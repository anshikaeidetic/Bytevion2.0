import { existsSync, mkdirSync, openSync, closeSync, readFileSync, readdirSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

import { byteDir } from './paths'

// Local record of a submitted batch so `bytevion batch poll --resume` can pick a run back up
// after the terminal closed, without re-listing the whole org. Stored per named batch
// under ~/.byte/batch/<batch>.json. Purely additive: nothing reads this unless --resume
// (or save) is used, so default behavior is unchanged.
export interface BatchRecord {
  batch: string
  jobIds: string[]
  model?: string
  createdAt: string
  updatedAt: string
}

function batchRoot(): string {
  const dir = join(byteDir(), 'batch')
  mkdirSync(dir, { recursive: true, mode: 0o700 })
  return dir
}

// Keep batch names filesystem-safe; callers may pass arbitrary labels. Path separators
// and traversal segments are scrubbed so a name can never escape the batch dir.
export function sanitizeBatchName(name: string): string {
  const cleaned = name
    .trim()
    .replace(/\.+/g, '.') // collapse dot-runs (kills ".." traversal)
    .replace(/[^a-zA-Z0-9._-]+/g, '-') // path separators / spaces / etc → dash
    .replace(/^[.\-]+|[.\-]+$/g, '') // trim leading/trailing dots and dashes
  return cleaned || 'default'
}

function batchPath(name: string): string {
  return join(batchRoot(), `${sanitizeBatchName(name)}.json`)
}

function persist(path: string, record: BatchRecord): void {
  const tmp = `${path}.tmp`
  writeFileSync(tmp, `${JSON.stringify(record, null, 2)}\n`, { mode: 0o600 })
  renameSync(tmp, path)
}

// Read a record straight off disk (no lock). Returns undefined when the file is absent or the
// JSON is unusable, so a half-written / corrupt record never crashes a resume.
function readRecord(path: string): BatchRecord | undefined {
  if (!existsSync(path)) return undefined
  try {
    const data = JSON.parse(readFileSync(path, 'utf8')) as BatchRecord
    if (!data || typeof data !== 'object' || !Array.isArray(data.jobIds)) return undefined
    return data
  } catch {
    return undefined
  }
}

export function loadBatch(name: string): BatchRecord | undefined {
  return readRecord(batchPath(name))
}

// BV-017: appendBatch/saveBatch were a non-atomic read-modify-write — two concurrent submits to
// the SAME batch name each loaded, merged, and wrote, so the second writer clobbered the first
// writer's job ids and resumable jobs were silently lost. We guard the read-modify-write with an
// exclusive O_CREAT|O_EXCL lock file per batch and, crucially, RE-READ the record fresh inside the
// lock so the merge always sees the latest on-disk ids. A stale lock (a crashed prior writer) is
// reclaimed after a short timeout so a dead lock can never wedge submits forever.
const LOCK_STALE_MS = 10_000
const LOCK_RETRY_MS = 25
const LOCK_MAX_WAIT_MS = 5_000

function lockPath(path: string): string {
  return `${path}.lock`
}

// Acquire the per-batch lock, run `mutate` against the freshly re-read record, persist the result,
// and always release the lock. `mutate` receives the current on-disk record (or undefined) and
// returns the record to write. Synchronous on purpose: the whole critical section is tiny local IO,
// and a sync section cannot be interleaved within a single Node process, which closes the
// same-process race; the lock file closes the cross-process race.
function withBatchLock(path: string, mutate: (current: BatchRecord | undefined) => BatchRecord): BatchRecord {
  const lock = lockPath(path)
  const deadline = Date.now() + LOCK_MAX_WAIT_MS
  let fd: number | undefined
  for (;;) {
    try {
      // wx: create-exclusive. Succeeds only if no live lock exists.
      fd = openSync(lock, 'wx')
      break
    } catch (err: any) {
      if (err?.code !== 'EEXIST') throw err
      // Someone holds it. Reclaim a stale lock (crashed writer) past the timeout, else spin briefly.
      let stale = false
      try {
        const ageMs = Date.now() - Number(readFileSync(lock, 'utf8'))
        stale = !Number.isFinite(ageMs) || ageMs > LOCK_STALE_MS
      } catch {
        stale = true
      }
      if (stale) {
        try {
          rmSync(lock, { force: true })
        } catch {
          /* another writer may have just released it; retry the open */
        }
        continue
      }
      if (Date.now() > deadline) {
        // Could not get the lock in time. Fall back to a best-effort lockless read-modify-write so
        // a contended-but-not-dead lock degrades to today's behavior rather than failing the submit.
        return persistUnlocked(path, mutate)
      }
      spinSync(LOCK_RETRY_MS)
    }
  }
  try {
    writeFileSync(fd, String(Date.now()))
  } catch {
    /* recording the lock timestamp is best-effort */
  }
  try {
    const next = mutate(readRecord(path))
    persist(path, next)
    return next
  } finally {
    if (fd !== undefined) {
      try {
        closeSync(fd)
      } catch {
        /* ignore */
      }
    }
    try {
      rmSync(lock, { force: true })
    } catch {
      /* ignore */
    }
  }
}

// Lockless fallback used only when the lock could not be acquired within the wait budget.
function persistUnlocked(path: string, mutate: (current: BatchRecord | undefined) => BatchRecord): BatchRecord {
  const next = mutate(readRecord(path))
  persist(path, next)
  return next
}

// A tiny synchronous busy-wait between lock attempts. Atomics.wait on a throwaway buffer yields a
// precise sub-process-tick sleep with no event-loop dependency (the critical section is sync).
function spinSync(ms: number): void {
  try {
    Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms)
  } catch {
    // SharedArrayBuffer/Atomics unavailable: a no-op spin still re-checks the lock immediately.
  }
}

// Build the merged record from the freshly re-read `current` plus the incoming ids. Order is
// preserved and ids are de-duped; createdAt is carried from the existing record so an append never
// resets it; model falls back to the supplied value, then the existing one.
function mergeRecord(name: string, current: BatchRecord | undefined, jobIds: string[], model: string | undefined, mode: 'replace' | 'append'): BatchRecord {
  const now = new Date().toISOString()
  const base = mode === 'append' ? current?.jobIds ?? [] : []
  return {
    batch: sanitizeBatchName(name),
    jobIds: dedupe([...base, ...jobIds]),
    model: model ?? current?.model,
    createdAt: current?.createdAt ?? now,
    updatedAt: now,
  }
}

// Create or replace a batch record outright (still lock-guarded so a concurrent append cannot be
// lost between this read and write).
export function saveBatch(name: string, jobIds: string[], model?: string): BatchRecord {
  return withBatchLock(batchPath(name), (current) => mergeRecord(name, current, jobIds, model, 'replace'))
}

// Append job ids to a batch (creating it if absent), preserving order and de-duping. The merge runs
// against a fresh re-read INSIDE the lock, so two concurrent appends to the same batch both land
// (BV-017) instead of the second clobbering the first.
export function appendBatch(name: string, jobIds: string[], model?: string): BatchRecord {
  return withBatchLock(batchPath(name), (current) => mergeRecord(name, current, jobIds, model, 'append'))
}

export function listBatches(): string[] {
  try {
    return readdirSync(batchRoot())
      .filter((f) => f.endsWith('.json') && !f.endsWith('.tmp.json'))
      .map((f) => f.slice(0, -'.json'.length))
      .sort()
  } catch {
    return []
  }
}

function dedupe(ids: string[]): string[] {
  const seen = new Set<string>()
  const out: string[] = []
  for (const id of ids) {
    const s = String(id)
    if (!s || seen.has(s)) continue
    seen.add(s)
    out.push(s)
  }
  return out
}
