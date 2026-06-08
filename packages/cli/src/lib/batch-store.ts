import { existsSync, mkdirSync, readFileSync, readdirSync, renameSync, writeFileSync } from 'node:fs'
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

export function loadBatch(name: string): BatchRecord | undefined {
  const path = batchPath(name)
  if (!existsSync(path)) return undefined
  try {
    const data = JSON.parse(readFileSync(path, 'utf8')) as BatchRecord
    if (!data || typeof data !== 'object' || !Array.isArray(data.jobIds)) return undefined
    return data
  } catch {
    return undefined
  }
}

// Create or replace a batch record outright.
export function saveBatch(name: string, jobIds: string[], model?: string): BatchRecord {
  const now = new Date().toISOString()
  const existing = loadBatch(name)
  const record: BatchRecord = {
    batch: sanitizeBatchName(name),
    jobIds: dedupe(jobIds),
    model: model ?? existing?.model,
    createdAt: existing?.createdAt ?? now,
    updatedAt: now,
  }
  persist(batchPath(name), record)
  return record
}

// Append job ids to a batch (creating it if absent), preserving order and de-duping.
export function appendBatch(name: string, jobIds: string[], model?: string): BatchRecord {
  const existing = loadBatch(name)
  const merged = dedupe([...(existing?.jobIds ?? []), ...jobIds])
  return saveBatch(name, merged, model ?? existing?.model)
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
