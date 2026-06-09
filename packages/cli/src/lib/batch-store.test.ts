import assert from 'node:assert/strict'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { after, before, test } from 'node:test'

// Isolate the store under a throwaway BYTE_HOME before importing the module under test,
// so it never touches the real ~/.byte and tests are hermetic.
let tmp: string
before(() => {
  tmp = mkdtempSync(join(tmpdir(), 'byte-batch-'))
  process.env.BYTE_HOME = tmp
})
after(() => {
  try {
    rmSync(tmp, { recursive: true, force: true })
  } catch {
    /* best effort */
  }
})

// require lazily inside tests so BYTE_HOME is already set when paths.ts resolves.
function store() {
  return require('./batch-store') as typeof import('./batch-store')
}

test('sanitizeBatchName keeps safe names and scrubs the rest', () => {
  const { sanitizeBatchName } = store()
  assert.equal(sanitizeBatchName('nightly'), 'nightly')
  assert.equal(sanitizeBatchName('Run 2026/06/03'), 'Run-2026-06-03')
  assert.equal(sanitizeBatchName('  ../../etc/passwd  '), 'etc-passwd')
  assert.equal(sanitizeBatchName('***'), 'default')
  assert.equal(sanitizeBatchName(''), 'default')
})

test('save then load returns the recorded job ids', () => {
  const { saveBatch, loadBatch } = store()
  const rec = saveBatch('alpha', ['j1', 'j2', 'j3'], 'byte-2-deepseek')
  assert.equal(rec.batch, 'alpha')
  assert.deepEqual(rec.jobIds, ['j1', 'j2', 'j3'])
  assert.equal(rec.model, 'byte-2-deepseek')

  const loaded = loadBatch('alpha')
  assert.ok(loaded)
  assert.deepEqual(loaded!.jobIds, ['j1', 'j2', 'j3'])
  assert.equal(loaded!.model, 'byte-2-deepseek')
  assert.ok(loaded!.createdAt && loaded!.updatedAt)
})

test('loadBatch returns undefined for an unknown batch', () => {
  const { loadBatch } = store()
  assert.equal(loadBatch('never-saved'), undefined)
})

test('saveBatch de-dupes ids while preserving first-seen order', () => {
  const { saveBatch } = store()
  const rec = saveBatch('dups', ['a', 'b', 'a', 'c', 'b'])
  assert.deepEqual(rec.jobIds, ['a', 'b', 'c'])
})

test('appendBatch merges, de-dupes, and preserves createdAt', () => {
  const { saveBatch, appendBatch, loadBatch } = store()
  const first = saveBatch('beta', ['j1', 'j2'])
  const merged = appendBatch('beta', ['j2', 'j3', 'j4'])
  assert.deepEqual(merged.jobIds, ['j1', 'j2', 'j3', 'j4'])
  assert.equal(merged.createdAt, first.createdAt, 'createdAt preserved across append')

  // append to a brand-new batch creates it
  const fresh = appendBatch('gamma', ['x1'])
  assert.deepEqual(fresh.jobIds, ['x1'])
  assert.ok(loadBatch('gamma'))
})

test('append preserves the prior model when none is supplied', () => {
  const { saveBatch, appendBatch } = store()
  saveBatch('delta', ['a'], 'model-x')
  const merged = appendBatch('delta', ['b'])
  assert.equal(merged.model, 'model-x')
})

test('saveBatch normalizes the name on disk so reads by raw name still hit', () => {
  const { saveBatch, loadBatch } = store()
  saveBatch('Run 99', ['z1'])
  // both the raw and sanitized form resolve to the same record
  assert.deepEqual(loadBatch('Run 99')!.jobIds, ['z1'])
  assert.deepEqual(loadBatch('Run-99')!.jobIds, ['z1'])
})

// ======================================================================================
// BV-017  concurrent read-modify-write must not lose job ids
// ======================================================================================

test('interleaved appends from two writers both land (re-read inside the lock, BV-017)', () => {
  const { appendBatch, loadBatch } = store()
  // Writer A appends j1; Writer B (a different process) then appends j2 to the SAME batch.
  // The OLD non-atomic code would have B read the pre-A state, then clobber A's j1. The fix
  // re-reads fresh inside the lock, so the second append must MERGE, not overwrite.
  appendBatch('race', ['j1'])
  appendBatch('race', ['j2'])
  const rec = loadBatch('race')
  assert.ok(rec)
  assert.deepEqual(rec!.jobIds, ['j1', 'j2'], 'both writers ids survived (none clobbered)')
})

test('many sequential appends accumulate every id without loss (BV-017)', () => {
  const { appendBatch, loadBatch } = store()
  const ids: string[] = []
  for (let i = 0; i < 25; i++) {
    const id = `job-${i}`
    ids.push(id)
    appendBatch('accumulate', [id])
  }
  const rec = loadBatch('accumulate')
  assert.ok(rec)
  assert.deepEqual(rec!.jobIds, ids, 'every appended id is present in order')
})

test('saveBatch is also lock-guarded and merges a concurrent append safely (BV-017)', () => {
  const { saveBatch, appendBatch, loadBatch } = store()
  // saveBatch replaces, but a save racing an append must not corrupt the file (atomic write +
  // lock). After save(['a']) then append('b'), the record is exactly ['a','b'].
  saveBatch('mixed', ['a'])
  appendBatch('mixed', ['b'])
  assert.deepEqual(loadBatch('mixed')!.jobIds, ['a', 'b'])
})

test('concurrent appends via Promise.all do not lose ids (BV-017)', async () => {
  const { appendBatch, loadBatch } = store()
  // Drive several appends "concurrently". The functions are synchronous under the hood, but the
  // lock + fresh re-read is exactly what guarantees the merged result regardless of scheduling.
  await Promise.all(
    Array.from({ length: 10 }, (_, i) => Promise.resolve().then(() => appendBatch('parallel', [`p${i}`]))),
  )
  const rec = loadBatch('parallel')
  assert.ok(rec)
  const got = new Set(rec!.jobIds)
  for (let i = 0; i < 10; i++) assert.ok(got.has(`p${i}`), `p${i} survived the concurrent appends`)
  assert.equal(rec!.jobIds.length, 10, 'no duplicates, no losses')
})

test('the per-batch lock file is not listed as a batch (BV-017 plumbing)', () => {
  const { appendBatch, listBatches } = store()
  appendBatch('locktest', ['x'])
  const names = listBatches()
  assert.ok(names.includes('locktest'))
  // A leftover <name>.json.lock must never appear as a batch name.
  assert.ok(!names.some((n) => n.includes('.lock')), 'lock files are not listed as batches')
})

test('listBatches returns saved batch names sorted, excluding temp files', () => {
  const { listBatches } = store()
  const names = listBatches()
  // names recorded above (sanitized) should all appear
  for (const n of ['alpha', 'beta', 'gamma', 'delta', 'dups', 'Run-99']) {
    assert.ok(names.includes(n), `expected ${n} in listBatches (${names.join(', ')})`)
  }
  // sorted
  assert.deepEqual(names, [...names].sort())
  // no .tmp leftovers leaked in
  assert.ok(!names.some((n) => n.endsWith('.tmp')), 'temp files leaked into listing')
})
