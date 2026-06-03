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
