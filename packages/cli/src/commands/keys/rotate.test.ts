import assert from 'node:assert/strict'
import { test } from 'node:test'

import { collectSyncFailures } from './rotate'

// `keys rotate --sync` reports exactly which wired tools did NOT take the new key. The
// failure-collection is pure over a `bytevion sync` result, so it tests without a server.

test('collectSyncFailures flags parse errors, verify failures, and unverified tools', () => {
  const syncResult = {
    model: 'auto',
    synced: [
      { target: 'opencode', drift: 'reapplied', verified: true },
      { target: 'codex', drift: 'parse_error', verified: false },
      { target: 'zed', drift: 'verify_failed', verified: false, reason: 'BYTE_KEY_REQUIRED' },
      { target: 'cursor', drift: 'in-sync', verified: false },
    ],
  }
  const failures = collectSyncFailures(syncResult).map((f) => f.target).sort()
  assert.deepEqual(failures, ['codex', 'cursor', 'zed'])
})

test('collectSyncFailures returns [] when every tool verified', () => {
  const syncResult = { synced: [{ target: 'opencode', drift: 'in-sync', verified: true }] }
  assert.deepEqual(collectSyncFailures(syncResult), [])
})

test('collectSyncFailures tolerates a missing/garbage sync result', () => {
  assert.deepEqual(collectSyncFailures(undefined), [])
  assert.deepEqual(collectSyncFailures({}), [])
  assert.deepEqual(collectSyncFailures({ synced: 'nope' }), [])
})
