import assert from 'node:assert/strict'
import { test } from 'node:test'

import Sessions from './index'

// BV-032: the CLI `sessions` count lists CLI-scope sessions only, which legitimately differs from
// the dashboard's "Active sessions" (it includes web/browser sessions). The fix documents that in
// the command help so the difference is understood as a scope filter, not a discrepancy.

test('sessions help documents that it lists CLI-scope sessions only (BV-032)', () => {
  const desc = (Sessions as any).description as string
  assert.ok(typeof desc === 'string' && desc.length > 0)
  assert.match(desc, /CLI-scope/i)
  // It names the dashboard count so the reader knows WHY the numbers can differ.
  assert.match(desc, /dashboard/i)
  assert.match(desc, /browser|web/i)
})
