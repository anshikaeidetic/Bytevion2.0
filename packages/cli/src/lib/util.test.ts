import assert from 'node:assert/strict'
import { test } from 'node:test'

import { spawnDetached, withTimeout } from './util'

// spawnDetached underpins openBrowser's robustness (G5-A): a launchable command resolves
// true, a missing one rejects (ENOENT). openBrowser folds those into a boolean so the login
// flow can print the URL manually on failure instead of silently hanging. We test the
// mechanism here rather than openBrowser directly, since the latter would launch a real
// browser as a side effect.

test('spawnDetached resolves true for a command that launches', async () => {
  // `node -e 0` exits immediately; the point is it spawns without an ENOENT.
  const ok = await spawnDetached(process.execPath, ['-e', '0'])
  assert.equal(ok, true)
})

test('spawnDetached rejects when the command does not exist', async () => {
  await assert.rejects(() => spawnDetached('byte-no-such-binary-xyzzy', []))
})

test('withTimeout falls back when the promise does not settle in time', async () => {
  const result = await withTimeout(new Promise<string>(() => {}), 5, 'fallback')
  assert.equal(result, 'fallback')
})
