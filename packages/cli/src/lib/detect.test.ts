import assert from 'node:assert/strict'
import { test } from 'node:test'

import { configPathFor, detectTools } from './detect'
import { findIntegration, listIntegrations } from './integrations'

// detect.ts must derive its probe set from the integration registry so the two can never
// drift: every integration is reported, and every reported tool is a real integration.

test('detectTools reports exactly one row per integration', () => {
  const tools = detectTools()
  const igKeys = listIntegrations().map((i) => i.key)
  assert.equal(tools.length, igKeys.length, 'detect count must equal integration count')

  const detKeys = new Set(tools.map((t) => t.key))
  assert.equal(detKeys.size, tools.length, 'duplicate detected keys')

  for (const key of igKeys) assert.ok(detKeys.has(key), `integration ${key} is not detected`)
  for (const t of tools) assert.ok(findIntegration(t.key), `detected ${t.key} is not an integration`)
})

test('every detected row has a coherent shape', () => {
  for (const t of detectTools()) {
    assert.equal(typeof t.key, 'string')
    assert.equal(typeof t.title, 'string')
    assert.equal(typeof t.installed, 'boolean')
    assert.ok(['binary', 'config', 'both', 'none'].includes(t.reason), `${t.key}: bad reason ${t.reason}`)
    assert.equal(typeof t.canAutoWrite, 'boolean')
    // installed implies a non-none reason; not-installed implies none
    if (t.installed) assert.notEqual(t.reason, 'none', `${t.key}: installed but reason none`)
    else assert.equal(t.reason, 'none', `${t.key}: not installed but reason ${t.reason}`)
  }
})

test('canAutoWrite mirrors whether the integration builds a settingsFile', () => {
  for (const t of detectTools()) {
    const file = findIntegration(t.key)!.build({ baseUrl: '', byteKey: '', modelAlias: '' }).settingsFile
    assert.equal(t.canAutoWrite, Boolean(file), `${t.key}: canAutoWrite mismatch`)
  }
})

test('configPathFor returns the writer path for auto-writable tools', () => {
  // tools with a settingsFile resolve to that exact path
  for (const key of ['codex', 'pearai', 'gptme', 'opencode', 'zed', 'claude-code']) {
    const p = configPathFor(key)
    assert.ok(typeof p === 'string' && p.length > 0, `${key}: expected a config path`)
    const file = findIntegration(key)!.build({ baseUrl: '', byteKey: '', modelAlias: 'auto' }).settingsFile!
    assert.equal(p, file.path, `${key}: configPathFor should match the writer path`)
  }
})

test('configPathFor falls back to a probe dir for tools without a writer', () => {
  // plandex has no settingsFile but has known config dirs
  assert.ok(typeof configPathFor('plandex') === 'string', 'plandex should resolve to a probe dir')
  // unknown keys resolve to undefined
  assert.equal(configPathFor('totally-unknown-tool'), undefined)
})
