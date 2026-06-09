import assert from 'node:assert/strict'
import { test } from 'node:test'

import { knownOptKeys } from './set'

// BV-011: `opt set <garbage> off` used to "succeed" (exit 0) for any layer name. The fix validates
// the requested field against the keys the server's `opt show` actually exposes. knownOptKeys is the
// pure extractor of that set (layers[].key ∪ the boolean settings fields), so it tests with no server.

test('knownOptKeys collects layer keys from layers[].key', () => {
  const payload = { layers: [{ key: 'verified_reuse', enabled: true }, { key: 'tool_contract_gate', enabled: false }] }
  const keys = knownOptKeys(payload)
  assert.ok(keys.has('verified_reuse'))
  assert.ok(keys.has('tool_contract_gate'))
})

test('knownOptKeys collects boolean settings fields and ignores non-boolean ones', () => {
  const payload = {
    settings: {
      compression_enabled: true,
      response_cache_enabled: false,
      default_mode: 'maximum', // a string, not a toggle -> excluded
      cache_mode: 'aggressive', // a string -> excluded
      some_count: 5, // a number -> excluded
    },
  }
  const keys = knownOptKeys(payload)
  assert.ok(keys.has('compression_enabled'))
  assert.ok(keys.has('response_cache_enabled'))
  assert.ok(!keys.has('default_mode'), 'a string mode is not a toggleable layer')
  assert.ok(!keys.has('cache_mode'))
  assert.ok(!keys.has('some_count'))
})

test('knownOptKeys unions layer keys and settings booleans', () => {
  const payload = {
    layers: [{ key: 'verified_reuse' }],
    settings: { compression_enabled: true },
  }
  const keys = knownOptKeys(payload)
  assert.ok(keys.has('verified_reuse'))
  assert.ok(keys.has('compression_enabled'))
})

test('knownOptKeys reads settings off the top level when there is no nested settings object', () => {
  // Some responses put the booleans at the top level rather than under .settings.
  const payload = { compression_enabled: true, response_cache_enabled: true, layers: [] }
  const keys = knownOptKeys(payload)
  assert.ok(keys.has('compression_enabled'))
  assert.ok(keys.has('response_cache_enabled'))
})

test('knownOptKeys returns an empty set for an unusable payload (caller then stays permissive)', () => {
  assert.equal(knownOptKeys(undefined).size, 0)
  assert.equal(knownOptKeys(null).size, 0)
  assert.equal(knownOptKeys('nope').size, 0)
  // No layers, no boolean settings -> nothing to validate against.
  assert.equal(knownOptKeys({ settings: { default_mode: 'maximum' } }).size, 0)
})

test('a typo layer name is NOT in the known set, but a real one is (the BV-011 guard input)', () => {
  const payload = { layers: [{ key: 'verified_reuse' }], settings: { compression_enabled: true } }
  const keys = knownOptKeys(payload)
  assert.ok(!keys.has('definitely_not_a_real_layer'), 'a garbage layer is rejected by the guard')
  assert.ok(keys.has('verified_reuse'), 'a real layer passes the guard')
})
