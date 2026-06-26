import assert from 'node:assert/strict'
import { test } from 'node:test'

import OptSet, { knownOptKeys, normalizeOptKey, persistedOptValue } from './set'

// BV-011: `opt set <garbage> off` used to "succeed" (exit 0) for any layer name. The fix validates
// the requested field against the public keys the server's `opt show` exposes. knownOptKeys is the
// pure extractor of that set (layers/cards key union the boolean settings fields), so it tests with
// no server.

test('normalizeOptKey maps legacy *_enabled names to public optimization keys', () => {
  assert.equal(normalizeOptKey('compression_enabled'), 'compression')
  assert.equal(normalizeOptKey('response_cache_enabled'), 'response_cache')
  assert.equal(normalizeOptKey('verified_reuse'), 'verified_reuse')
})

test('knownOptKeys collects public layer keys from layers[].key and cards[].key', () => {
  const payload = {
    layers: [{ key: 'verified_reuse', enabled: true }],
    cards: [{ key: 'tool_contract_gate', enabled: false }],
  }
  const keys = knownOptKeys(payload)
  assert.ok(keys.has('verified_reuse'))
  assert.ok(keys.has('tool_contract_gate'))
})

test('knownOptKeys collects public boolean settings fields and ignores non-boolean ones', () => {
  const payload = {
    settings: {
      compression: true,
      response_cache: false,
      default_mode: 'maximum',
      cache_mode: 'aggressive',
      some_count: 5,
    },
  }
  const keys = knownOptKeys(payload)
  assert.ok(keys.has('compression'))
  assert.ok(keys.has('response_cache'))
  assert.ok(!keys.has('default_mode'), 'a string mode is not a toggleable layer')
  assert.ok(!keys.has('cache_mode'))
  assert.ok(!keys.has('some_count'))
})

test('knownOptKeys normalizes legacy boolean settings fields to public keys', () => {
  const payload = {
    settings: {
      compression_enabled: true,
      response_cache_enabled: false,
    },
  }
  const keys = knownOptKeys(payload)
  assert.ok(keys.has('compression'))
  assert.ok(keys.has('response_cache'))
  assert.ok(!keys.has('compression_enabled'))
  assert.ok(!keys.has('response_cache_enabled'))
})

test('knownOptKeys unions layer keys and settings booleans', () => {
  const payload = {
    layers: [{ key: 'verified_reuse' }],
    settings: { compression: true },
  }
  const keys = knownOptKeys(payload)
  assert.ok(keys.has('verified_reuse'))
  assert.ok(keys.has('compression'))
})

test('knownOptKeys reads settings off the top level when there is no nested settings object', () => {
  const payload = { compression: true, response_cache: true, layers: [] }
  const keys = knownOptKeys(payload)
  assert.ok(keys.has('compression'))
  assert.ok(keys.has('response_cache'))
})

test('knownOptKeys returns an empty set for an unusable payload (caller then stays permissive)', () => {
  assert.equal(knownOptKeys(undefined).size, 0)
  assert.equal(knownOptKeys(null).size, 0)
  assert.equal(knownOptKeys('nope').size, 0)
  // No layers/cards, no boolean settings -> nothing to validate against.
  assert.equal(knownOptKeys({ settings: { default_mode: 'maximum' } }).size, 0)
})

test('a typo layer name is NOT in the known set, but a real one is (the BV-011 guard input)', () => {
  const payload = { layers: [{ key: 'verified_reuse' }], settings: { compression: true } }
  const keys = knownOptKeys(payload)
  assert.ok(!keys.has('definitely_not_a_real_layer'), 'a garbage layer is rejected by the guard')
  assert.ok(keys.has('verified_reuse'), 'a real layer passes the guard')
})

test('opt set examples use public keys, not legacy *_enabled settings fields', () => {
  const examples = (OptSet as any).examples.join('\n')
  assert.match(examples, /opt set compression off/)
  assert.match(examples, /opt set response_cache on/)
  assert.doesNotMatch(examples, /_enabled/)
})

test('persistedOptValue reports the server-persisted value from layers/cards/settings when present', () => {
  assert.equal(persistedOptValue({ layers: [{ key: 'compression', enabled: false }] }, 'compression', true), false)
  assert.equal(persistedOptValue({ cards: [{ key: 'response_cache', enabled: true }] }, 'response_cache', false), true)
  assert.equal(persistedOptValue({ settings: { compression: false } }, 'compression', true), false)
  assert.equal(persistedOptValue({ settings: { response_cache_enabled: true } }, 'response_cache', false), true)
  assert.equal(persistedOptValue({}, 'compression', true), true)
})
