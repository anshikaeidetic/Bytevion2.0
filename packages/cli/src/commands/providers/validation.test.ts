import assert from 'node:assert/strict'
import { test } from 'node:test'

import { validateProviderBaseUrl } from './add'
import { MAX_PRICE_PER_MTOK, validatePrice } from './set-pricing'
import { ByteError } from '../../lib/errors'

// BV-031: client-side input validation foot-guns.
//   providers add --provider-base-url : was unvalidated on the non-interactive path.
//   providers set-pricing --input/--output : accepted 0 (zeroes savings) and unbounded values.

// --- provider base URL must be a real http(s) URL ---

test('validateProviderBaseUrl accepts http and https URLs', () => {
  assert.equal(validateProviderBaseUrl('https://api.example.com/v1'), 'https://api.example.com/v1')
  assert.equal(validateProviderBaseUrl('http://localhost:11434/v1'), 'http://localhost:11434/v1')
})

test('validateProviderBaseUrl rejects a scheme-less or malformed URL (exit 2)', () => {
  for (const bad of ['api.example.com/v1', 'not a url', '']) {
    let caught: unknown
    try {
      validateProviderBaseUrl(bad)
      assert.fail(`expected ${JSON.stringify(bad)} to be rejected`)
    } catch (err) {
      caught = err
    }
    assert.ok(caught instanceof ByteError, `${JSON.stringify(bad)} threw a ByteError`)
    assert.equal((caught as ByteError).code, 'BYTE_PROVIDER_URL_INVALID')
    assert.equal((caught as ByteError).exit, 2)
  }
})

test('validateProviderBaseUrl rejects a non-http(s) scheme (file:, ftp:, javascript:)', () => {
  for (const bad of ['file:///etc/passwd', 'ftp://host/x', 'javascript:alert(1)']) {
    assert.throws(() => validateProviderBaseUrl(bad), (err: unknown) => err instanceof ByteError && (err as ByteError).code === 'BYTE_PROVIDER_URL_INVALID')
  }
})

// --- pricing must be strictly in (0, cap] ---

test('validatePrice accepts a normal positive price', () => {
  assert.equal(validatePrice('input', 0.27), 0.27)
  assert.equal(validatePrice('output', 1.1), 1.1)
})

test('validatePrice rejects 0 (a $0 price would zero out every savings calc)', () => {
  let caught: unknown
  try {
    validatePrice('input', 0)
    assert.fail('expected 0 to be rejected')
  } catch (err) {
    caught = err
  }
  assert.ok(caught instanceof ByteError)
  assert.equal((caught as ByteError).code, 'BYTE_PRICING_INVALID')
  assert.equal((caught as ByteError).exit, 2)
})

test('validatePrice rejects a negative price', () => {
  assert.throws(() => validatePrice('output', -1), ByteError)
})

test('validatePrice rejects NaN (e.g. Number("") -> NaN, the --input "" foot-gun)', () => {
  assert.throws(() => validatePrice('input', Number('')), (err: unknown) => err instanceof ByteError && (err as ByteError).code === 'BYTE_PRICING_INVALID')
})

test('validatePrice rejects a value above the per-million-token cap', () => {
  assert.throws(() => validatePrice('input', MAX_PRICE_PER_MTOK + 1), ByteError)
  // The cap itself is allowed (inclusive upper bound).
  assert.equal(validatePrice('input', MAX_PRICE_PER_MTOK), MAX_PRICE_PER_MTOK)
})
