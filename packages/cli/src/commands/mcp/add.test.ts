import assert from 'node:assert/strict'
import { test } from 'node:test'

import { parseHeaders } from './add'
import { ByteError } from '../../lib/errors'

// BV-012: `mcp add ... --header NoColonHeader` used to SILENTLY DROP the malformed header, so a
// server could be registered with no auth and the user only found out on a later 401. parseHeaders
// now throws a usage error (exit 2) on any header lacking a ':'.

test('parseHeaders parses well-formed KEY:VALUE headers', () => {
  const h = parseHeaders(['Authorization:Bearer abc', 'X-Tenant:acme'])
  assert.deepEqual(h, { Authorization: 'Bearer abc', 'X-Tenant': 'acme' })
})

test('parseHeaders splits on the FIRST colon so values may contain colons', () => {
  const h = parseHeaders(['Authorization:Bearer a:b:c'])
  assert.equal(h.Authorization, 'Bearer a:b:c')
})

test('parseHeaders trims surrounding whitespace on key and value', () => {
  const h = parseHeaders(['  X-Key  :  val  '])
  assert.deepEqual(h, { 'X-Key': 'val' })
})

test('parseHeaders THROWS (exit 2) on a header with no colon (BV-012)', () => {
  let caught: unknown
  try {
    parseHeaders(['NoColonHeader'])
    assert.fail('expected parseHeaders to throw on a colon-less header')
  } catch (err) {
    caught = err
  }
  assert.ok(caught instanceof ByteError)
  assert.equal((caught as ByteError).code, 'BYTE_MCP_HEADER_INVALID')
  assert.equal((caught as ByteError).exit, 2)
  assert.match((caught as ByteError).message, /NoColonHeader/)
})

test('parseHeaders rejects a header whose key is empty (leading colon)', () => {
  assert.throws(() => parseHeaders([':justavalue']), (err: unknown) => err instanceof ByteError && (err as ByteError).code === 'BYTE_MCP_HEADER_INVALID')
})

test('parseHeaders rejects the whole set when ANY header is malformed (no silent drop)', () => {
  // A good header alongside a bad one must still fail, so a typo can never be silently dropped
  // while the rest registers with partial auth.
  assert.throws(() => parseHeaders(['X-Auth:val', 'NoColonHeader']), ByteError)
})

test('parseHeaders returns an empty object for no headers', () => {
  assert.deepEqual(parseHeaders(undefined), {})
  assert.deepEqual(parseHeaders([]), {})
})
