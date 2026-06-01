import assert from 'node:assert/strict'
import { test } from 'node:test'

import { byteErrorFromResponse } from './errors'
import { friendlyError, renderErrorPanel } from './friendly'

// The gateway emits an OpenAI/Anthropic-compatible envelope:
//   { error: { message, type, code }, detail }
// byteErrorFromResponse must lift the machine code from `error.code` (so remediation
// maps), keep the rich human message from `error.message`, and never lose the legacy
// top-level `detail` string for older envelopes.

test('byteErrorFromResponse prefers error.code and error.message from the object envelope', () => {
  const err = byteErrorFromResponse(
    { error: { message: 'BYTE_NATIVE_REQUEST_FAILED: upstream 503', type: 'byte_gateway_error', code: 'BYTE_NATIVE_REQUEST_FAILED' }, detail: 'BYTE_NATIVE_REQUEST_FAILED' },
    502,
    'Bad Gateway',
  )
  assert.equal(err.code, 'BYTE_NATIVE_REQUEST_FAILED')
  assert.equal(err.message, 'BYTE_NATIVE_REQUEST_FAILED: upstream 503')
  assert.equal(err.status, 502)
  assert.equal(err.exit, 6)
})

test('byteErrorFromResponse falls back to the legacy top-level detail string', () => {
  const err = byteErrorFromResponse({ detail: 'BYTE_ALIAS_NOT_CONFIGURED' }, 503, 'Service Unavailable')
  assert.equal(err.code, 'BYTE_ALIAS_NOT_CONFIGURED')
  assert.equal(err.exit, 4)
})

test('byteErrorFromResponse tolerates a string error field and a raw string body', () => {
  const fromStringError = byteErrorFromResponse({ error: 'BYTE_RATE' }, 429, 'Too Many Requests')
  assert.equal(fromStringError.code, 'BYTE_RATE')
  assert.equal(fromStringError.exit, 6)

  const fromRaw = byteErrorFromResponse('plain text failure', 500, 'Internal Server Error')
  assert.equal(fromRaw.code, 'BYTE_HTTP_ERROR')
  assert.equal(fromRaw.message, 'plain text failure')
})

// friendlyError must turn the BYTE_* native codes into actionable guidance and fold the
// provider's reason (carried in the message as "CODE: reason") into the explanation.

test('friendlyError maps BYTE_NATIVE_REQUEST_FAILED to a provider-side message with the reason', () => {
  const err = byteErrorFromResponse(
    { error: { message: 'BYTE_NATIVE_REQUEST_FAILED: model is overloaded', code: 'BYTE_NATIVE_REQUEST_FAILED' } },
    502,
    'Bad Gateway',
  )
  const f = friendlyError(err)
  assert.match(f.issue, /provider hit an error/i)
  assert.match(f.issue, /model is overloaded/)
  assert.match(f.next, /retry/i)
})

test('friendlyError maps rate-limit, route, and key-rejected codes', () => {
  assert.match(friendlyError(byteErrorFromResponse({ error: { message: 'x', code: 'BYTE_NATIVE_RATE_LIMITED' } }, 429, '')).issue, /rate-limiting/i)
  assert.match(friendlyError(byteErrorFromResponse({ error: { message: 'x', code: 'BYTE_NATIVE_ROUTE_UNAVAILABLE' } }, 404, '')).issue, /model or route/i)
  assert.match(friendlyError(byteErrorFromResponse({ error: { message: 'x', code: 'BYTE_MODEL_KEY_REJECTED' } }, 401, '')).next, /rotate/i)
})

test('renderErrorPanel includes the raw code line when given a code', () => {
  const f = friendlyError(byteErrorFromResponse({ error: { message: 'x', code: 'BYTE_NATIVE_UNAVAILABLE' } }, 503, ''))
  const panel = renderErrorPanel(f, 'BYTE_NATIVE_UNAVAILABLE')
  assert.match(panel, /BYTE_NATIVE_UNAVAILABLE/)
})
