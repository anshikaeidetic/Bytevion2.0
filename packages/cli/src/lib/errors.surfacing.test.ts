import assert from 'node:assert/strict'
import { test } from 'node:test'

import { byteErrorFromResponse, exitForStatus } from './errors'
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
  // BV-057: a 503 is a transient 5xx, so it exits 6 (upstream), NOT 4 (not-configured). The
  // body code is still lifted for remediation; only the exit class changed.
  const err = byteErrorFromResponse({ detail: 'BYTE_ALIAS_NOT_CONFIGURED' }, 503, 'Service Unavailable')
  assert.equal(err.code, 'BYTE_ALIAS_NOT_CONFIGURED')
  assert.equal(err.exit, 6)
})

test('byteErrorFromResponse lifts a structured {code, detail} object detail (MCP test endpoint)', () => {
  const err = byteErrorFromResponse(
    { detail: { code: 'BYTE_MCP_UNREACHABLE', detail: 'connection refused' } },
    502,
    'Bad Gateway',
  )
  assert.equal(err.code, 'BYTE_MCP_UNREACHABLE')
  assert.equal(err.message, 'connection refused')
  assert.equal(err.exit, 6)
  // An object detail WITHOUT a string code stays on the statusText fallback (defensive).
  const unknown = byteErrorFromResponse({ detail: { reason: 'x' } }, 400, 'Bad Request')
  assert.equal(unknown.code, 'BYTE_HTTP_ERROR')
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

// --- BV-057: exit-code class for 503 and the rest of the status map -----------------------

test('BV-057: a 503 exits 6 (5xx upstream), distinct from 404 not-configured (exit 4)', () => {
  assert.equal(exitForStatus(503), 6, '503 is transient 5xx -> upstream, not not-configured')
  assert.equal(exitForStatus(404), 4, '404 stays the only not-configured status')
  assert.equal(exitForStatus(500), 6)
  assert.equal(exitForStatus(502), 6)
  assert.equal(exitForStatus(504), 6)
  assert.equal(exitForStatus(429), 6)
  assert.equal(exitForStatus(401), 3)
  assert.equal(exitForStatus(403), 3)
  assert.equal(exitForStatus(0), 5)
  assert.equal(exitForStatus(400), 1)
  assert.equal(exitForStatus(422), 1)
})

test('BV-057: byteErrorFromResponse stamps exit 6 on a bare 503 (statusText only)', () => {
  const err = byteErrorFromResponse(undefined, 503, 'Service Unavailable')
  assert.equal(err.exit, 6)
  assert.equal(err.status, 503)
})

// --- BV-058 / BV-025: the 4xx friendly bucket; bare HTTP statusText never leaks -----------

test('BV-058: a 422 with only a statusText body yields a friendly panel, NOT raw "Unprocessable Entity"', () => {
  // This is the exact `explain <bad-id>` case: a 422 whose body carries no usable message, so
  // byteErrorFromResponse falls back to the statusText. The friendly layer must NOT surface that
  // bare phrase.
  const err = byteErrorFromResponse({ detail: [{ type: 'value_error' }] }, 422, 'Unprocessable Entity')
  const f = friendlyError(err)
  assert.ok(!/unprocessable entity/i.test(f.issue), 'the raw status phrase never leaks as the issue')
  assert.ok(!/unprocessable entity/i.test(f.why))
  // BV-025: it reads as an actionable not-found-style hint pointing at how to find a valid id.
  assert.match(f.next, /requests/i)
})

test('BV-058: a 400 with only statusText does not leak "Bad Request" as the issue', () => {
  const err = byteErrorFromResponse(undefined, 400, 'Bad Request')
  const f = friendlyError(err)
  assert.ok(!/^bad request$/i.test(f.issue.trim()))
  assert.match(f.issue, /could not be processed/i)
})

test('BV-058: a 4xx with a REAL server reason folds that reason into the issue', () => {
  // When the gateway DOES send a real message, surface it (it is genuinely useful), not a generic line.
  const err = byteErrorFromResponse(
    { error: { code: 'BYTE_BAD_INPUT', message: 'samples must be between 1 and 100' } },
    422,
    'Unprocessable Entity',
  )
  const f = friendlyError(err)
  assert.match(f.issue, /samples must be between 1 and 100/)
})

test('BV-058: an unhandled 4xx (e.g. 409) still avoids a bare statusText leak', () => {
  const err = byteErrorFromResponse(undefined, 409, 'Conflict')
  const f = friendlyError(err)
  assert.ok(!/^conflict$/i.test(f.issue.trim()), 'no bare status phrase as the issue')
  assert.match(f.why, /HTTP 409/)
})
