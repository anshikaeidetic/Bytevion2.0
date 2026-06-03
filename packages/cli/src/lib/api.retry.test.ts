import assert from 'node:assert/strict'
import { afterEach, beforeEach, test } from 'node:test'

import { ByteApi } from './api'
import { ByteError } from './errors'

// These tests drive the resilient request() loop through a stubbed global fetch. Each case
// scripts a sequence of outcomes (an HTTP Response or a thrown transport error) and asserts
// on attempt counts, the headers we send, the backoff source, and the surfaced error.

interface Recorded {
  url: string
  method: string
  headers: Record<string, string>
  body?: string
}

type Outcome = Response | (() => never) | Error

const realFetch = globalThis.fetch
let calls: Recorded[] = []
let script: Outcome[] = []

function jsonResponse(status: number, body: unknown, headers: Record<string, string> = {}): Response {
  return new Response(body === undefined ? '' : JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json', ...headers },
  })
}

function abortError(): Error {
  const e = new Error('The operation was aborted')
  e.name = 'AbortError'
  return e
}

beforeEach(() => {
  calls = []
  script = []
  // Stub fetch to record the request and replay the next scripted outcome. We also stub the
  // global setTimeout used by the backoff sleeps so retries do not actually wait in tests.
  globalThis.fetch = (async (url: string, init: any) => {
    const headers: Record<string, string> = {}
    const h = init?.headers ?? {}
    for (const k of Object.keys(h)) headers[k.toLowerCase()] = h[k]
    calls.push({ url: String(url), method: init?.method ?? 'GET', headers, body: init?.body })
    const next = script.shift()
    if (next === undefined) throw new Error('fetch called more times than scripted')
    if (next instanceof Error) throw next
    if (typeof next === 'function') return (next as () => never)()
    return next
  }) as unknown as typeof fetch
})

afterEach(() => {
  globalThis.fetch = realFetch
})

// Patch out the real delay so retry loops resolve instantly. The module sleeps via
// setTimeout; replace it with an immediate scheduler for the duration of a test.
const realSetTimeout = globalThis.setTimeout
function instantTimers(): void {
  globalThis.setTimeout = ((fn: (...a: any[]) => void) => {
    fn()
    return 0 as any
  }) as any
}
afterEach(() => {
  globalThis.setTimeout = realSetTimeout
})

test('GET retries on a 503 then succeeds, surfacing the eventual body', async () => {
  instantTimers()
  script = [jsonResponse(503, { error: { code: 'BYTE_BUSY' } }), jsonResponse(200, { ok: true })]
  const api = new ByteApi('https://x.test')
  const res: any = await api.request('GET', '/api/v1/health')
  assert.deepEqual(res, { ok: true })
  assert.equal(calls.length, 2)
})

test('a plain POST is NOT retried (one attempt) and throws the real error', async () => {
  instantTimers()
  script = [jsonResponse(503, { error: { code: 'BYTE_BUSY', message: 'busy' } })]
  const api = new ByteApi('https://x.test')
  await assert.rejects(
    () => api.request('POST', '/api/v1/keys', { body: { name: 'k' } }),
    (err: ByteError) => {
      assert.equal(err.code, 'BYTE_BUSY')
      assert.equal(err.status, 503)
      return true
    },
  )
  assert.equal(calls.length, 1)
})

test('a POST WITH an idempotency key retries and sends a stable Idempotency-Key header', async () => {
  instantTimers()
  script = [jsonResponse(429, { error: { code: 'BYTE_RATE' } }), jsonResponse(200, { id: 1 })]
  const api = new ByteApi('https://x.test')
  const res: any = await api.request('POST', '/api/v1/keys', { body: { name: 'k' }, idempotencyKey: true })
  assert.deepEqual(res, { id: 1 })
  assert.equal(calls.length, 2)
  const key0 = calls[0].headers['idempotency-key']
  const key1 = calls[1].headers['idempotency-key']
  assert.ok(key0, 'first attempt carries an Idempotency-Key')
  assert.equal(key0, key1, 'the same key is replayed on retry so the server can dedupe')
})

test('an explicit idempotencyKeyValue is forwarded verbatim', async () => {
  instantTimers()
  script = [jsonResponse(200, { ok: true })]
  const api = new ByteApi('https://x.test')
  await api.request('POST', '/api/v1/auth/device/token', { body: { device_code: 'd' }, idempotencyKeyValue: 'fixed-123' })
  assert.equal(calls[0].headers['idempotency-key'], 'fixed-123')
})

test('every request carries X-Request-ID, X-Byte-Client and Accept', async () => {
  instantTimers()
  script = [jsonResponse(200, {})]
  const api = new ByteApi('https://x.test')
  await api.request('GET', '/api/v1/health')
  const h = calls[0].headers
  assert.match(h['x-request-id'], /[0-9a-f-]{36}/i)
  assert.match(h['x-byte-client'], /^byte-cli\//)
  assert.equal(h.accept, 'application/json')
})

test('Authorization header set from the constructor token, overridable per call', async () => {
  instantTimers()
  script = [jsonResponse(200, {}), jsonResponse(200, {})]
  const api = new ByteApi('https://x.test', 'tok_ctor')
  await api.request('GET', '/a')
  assert.equal(calls[0].headers.authorization, 'Bearer tok_ctor')
  await api.request('GET', '/b', { auth: 'tok_call' })
  assert.equal(calls[1].headers.authorization, 'Bearer tok_call')
})

test('--no-retry behavior (maxRetries=1) makes exactly one attempt, same as today', async () => {
  instantTimers()
  script = [jsonResponse(503, { error: { code: 'BYTE_BUSY' } })]
  const api = new ByteApi('https://x.test', undefined, { maxRetries: 1 })
  await assert.rejects(() => api.request('GET', '/api/v1/health'))
  assert.equal(calls.length, 1)
})

test('retry exhaustion throws the LAST real error, never a synthetic one', async () => {
  instantTimers()
  // Two transient 502s then a final 500: all retryable, attempts capped at 3.
  script = [
    jsonResponse(502, { error: { code: 'BYTE_A', message: 'first' } }),
    jsonResponse(502, { error: { code: 'BYTE_B', message: 'second' } }),
    jsonResponse(500, { error: { code: 'BYTE_LAST', message: 'final upstream' } }),
  ]
  const api = new ByteApi('https://x.test', undefined, { maxRetries: 3 })
  await assert.rejects(
    () => api.request('GET', '/api/v1/health'),
    (err: ByteError) => {
      assert.equal(err.code, 'BYTE_LAST')
      assert.equal(err.message, 'final upstream')
      assert.equal(err.status, 500)
      return true
    },
  )
  assert.equal(calls.length, 3)
})

test('network errors retry for safe calls and surface the real offline error on exhaustion', async () => {
  instantTimers()
  script = [new Error('ECONNRESET'), new Error('ECONNRESET')]
  const api = new ByteApi('https://x.test', undefined, { maxRetries: 2 })
  await assert.rejects(
    () => api.request('GET', '/api/v1/health'),
    (err: ByteError) => {
      assert.equal(err.code, 'BYTE_API_OFFLINE')
      assert.match(err.message, /ECONNRESET/)
      return true
    },
  )
  assert.equal(calls.length, 2)
})

test('a network error on a plain POST is NOT retried', async () => {
  instantTimers()
  script = [new Error('ECONNRESET')]
  const api = new ByteApi('https://x.test')
  await assert.rejects(() => api.request('POST', '/api/v1/keys', { body: {} }), (err: ByteError) => err.code === 'BYTE_API_OFFLINE')
  assert.equal(calls.length, 1)
})

test('an AbortError (timeout) maps to BYTE_API_TIMEOUT with exit code 5', async () => {
  instantTimers()
  script = [abortError()]
  const api = new ByteApi('https://x.test', undefined, { maxRetries: 1 })
  await assert.rejects(
    () => api.request('GET', '/api/v1/health'),
    (err: ByteError) => {
      assert.equal(err.code, 'BYTE_API_TIMEOUT')
      assert.equal(err.exit, 5)
      return true
    },
  )
})

test('a timeout on a safe call is retried, then succeeds', async () => {
  instantTimers()
  script = [abortError(), jsonResponse(200, { ok: true })]
  const api = new ByteApi('https://x.test', undefined, { maxRetries: 2 })
  const res: any = await api.request('GET', '/api/v1/health')
  assert.deepEqual(res, { ok: true })
  assert.equal(calls.length, 2)
})

test('a non-retryable 400 is thrown immediately even for a GET', async () => {
  instantTimers()
  script = [jsonResponse(400, { error: { code: 'BYTE_BAD', message: 'nope' } })]
  const api = new ByteApi('https://x.test')
  await assert.rejects(() => api.request('GET', '/a'), (err: ByteError) => err.code === 'BYTE_BAD' && err.status === 400)
  assert.equal(calls.length, 1)
})

test('Retry-After header (seconds) is honored for the backoff', async () => {
  // Capture the delay the loop requests by intercepting setTimeout durations.
  const durations: number[] = []
  globalThis.setTimeout = ((fn: (...a: any[]) => void, ms?: number) => {
    durations.push(ms ?? 0)
    fn()
    return 0 as any
  }) as any
  script = [jsonResponse(429, { error: { code: 'BYTE_RATE' } }, { 'retry-after': '2' }), jsonResponse(200, { ok: true })]
  const api = new ByteApi('https://x.test')
  await api.request('GET', '/a')
  assert.equal(durations.length, 1)
  assert.equal(durations[0], 2000, 'Retry-After: 2 means a 2000ms wait')
})

test('serverTime() reflects the Date header of the last response', async () => {
  instantTimers()
  const when = 'Tue, 03 Jun 2026 12:00:00 GMT'
  script = [jsonResponse(200, { ok: true }, { date: when })]
  const api = new ByteApi('https://x.test')
  assert.equal(api.serverTime(), undefined)
  await api.request('GET', '/a')
  assert.equal(api.serverTime(), Date.parse(when))
})

test('embeddings() retries (idempotent by default) and targets /v1/embeddings with the byte key', async () => {
  instantTimers()
  script = [jsonResponse(503, { error: { code: 'BYTE_BUSY' } }), jsonResponse(200, { data: [] })]
  const api = new ByteApi('https://x.test')
  const res: any = await api.embeddings('byte_sk_live_x', { model: 'e', input: 'hi' })
  assert.deepEqual(res, { data: [] })
  assert.equal(calls.length, 2)
  assert.match(calls[0].url, /\/v1\/embeddings$/)
  assert.equal(calls[0].headers.authorization, 'Bearer byte_sk_live_x')
  assert.ok(calls[0].headers['idempotency-key'])
})

test('cliRefresh() POSTs to /api/v1/auth/cli/refresh and is retry-safe', async () => {
  instantTimers()
  script = [jsonResponse(502, { error: { code: 'BYTE_BUSY' } }), jsonResponse(200, { access_token: 'new' })]
  const api = new ByteApi('https://x.test', 'old')
  const res: any = await api.cliRefresh()
  assert.deepEqual(res, { access_token: 'new' })
  assert.equal(calls.length, 2)
  assert.match(calls[0].url, /\/api\/v1\/auth\/cli\/refresh$/)
})

test('requestId from the X-Request-ID response header is attached to the error', async () => {
  instantTimers()
  script = [jsonResponse(400, { error: { code: 'BYTE_BAD' } }, { 'x-request-id': 'req-789' })]
  const api = new ByteApi('https://x.test')
  await assert.rejects(() => api.request('GET', '/a'), (err: ByteError) => err.requestId === 'req-789')
})
