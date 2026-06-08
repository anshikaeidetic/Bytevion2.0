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

// An SSE response whose body streams the given chunks (already-formatted text). Used to drive
// the streaming generators (streamChat/compareStream) through the shared connect+parse loop.
function sseResponse(chunks: string[], status = 200, headers: Record<string, string> = {}): Response {
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      const enc = new TextEncoder()
      for (const c of chunks) controller.enqueue(enc.encode(c))
      controller.close()
    },
  })
  return new Response(stream, { status, headers: { 'content-type': 'text/event-stream', ...headers } })
}

// A response that streams the given chunks one per reader pull and then errors (a dropped
// connection), proving a partial stream surfaces what it got and is never replayed. Using
// pull() (rather than enqueue+error in start) models a real drop: the buffered chunks are
// delivered to the consumer before the error lands on the next read.
function sseDropResponse(chunks: string[]): Response {
  const enc = new TextEncoder()
  let i = 0
  const stream = new ReadableStream<Uint8Array>({
    pull(controller) {
      if (i < chunks.length) {
        controller.enqueue(enc.encode(chunks[i++]))
      } else {
        controller.error(new Error('connection reset mid-stream'))
      }
    },
  })
  return new Response(stream, { status: 200, headers: { 'content-type': 'text/event-stream' } })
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

// --- streamChat / streamMessages (gateway SSE) ----------------------------------------

test('streamChat POSTs /v1/chat/completions with the byte key, stream:true, and yields parsed chunks', async () => {
  instantTimers()
  script = [
    sseResponse([
      'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n',
      'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n',
      'data: [DONE]\n\n',
    ]),
  ]
  const api = new ByteApi('https://x.test')
  const out: any[] = []
  for await (const ev of api.streamChat('byte_sk_live_x', { model: 'auto', messages: [{ role: 'user', content: 'hi' }] })) out.push(ev)
  assert.equal(out.length, 2, '[DONE] is swallowed, two content deltas yielded')
  assert.equal(out[0].choices[0].delta.content, 'Hel')
  assert.equal(out[1].choices[0].delta.content, 'lo')
  // Targets the gateway path with the byte key as the bearer, and forced stream:true.
  assert.match(calls[0].url, /\/v1\/chat\/completions$/)
  assert.equal(calls[0].method, 'POST')
  assert.equal(calls[0].headers.authorization, 'Bearer byte_sk_live_x')
  assert.equal(calls[0].headers.accept, 'text/event-stream')
  const body = JSON.parse(calls[0].body as string)
  assert.equal(body.stream, true)
  assert.equal(body.model, 'auto')
})

test('streamChat reassembles a tool_calls delta sequence the caller can parse to valid JSON', async () => {
  instantTimers()
  // The OpenAI streaming shape splits a tool call's arguments across deltas; the caller
  // concatenates them. Prove the generator faithfully yields each fragment in order.
  script = [
    sseResponse([
      'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"get_weather","arguments":"{\\"ci"}}]}}]}\n\n',
      'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"ty\\":\\"SF\\"}"}}]}}]}\n\n',
      'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n',
      'data: [DONE]\n\n',
    ]),
  ]
  const api = new ByteApi('https://x.test')
  let args = ''
  let finish = ''
  for await (const ev of api.streamChat('byte_sk_live_x', { model: 'auto', tools: [] })) {
    const d = ev.choices?.[0]?.delta
    const fr = ev.choices?.[0]?.finish_reason
    if (d?.tool_calls?.[0]?.function?.arguments) args += d.tool_calls[0].function.arguments
    if (fr) finish = fr
  }
  assert.equal(finish, 'tool_calls')
  assert.deepEqual(JSON.parse(args), { city: 'SF' }, 'the reassembled tool arguments are valid JSON')
})

test('streamChat retries the CONNECT on a transient 503, then streams', async () => {
  instantTimers()
  script = [jsonResponse(503, { error: { code: 'BYTE_BUSY' } }), sseResponse(['data: {"ok":true}\n\n', 'data: [DONE]\n\n'])]
  const api = new ByteApi('https://x.test')
  const out: any[] = []
  for await (const ev of api.streamChat('byte_sk_live_x', { model: 'auto' })) out.push(ev)
  assert.equal(calls.length, 2, 'connect retried once then streamed')
  assert.deepEqual(out, [{ ok: true }])
})

test('streamChat surfaces a non-retryable connect error (401) without streaming', async () => {
  instantTimers()
  script = [jsonResponse(401, { error: { code: 'BYTE_AUTH', message: 'bad key' } })]
  const api = new ByteApi('https://x.test')
  await assert.rejects(
    async () => {
      for await (const _ of api.streamChat('byte_sk_live_x', { model: 'auto' })) void _
    },
    (err: ByteError) => err.code === 'BYTE_AUTH' && err.status === 401,
  )
  assert.equal(calls.length, 1, 'a 401 connect is not retried')
})

test('streamChat surfaces a mid-stream drop to the caller (never replays a partial stream)', async () => {
  instantTimers()
  // First chunk arrives, then the body errors. The already-yielded chunk is seen and the throw
  // propagates; the request is NOT re-sent.
  script = [sseDropResponse(['data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'])]
  const api = new ByteApi('https://x.test')
  const out: any[] = []
  await assert.rejects(async () => {
    for await (const ev of api.streamChat('byte_sk_live_x', { model: 'auto' })) out.push(ev)
  })
  assert.equal(out.length, 1, 'the pre-drop chunk was delivered')
  assert.equal(out[0].choices[0].delta.content, 'partial')
  assert.equal(calls.length, 1, 'a partial stream is never replayed')
})

test('streamMessages targets /v1/messages with the byte key and stream:true', async () => {
  instantTimers()
  script = [sseResponse(['data: {"type":"content_block_delta","delta":{"text":"hi"}}\n\n', 'data: [DONE]\n\n'])]
  const api = new ByteApi('https://x.test')
  const out: any[] = []
  for await (const ev of api.streamMessages('byte_sk_live_x', { model: 'byte-default', messages: [] })) out.push(ev)
  assert.match(calls[0].url, /\/v1\/messages$/)
  assert.equal(calls[0].headers.authorization, 'Bearer byte_sk_live_x')
  assert.equal(JSON.parse(calls[0].body as string).stream, true)
  assert.equal(out[0].delta.text, 'hi')
})

// --- usage()/requests() query params (W) ----------------------------------------------

test('usage() with no window is byte-identical to the prior single-param call', async () => {
  instantTimers()
  script = [jsonResponse(200, { series: [] })]
  const api = new ByteApi('https://x.test')
  await api.usage('day')
  assert.match(calls[0].url, /\/api\/v1\/usage\/timeseries\?granularity=day$/)
})

test('usage() appends since/until/limit when provided', async () => {
  instantTimers()
  script = [jsonResponse(200, { series: [] })]
  const api = new ByteApi('https://x.test')
  await api.usage('hour', { since: '2026-06-01', until: '2026-06-08', limit: 50 })
  const u = new URL(calls[0].url)
  assert.equal(u.searchParams.get('granularity'), 'hour')
  assert.equal(u.searchParams.get('since'), '2026-06-01')
  assert.equal(u.searchParams.get('until'), '2026-06-08')
  assert.equal(u.searchParams.get('limit'), '50')
})

test('requests() is a plain passthrough, with an optional limit', async () => {
  instantTimers()
  script = [jsonResponse(200, []), jsonResponse(200, [])]
  const api = new ByteApi('https://x.test')
  await api.requests()
  assert.match(calls[0].url, /\/api\/v1\/requests$/)
  await api.requests({ limit: 25 })
  assert.match(calls[1].url, /\/api\/v1\/requests\?limit=25$/)
})

test('compareStream still works after the SSE loop was factored out (no behavior change)', async () => {
  instantTimers()
  script = [sseResponse(['data: {"panel":"byte","metrics":{"cost_usd":0.1}}\n\n', 'data: [DONE]\n\n'])]
  const api = new ByteApi('https://x.test')
  const out: any[] = []
  for await (const ev of api.compareStream({ messages: [], model: 'auto' })) out.push(ev)
  assert.match(calls[0].url, /\/api\/v1\/compare\/chat$/)
  assert.equal(out[0].panel, 'byte')
  assert.equal(out[0].metrics.cost_usd, 0.1)
})
