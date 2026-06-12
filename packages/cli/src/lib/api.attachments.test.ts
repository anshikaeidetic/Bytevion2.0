import assert from 'node:assert/strict'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, test } from 'node:test'

import { ByteApi } from './api'
import { ByteError } from './errors'

// C14: the attachment upload + readiness-poll transport behind `compare --attach`. fetch is
// stubbed; each test scripts the response sequence and asserts on the recorded calls — no
// network, no server.

interface Recorded {
  url: string
  method: string
  headers: Record<string, string>
  body?: unknown
}

const realFetch = globalThis.fetch
let calls: Recorded[] = []
let script: Response[] = []

function jsonResponse(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } })
}

beforeEach(() => {
  calls = []
  script = []
  globalThis.fetch = (async (url: string, init: any) => {
    const headers: Record<string, string> = {}
    const h = init?.headers ?? {}
    for (const k of Object.keys(h)) headers[k.toLowerCase()] = h[k]
    calls.push({ url: String(url), method: init?.method ?? 'GET', headers, body: init?.body })
    const next = script.shift()
    if (!next) throw new Error('fetch called more times than scripted')
    return next
  }) as unknown as typeof fetch
})

afterEach(() => {
  globalThis.fetch = realFetch
})

test('uploadAttachment POSTs multipart FormData to /api/v1/attachments, never JSON (C14)', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'byte-cli-attach-'))
  t.after(() => rmSync(dir, { recursive: true, force: true }))
  const file = join(dir, 'report.pdf')
  writeFileSync(file, 'pdf bytes')

  script = [jsonResponse(200, { id: 'att_1', status: 'extracting' })]
  const api = new ByteApi('https://byte.example', 'tok')
  const row = await api.uploadAttachment(file)
  assert.equal(row.id, 'att_1')
  assert.equal(calls.length, 1)
  assert.equal(calls[0].method, 'POST')
  assert.match(calls[0].url, /\/api\/v1\/attachments$/)
  // The body is the FormData itself: NOT JSON-encoded, and no JSON content type is forced —
  // fetch derives the multipart boundary header from the form.
  assert.ok(calls[0].body instanceof FormData, 'body must be the FormData, not a JSON string')
  assert.equal(calls[0].headers['content-type'], undefined)
  assert.equal(calls[0].headers.authorization, 'Bearer tok')
  // The form carries the file part under the original filename.
  const part = (calls[0].body as FormData).get('file') as any
  assert.ok(part, 'form carries a "file" part')
  assert.equal(part.name, 'report.pdf')
})

test('waitAttachmentReady polls GET /api/v1/attachments/{id} until status==="ready" (C14)', async () => {
  script = [
    jsonResponse(200, { id: 'att_1', status: 'extracting' }),
    jsonResponse(200, { id: 'att_1', status: 'extracting' }),
    jsonResponse(200, { id: 'att_1', status: 'ready', sha256: 'abc123' }),
  ]
  const api = new ByteApi('https://byte.example', 'tok')
  const row = await api.waitAttachmentReady('att_1', 5_000, 1)
  assert.equal(row.status, 'ready')
  assert.equal(row.sha256, 'abc123')
  assert.equal(calls.length, 3)
  assert.equal(calls[0].method, 'GET')
  assert.match(calls[0].url, /\/api\/v1\/attachments\/att_1$/)
})

test('waitAttachmentReady throws exit-2 with the ROW error_code on status==="failed" (C14)', async () => {
  script = [jsonResponse(200, { id: 'att_1', status: 'failed', error_code: 'BYTE_EXTRACTION_FAILED' })]
  const api = new ByteApi('https://byte.example', 'tok')
  await assert.rejects(api.waitAttachmentReady('att_1', 5_000, 1), (err: unknown) => {
    assert.ok(err instanceof ByteError)
    assert.equal(err.code, 'BYTE_EXTRACTION_FAILED')
    assert.equal(err.exit, 2)
    return true
  })
  // A failed row without an error_code still surfaces a typed, exit-2 failure.
  script = [jsonResponse(200, { id: 'att_2', status: 'failed' })]
  await assert.rejects(api.waitAttachmentReady('att_2', 5_000, 1), (err: unknown) => {
    assert.ok(err instanceof ByteError)
    assert.equal(err.code, 'BYTE_ATTACHMENT_FAILED')
    assert.equal(err.exit, 2)
    return true
  })
})

test('waitAttachmentReady throws BYTE_ATTACHMENT_NOT_READY (exit 2) on timeout — no silent skip (C14)', async () => {
  script = [jsonResponse(200, { id: 'att_1', status: 'extracting' })]
  const api = new ByteApi('https://byte.example', 'tok')
  await assert.rejects(api.waitAttachmentReady('att_1', 0, 1), (err: unknown) => {
    assert.ok(err instanceof ByteError)
    assert.equal(err.code, 'BYTE_ATTACHMENT_NOT_READY')
    assert.equal(err.exit, 2)
    return true
  })
  // Polled once (so an already-ready row would have resolved), then refused to wait past
  // the deadline rather than dispatching a compare with a half-extracted document.
  assert.equal(calls.length, 1)
})

test('waitAttachmentReady resolves immediately on an already-ready row, even with timeout 0', async () => {
  script = [jsonResponse(200, { id: 'att_1', status: 'ready' })]
  const api = new ByteApi('https://byte.example', 'tok')
  const row = await api.waitAttachmentReady('att_1', 0, 1)
  assert.equal(row.status, 'ready')
  assert.equal(calls.length, 1)
})

test('waitAttachmentReady encodes a hostile id so it cannot reshape the path (BV-041 pattern)', async () => {
  script = [jsonResponse(200, { status: 'ready' })]
  const api = new ByteApi('https://byte.example', 'tok')
  await api.waitAttachmentReady('a/../b?x=1', 5_000, 1)
  assert.match(calls[0].url, /\/api\/v1\/attachments\/a%2F\.\.%2Fb%3Fx%3D1$/)
})
