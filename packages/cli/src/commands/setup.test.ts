import assert from 'node:assert/strict'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, test } from 'node:test'

import Setup from './setup'

// P1-J (CLI half): re-running setup must not duplicate a provider; the non-interactive
// addProvider body carries upsert:true. P1-C (CLI half): the non-interactive default-model
// pick prefers a CHAT model over a non-chat one (image/embedding/realtime/…).

interface Recorded {
  url: string
  method: string
  body?: any
}

const realFetch = globalThis.fetch
const savedEnv: Record<string, string | undefined> = {}
let calls: Recorded[]
let home: string
let reply: (r: Recorded) => { status: number; body: unknown }

function setEnv(k: string, v: string | undefined): void {
  if (!(k in savedEnv)) savedEnv[k] = process.env[k]
  if (v === undefined) delete process.env[k]
  else process.env[k] = v
}

beforeEach(() => {
  calls = []
  home = mkdtempSync(join(tmpdir(), 'byte-setup-'))
  reply = () => ({ status: 200, body: {} })
  setEnv('BYTE_HOME', home) // so keysCreate persists the byte key into a throwaway dir
  setEnv('BYTE_TOKEN', 'tok-test')
  setEnv('BYTE_BASE_URL', 'https://gw.example.test')
  setEnv('BYTE_NO_MENU', '1')
  globalThis.fetch = (async (url: any, init: any) => {
    const rec: Recorded = { url: String(url), method: init?.method ?? 'GET', body: init?.body ? JSON.parse(init.body) : undefined }
    calls.push(rec)
    const { status, body } = reply(rec)
    return new Response(body === undefined ? '' : JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } })
  }) as unknown as typeof fetch
})

afterEach(() => {
  globalThis.fetch = realFetch
  process.exitCode = 0 // oclif may set a non-zero exit code as a side effect; reset it.
  rmSync(home, { recursive: true, force: true })
  for (const [k, v] of Object.entries(savedEnv)) {
    if (v === undefined) delete process.env[k]
    else process.env[k] = v
  }
  for (const k of Object.keys(savedEnv)) delete savedEnv[k]
})

// Script the four backend calls a non-interactive setup makes (providersAdd, optPatch,
// keysCreate; models come back on the add). `models` lets a test shape the import list.
function scriptSetup(models: any[]): void {
  reply = (r) => {
    if (r.method === 'POST' && r.url.endsWith('/api/v1/model-connections')) {
      return { status: 200, body: { id: 7, fetch_result: { imported: models.length, status: 'ok' }, models } }
    }
    if (r.url.endsWith('/api/v1/optimizations')) return { status: 200, body: {} }
    if (r.url.endsWith('/api/v1/keys')) return { status: 200, body: { key: 'byte_sk_live_test', id: 1 } }
    if (r.url.endsWith('/api/v1/models/9')) return { status: 200, body: { id: 9, enabled: true } }
    return { status: 200, body: {} }
  }
}

test('setup (non-interactive) sends upsert:true on the provider add so a re-run does not duplicate', async () => {
  scriptSetup([{ id: 9, byte_alias: 'byte-2-deepseek-chat', model_id: 'deepseek-chat' }])
  await (Setup as any).run(['--provider', 'deepseek', '--provider-key', 'sk-test', '--json'])
  const add = calls.find((c) => c.method === 'POST' && c.url.endsWith('/api/v1/model-connections'))
  assert.ok(add, 'expected a provider add POST')
  assert.equal(add!.body.upsert, true)
})

test('setup (non-interactive) prefers the first CHAT model as the auto-wired default', async () => {
  // The import list leads with a non-chat (embedding) model; setup must skip it for a chat one.
  scriptSetup([
    { id: 8, byte_alias: 'byte-embed', model_id: 'text-embedding-3-large' },
    { id: 9, byte_alias: 'byte-2-deepseek-chat', model_id: 'deepseek-chat' },
  ])
  const res: any = await (Setup as any).run(['--provider', 'deepseek', '--provider-key', 'sk-test', '--json'])
  assert.equal(res.model, 'byte-2-deepseek-chat', 'chose the chat model, not the embedding one')
  // And it enabled exactly that model (id 9), not the embedding (id 8).
  const enables = calls.filter((c) => c.method === 'PATCH' && /\/api\/v1\/models\/\d+$/.test(c.url))
  assert.ok(enables.some((c) => c.url.endsWith('/api/v1/models/9')), 'enabled the chosen chat model')
  assert.ok(!enables.some((c) => c.url.endsWith('/api/v1/models/8')), 'did not enable the embedding model')
})
