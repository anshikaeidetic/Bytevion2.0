import assert from 'node:assert/strict'
import { afterEach, beforeEach, test } from 'node:test'

import ProvidersDisable from './disable'
import ProvidersEnable from './enable'
import { aliasSummary, providerRowWithAlias } from './list'
import ProvidersList from './list'

// Stubbed-fetch harness (same shape as the sibling providers suite) for the G3-E additions:
// the alias column on `providers list` and the enable/disable-by-alias commands.

interface Recorded {
  url: string
  method: string
  body?: any
}

const realFetch = globalThis.fetch
const savedEnv: Record<string, string | undefined> = {}
let calls: Recorded[]
let reply: (r: Recorded) => { status: number; body: unknown }

function setEnv(k: string, v: string | undefined): void {
  if (!(k in savedEnv)) savedEnv[k] = process.env[k]
  if (v === undefined) delete process.env[k]
  else process.env[k] = v
}

beforeEach(() => {
  calls = []
  reply = () => ({ status: 200, body: {} })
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
  process.exitCode = 0
  for (const [k, v] of Object.entries(savedEnv)) {
    if (v === undefined) delete process.env[k]
    else process.env[k] = v
  }
  for (const k of Object.keys(savedEnv)) delete savedEnv[k]
})

// ======================================================================================
// G3-E  providers list alias column (pure helpers)
// ======================================================================================
test('aliasSummary: none -> "-", one -> the alias, many -> "<first> (+N)"', () => {
  assert.equal(aliasSummary([]), '-')
  assert.equal(aliasSummary(['byte-2-deepseek-chat']), 'byte-2-deepseek-chat')
  assert.equal(aliasSummary(['byte-2-a', 'byte-2-b', 'byte-2-c']), 'byte-2-a (+2)')
})

test('providerRowWithAlias appends the alias summary to the original 5-cell row', () => {
  const row = providerRowWithAlias({ id: 5, label: 'DeepSeek', models_fetched: 2 }, ['byte-2-deepseek-chat', 'byte-2-deepseek-reasoner'])
  assert.deepEqual(row, [5, 'DeepSeek', '-', '-', 2, 'byte-2-deepseek-chat (+1)'])
})

test('providers list renders the alias column (enabled alias first)', async () => {
  reply = (r) => {
    if (r.url.endsWith('/api/v1/model-connections')) return { status: 200, body: { connections: [{ id: 5, label: 'DeepSeek', models_fetched: 2 }] } }
    if (r.url.endsWith('/api/v1/models')) {
      return {
        status: 200,
        body: {
          models: [
            { connection_id: 5, byte_alias: 'byte-2-disabled', enabled: false },
            { connection_id: 5, byte_alias: 'byte-2-enabled', enabled: true },
          ],
        },
      }
    }
    return { status: 200, body: {} }
  }
  const chunks: string[] = []
  const real = process.stdout.write.bind(process.stdout)
  process.stdout.write = ((c: any) => {
    chunks.push(typeof c === 'string' ? c : c.toString())
    return true
  }) as any
  try {
    await (ProvidersList as any).run([])
  } finally {
    process.stdout.write = real
  }
  const out = chunks.join('')
  // Enabled alias sorts first, so it is the primary shown with a (+1) for the disabled one.
  assert.match(out, /byte-2-enabled \(\+1\)/)
  assert.match(out, /Alias/)
})

// ======================================================================================
// G3-E  providers enable/disable <alias>
// ======================================================================================
test('providers enable resolves the alias and PATCHes enabled:true', async () => {
  reply = (r) => {
    if (r.url.endsWith('/api/v1/models') && r.method === 'GET') return { status: 200, body: { models: [{ id: 42, byte_alias: 'byte-2-deepseek-chat', enabled: false }] } }
    return { status: 200, body: { id: 42, enabled: true } }
  }
  await (ProvidersEnable as any).run(['byte-2-deepseek-chat', '--json'])
  const patch = calls.find((c) => c.method === 'PATCH')
  assert.ok(patch)
  assert.equal(patch!.url, 'https://gw.example.test/api/v1/models/42')
  assert.deepEqual(patch!.body, { enabled: true })
})

test('providers disable resolves the alias and PATCHes enabled:false', async () => {
  reply = (r) => {
    if (r.url.endsWith('/api/v1/models') && r.method === 'GET') return { status: 200, body: { models: [{ id: 42, byte_alias: 'byte-2-deepseek-chat', enabled: true }] } }
    return { status: 200, body: { id: 42, enabled: false } }
  }
  await (ProvidersDisable as any).run(['byte-2-deepseek-chat', '--json'])
  const patch = calls.find((c) => c.method === 'PATCH')
  assert.ok(patch)
  assert.deepEqual(patch!.body, { enabled: false })
})

test('providers enable on an unknown alias exits not-configured (4)', async () => {
  reply = (r) => (r.url.endsWith('/api/v1/models') ? { status: 200, body: { models: [{ id: 1, byte_alias: 'byte-2-other' }] } } : { status: 200, body: {} })
  const realErr = process.stderr.write.bind(process.stderr)
  process.stderr.write = (() => true) as any
  try {
    await assert.rejects(
      () => (ProvidersEnable as any).run(['byte-2-missing']),
      (err: any) => {
        assert.equal(err.oclif?.exit ?? err.exitCode ?? err.exit, 4)
        return true
      },
    )
  } finally {
    process.stderr.write = realErr
  }
})
