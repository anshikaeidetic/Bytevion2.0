import assert from 'node:assert/strict'
import { afterEach, beforeEach, test } from 'node:test'

import ProvidersAdd from './add'
import { providerRow } from './list'
import ProvidersRemove from './remove'
import ProvidersSetPricing from './set-pricing'
import ProvidersShow from './show'

// These drive the real oclif commands with a stubbed global fetch (and a real Response so
// the resilient client's header reads work). We assert on the HTTP verb/path/body each
// command sends and on what it returns under --json.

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
  // A signed-in profile pointed at a fixed base URL so paths are deterministic.
  setEnv('BYTE_TOKEN', 'tok-test')
  setEnv('BYTE_BASE_URL', 'https://gw.example.test')
  setEnv('BYTE_NO_MENU', '1') // never attempt an interactive prompt under test
  globalThis.fetch = (async (url: any, init: any) => {
    const rec: Recorded = { url: String(url), method: init?.method ?? 'GET', body: init?.body ? JSON.parse(init.body) : undefined }
    calls.push(rec)
    const { status, body } = reply(rec)
    return new Response(body === undefined ? '' : JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } })
  }) as unknown as typeof fetch
})

afterEach(() => {
  globalThis.fetch = realFetch
  // oclif sets a non-zero process.exitCode as a side effect of this.error()/exit() even when
  // the thrown error is caught in-process; reset it so the node test runner does not mark the
  // whole file failed on an otherwise-green suite.
  process.exitCode = 0
  for (const [k, v] of Object.entries(savedEnv)) {
    if (v === undefined) delete process.env[k]
    else process.env[k] = v
  }
  for (const k of Object.keys(savedEnv)) delete savedEnv[k]
})

// ======================================================================================
// P1-G  providers remove
// ======================================================================================
test('providers remove: calls DELETE with the right id and reports the deleted id', async () => {
  reply = () => ({ status: 200, body: {} })
  const res: any = await (ProvidersRemove as any).run(['12', '--yes', '--json'])
  assert.equal(calls.length, 1)
  assert.equal(calls[0].method, 'DELETE')
  assert.equal(calls[0].url, 'https://gw.example.test/api/v1/model-connections/12')
  assert.deepEqual(res, { status: 'removed', id: 12 })
})

// ======================================================================================
// P1-H  providers list: the Models column reads models_fetched
// ======================================================================================
test('providers list row: models_fetched renders the count, 0 renders 0, missing renders "-"', () => {
  assert.deepEqual(providerRow({ id: 1, label: 'a', models_fetched: 7 }), [1, 'a', '-', '-', 7])
  assert.deepEqual(providerRow({ id: 2, label: 'b', models_fetched: 0 }), [2, 'b', '-', '-', 0])
  assert.deepEqual(providerRow({ id: 3, label: 'c' }), [3, 'c', '-', '-', '-'])
})

// ======================================================================================
// P1-I  providers show
// ======================================================================================
test('providers show: renders base_url + the alias→model rows for the connection (--json)', async () => {
  reply = (r) => {
    if (r.url.endsWith('/api/v1/model-connections')) {
      return { status: 200, body: { connections: [{ id: 5, label: 'DeepSeek', base_url: 'https://api.deepseek.com/v1', gateway_mode: 'byte_compatible', status: 'active' }, { id: 9, label: 'Other' }] } }
    }
    if (r.url.endsWith('/api/v1/models')) {
      return {
        status: 200,
        body: {
          models: [
            { connection_id: 5, byte_alias: 'byte-2-deepseek-chat', model_id: 'deepseek-chat', enabled: true },
            { connection_id: 5, byte_alias: 'byte-2-deepseek-reasoner', model_id: 'deepseek-reasoner', enabled: false },
            { connection_id: 9, byte_alias: 'byte-other', model_id: 'other' },
          ],
        },
      }
    }
    return { status: 200, body: {} }
  }
  const res: any = await (ProvidersShow as any).run(['5', '--json'])
  assert.equal(res.connection.id, 5)
  assert.equal(res.connection.base_url, 'https://api.deepseek.com/v1')
  // Only rows whose connection_id matches the arg are returned.
  assert.equal(res.models.length, 2)
  assert.deepEqual(res.models.map((m: any) => m.byte_alias).sort(), ['byte-2-deepseek-chat', 'byte-2-deepseek-reasoner'])
})

test('providers show: an unknown id exits with code 2', async () => {
  reply = (r) => (r.url.endsWith('/api/v1/model-connections') ? { status: 200, body: { connections: [{ id: 1 }] } } : { status: 200, body: { models: [] } })
  // Without --json, oclif's this.error(…, {exit:2}) throws; the rejection carries oclif.exit.
  // (Under --json oclif prints the error envelope and resolves instead of throwing.)
  const realErr = process.stderr.write.bind(process.stderr)
  process.stderr.write = (() => true) as any
  try {
    await assert.rejects(
      () => (ProvidersShow as any).run(['999']),
      (err: any) => {
        assert.equal(err.oclif?.exit ?? err.exitCode, 2)
        return true
      },
    )
  } finally {
    process.stderr.write = realErr
  }
})

// ======================================================================================
// P1-K  providers set-pricing
// ======================================================================================
test('providers set-pricing: PATCHes the two price fields on /api/v1/models/{id}', async () => {
  reply = () => ({ status: 200, body: { id: 42, pricing_status: 'verified' } })
  await (ProvidersSetPricing as any).run(['42', '--input', '0.27', '--output', '1.10', '--json'])
  assert.equal(calls.length, 1)
  assert.equal(calls[0].method, 'PATCH')
  assert.equal(calls[0].url, 'https://gw.example.test/api/v1/models/42')
  assert.deepEqual(calls[0].body, { input_price_per_million: 0.27, output_price_per_million: 1.1 })
})

// ======================================================================================
// P1-J  providers add: idempotent by default (upsert:true)
// ======================================================================================
test('providers add: sends upsert:true by default so a re-run does not duplicate', async () => {
  reply = (r) => {
    if (r.url.endsWith('/api/v1/model-connections')) return { status: 200, body: { id: 3, fetch_result: { imported: 1 }, models: [] } }
    return { status: 200, body: {} }
  }
  await (ProvidersAdd as any).run(['--provider', 'deepseek', '--api-key', 'sk-test', '--json'])
  const add = calls.find((c) => c.method === 'POST' && c.url.endsWith('/api/v1/model-connections'))
  assert.ok(add, 'expected a POST to model-connections')
  assert.equal(add!.body.upsert, true)
})
