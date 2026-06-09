import assert from 'node:assert/strict'
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { afterEach, beforeEach, test } from 'node:test'

import KeysCreate, { parseOptOverrides } from './create'
import KeysList from './list'
import KeysRotate from './rotate'
import KeysUse from './use'

// Drive the real oclif keys commands against a stubbed global fetch (with a real Response so
// the resilient client's header reads work). A throwaway BYTE_HOME holds the on-disk
// credentials so `keys use`/`keys list` exercise the real credentials module end-to-end.

interface Recorded {
  url: string
  method: string
  body?: any
}

const realFetch = globalThis.fetch
const savedEnv: Record<string, string | undefined> = {}
let calls: Recorded[]
let reply: (r: Recorded) => { status: number; body: unknown }
let home: string

function setEnv(k: string, v: string | undefined): void {
  if (!(k in savedEnv)) savedEnv[k] = process.env[k]
  if (v === undefined) delete process.env[k]
  else process.env[k] = v
}

function credsFile(): any {
  try {
    return JSON.parse(readFileSync(path.join(home, 'credentials.json'), 'utf8'))
  } catch {
    return {}
  }
}

beforeEach(() => {
  calls = []
  reply = () => ({ status: 200, body: {} })
  home = mkdtempSync(path.join(tmpdir(), 'byte-keys-'))
  setEnv('BYTE_HOME', home)
  setEnv('BYTE_TOKEN', 'tok-test')
  setEnv('BYTE_BASE_URL', 'https://gw.example.test')
  setEnv('BYTE_NO_MENU', '1')
  // keys use reads --key from $BYTE_API_KEY; clear it so only explicit cases set it.
  setEnv('BYTE_API_KEY', undefined)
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
  rmSync(home, { recursive: true, force: true })
  for (const [k, v] of Object.entries(savedEnv)) {
    if (v === undefined) delete process.env[k]
    else process.env[k] = v
  }
  for (const k of Object.keys(savedEnv)) delete savedEnv[k]
})

// The server stores key_prefix = raw[:24]. "byte_sk_test_" is 13 chars, so the prefix keeps
// 11 chars of the random tail. PFX must equal SECRET.slice(0, 24) exactly for the match.
const SECRET = 'byte_sk_test_aaaaaaaaaaabbbbbbbbbbbbbbbbbbbbb' // 13 + 32 = 45 chars
const PFX = SECRET.slice(0, 24) // "byte_sk_test_aaaaaaaaaaa" (13 + 11)
const OTHER_PFX = 'byte_sk_test_zzzzzzzzzzz' // 24 chars, distinct tail

// ======================================================================================
// G3-A  keys list: Suffix (last 4 of key_prefix) + Primary marker on the active key
// ======================================================================================
test('keys list (--json) returns the rows unchanged', async () => {
  reply = (r) => {
    if (r.url.endsWith('/api/v1/keys')) return { status: 200, body: [{ id: 1, name: 'a', key_prefix: PFX, preset: 'maximum', active: true }] }
    return { status: 200, body: { models: [] } }
  }
  const rows: any = await (KeysList as any).run(['--json'])
  assert.equal(rows.length, 1)
  assert.equal(rows[0].key_prefix, PFX)
})

// Capture everything a command writes to stdout while it runs (oclif `this.log` -> stdout).
async function captureStdout(run: () => Promise<unknown>): Promise<string> {
  const chunks: string[] = []
  const real = process.stdout.write.bind(process.stdout)
  process.stdout.write = ((chunk: any) => {
    chunks.push(typeof chunk === 'string' ? chunk : chunk.toString())
    return true
  }) as any
  try {
    await run()
  } finally {
    process.stdout.write = real
  }
  return chunks.join('')
}

test('keys list marks the active key Primary by matching its 24-char prefix', async () => {
  // Seed the active key so its derived prefix equals PFX.
  const { setByteKey } = await import('../../lib/credentials')
  setByteKey('default', SECRET)
  reply = (r) => {
    if (r.url.endsWith('/api/v1/keys')) {
      return {
        status: 200,
        body: [
          { id: 1, name: 'active', key_prefix: PFX, active: true },
          { id: 2, name: 'other', key_prefix: OTHER_PFX, active: true },
        ],
      }
    }
    return { status: 200, body: { models: [{ enabled: true }, { enabled: false }] } }
  }
  const out = await captureStdout(() => (KeysList as any).run([]))
  // The Suffix column shows the last 4 of the prefix.
  assert.match(out, /aaaa/)
  // The connected-model count line reflects the one enabled model.
  assert.match(out, /Connected models in this org: 1/)
  // The active key (id 1) is starred; the table renders a Primary column.
  assert.match(out, /Primary/)
})

// ======================================================================================
// G3-B  keys use: pin the active key for the profile (writes byte_key + prefix)
// ======================================================================================
test('keys use writes the supplied secret and its prefix to the profile', async () => {
  reply = (r) => (r.url.endsWith('/api/v1/keys') ? { status: 200, body: [{ id: 7, name: 'prod', key_prefix: PFX }] } : { status: 200, body: {} })
  const res: any = await (KeysUse as any).run(['7', '--key', SECRET, '--json'])
  assert.equal(res.id, 7)
  assert.equal(res.key_prefix, PFX)
  const store = credsFile()
  assert.equal(store.default.byte_key, SECRET)
  assert.equal(store.default.byte_key_prefix, PFX)
})

// Error paths are asserted WITHOUT --json: base.catch renders the panel and re-throws an
// oclif error carrying the exit code (the same pattern the providers suite uses). stderr is
// silenced so a clean run does not print the panel.
async function expectExit(run: () => Promise<unknown>, exit: number): Promise<void> {
  const realErr = process.stderr.write.bind(process.stderr)
  process.stderr.write = (() => true) as any
  try {
    await assert.rejects(run, (err: any) => {
      assert.equal(err.oclif?.exit ?? err.exitCode ?? err.exit, exit)
      return true
    })
  } finally {
    process.stderr.write = realErr
  }
}

test('keys use without a secret fails with a not-configured exit (4)', async () => {
  reply = (r) => (r.url.endsWith('/api/v1/keys') ? { status: 200, body: [{ id: 7, key_prefix: PFX }] } : { status: 200, body: {} })
  await expectExit(() => (KeysUse as any).run(['7']), 4)
})

test('keys use rejects a secret whose prefix does not match the requested id', async () => {
  reply = (r) => (r.url.endsWith('/api/v1/keys') ? { status: 200, body: [{ id: 7, name: 'prod', key_prefix: OTHER_PFX }] } : { status: 200, body: {} })
  await expectExit(() => (KeysUse as any).run(['7', '--key', SECRET]), 2)
  // Nothing was written on the mismatch.
  assert.equal(credsFile().default?.byte_key, undefined)
})

test('keys use on an unknown id exits not-configured (4)', async () => {
  reply = (r) => (r.url.endsWith('/api/v1/keys') ? { status: 200, body: [{ id: 1, key_prefix: PFX }] } : { status: 200, body: {} })
  await expectExit(() => (KeysUse as any).run(['999', '--key', SECRET]), 4)
})

// ======================================================================================
// G2-A  keys create: maximum preset + --opt overrides
// ======================================================================================
test('parseOptOverrides parses on/off (and synonyms) into booleans', () => {
  assert.deepEqual(parseOptOverrides('routing=on,prefix_cache=off'), { routing: true, prefix_cache: false })
  assert.deepEqual(parseOptOverrides('a=true, b=false , c=1, d=no'), { a: true, b: false, c: true, d: false })
})

test('parseOptOverrides throws on a malformed token', () => {
  assert.throws(() => parseOptOverrides('routing'))
  assert.throws(() => parseOptOverrides('routing=maybe'))
})

test('keys create accepts --preset maximum and sends optimization_overrides from --opt', async () => {
  reply = () => ({ status: 200, body: { key: 'byte_sk_test_new', record: { id: 5, name: 'edge' } } })
  await (KeysCreate as any).run(['edge', '--preset', 'maximum', '--opt', 'routing=on,prefix_cache=off', '--idempotency-key', 'fixed', '--json'])
  const post = calls.find((c) => c.method === 'POST' && c.url.endsWith('/api/v1/keys'))
  assert.ok(post)
  assert.equal(post!.body.preset, 'maximum')
  assert.deepEqual(post!.body.optimization_overrides, { routing: true, prefix_cache: false })
})

// ======================================================================================
// BV-013  keys create: activate with --use, or print the `keys use` hint
// ======================================================================================

test('keys create --use activates the new key for the profile (writes byte_key + prefix)', async () => {
  // The create returns the full secret; --use pins it as the active key right away so the gateway
  // is usable without a separate `keys use` (the BV-013 fix).
  reply = () => ({ status: 200, body: { key: SECRET, record: { id: 29, name: 'qa-cli-key' } } })
  const res: any = await (KeysCreate as any).run(['qa-cli-key', '--use', '--idempotency-key', 'fixed', '--json'])
  // The active key was persisted to the profile.
  const store = credsFile()
  assert.equal(store.default.byte_key, SECRET, 'the new key is now the active key')
  assert.equal(store.default.byte_key_prefix, PFX, 'its 24-char prefix was stored')
  // --json signals the activation outcome (and still redacts the secret by default).
  assert.equal(res.activated, true)
  assert.notEqual(res.key, SECRET, 'the secret is still redacted under --json by default')
})

test('keys create WITHOUT --use does NOT activate, and prints the `keys use <id>` hint (BV-013)', async () => {
  reply = () => ({ status: 200, body: { key: SECRET, record: { id: 29, name: 'qa-cli-key' } } })
  const out = await captureStdout(() => (KeysCreate as any).run(['qa-cli-key', '--idempotency-key', 'fixed']))
  // Nothing was activated (no silent pinning without opt-in).
  assert.equal(credsFile().default?.byte_key, undefined, 'create alone does not change the active key')
  // The actionable next step the report asked for is printed, naming the new id.
  assert.match(out, /next: bytevion keys use 29/)
})

test('keys create --use under --json carries activated=true and the active key is set', async () => {
  reply = () => ({ status: 200, body: { key: SECRET, record: { id: 30, name: 'k2' } } })
  const res: any = await (KeysCreate as any).run(['k2', '--use', '--show-secret', '--idempotency-key', 'fixed', '--json'])
  assert.equal(res.activated, true)
  // With --show-secret the secret is intact AND it equals what was activated.
  assert.equal(res.key, SECRET)
  assert.equal(credsFile().default.byte_key, SECRET)
})

// ======================================================================================
// G3-C  keys rotate: --preset is carried in the rotate body
// ======================================================================================
test('keys rotate sends an empty body by default (behavior unchanged)', async () => {
  reply = () => ({ status: 200, body: { key: 'byte_sk_test_rot' } })
  await (KeysRotate as any).run(['12', '--json'])
  const post = calls.find((c) => c.method === 'POST' && c.url.endsWith('/api/v1/keys/12/rotate'))
  assert.ok(post)
  assert.deepEqual(post!.body, {})
})

test('keys rotate --preset carries the preset in the rotate body', async () => {
  reply = () => ({ status: 200, body: { key: 'byte_sk_test_rot' } })
  await (KeysRotate as any).run(['12', '--preset', 'maximum', '--json'])
  const post = calls.find((c) => c.method === 'POST' && c.url.endsWith('/api/v1/keys/12/rotate'))
  assert.ok(post)
  assert.deepEqual(post!.body, { preset: 'maximum' })
})
