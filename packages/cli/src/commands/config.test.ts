import assert from 'node:assert/strict'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { afterEach, beforeEach, test } from 'node:test'

import Config from './config'
import Env from './env'

// Drive `config` and `env` against a stubbed fetch plus a real on-disk profile + credentials
// under a throwaway BYTE_HOME, so the assembled profile view is exercised end to end.

interface Recorded {
  url: string
  method: string
}

const realFetch = globalThis.fetch
const savedEnv: Record<string, string | undefined> = {}
let home: string
let reply: (r: Recorded) => { status: number; body: unknown }

function setEnv(k: string, v: string | undefined): void {
  if (!(k in savedEnv)) savedEnv[k] = process.env[k]
  if (v === undefined) delete process.env[k]
  else process.env[k] = v
}

const SECRET = 'byte_sk_test_aaaaaaaaaaabbbbbbbbbbbbbbbbbbbbb'
const PFX = SECRET.slice(0, 24)

function seedProfileAndKey(): void {
  writeFileSync(
    path.join(home, 'config.json'),
    JSON.stringify({
      version: 1,
      current_profile: 'default',
      profiles: {
        default: { base_url: 'https://gw.example.test', dashboard_url: 'https://dash.example.test', org_id: 7, org_name: 'Acme', email: 'a@acme.test' },
      },
    }),
  )
  writeFileSync(path.join(home, 'credentials.json'), JSON.stringify({ default: { token: 'tok-test', byte_key: SECRET, byte_key_prefix: PFX } }))
}

beforeEach(() => {
  home = mkdtempSync(path.join(tmpdir(), 'byte-config-'))
  setEnv('BYTE_HOME', home)
  setEnv('BYTE_NO_MENU', '1')
  // Do NOT set BYTE_TOKEN/BYTE_API_KEY env: the on-disk store must be the source of truth.
  setEnv('BYTE_TOKEN', undefined)
  setEnv('BYTE_API_KEY', undefined)
  setEnv('BYTE_BASE_URL', undefined)
  seedProfileAndKey()
  reply = (r) => {
    if (r.url.endsWith('/api/v1/optimizations')) return { status: 200, body: { settings: { default_mode: 'maximum' } } }
    if (r.url.endsWith('/api/v1/keys')) return { status: 200, body: [{ id: 1, key_prefix: PFX, preset: 'balanced' }] }
    return { status: 200, body: {} }
  }
  globalThis.fetch = (async (url: any) => {
    const { status, body } = reply({ url: String(url), method: 'GET' })
    return new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } })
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

// ======================================================================================
// G3-B  bytevion config: full active profile
// ======================================================================================
test('config (--json) returns the full profile view: org, email, key suffix, preset, mode', async () => {
  const view: any = await (Config as any).run(['--json'])
  assert.equal(view.profile, 'default')
  assert.equal(view.base_url, 'https://gw.example.test')
  assert.equal(view.dashboard_url, 'https://dash.example.test')
  assert.equal(view.org_id, 7)
  assert.equal(view.org_name, 'Acme')
  assert.equal(view.email, 'a@acme.test')
  // Suffix is the last 4 of the key PREFIX (matching keys list / status), never the secret tail.
  assert.equal(view.key_suffix, PFX.slice(-4))
  assert.equal(view.preset, 'balanced') // the active key's bound preset (matched by prefix)
  assert.equal(view.mode, 'maximum') // the org default_mode
})

test('config tolerates a control-plane outage: static fields stay, preset/mode go undefined', async () => {
  reply = (r) => (r.url.endsWith('/api/v1/optimizations') || r.url.endsWith('/api/v1/keys') ? { status: 503, body: { detail: 'down' } } : { status: 200, body: {} })
  const view: any = await (Config as any).run(['--json'])
  assert.equal(view.org_name, 'Acme')
  assert.equal(view.mode, undefined)
  assert.equal(view.preset, undefined)
  assert.equal(view.key_suffix, PFX.slice(-4))
})

// ======================================================================================
// G3-D  env: keeps the exports AND surfaces the active config
// ======================================================================================
test('env (--json) returns the SDK exports and the active config view', async () => {
  const res: any = await (Env as any).run(['--json'])
  assert.equal(res.vars.OPENAI_BASE_URL, 'https://gw.example.test/v1')
  assert.equal(res.vars.OPENAI_API_KEY, SECRET)
  assert.equal(res.config.mode, 'maximum')
  assert.equal(res.config.key_suffix, PFX.slice(-4))
})

test('env --show prints the config summary (and the key suffix, not the secret)', async () => {
  const chunks: string[] = []
  const real = process.stdout.write.bind(process.stdout)
  process.stdout.write = ((c: any) => {
    chunks.push(typeof c === 'string' ? c : c.toString())
    return true
  }) as any
  try {
    await (Env as any).run(['--show'])
  } finally {
    process.stdout.write = real
  }
  const out = chunks.join('')
  assert.match(out, /Acme/)
  assert.match(out, new RegExp(PFX.slice(-4)))
  // The full secret must never be printed.
  assert.doesNotMatch(out, /aaaaaaaaaaa/)
  assert.doesNotMatch(out, new RegExp(SECRET.slice(-4)))
})
