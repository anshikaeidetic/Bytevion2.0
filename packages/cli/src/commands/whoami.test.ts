import assert from 'node:assert/strict'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { afterEach, beforeEach, test } from 'node:test'

import Whoami from './whoami'

// BV-028: `whoami --json` used to spread the RAW /auth/me payload verbatim, so any field the
// server later added (internal flags, tokens) would silently leak. It now projects an explicit
// allow-list (user.{id,email,name}, org.{id,name,role}, profile, base_url, session). We drive the
// real command against a stubbed fetch with a payload that ALSO carries surprise fields and assert
// they are NOT echoed.

const realFetch = globalThis.fetch
const savedEnv: Record<string, string | undefined> = {}
let home: string

function setEnv(k: string, v: string | undefined): void {
  if (!(k in savedEnv)) savedEnv[k] = process.env[k]
  if (v === undefined) delete process.env[k]
  else process.env[k] = v
}

beforeEach(() => {
  home = mkdtempSync(path.join(tmpdir(), 'byte-whoami-'))
  setEnv('BYTE_HOME', home)
  setEnv('BYTE_TOKEN', undefined)
  setEnv('BYTE_API_KEY', undefined)
  setEnv('BYTE_BASE_URL', undefined)
  setEnv('BYTE_NO_MENU', '1')
  // A real on-disk profile + token so requireToken passes and base_url is deterministic.
  writeFileSync(
    path.join(home, 'config.json'),
    JSON.stringify({ version: 1, current_profile: 'default', profiles: { default: { base_url: 'https://gw.example.test', dashboard_url: 'https://d.example.test' } } }),
  )
  writeFileSync(path.join(home, 'credentials.json'), JSON.stringify({ default: { token: 'tok-test' } }))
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

test('whoami --json projects an explicit field allow-list and drops unexpected server fields (BV-028)', async () => {
  globalThis.fetch = (async () =>
    new Response(
      JSON.stringify({
        user: { id: 7, email: 'a@acme.test', role: 'owner', org_id: 3, password_hash: 'LEAK', internal_flag: true },
        org: { id: 3, name: 'Acme', slug: 'acme', plan: 'pro', billing_secret: 'LEAK' },
        // a brand-new top-level field a future server might add
        impersonation_token: 'LEAK',
      }),
      { status: 200, headers: { 'content-type': 'application/json' } },
    )) as unknown as typeof fetch

  const out: any = await (Whoami as any).run(['--json'])
  // The documented fields are present and correct.
  assert.equal(out.user.id, 7)
  assert.equal(out.user.email, 'a@acme.test')
  assert.equal(out.user.role, 'owner')
  assert.equal(out.user.name, undefined)
  assert.equal(out.org.id, 3)
  assert.equal(out.org.name, 'Acme')
  assert.equal(out.org.plan, 'pro')
  assert.equal(out.profile, 'default')
  assert.equal(out.base_url, 'https://gw.example.test')

  // Crucially: NOTHING the server snuck in leaked through.
  assert.equal(out.user.password_hash, undefined)
  assert.equal(out.user.internal_flag, undefined)
  assert.equal(out.org.billing_secret, undefined)
  assert.equal(out.impersonation_token, undefined)
  // Belt-and-suspenders: no value in the whole serialized output equals the sentinel.
  assert.ok(!JSON.stringify(out).includes('LEAK'), 'no leaked field value appears anywhere in --json')
})

test('whoami --json returns null user/org cleanly when the server omits them (BV-028)', async () => {
  globalThis.fetch = (async () => new Response(JSON.stringify({}), { status: 200, headers: { 'content-type': 'application/json' } })) as unknown as typeof fetch
  const out: any = await (Whoami as any).run(['--json'])
  assert.equal(out.user, null)
  assert.equal(out.org, null)
  assert.equal(out.profile, 'default')
})
