import assert from 'node:assert/strict'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { afterEach, beforeEach, test } from 'node:test'

import { BaseCommand, normalizeBaseUrl } from './base'
import Bill from './commands/bill/index'
import { ByteError } from './lib/errors'

// A minimal concrete command so the protected BaseCommand methods (toErrorJson / confirmDestructive
// / assertTokenHostTrusted) can be exercised directly, without oclif's full run()+stdout machinery.
class Probe extends BaseCommand {
  async run(): Promise<unknown> {
    return null
  }
}
function probe(): any {
  return new (Probe as any)([], { bin: 'bytevion' })
}

// ======================================================================================
// BV-005 / BV-015 / BV-052: normalizeBaseUrl is the single source that validates + canonical-
// izes a base URL. It strips trailing slashes (so no writer emits host//v1), requires https for
// any non-loopback host (so the bearer token never crosses cleartext), allows http only for
// localhost/127.0.0.1, and rejects a malformed URL as a USAGE error (exit 2) so a typo is never
// blamed on the network.
// ======================================================================================

test('normalizeBaseUrl strips a single trailing slash (BV-015)', () => {
  assert.equal(normalizeBaseUrl('https://admin.bytevion.com/'), 'https://admin.bytevion.com')
})

test('normalizeBaseUrl strips multiple trailing slashes (BV-015)', () => {
  assert.equal(normalizeBaseUrl('https://admin.bytevion.com///'), 'https://admin.bytevion.com')
})

test('normalizeBaseUrl keeps a path but strips its trailing slash (BV-015)', () => {
  assert.equal(normalizeBaseUrl('https://gw.example.test/v1/'), 'https://gw.example.test/v1')
})

test('normalizeBaseUrl leaves a clean https URL unchanged', () => {
  assert.equal(normalizeBaseUrl('https://admin.bytevion.com'), 'https://admin.bytevion.com')
})

test('normalizeBaseUrl allows http for localhost / 127.0.0.1 (local dev)', () => {
  assert.equal(normalizeBaseUrl('http://localhost:8010'), 'http://localhost:8010')
  assert.equal(normalizeBaseUrl('http://127.0.0.1:8010/'), 'http://127.0.0.1:8010')
})

test('normalizeBaseUrl refuses http for a non-loopback host (BV-005)', () => {
  assert.throws(
    () => normalizeBaseUrl('http://gw.example.test'),
    (err: any) => err.code === 'BYTE_USAGE' && err.exit === 2,
  )
})

test('normalizeBaseUrl rejects a malformed URL as a usage error, not offline (BV-052)', () => {
  assert.throws(
    () => normalizeBaseUrl('https://x x/v1'),
    (err: any) => err.code === 'BYTE_USAGE' && err.exit === 2,
  )
  assert.throws(
    () => normalizeBaseUrl('not-a-url'),
    (err: any) => err.code === 'BYTE_USAGE' && err.exit === 2,
  )
})

test('normalizeBaseUrl rejects a non-http(s) scheme (BV-005)', () => {
  assert.throws(
    () => normalizeBaseUrl('ftp://gw.example.test'),
    (err: any) => err.code === 'BYTE_USAGE' && err.exit === 2,
  )
})

// ======================================================================================
// BV-003: toErrorJson is the --json error envelope oclif writes to STDOUT. A ByteError must
// produce a stable {error:{code,message,status,requestId}} so `bytevion ... --json | jq` works
// on every error path (auth/4xx/5xx), not just the success path.
// ======================================================================================

test('BV-003: toErrorJson shapes a ByteError into {error:{code,message,status,requestId}}', () => {
  const env: any = probe().toErrorJson(new ByteError('overloaded', 'BYTE_BUSY', 6, 503, 'req-503-abc'))
  assert.deepEqual(env, { error: { code: 'BYTE_BUSY', message: 'overloaded', status: 503, requestId: 'req-503-abc' } })
})

test('BV-003: toErrorJson fills status/requestId with null when absent (always parseable shape)', () => {
  const env: any = probe().toErrorJson(new ByteError('Not signed in.', 'BYTE_AUTH_REQUIRED', 3))
  assert.equal(env.error.code, 'BYTE_AUTH_REQUIRED')
  assert.equal(env.error.message, 'Not signed in.')
  assert.equal(env.error.status, null)
  assert.equal(env.error.requestId, null)
})

// ======================================================================================
// BV-008: confirmDestructive must NOT auto-proceed in a non-interactive (--json / no-TTY)
// context; consent there is EXPLICIT only (--yes/--force). Otherwise it refuses (returns false)
// so a scripted typo cannot wipe config / revoke sessions / clear org memory.
// ======================================================================================

test('BV-008: confirmDestructive refuses a non-interactive run without --yes/--force', async () => {
  const cmd = probe()
  process.env.BYTE_NO_MENU = '1' // force interactive()=false
  const realErr = process.stderr.write.bind(process.stderr)
  process.stderr.write = (() => true) as any
  try {
    assert.equal(await cmd.confirmDestructive('wipe?', {}), false, 'no consent -> refuse, never auto-proceed')
    assert.equal(await cmd.confirmDestructive('wipe?', { yes: true }), true, '--yes proceeds')
    assert.equal(await cmd.confirmDestructive('wipe?', { force: true }), true, '--force proceeds')
  } finally {
    process.stderr.write = realErr
    delete process.env.BYTE_NO_MENU
  }
})

// ======================================================================================
// BV-005: the control-token host guard. A PERSISTED session token must not be redirected to a
// host that is neither the default nor the profile's logged-in host, unless explicitly allowed.
// An env-supplied BYTE_TOKEN (deliberate scripted auth) is never guarded.
// ======================================================================================

const savedEnv: Record<string, string | undefined> = {}
let home: string
function setEnv(k: string, v: string | undefined): void {
  if (!(k in savedEnv)) savedEnv[k] = process.env[k]
  if (v === undefined) delete process.env[k]
  else process.env[k] = v
}

test('BV-005: a persisted token redirected to an untrusted host is refused (non-interactive)', async () => {
  home = mkdtempSync(path.join(tmpdir(), 'byte-host-'))
  setEnv('BYTE_HOME', home)
  setEnv('BYTE_NO_MENU', '1')
  setEnv('BYTE_TOKEN', undefined) // token comes from disk, NOT env
  setEnv('BYTE_BASE_URL', undefined)
  setEnv('BYTE_ALLOW_HOST', undefined)
  // Seed a real persisted login: profile + token both for admin.bytevion.com (the default).
  writeFileSync(
    path.join(home, 'config.json'),
    JSON.stringify({ version: 1, current_profile: 'default', profiles: { default: { base_url: 'https://admin.bytevion.com', dashboard_url: 'https://admin.bytevion.com' } } }),
  )
  writeFileSync(path.join(home, 'credentials.json'), JSON.stringify({ default: { token: 'persisted-tok' } }))
  const cmd = probe()
  // Redirect to a different host via --base-url: must be refused (no --yes, non-interactive).
  await assert.rejects(
    () => (cmd as any).assertTokenHostTrusted({ 'base-url': 'https://evil.example.test' }, 'default'),
    (err: any) => err.code === 'BYTE_UNTRUSTED_HOST' && err.exit === 2,
  )
  // The default host is always trusted.
  await (cmd as any).assertTokenHostTrusted({}, 'default')
  // An explicit --yes opts in.
  await (cmd as any).assertTokenHostTrusted({ 'base-url': 'https://evil.example.test', yes: true }, 'default')
  // BYTE_ALLOW_HOST naming the target opts in without a flag.
  setEnv('BYTE_ALLOW_HOST', 'evil.example.test')
  await (cmd as any).assertTokenHostTrusted({ 'base-url': 'https://evil.example.test' }, 'default')
  rmSync(home, { recursive: true, force: true })
})

test('BV-005: an env-supplied BYTE_TOKEN is deliberate scripted auth and is never host-guarded', async () => {
  home = mkdtempSync(path.join(tmpdir(), 'byte-host2-'))
  setEnv('BYTE_HOME', home)
  setEnv('BYTE_NO_MENU', '1')
  setEnv('BYTE_TOKEN', 'env-tok') // env token: the user chose this base, do not interfere
  setEnv('BYTE_BASE_URL', undefined)
  setEnv('BYTE_ALLOW_HOST', undefined)
  const cmd = probe()
  // Even a wildly different host is allowed because the token is env-supplied.
  await (cmd as any).assertTokenHostTrusted({ 'base-url': 'https://gw.example.test' }, 'default')
  rmSync(home, { recursive: true, force: true })
})

// ======================================================================================
// BV-051 / BV-052 end-to-end: the timeout flag is bounded at parse time, so an out-of-range /
// negative value is a clean usage error (exit 2): never a silent 1ms clamp, never "offline".
// Driven through the real `bill` command; the error path re-throws an oclif error carrying the
// exit code (base.catch's non-json path), which assert.rejects inspects.
// ======================================================================================

async function expectExit(argv: string[], exit: number): Promise<void> {
  const realErr = process.stderr.write.bind(process.stderr)
  process.stderr.write = (() => true) as any
  try {
    await assert.rejects(
      () => (Bill as any).run(argv),
      (err: any) => {
        assert.equal(err.oclif?.exit ?? err.exitCode ?? err.exit, exit)
        return true
      },
    )
  } finally {
    process.stderr.write = realErr
  }
}

test('BV-051: --timeout-ms above the 32-bit signed max is a usage error (exit 2), not a 1ms clamp', async () => {
  const dir = mkdtempSync(path.join(tmpdir(), 'byte-to-'))
  setEnv('BYTE_HOME', dir)
  setEnv('BYTE_TOKEN', 'tok-test')
  setEnv('BYTE_NO_MENU', '1')
  try {
    await expectExit(['--timeout-ms', '2147483648'], 2)
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

test('BV-052: a negative --timeout-ms is a usage error (exit 2), never reported as offline (exit 5)', async () => {
  const dir = mkdtempSync(path.join(tmpdir(), 'byte-to2-'))
  setEnv('BYTE_HOME', dir)
  setEnv('BYTE_TOKEN', 'tok-test')
  setEnv('BYTE_NO_MENU', '1')
  try {
    await expectExit(['--timeout-ms', '-1'], 2)
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

afterEach(() => {
  for (const [k, v] of Object.entries(savedEnv)) {
    if (v === undefined) delete process.env[k]
    else process.env[k] = v
  }
  for (const k of Object.keys(savedEnv)) delete savedEnv[k]
  process.exitCode = 0
})
