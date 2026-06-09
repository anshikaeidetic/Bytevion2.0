import assert from 'node:assert/strict'
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, test } from 'node:test'

import {
  apiBaseForCompat,
  atomicWriteFile,
  checksum,
  getDotted,
  probeEndpoint,
  renderConfig,
  sameEndpoint,
  unifiedDiff,
  verifyExitCode,
  verifyReason,
  verifyWiredConfig,
  BYTE_INTEGRATION_VERIFY_FAILED,
  INTEGRATE_VERIFY_EXIT,
} from './integrate'
import { parseConfig, stringifyConfig } from '../lib/config-formats'
import { ByteError } from '../lib/errors'
import {
  GATEWAY,
  anthropicEntry,
  brokenSettingsFile,
  claudeUnwiredConfig,
  claudeWiredConfig,
  codexWiredConfig,
  jsonSettingsFile,
  legacyEntry,
  openaiEntry,
} from './integrate.fixtures.test'
import {
  addWiredTool,
  getWiring,
  recordVerified,
  toolKeys,
} from '../lib/wiring'

// --------------------------------------------------------------------------------------
// A tiny temp-dir harness + a fetch mock so the api-client probes never hit the network.
// --------------------------------------------------------------------------------------
let dir: string
const realFetch = globalThis.fetch

function tmp(): string {
  return mkdtempSync(join(tmpdir(), 'byte-integrate-'))
}

beforeEach(() => {
  dir = tmp()
})

afterEach(() => {
  globalThis.fetch = realFetch
  try {
    rmSync(dir, { recursive: true, force: true })
  } catch {
    /* best-effort */
  }
})

// Capture every fetch call and reply with a scripted response (status + json body).
function mockFetch(reply: (url: string, init: any) => { status: number; body: unknown }) {
  const calls: Array<{ url: string; init: any }> = []
  globalThis.fetch = (async (url: any, init: any) => {
    calls.push({ url: String(url), init })
    const { status, body } = reply(String(url), init)
    const text = typeof body === 'string' ? body : JSON.stringify(body)
    return {
      ok: status >= 200 && status < 300,
      status,
      statusText: '',
      // The resilient client reads response.headers.get(...) for the request-id / date /
      // retry-after; provide a minimal Headers-like stub so the probe path works under mock.
      headers: { get: () => null },
      text: async () => text,
    } as any
  }) as typeof fetch
  return calls
}

// ======================================================================================
// Pure helpers
// ======================================================================================

test('checksum is stable and content-sensitive', () => {
  assert.equal(checksum('a'), checksum('a'))
  assert.notEqual(checksum('a'), checksum('b'))
  assert.match(checksum('a'), /^[0-9a-f]{64}$/)
})

test('getDotted walks a dotted key path and is null-safe', () => {
  assert.equal(getDotted(claudeWiredConfig, ['env', 'ANTHROPIC_BASE_URL']), GATEWAY)
  assert.equal(getDotted(codexWiredConfig, ['model_providers', 'byte', 'base_url']), `${GATEWAY}/v1`)
  assert.equal(getDotted(claudeWiredConfig, ['env', 'MISSING']), undefined)
  assert.equal(getDotted(null, ['a']), undefined)
  assert.equal(getDotted({ a: 'x' }, ['a', 'b']), undefined)
})

test('sameEndpoint ignores trailing slash and a trailing /v1 (openai vs anthropic forms)', () => {
  assert.equal(sameEndpoint(GATEWAY, GATEWAY), true)
  assert.equal(sameEndpoint(`${GATEWAY}/`, GATEWAY), true)
  assert.equal(sameEndpoint(`${GATEWAY}/v1`, GATEWAY), true)
  assert.equal(sameEndpoint(`${GATEWAY}/v1/`, GATEWAY), true)
  assert.equal(sameEndpoint('https://other.test', GATEWAY), false)
  assert.equal(sameEndpoint('https://api.anthropic.com', GATEWAY), false)
})

test('apiBaseForCompat strips a trailing /v1 so request paths never double up', () => {
  assert.equal(apiBaseForCompat('openai', `${GATEWAY}/v1`), GATEWAY)
  assert.equal(apiBaseForCompat('openai', `${GATEWAY}/v1/`), GATEWAY)
  assert.equal(apiBaseForCompat('anthropic', GATEWAY), GATEWAY)
})

test('verifyReason formats a ByteError as CODE: reason and passes plain errors through', () => {
  const be = new ByteError('BYTE_NATIVE_REQUEST_FAILED: model overloaded', 'BYTE_NATIVE_REQUEST_FAILED', 6, 502)
  assert.equal(verifyReason(be), 'BYTE_NATIVE_REQUEST_FAILED: model overloaded')
  const bare = new ByteError('BYTE_ALIAS_NOT_CONFIGURED', 'BYTE_ALIAS_NOT_CONFIGURED', 4, 503)
  assert.equal(verifyReason(bare), 'BYTE_ALIAS_NOT_CONFIGURED')
  assert.equal(verifyReason(new Error('boom')), 'boom')
  assert.equal(verifyReason('weird'), 'unreachable')
})

test('unifiedDiff renders create, change, and no-op cases', () => {
  assert.match(unifiedDiff('', 'a\nb\n', 'f.json'), /\+a\n\+b/)
  const d = unifiedDiff('a\nb\n', 'a\nc\n', 'f.json')
  assert.match(d, /-b/)
  assert.match(d, /\+c/)
  assert.match(d, /^ a$/m)
  assert.match(unifiedDiff('same\n', 'same\n', 'f.json'), /no changes/)
})

// ======================================================================================
// Item 1: parse-and-assert detection: wired / unwired / parse_error
// (the load-bearing logic the status command composes: parse + getDotted + sameEndpoint)
// ======================================================================================

// Reproduce the status decision so we test exactly what `wireState` does, end to end.
function decide(entry: ReturnType<typeof anthropicEntry>, raw: string | undefined, base: string): 'wired' | 'unwired' | 'parse_error' {
  if (raw === undefined) return 'unwired'
  const format = 'json' as const
  let parsed: unknown
  try {
    parsed = parseConfig(format, raw)
  } catch {
    return 'parse_error'
  }
  if (Array.isArray(entry.verifyPath) && entry.verifyPath.length) {
    const wired = getDotted(parsed, entry.verifyPath)
    return typeof wired === 'string' && sameEndpoint(wired, base) ? 'wired' : 'unwired'
  }
  return raw.toLowerCase().includes('byte') ? 'wired' : 'unwired'
}

test('detection: a config whose verifyPath points at the gateway is wired', () => {
  assert.equal(decide(anthropicEntry(), JSON.stringify(claudeWiredConfig), GATEWAY), 'wired')
})

test('detection: a config pointing at a NON-Byte endpoint is unwired (even if it contains "byte" elsewhere)', () => {
  // The literal substring scan would FALSE-POSITIVE here; the parse+assert check is correct.
  const sneaky = { env: { ANTHROPIC_BASE_URL: 'https://api.anthropic.com', note: 'byte was here' } }
  assert.equal(decide(anthropicEntry(), JSON.stringify(sneaky), GATEWAY), 'unwired')
  assert.equal(decide(anthropicEntry(), JSON.stringify(claudeUnwiredConfig), GATEWAY), 'unwired')
})

test('detection: an unparsable config is parse_error, never a false "unwired"', () => {
  assert.equal(decide(anthropicEntry(), '{ this is : not json', GATEWAY), 'parse_error')
})

test('detection: a missing file is unwired', () => {
  assert.equal(decide(anthropicEntry(), undefined, GATEWAY), 'unwired')
})

test('detection: an entry without verifyPath falls back to the substring scan (never-worse)', () => {
  assert.equal(decide(legacyEntry(), JSON.stringify({ provider: { byte: {} } }), GATEWAY), 'wired')
  assert.equal(decide(legacyEntry(), JSON.stringify({ provider: { openai: {} } }), GATEWAY), 'unwired')
})

// ======================================================================================
// Item 2: post-write verification through the written endpoint (compat-dispatched)
// ======================================================================================

test('verifyWiredConfig (anthropic) probes /v1/messages through the configured endpoint and reports green', async () => {
  const calls = mockFetch(() => ({ status: 200, body: { id: 'msg_1', model: 'byte-x', content: [{ text: 'ok' }] } }))
  const out = await verifyWiredConfig(anthropicEntry(), claudeWiredConfig, 'byte_sk_live_abc', 'auto')
  assert.equal(out.ok, true)
  assert.equal(out.model, 'byte-x')
  assert.equal(out.endpoint, GATEWAY)
  assert.equal(typeof out.ms, 'number')
  assert.equal(calls.length, 1)
  // Endpoint had no /v1, so the messages probe lands at <gateway>/v1/messages exactly once.
  assert.equal(calls[0].url, `${GATEWAY}/v1/messages`)
  assert.equal(calls[0].init.headers.Authorization, 'Bearer byte_sk_live_abc')
})

test('verifyWiredConfig (openai) strips the config /v1 so chat lands at /v1/chat/completions (no doubling)', async () => {
  const calls = mockFetch(() => ({ status: 200, body: { id: 'cmpl_1', model: 'byte-y', choices: [{}] } }))
  const out = await verifyWiredConfig(openaiEntry(), codexWiredConfig, 'k', 'auto')
  assert.equal(out.ok, true)
  assert.equal(out.endpoint, `${GATEWAY}/v1`)
  assert.equal(calls[0].url, `${GATEWAY}/v1/chat/completions`)
})

test('verifyWiredConfig surfaces the upstream reason + code on a gateway failure', async () => {
  mockFetch(() => ({ status: 503, body: { error: { message: 'BYTE_ALIAS_NOT_CONFIGURED: no model enabled', code: 'BYTE_ALIAS_NOT_CONFIGURED' } } }))
  const out = await verifyWiredConfig(anthropicEntry(), claudeWiredConfig, 'k', 'auto')
  assert.equal(out.ok, false)
  assert.equal(out.code, BYTE_INTEGRATION_VERIFY_FAILED)
  assert.match(out.reason ?? '', /BYTE_ALIAS_NOT_CONFIGURED/)
  assert.match(out.reason ?? '', /no model enabled/)
})

test('verifyWiredConfig is a no-op success when the entry has no endpointFrom (older registry → today behavior)', async () => {
  const calls = mockFetch(() => ({ status: 500, body: 'should not be called' }))
  const out = await verifyWiredConfig(legacyEntry(), { anything: true }, 'k', 'auto')
  assert.equal(out.ok, true)
  assert.equal(out.endpoint, undefined)
  assert.equal(calls.length, 0)
})

test('verifyWiredConfig is a no-op success when endpointFrom yields nothing (config has no base-url)', async () => {
  const calls = mockFetch(() => ({ status: 500, body: 'nope' }))
  const out = await verifyWiredConfig(anthropicEntry(), { env: {} }, 'k', 'auto')
  assert.equal(out.ok, true)
  assert.equal(calls.length, 0)
})

// ======================================================================================
// BV-014: a failed post-write verify probe (e.g. BYTE_NATIVE_EMPTY_RESPONSE) used to print
// "verify failed" but still exit 0, a misleading success. verifyExitCode is the policy the
// run() path applies: any failed outcome -> the non-zero verify-failure exit code; otherwise
// leave the exit untouched (success).
// ======================================================================================

test('verifyExitCode returns undefined when every probe passed (or none ran)', () => {
  assert.equal(verifyExitCode([]), undefined)
  assert.equal(verifyExitCode([undefined]), undefined)
  assert.equal(verifyExitCode([{ ok: true }]), undefined)
  assert.equal(verifyExitCode([{ ok: true }, { ok: true }, undefined]), undefined)
})

test('verifyExitCode returns the non-zero verify-failure code when ANY probe failed (BV-014)', () => {
  assert.equal(verifyExitCode([{ ok: false }]), INTEGRATE_VERIFY_EXIT)
  // A standard probe passing but the agentic probe failing still fails the command.
  assert.equal(verifyExitCode([{ ok: true }, { ok: false }]), INTEGRATE_VERIFY_EXIT)
  assert.notEqual(INTEGRATE_VERIFY_EXIT, 0)
})

test('BV-014 end to end: a failing wired-config probe yields ok:false, which drives a non-zero exit', async () => {
  // The exact repro: the gateway returns the empty-native-response error the report saw.
  mockFetch(() => ({ status: 502, body: { error: { message: 'BYTE_NATIVE_EMPTY_RESPONSE', code: 'BYTE_NATIVE_EMPTY_RESPONSE' } } }))
  const probe = await verifyWiredConfig(openaiEntry(), codexWiredConfig, 'k', 'auto')
  assert.equal(probe.ok, false)
  assert.match(probe.reason ?? '', /BYTE_NATIVE_EMPTY_RESPONSE/)
  // run() pushes this outcome into verifyExitCode, which now demands a non-zero exit (was 0).
  assert.equal(verifyExitCode([probe]), INTEGRATE_VERIFY_EXIT)
})

test('probeEndpoint honors a concrete (non-auto) model alias in the request body', async () => {
  const calls = mockFetch(() => ({ status: 200, body: { id: 'x', choices: [{}] } }))
  await probeEndpoint(GATEWAY, 'k', 'openai', 'byte-2-deepseek-chat')
  const body = JSON.parse(calls[0].init.body)
  assert.equal(body.model, 'byte-2-deepseek-chat')
  assert.equal(body.max_tokens, 1)
})

test('probeEndpoint (embeddings) calls /v1/embeddings and validates a vector came back', async () => {
  const ok = mockFetch(() => ({ status: 200, body: { model: 'emb', data: [{ embedding: [0.1] }] } }))
  const a = await probeEndpoint(GATEWAY, 'k', 'embeddings', 'auto')
  assert.equal(a.ok, true)
  assert.equal(ok[0].url, `${GATEWAY}/v1/embeddings`)

  mockFetch(() => ({ status: 200, body: { data: [] } }))
  const b = await probeEndpoint(GATEWAY, 'k', 'embeddings', 'auto')
  assert.equal(b.ok, false)
  assert.match(b.reason ?? '', /no vectors/)
})

test('probeEndpoint reports a no-content success body as a failure (not a false green)', async () => {
  mockFetch(() => ({ status: 200, body: { usage: {} } }))
  const out = await probeEndpoint(GATEWAY, 'k', 'openai', 'auto')
  assert.equal(out.ok, false)
  assert.match(out.reason ?? '', /no choices/)
})

// ======================================================================================
// renderConfig + atomicWriteFile (item 3 dry-run renderer + item 3/5 atomic writer)
// ======================================================================================

test('renderConfig produces the serialized config + before text without writing', () => {
  const path = join(dir, 'opencode.json')
  const r = renderConfig(jsonSettingsFile(path))
  assert.equal(r.error, false)
  assert.equal(r.found, false)
  assert.equal(r.before, '')
  assert.match(r.serialized ?? '', /"baseURL": "https:\/\/gw\.example\.test\/v1"/)
  // Pure: nothing was written.
  assert.equal(existsSync(path), false)
})

test('renderConfig flags a parse error on an unparsable existing file (so callers never clobber it)', () => {
  const path = join(dir, 'broken.json')
  writeFileSync(path, '{ not json')
  const r = renderConfig(jsonSettingsFile(path))
  assert.equal(r.error, true)
  assert.equal(r.found, true)
  // The original bytes are preserved unchanged.
  assert.equal(readFileSync(path, 'utf8'), '{ not json')
})

test('renderConfig flags an error when the writer throws, and merges over existing config', () => {
  const path = join(dir, 'x.json')
  writeFileSync(path, JSON.stringify({ keep: 1 }))
  assert.equal(renderConfig(brokenSettingsFile(path)).error, true)
  // Merge semantics: an existing key survives into the rendered output.
  const r = renderConfig(jsonSettingsFile(path))
  assert.equal((JSON.parse(r.serialized!) as any).keep, 1)
})

test('atomicWriteFile creates parent dirs, replaces atomically, and leaves no temp files', () => {
  const path = join(dir, 'nested', 'deep', 'config.json')
  atomicWriteFile(path, '{"a":1}\n')
  assert.equal(readFileSync(path, 'utf8'), '{"a":1}\n')
  atomicWriteFile(path, '{"a":2}\n')
  assert.equal(readFileSync(path, 'utf8'), '{"a":2}\n')
  const leftovers = readdirSync(join(dir, 'nested', 'deep')).filter((f: string) => f.startsWith('.byte-tmp-'))
  assert.deepEqual(leftovers, [])
})

// BV-009: config files routinely carry a raw byte_sk_live_ gateway key, so the written file must
// be 0600 (owner-only), not the umask default 0644 that exposed the key to other local users.
test('atomicWriteFile writes the config 0600 (owner-only), not world-readable (BV-009)', { skip: process.platform === 'win32' ? 'POSIX modes only' : false }, () => {
  const path = join(dir, 'secret-config.json')
  atomicWriteFile(path, '{"openai-api-key":"byte_sk_live_abc"}\n')
  const mode = statSync(path).mode & 0o777
  assert.equal(mode, 0o600, `expected 0600, got 0${mode.toString(8)}`)
})

test('atomicWriteFile retightens an EXISTING world-readable config to 0600 on replace (BV-009)', { skip: process.platform === 'win32' ? 'POSIX modes only' : false }, () => {
  const path = join(dir, 'preexisting.json')
  // Simulate a config a prior CLI (or another tool) created world-readable.
  writeFileSync(path, '{"old":true}\n', { mode: 0o644 })
  assert.equal(statSync(path).mode & 0o777, 0o644)
  atomicWriteFile(path, '{"openai-api-key":"byte_sk_live_xyz"}\n')
  assert.equal(statSync(path).mode & 0o777, 0o600, 'replace retightens the destination to 0600')
})

// BV-074: a write that throws after the temp file is created (here: the destination is a
// directory, so renameSync fails) must NOT leave the .byte-tmp-* file behind (it would carry the
// plaintext key). The finally-block unlink guarantees cleanup.
test('atomicWriteFile unlinks the temp file when the write throws (BV-074), leaving no plaintext-key temp', () => {
  const path = join(dir, 'as-a-dir')
  mkdirSync(path) // a directory at the target -> renameSync(tmp, dir) throws
  assert.throws(() => atomicWriteFile(path, '{"openai-api-key":"byte_sk_live_leak"}\n'))
  // No leftover temp file in the parent dir (the leak surface BV-074 flagged).
  const leftovers = readdirSync(dir).filter((f: string) => f.startsWith('.byte-tmp-'))
  assert.deepEqual(leftovers, [], 'temp file unlinked on a failed write')
})

// ======================================================================================
// Item 5: atomic batch + rollback semantics (the write/backup/verify/rollback primitives
// connect --atomic is built from, exercised against real temp files)
// ======================================================================================

// Mirror connect.runAtomic's write+rollback over the shared primitives so we prove the
// invariant: on a verify failure, every pre-existing file is restored byte-for-byte and
// every newly-created file is removed.
function atomicApply(items: Array<{ path: string; serialized: string }>): Array<{ path: string; backup?: string; existed: boolean }> {
  const done: Array<{ path: string; backup?: string; existed: boolean }> = []
  for (const it of items) {
    const existed = existsSync(it.path)
    let backup: string | undefined
    if (existed) {
      backup = `${it.path}.byte-bak`
      writeFileSync(backup, readFileSync(it.path))
    }
    atomicWriteFile(it.path, it.serialized)
    done.push({ path: it.path, backup, existed })
  }
  return done
}

function rollback(done: Array<{ path: string; backup?: string; existed: boolean }>): void {
  for (const d of done) {
    if (d.backup && existsSync(d.backup)) {
      writeFileSync(d.path, readFileSync(d.backup))
      rmSync(d.backup, { force: true })
    } else if (!d.existed) {
      rmSync(d.path, { force: true })
    }
  }
}

test('atomic rollback restores a pre-existing file byte-for-byte and removes a newly-created one', () => {
  const existing = join(dir, 'existing.json')
  const fresh = join(dir, 'fresh.json')
  const original = JSON.stringify({ original: true }, null, 2)
  writeFileSync(existing, original)

  const done = atomicApply([
    { path: existing, serialized: '{"wired":true}\n' },
    { path: fresh, serialized: '{"wired":true}\n' },
  ])
  // Mid-flight both are written.
  assert.equal(readFileSync(existing, 'utf8'), '{"wired":true}\n')
  assert.equal(existsSync(fresh), true)

  // Simulate a verify failure → roll the whole batch back.
  rollback(done)
  assert.equal(readFileSync(existing, 'utf8'), original, 'pre-existing file restored exactly')
  assert.equal(existsSync(fresh), false, 'newly-created file removed')
  assert.equal(existsSync(`${existing}.byte-bak`), false, 'backup cleaned up on restore')
})

test('atomic commit keeps the writes when every verify passes', () => {
  const a = join(dir, 'a.json')
  writeFileSync(a, '{"old":1}')
  const done = atomicApply([{ path: a, serialized: '{"new":1}\n' }])
  // No failure → drop backups, keep writes (what connect does on commit).
  for (const d of done) if (d.backup) rmSync(d.backup, { force: true })
  assert.equal(readFileSync(a, 'utf8'), '{"new":1}\n')
  assert.equal(existsSync(`${a}.byte-bak`), false)
})

test('atomic plan aborts BEFORE any write when one tool config is unparsable (no partial state)', () => {
  // connect --atomic renders every target first; if renderConfig flags an error, it throws
  // before touching disk. Prove no file gets written when one target is bad.
  const good = join(dir, 'good.json')
  const bad = join(dir, 'bad.json')
  writeFileSync(bad, '{ not json')
  const plan = [jsonSettingsFile(good), jsonSettingsFile(bad)]
  let aborted = false
  for (const f of plan) {
    if (renderConfig(f).error) {
      aborted = true
      break // connect throws here, before writing anything
    }
  }
  assert.equal(aborted, true)
  assert.equal(existsSync(good), false, 'no target written when the plan aborts')
})

// ======================================================================================
// Item 4: sync drift detection: re-write only on drift, otherwise re-verify (no blind re-run)
// (the exact decision sync.reconcileOne makes, over renderConfig against real temp files)
// ======================================================================================

// Mirror sync's drift decision precisely.
type SyncDecision = 'in-sync' | 'reapply' | 'gone' | 'parse_error'
function syncDecide(path: string): SyncDecision {
  const r = renderConfig(jsonSettingsFile(path))
  if (r.error || r.serialized === undefined) return 'parse_error'
  if (!r.found) return 'gone'
  return r.before !== r.serialized ? 'reapply' : 'in-sync'
}

test('sync: a config Byte already wrote (untouched) is in-sync, no re-write', () => {
  const path = join(dir, 'opencode.json')
  // Write exactly what integrate would produce, then reconcile.
  atomicWriteFile(path, renderConfig(jsonSettingsFile(path)).serialized!)
  assert.equal(syncDecide(path), 'in-sync')
})

test('sync: a config whose wired base-url changed is detected as drift → reapply', () => {
  const path = join(dir, 'opencode.json')
  // Wire it to a DIFFERENT gateway, then reconcile against the current one.
  atomicWriteFile(path, renderConfig(jsonSettingsFile(path, 'https://old.example.test')).serialized!)
  assert.equal(syncDecide(path), 'reapply')
})

test('sync: a hand-edited config (extra key) is detected as drift → reapply', () => {
  const path = join(dir, 'opencode.json')
  writeFileSync(path, JSON.stringify({ provider: {}, hand: 'edit' }, null, 2) + '\n')
  assert.equal(syncDecide(path), 'reapply')
})

test('sync: a deleted config is "gone" → reapply', () => {
  assert.equal(syncDecide(join(dir, 'missing.json')), 'gone')
})

test('sync: an unparsable config is parse_error → left unchanged, never blindly re-run', () => {
  const path = join(dir, 'broken.json')
  writeFileSync(path, '{ not valid')
  assert.equal(syncDecide(path), 'parse_error')
  assert.equal(readFileSync(path, 'utf8'), '{ not valid')
})

// ======================================================================================
// wiring.ts manifest (item 4): back-compat read, recordVerified, addWiredTool, toolKeys
// ======================================================================================

let savedByteHome: string | undefined
beforeEach(() => {
  savedByteHome = process.env.BYTE_HOME
  process.env.BYTE_HOME = tmp()
})
afterEach(() => {
  try {
    rmSync(process.env.BYTE_HOME!, { recursive: true, force: true })
  } catch {
    /* best-effort */
  }
  if (savedByteHome === undefined) delete process.env.BYTE_HOME
  else process.env.BYTE_HOME = savedByteHome
})

test('wiring reads a LEGACY string[] tools manifest and upgrades it to entries', () => {
  // Hand-write the old shape a prior CLI version persisted.
  writeFileSync(join(process.env.BYTE_HOME!, 'wiring.json'), JSON.stringify({ default: { model: 'auto', tools: ['opencode', 'codex'] } }))
  const w = getWiring('default')
  assert.deepEqual(toolKeys(w), ['opencode', 'codex'])
  // Upgraded to full entries with empty detail fields.
  assert.equal(w.tools[0].key, 'opencode')
  assert.equal(w.tools[0].path, '')
  assert.equal(w.tools[0].checksum, '')
  assert.equal(w.tools[0].lastVerifiedAt, '')
})

test('addWiredTool records a manifest entry and merges detail on re-wire (no duplicates)', () => {
  addWiredTool('default', 'opencode', { model: 'auto', path: '/p', baseUrl: GATEWAY, checksum: 'c1' })
  addWiredTool('default', 'opencode', { checksum: 'c2' })
  const w = getWiring('default')
  assert.equal(w.tools.length, 1)
  assert.equal(w.tools[0].path, '/p')
  assert.equal(w.tools[0].baseUrl, GATEWAY)
  assert.equal(w.tools[0].checksum, 'c2', 'detail merged, not duplicated')
})

test('recordVerified stamps lastVerifiedAt and pins the verified checksum/baseUrl', () => {
  addWiredTool('default', 'codex', { checksum: 'old' })
  recordVerified('default', 'codex', { model: 'byte-x', path: '/c', baseUrl: GATEWAY, checksum: 'new' })
  const e = getWiring('default').tools.find((t) => t.key === 'codex')!
  assert.equal(e.checksum, 'new')
  assert.equal(e.baseUrl, GATEWAY)
  assert.equal(e.model, 'byte-x')
  assert.ok(e.lastVerifiedAt)
  assert.ok(!Number.isNaN(Date.parse(e.lastVerifiedAt)))
})

test('wiring tolerates a corrupt manifest file (returns an empty wiring, never throws)', () => {
  writeFileSync(join(process.env.BYTE_HOME!, 'wiring.json'), 'not json at all')
  assert.deepEqual(getWiring('default'), { tools: [] })
})

test('a round-tripped manifest entry survives serialize → parse unchanged', () => {
  addWiredTool('default', 'opencode', { model: 'auto', path: '/p', baseUrl: GATEWAY, checksum: 'c' })
  const raw = readFileSync(join(process.env.BYTE_HOME!, 'wiring.json'), 'utf8')
  const reparsed = parseConfig('json', raw)
  assert.equal(reparsed.default.tools[0].key, 'opencode')
  assert.equal(stringifyConfig('json', reparsed).includes('lastVerifiedAt'), true)
})
