import assert from 'node:assert/strict'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { afterEach, beforeEach, test } from 'node:test'

import { listBackups, newestBackup, stripByteBlock } from './disconnect'
import { findIntegration, type Integration } from '../lib/integrations'

// disconnect's on-disk reversal is built from pure helpers (backup discovery + byte-block
// stripping) so the risky logic tests without a server or a real home dir.

let dir: string

beforeEach(() => {
  dir = mkdtempSync(path.join(tmpdir(), 'byte-disconnect-'))
})

afterEach(() => {
  rmSync(dir, { recursive: true, force: true })
})

const integ = (key: string): Integration => {
  const i = findIntegration(key)
  if (!i) throw new Error(`fixture integration ${key} missing`)
  return i
}

// --- backup discovery -------------------------------------------------------------------

test('listBackups finds only the .byte-bak-* siblings of the exact config file', () => {
  const cfg = path.join(dir, 'settings.json')
  writeFileSync(cfg, '{}')
  writeFileSync(`${cfg}.byte-bak-100`, 'a')
  writeFileSync(`${cfg}.byte-bak-200`, 'b')
  writeFileSync(path.join(dir, 'other.json.byte-bak-300'), 'c') // different file
  writeFileSync(path.join(dir, 'settings.json.bak'), 'd') // not a byte-bak
  const found = listBackups(cfg).map((p) => path.basename(p)).sort()
  assert.deepEqual(found, ['settings.json.byte-bak-100', 'settings.json.byte-bak-200'])
})

test('newestBackup picks the highest millisecond suffix', () => {
  const cfg = path.join(dir, 'config.toml')
  writeFileSync(cfg, '')
  writeFileSync(`${cfg}.byte-bak-1000`, 'old')
  writeFileSync(`${cfg}.byte-bak-3000`, 'new')
  writeFileSync(`${cfg}.byte-bak-2000`, 'mid')
  assert.equal(path.basename(newestBackup(cfg)!), 'config.toml.byte-bak-3000')
})

test('newestBackup returns undefined when there are no backups', () => {
  assert.equal(newestBackup(path.join(dir, 'nope.json')), undefined)
})

// --- stripByteBlock: named "byte" sub-table (opencode) ---------------------------------

test('stripByteBlock removes a byte provider but keeps the user other provider', () => {
  // opencode verifyPath = ['provider','byte','options','baseURL']
  const cfg = {
    provider: {
      byte: { name: 'Byte', options: { baseURL: 'https://b/v1' } },
      openai: { name: 'OpenAI' },
    },
    model: 'byte/auto',
  }
  const { changed, empty } = stripByteBlock(cfg, integ('opencode'))
  assert.equal(changed, true)
  assert.equal(empty, false)
  assert.equal((cfg.provider as any).byte, undefined)
  assert.ok((cfg.provider as any).openai, 'unrelated provider is preserved')
})

test('stripByteBlock prunes the empty parent and reports empty when byte was the only content', () => {
  const cfg: any = { provider: { byte: { name: 'Byte', options: { baseURL: 'https://b/v1' } } } }
  const { changed, empty } = stripByteBlock(cfg, integ('opencode'))
  assert.equal(changed, true)
  // provider had only byte → pruned, leaving {} → empty.
  assert.equal(cfg.provider, undefined)
  assert.equal(empty, true)
})

test('stripByteBlock treats a lone $schema as effectively empty', () => {
  const cfg: any = { $schema: 'https://opencode.ai/config.json', provider: { byte: { options: { baseURL: 'x' } } } }
  const { changed, empty } = stripByteBlock(cfg, integ('opencode'))
  assert.equal(changed, true)
  assert.equal(empty, true)
})

// --- stripByteBlock: Codex root pointers -----------------------------------------------

test('stripByteBlock removes the codex byte table and its root model_provider/model pointers', () => {
  // codex verifyPath = ['model_providers','byte','base_url']
  const cfg: any = {
    model_provider: 'byte',
    model: 'auto',
    model_providers: { byte: { name: 'Byte', base_url: 'https://b/v1' } },
  }
  const { changed, empty } = stripByteBlock(cfg, integ('codex'))
  assert.equal(changed, true)
  assert.equal(cfg.model_provider, undefined)
  assert.equal(cfg.model, undefined)
  assert.equal(cfg.model_providers, undefined)
  assert.equal(empty, true)
})

test('stripByteBlock leaves a foreign model_provider untouched', () => {
  const cfg: any = {
    model_provider: 'openai',
    model: 'gpt-4o',
    model_providers: { byte: { base_url: 'x' }, openai: { base_url: 'y' } },
  }
  const { changed } = stripByteBlock(cfg, integ('codex'))
  assert.equal(changed, true)
  // byte table dropped, but the user's openai provider + pointer remain.
  assert.equal(cfg.model_provider, 'openai')
  assert.equal(cfg.model, 'gpt-4o')
  assert.ok(cfg.model_providers.openai)
  assert.equal(cfg.model_providers.byte, undefined)
})

// --- stripByteBlock: env-style writer (claude-code) ------------------------------------

test('stripByteBlock removes only the byte env vars under env, keeping the users own', () => {
  // claude-code writes env.ANTHROPIC_BASE_URL + env.ANTHROPIC_AUTH_TOKEN. The strip is
  // value-gated on the base-url sentinel, so we pass the gateway base it points at.
  const cfg: any = { env: { ANTHROPIC_BASE_URL: 'https://b', ANTHROPIC_AUTH_TOKEN: 'k', EDITOR: 'vim' }, theme: 'dark' }
  const { changed, empty } = stripByteBlock(cfg, integ('claude-code'), { baseUrl: 'https://b' })
  assert.equal(changed, true)
  assert.equal(empty, false)
  assert.equal(cfg.env.ANTHROPIC_BASE_URL, undefined)
  assert.equal(cfg.env.ANTHROPIC_AUTH_TOKEN, undefined)
  assert.equal(cfg.env.EDITOR, 'vim', 'a user env var is preserved')
  assert.equal(cfg.theme, 'dark')
})

test('stripByteBlock reports empty when the byte env vars were the entire file', () => {
  const cfg: any = { env: { ANTHROPIC_BASE_URL: 'https://b', ANTHROPIC_AUTH_TOKEN: 'k' } }
  const { changed, empty } = stripByteBlock(cfg, integ('claude-code'), { baseUrl: 'https://b' })
  assert.equal(changed, true)
  // env emptied → pruned → {} → empty.
  assert.equal(cfg.env, undefined)
  assert.equal(empty, true)
})

// BV-016/048: the env unit is removed ONLY when the sentinel base-url matches what Byte wrote.
// A user's own pre-Byte ANTHROPIC_* (a different base-url) is left completely intact.
test('stripByteBlock leaves a users own env credentials when the base-url is not Byte', () => {
  const cfg: any = { env: { ANTHROPIC_BASE_URL: 'https://api.anthropic.com', ANTHROPIC_AUTH_TOKEN: 'sk-ant-mine' } }
  const { changed } = stripByteBlock(cfg, integ('claude-code'), { baseUrl: 'https://gw.byte.test' })
  assert.equal(changed, false, 'nothing removed: the env points at the users own provider, not Byte')
  assert.equal(cfg.env.ANTHROPIC_BASE_URL, 'https://api.anthropic.com')
  assert.equal(cfg.env.ANTHROPIC_AUTH_TOKEN, 'sk-ant-mine', 'user key preserved')
})

test('stripByteBlock reports no change when there is no byte block to remove', () => {
  const cfg: any = { provider: { openai: { name: 'OpenAI' } }, model: 'gpt-4o' }
  const { changed } = stripByteBlock(cfg, integ('opencode'))
  assert.equal(changed, false)
})

// =======================================================================================
// BV-035 / BV-016 / BV-048 / BV-044: FLAT-KEY and ARRAY writers. Every writer shape must
// strip Byte cleanly (the live byte_sk_live_ key MUST leave disk) WITHOUT destroying a user's
// own pre-Byte credentials, and dangling top-level model pointers must be cleared.
// =======================================================================================

const BASE = 'https://gw.byte.test'
const BYTE_KEY = 'byte_sk_live_SECRET'

// Build the exact config each writer produces, so the strip tests run against real apply()
// output (not hand-rolled fixtures that could drift from the writer).
function wired(key: string, existing: any = {}, model = 'auto'): any {
  const file = integ(key).build({ baseUrl: BASE, byteKey: BYTE_KEY, modelAlias: model }).settingsFile!
  return file.apply(existing)
}

// --- aider (flat-key: openai-api-base/key + model openai/<alias>) ----------------------

test('BV-035 aider: strip removes the flat keys + the live key + the model pointer', () => {
  const cfg = wired('aider')
  assert.equal(cfg['openai-api-key'], BYTE_KEY, 'precondition: the live key is on disk')
  const { changed, empty } = stripByteBlock(cfg, integ('aider'), { baseUrl: BASE })
  assert.equal(changed, true)
  assert.equal(cfg['openai-api-base'], undefined)
  assert.equal(cfg['openai-api-key'], undefined, 'the live byte_sk_live_ key is gone')
  assert.equal(cfg.model, undefined, 'the model "openai/auto" pointer is cleared (BV-044)')
  assert.equal(empty, true)
})

test('BV-016 aider: a user pre-Byte openai-api-key (different base) is preserved', () => {
  const cfg: any = { 'openai-api-base': 'https://api.openai.com/v1', 'openai-api-key': 'sk-user-own', model: 'gpt-4o' }
  const { changed } = stripByteBlock(cfg, integ('aider'), { baseUrl: BASE })
  assert.equal(changed, false, 'the base-url sentinel does not match Byte, so nothing is touched')
  assert.equal(cfg['openai-api-key'], 'sk-user-own', 'user key preserved')
  assert.equal(cfg.model, 'gpt-4o', 'user model pointer (not byte/openai-prefixed Byte target) preserved')
})

// --- goose (flat-key: GOOSE_PROVIDER/GOOSE_MODEL/OPENAI_HOST; advisory OPENAI_API_KEY) ---

test('BV-048 goose: strip removes GOOSE_*/OPENAI_HOST but NOT the user-owned OPENAI_API_KEY', () => {
  // Goose never writes OPENAI_API_KEY into config.yaml - it is the user's own (keyring/env).
  const cfg: any = { ...wired('goose'), OPENAI_API_KEY: 'sk-user-own' }
  const { changed } = stripByteBlock(cfg, integ('goose'), { baseUrl: BASE })
  assert.equal(changed, true)
  assert.equal(cfg.GOOSE_PROVIDER, undefined)
  assert.equal(cfg.GOOSE_MODEL, undefined)
  assert.equal(cfg.OPENAI_HOST, undefined)
  assert.equal(cfg.OPENAI_API_KEY, 'sk-user-own', 'the users own OPENAI_API_KEY is NOT deleted (BV-048)')
})

// --- gptme (flat-key under [env]: OPENAI_BASE_URL + OPENAI_API_KEY) ---------------------

test('BV-016 gptme: strip removes the byte env pair (incl. live key) when the base matches', () => {
  const cfg = wired('gptme')
  assert.equal(cfg.env.OPENAI_API_KEY, BYTE_KEY)
  const { changed, empty } = stripByteBlock(cfg, integ('gptme'), { baseUrl: BASE })
  assert.equal(changed, true)
  assert.equal(cfg.env, undefined, 'env emptied and pruned')
  assert.equal(empty, true)
})

test('BV-016 gptme: a user pre-Byte OPENAI_* env (different base) is preserved', () => {
  const cfg: any = { env: { OPENAI_BASE_URL: 'https://api.openai.com/v1', OPENAI_API_KEY: 'sk-user-own' } }
  const { changed } = stripByteBlock(cfg, integ('gptme'), { baseUrl: BASE })
  assert.equal(changed, false)
  assert.equal(cfg.env.OPENAI_API_KEY, 'sk-user-own', 'user key preserved (value-gated on the base sentinel)')
})

// --- continue / pearai / aichat (ARRAY writers) ----------------------------------------

test('BV-035 continue: strip removes the Byte models[] entry (with its live key), keeps the user one', () => {
  const cfg = wired('continue', { models: [{ name: 'My GPT', provider: 'openai', model: 'gpt-4o', apiKey: 'sk-user' }] })
  assert.ok(cfg.models.some((m: any) => m.apiKey === BYTE_KEY), 'precondition: live key present')
  const { changed, empty } = stripByteBlock(cfg, integ('continue'), { baseUrl: BASE })
  assert.equal(changed, true)
  assert.equal(empty, false)
  assert.ok(!cfg.models.some((m: any) => m.apiKey === BYTE_KEY), 'the live byte_sk_live_ key is gone')
  assert.ok(cfg.models.some((m: any) => m.name === 'My GPT'), 'the users own model is preserved')
})

test('BV-035 continue: strip clears multiple stale Byte entries (legacy duplicates)', () => {
  const cfg: any = {
    models: [
      { name: 'Byte auto', provider: 'openai', model: 'auto', apiBase: `${BASE}/v1`, apiKey: 'byte_sk_live_OLD' },
      { name: 'Byte', provider: 'openai', model: 'deepseek', apiBase: `${BASE}/v1`, apiKey: BYTE_KEY },
    ],
  }
  const { changed, empty } = stripByteBlock(cfg, integ('continue'), { baseUrl: BASE })
  assert.equal(changed, true)
  assert.equal(empty, true, 'all Byte entries removed → file empty')
  assert.equal(cfg.models, undefined)
})

test('BV-035 pearai: strip removes the Byte models[] entry incl. the live key', () => {
  const cfg = wired('pearai')
  assert.ok(cfg.models.some((m: any) => m.apiKey === BYTE_KEY))
  const { changed, empty } = stripByteBlock(cfg, integ('pearai'), { baseUrl: BASE })
  assert.equal(changed, true)
  assert.equal(empty, true)
  assert.equal(cfg.models, undefined)
})

test('BV-035 aichat: strip removes the byte client entry incl. the live key, keeps user clients', () => {
  const cfg = wired('aichat', { clients: [{ type: 'openai', name: 'other', api_key: 'sk-user' }] })
  assert.ok(cfg.clients.some((c: any) => c.api_key === BYTE_KEY))
  const { changed } = stripByteBlock(cfg, integ('aichat'), { baseUrl: BASE })
  assert.equal(changed, true)
  assert.ok(!cfg.clients.some((c: any) => c.api_key === BYTE_KEY), 'the live key is gone')
  assert.ok(cfg.clients.some((c: any) => c.name === 'other'), 'the users own client is preserved')
})

// --- BV-044: opencode dangling top-level model pointer ----------------------------------

test('BV-044 opencode: a kept file (another provider) still has its byte/ model pointer cleared', () => {
  // provider.byte is removed but provider.openai keeps the file alive; the top-level
  // model:"byte/auto" must be cleared so opencode does not resolve a deleted provider.
  const cfg: any = {
    provider: { byte: { options: { baseURL: `${BASE}/v1` } }, openai: { name: 'OpenAI' } },
    model: 'byte/auto',
  }
  const { changed, empty } = stripByteBlock(cfg, integ('opencode'), { baseUrl: BASE })
  assert.equal(changed, true)
  assert.equal(empty, false, 'file kept for the users openai provider')
  assert.equal((cfg.provider as any).byte, undefined)
  assert.equal(cfg.model, undefined, 'dangling model "byte/auto" cleared')
  assert.ok((cfg.provider as any).openai, 'user provider kept')
})

test('BV-044 opencode: a user model pointer that does NOT name byte is left untouched', () => {
  const cfg: any = { provider: { byte: { options: { baseURL: `${BASE}/v1` } }, openai: {} }, model: 'gpt-4o' }
  stripByteBlock(cfg, integ('opencode'), { baseUrl: BASE })
  assert.equal(cfg.model, 'gpt-4o', 'a non-byte model pointer is preserved')
})

// --- end-to-end byte-bak restore via fs (no server) ------------------------------------

test('restoring the newest backup reproduces the pre-Byte file content', () => {
  const cfg = path.join(dir, 'opencode.json')
  // The original (pre-Byte) content the user had.
  const original = JSON.stringify({ provider: { openai: { name: 'OpenAI' } } }, null, 2)
  writeFileSync(`${cfg}.byte-bak-500`, original)
  // Byte's later overwrite.
  writeFileSync(cfg, JSON.stringify({ provider: { byte: {} } }))
  const backup = newestBackup(cfg)!
  // Simulate the restore step.
  writeFileSync(cfg, readFileSync(backup, 'utf8'))
  assert.equal(readFileSync(cfg, 'utf8'), original)
})
