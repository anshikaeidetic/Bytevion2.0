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
  // claude-code writes env.ANTHROPIC_BASE_URL + env.ANTHROPIC_AUTH_TOKEN
  const cfg: any = { env: { ANTHROPIC_BASE_URL: 'https://b', ANTHROPIC_AUTH_TOKEN: 'k', EDITOR: 'vim' }, theme: 'dark' }
  const { changed, empty } = stripByteBlock(cfg, integ('claude-code'))
  assert.equal(changed, true)
  assert.equal(empty, false)
  assert.equal(cfg.env.ANTHROPIC_BASE_URL, undefined)
  assert.equal(cfg.env.ANTHROPIC_AUTH_TOKEN, undefined)
  assert.equal(cfg.env.EDITOR, 'vim', 'a user env var is preserved')
  assert.equal(cfg.theme, 'dark')
})

test('stripByteBlock reports empty when the byte env vars were the entire file', () => {
  const cfg: any = { env: { ANTHROPIC_BASE_URL: 'https://b', ANTHROPIC_AUTH_TOKEN: 'k' } }
  const { changed, empty } = stripByteBlock(cfg, integ('claude-code'))
  assert.equal(changed, true)
  // env emptied → pruned → {} → empty.
  assert.equal(cfg.env, undefined)
  assert.equal(empty, true)
})

test('stripByteBlock reports no change when there is no byte block to remove', () => {
  const cfg: any = { provider: { openai: { name: 'OpenAI' } }, model: 'gpt-4o' }
  const { changed } = stripByteBlock(cfg, integ('opencode'))
  assert.equal(changed, false)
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
