import assert from 'node:assert/strict'
import { test } from 'node:test'

import { BYTE_TOML_LOSSY, BYTE_TOML_UNPATCHABLE, parseConfig, patchCodexToml, stringifyConfig } from './config-formats'

// The Codex config.toml writer must NEVER clobber a user's file. These exercise the
// structure-preserving raw patcher (patchCodexToml) and the round-trip lossy guard in
// parseConfig('toml', …) that makes the legacy whole-file writers fall back to manual.

const INPUT = { baseUrl: 'https://gw.example.test', alias: 'byte-2-deepseek-chat' }

function patchedText(raw: string): string {
  const res = patchCodexToml(raw, INPUT)
  assert.notEqual(res, BYTE_TOML_UNPATCHABLE, 'expected a patch, got the unpatchable sentinel')
  return (res as { text: string }).text
}

// ======================================================================================
// (1) a top-level key placed AFTER a [section]: the old parser would misfile it. The raw
//     patcher must preserve the whole file verbatim except its two surgical edits, so the
//     stray key (and the user's table) survive. User data is never lost.
// ======================================================================================
test('codex: a root key after a [section] is preserved verbatim by the surgical writer', () => {
  const raw = ['model = "o3"', '', '[tui]', 'theme = "dark"', '', 'stray_root = "kept"', ''].join('\n')
  const out = patchedText(raw)
  // Every original line is still present.
  assert.ok(out.includes('[tui]'), 'preserved the user section header')
  assert.ok(out.includes('theme = "dark"'), 'preserved a key inside the section')
  assert.ok(out.includes('stray_root = "kept"'), 'preserved the post-section root key (no data loss)')
  // The model root key (which appears before the first section) is replaced in place.
  assert.match(out, /^model = "byte-2-deepseek-chat"$/m)
  assert.ok(!out.includes('model = "o3"'), 'old model value replaced in place')
  // model_provider was absent before the first section, so it is inserted before [tui].
  assert.match(out, /^model_provider = "byte"$/m)
  assert.ok(out.indexOf('model_provider = "byte"') < out.indexOf('[tui]'), 'root key inserted before the first section')
  // The byte provider table is appended.
  assert.match(out, /\[model_providers\.byte\]/)
  assert.match(out, /base_url = "https:\/\/gw\.example\.test\/v1"/)
})

// The same fixture, routed through parseConfig as the legacy whole-file path would: the
// post-section root key makes a parse → re-stringify lossy, so the guard throws and the
// caller falls back to manual (the file is left untouched) rather than corrupting it.
test('codex/toml: a config with a post-section root key trips the BYTE_TOML_LOSSY guard', () => {
  const raw = ['model = "o3"', '', '[tui]', 'theme = "dark"', '', 'stray_root = "kept"', ''].join('\n')
  assert.throws(() => parseConfig('toml', raw), (e: Error) => e.message === BYTE_TOML_LOSSY)
})

// ======================================================================================
// (2) a config with an ARRAY value: left untouched, manual steps. parseConfig must refuse
//     (the emitter cannot represent the array), and the raw patcher still preserves it.
// ======================================================================================
test('codex/toml: a config with an array value trips the lossy/unsupported guard (legacy path falls back)', () => {
  const raw = ['model = "o3"', 'sandbox = ["read", "write"]', ''].join('\n')
  // The legacy whole-file path parses; an array makes it refuse rather than drop data.
  assert.throws(() => parseConfig('toml', raw))
})

test('codex: the surgical writer preserves an array value verbatim while still wiring byte', () => {
  const raw = ['model = "o3"', 'sandbox = ["read", "write"]', ''].join('\n')
  const out = patchedText(raw)
  assert.ok(out.includes('sandbox = ["read", "write"]'), 'array value preserved byte-for-byte')
  assert.match(out, /^model = "byte-2-deepseek-chat"$/m)
  assert.match(out, /^model_provider = "byte"$/m)
  assert.match(out, /\[model_providers\.byte\]/)
})

// ======================================================================================
// (3) a plain scalar + section config gets the [model_providers.byte] table injected and
//     model_provider/model set, with every other key intact.
// ======================================================================================
test('codex: a plain scalar+section config gets byte wired with all other keys intact', () => {
  const raw = ['approval_policy = "on-request"', '', '[tui]', 'theme = "dark"', ''].join('\n')
  const out = patchedText(raw)
  // Unrelated keys survive.
  assert.ok(out.includes('approval_policy = "on-request"'))
  assert.ok(out.includes('[tui]'))
  assert.ok(out.includes('theme = "dark"'))
  // Root keys inserted before the first section.
  assert.match(out, /^model_provider = "byte"$/m)
  assert.match(out, /^model = "byte-2-deepseek-chat"$/m)
  assert.ok(out.indexOf('model = "byte-2-deepseek-chat"') < out.indexOf('[tui]'))
  // The byte table is appended at the end with the full body.
  assert.match(out, /\[model_providers\.byte\]/)
  assert.match(out, /name = "Byte"/)
  assert.match(out, /base_url = "https:\/\/gw\.example\.test\/v1"/)
  assert.match(out, /wire_api = "chat"/)
  assert.match(out, /env_key = "BYTE_API_KEY"/)
  // The reported parsed view matches what the verifier reads back.
  const res = patchCodexToml(raw, INPUT) as { parsed: any }
  assert.equal(res.parsed.model_providers.byte.base_url, 'https://gw.example.test/v1')
  assert.equal(res.parsed.model_provider, 'byte')
  assert.equal(res.parsed.model, 'byte-2-deepseek-chat')
})

// --- additional structure-preserving guarantees ----------------------------------------

test('codex: an empty file becomes a minimal valid byte config', () => {
  const out = patchedText('')
  assert.match(out, /^model_provider = "byte"$/m)
  assert.match(out, /^model = "byte-2-deepseek-chat"$/m)
  assert.match(out, /\[model_providers\.byte\]/)
  // The result must itself round-trip cleanly (no lossy guard trip on our own output).
  const parsed = parseConfig('toml', out)
  assert.equal(parsed.model_provider, 'byte')
  assert.equal(parsed.model_providers.byte.env_key, 'BYTE_API_KEY')
})

test('codex: an existing [model_providers.byte] table has only its body replaced (header + neighbours kept)', () => {
  const raw = [
    'model = "byte-old"',
    'model_provider = "byte"',
    '',
    '[model_providers.byte]',
    'name = "Byte"',
    'base_url = "https://old.example/v1"',
    'wire_api = "chat"',
    'env_key = "BYTE_API_KEY"',
    '',
    '[tui]',
    'theme = "dark"',
    '',
  ].join('\n')
  const out = patchedText(raw)
  // The neighbouring table is untouched and only appears once.
  assert.equal(out.match(/\[tui\]/g)?.length, 1)
  assert.ok(out.includes('theme = "dark"'))
  // Exactly one byte table, now pointing at the new base_url.
  assert.equal(out.match(/\[model_providers\.byte\]/g)?.length, 1)
  assert.match(out, /base_url = "https:\/\/gw\.example\.test\/v1"/)
  assert.ok(!out.includes('https://old.example/v1'), 'old base_url replaced')
  assert.match(out, /^model = "byte-2-deepseek-chat"$/m)
})

test('codex: a [model_providers] parent table is ambiguous → unpatchable sentinel (never clobbered)', () => {
  const raw = ['[model_providers]', 'byte = { name = "x" }', ''].join('\n')
  assert.equal(patchCodexToml(raw, INPUT), BYTE_TOML_UNPATCHABLE)
})

test('codex: comments are preserved by the surgical writer (the lossy guard would refuse the legacy path)', () => {
  const raw = ['# my codex config', 'model = "o3"', ''].join('\n')
  const out = patchedText(raw)
  assert.ok(out.includes('# my codex config'), 'comment preserved verbatim')
  // The legacy whole-file path would drop the comment, so the guard flags it lossy.
  assert.throws(() => parseConfig('toml', raw), (e: Error) => e.message === BYTE_TOML_LOSSY)
})

// --- the lossy guard does NOT fire on clean configs our own writers emit (never-worse) --

test('toml round-trip guard accepts a clean scalar+table config (gptme-style) unchanged', () => {
  const clean = stringifyConfig('toml', { env: { OPENAI_BASE_URL: 'https://gw.example.test/v1', OPENAI_API_KEY: 'byte_sk_live_x' } })
  // No throw: a config our emitter produced parses back without the lossy guard tripping.
  const parsed = parseConfig('toml', clean)
  assert.equal(parsed.env.OPENAI_BASE_URL, 'https://gw.example.test/v1')
})

test('toml round-trip guard accepts a scalars-before-table file that already matches emit order', () => {
  const raw = ['model_provider = "byte"', 'model = "auto"', '', '[model_providers.byte]', 'name = "Byte"', ''].join('\n')
  const parsed = parseConfig('toml', raw)
  assert.equal(parsed.model, 'auto')
})
