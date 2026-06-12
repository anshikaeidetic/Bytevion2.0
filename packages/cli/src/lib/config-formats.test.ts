import assert from 'node:assert/strict'
import { test } from 'node:test'

import { appendCodexToml, BYTE_TOML_LOSSY, BYTE_TOML_UNPATCHABLE, BYTE_YAML_LOSSY, parseConfig, patchCodexToml, stringifyConfig } from './config-formats'

// The Codex config.toml writer must NEVER clobber a user's file. These exercise the
// structure-preserving raw patcher (patchCodexToml) and the round-trip lossy guard in
// parseConfig('toml', ...) that makes the legacy whole-file writers fall back to manual.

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

// The same fixture through parseConfig: per the TOML spec a key after a [section] header
// belongs to that section (a blank line does NOT close a table), so `stray_root` parses under
// `tui` and re-emits to a semantically identical document - the guard (which now tolerates
// comment/blank-only cosmetic differences) accepts it. No data is lost: the key keeps its
// table membership and value. Codex's real WRITE path still uses the surgical patcher, which
// preserves the user's exact blank-line layout verbatim (asserted above).
test('codex/toml: a post-section key parses under its section and round-trips (no data loss)', () => {
  const raw = ['model = "o3"', '', '[tui]', 'theme = "dark"', '', 'stray_root = "kept"', ''].join('\n')
  const parsed = parseConfig('toml', raw)
  assert.equal(parsed.model, 'o3')
  assert.equal(parsed.tui.theme, 'dark')
  assert.equal(parsed.tui.stray_root, 'kept', 'the key keeps its (spec-correct) table membership + value')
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

test('codex append fallback: a parent table no longer blocks wiring - root keys land in the root region, byte table appends at EOF', () => {
  const raw = ['# user config', 'approval = "never"', '', '[model_providers]', '[model_providers.custom]', 'name = "mine"', ''].join('\n')
  const res = appendCodexToml(raw, INPUT)
  assert.notEqual(res, BYTE_TOML_UNPATCHABLE)
  const out = (res as { text: string }).text
  assert.ok(out.includes('# user config'))
  assert.ok(out.includes('name = "mine"'))
  const rootRegion = out.split('[')[0]
  assert.match(rootRegion, /model_provider = "byte"/)
  assert.match(rootRegion, /^model = /m)
  assert.equal(out.match(/\[model_providers\.byte\]/g)?.length, 1)
  assert.ok(out.indexOf('[model_providers.byte]') > out.indexOf('[model_providers.custom]'))
})

test('codex append fallback: replaces existing root keys instead of duplicating them', () => {
  const raw = ['model = "o3"', 'model_provider = "openai"', '', '[model_providers]', ''].join('\n')
  const res = appendCodexToml(raw, INPUT)
  const out = (res as { text: string }).text
  assert.equal(out.match(/^model = /gm)?.length, 1)
  assert.equal(out.match(/^model_provider = /gm)?.length, 1)
  assert.match(out, /model_provider = "byte"/)
})

test('codex append fallback: an existing byte table still refuses (duplicate would corrupt)', () => {
  const raw = ['[model_providers.byte]', 'name = "Byte"', ''].join('\n')
  assert.equal(appendCodexToml(raw, INPUT), BYTE_TOML_UNPATCHABLE)
})

test('codex: comments are preserved verbatim by the surgical writer', () => {
  const raw = ['# my codex config', 'model = "o3"', ''].join('\n')
  const out = patchedText(raw)
  assert.ok(out.includes('# my codex config'), 'comment preserved verbatim')
})

// BV-043: a TOML config that differs from the canonical re-emit ONLY by whole-line comments
// (and blank lines) is no longer refused - it parses so the tool can be wired/unwired. The
// structural content round-trips; comments are dropped on a whole-file rewrite but the prior
// `.byte-bak` snapshot preserves the original. Anything the parser truly can't model still trips.
test('toml: a config with only a whole-line comment now parses (wire/unwire no longer blocked)', () => {
  const raw = ['# my gptme config', '[env]', 'OPENAI_BASE_URL = "https://gw.example.test/v1"', ''].join('\n')
  const parsed = parseConfig('toml', raw)
  assert.equal(parsed.env.OPENAI_BASE_URL, 'https://gw.example.test/v1')
})

// An INLINE TOML comment still trips the lossy guard: this tiny subset would fold ` # note`
// into the string value, so we refuse rather than corrupt it (mirrors the YAML inline case).
test('toml: an inline comment still trips the lossy guard (refused, never mis-parsed)', () => {
  const raw = ['model = "o3" # note', ''].join('\n')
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

// ======================================================================================
// S: the YAML arm (Continue/Goose/aider/mods/aichat). Same lossy-guard contract as TOML:
// it round-trips the tiny block subset and REFUSES (never clobbers) anything richer.
// ======================================================================================

test('yaml: stringify → parse round-trips a nested map of scalars', () => {
  const obj = { model: 'byte-2-deepseek-chat', api_base: 'https://gw.example.test/v1', stream: true, max_tokens: 4096 }
  const text = stringifyConfig('yaml', obj)
  // A hyphenated alias and a url both stay readable plain scalars (a `://` is not a key/value
  // separator, so no quotes are needed); typed scalars keep their type.
  assert.match(text, /^model: byte-2-deepseek-chat$/m)
  assert.match(text, /^api_base: https:\/\/gw\.example\.test\/v1$/m)
  assert.match(text, /^stream: true$/m)
  assert.match(text, /^max_tokens: 4096$/m)
  // The exact value round-trip is the real contract.
  assert.deepEqual(parseConfig('yaml', text), obj)
})

test('yaml: stringify → parse round-trips a list of mappings (Continue-style models:)', () => {
  const obj = {
    models: [
      { provider: 'openai', apiBase: 'https://gw.example.test/v1', apiKey: 'byte_sk_live_x', model: 'byte-2-deepseek-chat' },
      { provider: 'openai', model: 'byte-3-gpt-4o' },
    ],
  }
  const text = stringifyConfig('yaml', obj)
  // Block list: items sit at the key's indent (standard YAML), first key on the `- ` line and
  // the rest aligned under it. The exact value round-trip is the contract that matters.
  assert.match(text, /^models:$/m)
  assert.match(text, /^- provider: openai$/m)
  assert.match(text, /^ {2}apiBase: https:\/\/gw\.example\.test\/v1$/m)
  assert.deepEqual(parseConfig('yaml', text), obj)
})

test('yaml: round-trips nested maps two levels deep', () => {
  const obj = { providers: { byte: { base_url: 'https://gw.example.test/v1', api_key: 'byte_sk_live_x' } }, default: 'byte' }
  const text = stringifyConfig('yaml', obj)
  assert.deepEqual(parseConfig('yaml', text), obj)
})

test('yaml: a value that truly needs quoting (a leading-colon mapping-like string) round-trips', () => {
  // A value that begins with a YAML indicator (`:`) or embeds a `key: value` separator must be
  // quoted to survive a re-parse; a plain url (`://`) does not. Both must round-trip exactly.
  const obj = { weird: ': starts with colon', joined: 'a: b', url: 'https://gw.example.test/v1' }
  const text = stringifyConfig('yaml', obj)
  assert.match(text, /^weird: ": starts with colon"$/m)
  assert.match(text, /^joined: "a: b"$/m)
  assert.match(text, /^url: https:\/\/gw\.example\.test\/v1$/m)
  assert.deepEqual(parseConfig('yaml', text), obj)
})

// BV-043: a whole-line comment (the common case for real continue/aider/mods/goose configs)
// no longer blocks wiring - the file parses, the structural content round-trips, and the tool
// can be wired/unwired. Comments are dropped only on a whole-file rewrite, with the original
// preserved in the `.byte-bak` integrate keeps.
test('yaml: a whole-line comment now parses (continue/aider/mods/goose can be wired)', () => {
  const raw = ['# my continue config', 'models:', '- provider: openai', '  model: o3', ''].join('\n')
  const parsed = parseConfig('yaml', raw)
  assert.equal(parsed.models[0].provider, 'openai')
  assert.equal(parsed.models[0].model, 'o3')
})

test('yaml: a comment between keys is tolerated and the structure round-trips', () => {
  const raw = ['model: o3', '# a note', 'stream: true', ''].join('\n')
  const parsed = parseConfig('yaml', raw)
  assert.deepEqual(parsed, { model: 'o3', stream: true })
})

// An INLINE comment (` #` after content) is still refused: this tiny subset would fold it into
// the scalar value, so we leave such files to the manual path rather than mis-parse them.
test('yaml: an inline comment is still refused (left to manual, never mis-parsed)', () => {
  const raw = ['model: o3  # default', ''].join('\n')
  assert.throws(() => parseConfig('yaml', raw), (e: Error) => e.message === BYTE_YAML_LOSSY)
})

test('yaml: a flow-style mapping is out of subset and trips the lossy guard', () => {
  const raw = ['model: { name: o3 }', ''].join('\n')
  assert.throws(() => parseConfig('yaml', raw), (e: Error) => e.message === BYTE_YAML_LOSSY)
})

test('yaml: an anchor/alias is out of subset and trips the lossy guard', () => {
  const raw = ['base: &b https://x/v1', 'alias: *b', ''].join('\n')
  assert.throws(() => parseConfig('yaml', raw), (e: Error) => e.message === BYTE_YAML_LOSSY)
})

test('yaml: an empty document parses to an empty object', () => {
  assert.deepEqual(parseConfig('yaml', ''), {})
  assert.deepEqual(parseConfig('yaml', '\n\n'), {})
})

test('yaml: a list of scalars round-trips', () => {
  const obj = { stop: ['END', 'STOP'], temperature: 0.2 }
  const text = stringifyConfig('yaml', obj)
  assert.deepEqual(parseConfig('yaml', text), obj)
})

test('yaml: the guard does NOT fire on a clean config our own writer emits (never-worse)', () => {
  const clean = stringifyConfig('yaml', { clients: [{ type: 'openai-compatible', api_base: 'https://gw.example.test/v1', api_key: 'byte_sk_live_x' }] })
  // No throw: a config our emitter produced parses back without the lossy guard tripping.
  const parsed = parseConfig('yaml', clean)
  assert.equal(parsed.clients[0].type, 'openai-compatible')
})

// =======================================================================================
// BV-062: tomlString must escape control characters (newline/tab/CR + C0/DEL). A newline in a
// value (e.g. a crafted --model) must NOT be written raw inside the quotes - otherwise the next
// line would re-parse as a spurious root assignment and corrupt the file.
// =======================================================================================

test('toml: a value containing a newline is escaped, not written raw (no structural injection)', () => {
  // A crafted alias with an embedded newline + an injected assignment.
  const cfg = { model: 'auto\nmodel_provider = "evil"', model_provider: 'byte' }
  const out = stringifyConfig('toml', cfg)
  // The newline is escaped to \n inside the quoted scalar; no bare newline appears in the value.
  assert.match(out, /model = "auto\\nmodel_provider = \\"evil\\""/)
  assert.ok(!/model = "auto\nmodel_provider/.test(out), 'no raw newline inside the quoted value')
  // It round-trips byte-stably (the lossy guard does not trip) and the value is intact - the
  // injected line did NOT become a second root key.
  const parsed = parseConfig('toml', out)
  assert.equal(parsed.model, 'auto\nmodel_provider = "evil"')
  assert.equal(parsed.model_provider, 'byte', 'the injected assignment did not corrupt the root')
})

test('toml: tab and carriage-return in a value are escaped and round-trip', () => {
  const cfg = { k: 'a\tb\rc' }
  const out = stringifyConfig('toml', cfg)
  assert.match(out, /k = "a\\tb\\rc"/)
  assert.equal(parseConfig('toml', out).k, 'a\tb\rc')
})

test('toml: a C0 control becomes a \\uXXXX escape and round-trips', () => {
  const cfg = { k: 'ab' }
  const out = stringifyConfig('toml', cfg)
  assert.match(out, /k = "a\\u0001b"/)
  assert.equal(parseConfig('toml', out).k, 'ab')
})

// =======================================================================================
// BV-007: the JSON branch tolerates JSONC (opencode/Zed allow comments + trailing commas).
// Comments and trailing commas outside strings are stripped; a `//` or comma INSIDE a string
// (e.g. a URL) is never touched.
// =======================================================================================

test('jsonc: // line comments and trailing commas are tolerated (opencode/Zed)', () => {
  const raw = [
    '{',
    '  // the byte provider',
    '  "provider": {',
    '    "byte": { "options": { "baseURL": "https://gw.example.test/v1" } }, // trailing comment',
    '  },',
    '  "model": "byte/auto",', // trailing comma before }
    '}',
  ].join('\n')
  const parsed = parseConfig('json', raw)
  assert.equal(parsed.model, 'byte/auto')
  assert.equal(parsed.provider.byte.options.baseURL, 'https://gw.example.test/v1')
})

test('jsonc: /* block comments */ are tolerated', () => {
  const raw = '{\n  /* header\n     block */\n  "a": 1,\n  "b": 2\n}'
  assert.deepEqual(parseConfig('json', raw), { a: 1, b: 2 })
})

test('jsonc: a // or comma INSIDE a string value is preserved (never mangled)', () => {
  const raw = '{ "url": "https://x/v1", "note": "a, b // c" }'
  const parsed = parseConfig('json', raw)
  assert.equal(parsed.url, 'https://x/v1', 'the // in the URL is part of the value')
  assert.equal(parsed.note, 'a, b // c', 'comma + // inside a string survive')
})

test('jsonc: a comma-then-bracket INSIDE a string is not mistaken for a trailing comma', () => {
  // `",}"` and `",]"` inside string values must survive the trailing-comma stripper intact.
  const parsed = parseConfig('json', '{ "a": "x,}", "b": "y,]" }')
  assert.equal(parsed.a, 'x,}')
  assert.equal(parsed.b, 'y,]')
})

test('jsonc: a clean JSON document still parses unchanged (never-worse fast path)', () => {
  assert.deepEqual(parseConfig('json', '{"a":1,"b":[1,2,3]}'), { a: 1, b: [1, 2, 3] })
  assert.deepEqual(parseConfig('json', ''), {})
  assert.deepEqual(parseConfig('json', '   '), {})
})

test('jsonc: a genuinely malformed document still throws (caller falls back to manual)', () => {
  assert.throws(() => parseConfig('json', '{ "a": }'))
})
