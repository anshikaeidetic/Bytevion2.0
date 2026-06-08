import assert from 'node:assert/strict'
import { test } from 'node:test'

import { parseConfig, stringifyConfig } from './config-formats'
import { findIntegration, listIntegrations } from './integrations'

const CTX = { baseUrl: 'https://admin.bytevion.com', byteKey: 'byte_sk_live_TESTKEY', modelAlias: 'auto' }

test('integration registry has 50+ entries with unique keys', () => {
  const all = listIntegrations()
  assert.ok(all.length >= 50, `expected 50+ integrations, got ${all.length}`)
  const keys = all.map((i) => i.key)
  assert.equal(new Set(keys).size, keys.length, 'duplicate integration keys')
})

test('keys and aliases never collide across the registry', () => {
  const seen = new Map<string, string>()
  for (const i of listIntegrations()) {
    for (const name of [i.key, ...i.aliases]) {
      assert.ok(!seen.has(name), `name "${name}" used by both ${i.key} and ${seen.get(name)}`)
      seen.set(name, i.key)
    }
  }
})

test('the original 22 integrations are still present', () => {
  const original = [
    'claude-code', 'codex', 'opencode', 'cursor', 'cline', 'aider', 'continue', 'roo',
    'windsurf', 'zed', 'goose', 'kilo', 'open-interpreter', 'tabby', 'cody', 'copilot',
    'copilot-cli', 'qwen-code', 'kimi-cli', 'gemini-cli', 'openai', 'anthropic',
  ]
  for (const key of original) assert.ok(findIntegration(key), `missing original integration ${key}`)
})

test('a representative sample of new integrations is wired', () => {
  for (const key of ['plandex', 'gptme', 'shell-gpt', 'llm', 'mods', 'fabric', 'pearai', 'librechat', 'litellm-proxy', 'avante-nvim', 'codecompanion-nvim', 'aichat']) {
    assert.ok(findIntegration(key), `missing new integration ${key}`)
  }
})

test('every build() returns a well-formed result for both compat modes', () => {
  for (const i of listIntegrations()) {
    const r = i.build(CTX)
    assert.ok(Array.isArray(r.env), `${i.key}: env must be an array`)
    for (const pair of r.env) {
      assert.equal(pair.length, 2, `${i.key}: env entries must be [key, value]`)
      assert.equal(typeof pair[0], 'string')
      assert.equal(typeof pair[1], 'string')
    }
    assert.ok(Array.isArray(r.instructions) && r.instructions.length > 0, `${i.key}: instructions required`)
    assert.ok(i.compat === 'openai' || i.compat === 'anthropic', `${i.key}: bad compat`)
  }
})

test('every settingsFile writer round-trips and only uses supported formats', () => {
  let writers = 0
  for (const i of listIntegrations()) {
    const file = i.build(CTX).settingsFile
    if (!file) continue
    writers++
    const fmt = file.format ?? 'json'
    assert.ok(fmt === 'json' || fmt === 'toml' || fmt === 'yaml', `${i.key}: writer format ${fmt} is not supported by config-formats`)
    const serialized = stringifyConfig(fmt, file.apply({}))
    const reparsed = parseConfig(fmt, serialized)
    assert.equal(typeof reparsed, 'object', `${i.key}: writer output did not reparse`)
  }
  assert.ok(writers >= 5, `expected several config writers, got ${writers}`)
})

test('config writers deep-merge and never clobber unrelated keys', () => {
  // opencode preserves $schema and sibling providers, adds byte
  const oc = findIntegration('opencode')!.build(CTX).settingsFile!
  const ocOut = oc.apply({ $schema: 'mine', provider: { other: { x: 1 } }, model: 'keep/me' })
  assert.equal(ocOut.$schema, 'mine')
  assert.equal(ocOut.provider.other.x, 1)
  assert.ok(ocOut.provider.byte, 'byte provider added')

  // codex preserves an unrelated table and existing providers
  const cx = findIntegration('codex')!.build(CTX).settingsFile!
  const cxOut = cx.apply({ tui: { theme: 'dark' }, model_providers: { openai: { name: 'OpenAI' } } })
  assert.equal(cxOut.tui.theme, 'dark')
  assert.equal(cxOut.model_providers.openai.name, 'OpenAI')
  assert.ok(cxOut.model_providers.byte, 'byte provider added to codex')

  // gptme preserves existing [env] keys + other tables
  const gp = findIntegration('gptme')!.build(CTX).settingsFile!
  const gpOut = gp.apply({ prompt: { system: 'hi' }, env: { EXISTING: 'keep' } })
  assert.equal(gpOut.prompt.system, 'hi')
  assert.equal(gpOut.env.EXISTING, 'keep')
  assert.equal(gpOut.env.OPENAI_BASE_URL, `${CTX.baseUrl}/v1`)
})

test('pearai writer is idempotent and preserves existing models', () => {
  const pear = findIntegration('pearai')!.build(CTX).settingsFile!
  const start = { theme: 'dark', models: [{ title: 'gpt-4', provider: 'openai', model: 'gpt-4' }] }
  let out = pear.apply(start)
  assert.equal(out.theme, 'dark')
  assert.ok(out.models.some((m: any) => m.title === 'gpt-4'), 'kept existing model')
  assert.ok(out.models.some((m: any) => m.title === 'byte/auto'), 'added byte model')
  out = pear.apply(out)
  assert.equal(out.models.filter((m: any) => m.title === 'byte/auto').length, 1, 'idempotent: one byte entry')
})

test('contract fields verifyPath + endpointFrom resolve the wired endpoint', () => {
  for (const key of ['codex', 'opencode', 'zed', 'claude-code', 'gptme']) {
    const i = findIntegration(key)!
    assert.ok(Array.isArray(i.verifyPath) && i.verifyPath.length > 0, `${key}: verifyPath required`)
    assert.equal(typeof i.endpointFrom, 'function', `${key}: endpointFrom required`)
    const built = i.build(CTX).settingsFile!
    const cfg = built.apply({})
    // endpointFrom should read back a Byte endpoint string from the applied config
    const ep = i.endpointFrom!(cfg)
    assert.ok(typeof ep === 'string' && ep.includes('bytevion.com'), `${key}: endpointFrom did not resolve the Byte endpoint (got ${ep})`)
    // verifyPath should point at a set value in the config
    let node: any = cfg
    for (const seg of i.verifyPath!) node = node?.[seg]
    assert.ok(node !== undefined && node !== null, `${key}: verifyPath ${i.verifyPath!.join('.')} not set`)
  }
})

test('build() snapshot for opencode is stable', () => {
  const r = findIntegration('opencode')!.build(CTX)
  assert.deepEqual(r.env, [['BYTE_API_KEY', 'byte_sk_live_TESTKEY']])
  const cfg = r.settingsFile!.apply({})
  assert.equal(cfg.$schema, 'https://opencode.ai/config.json')
  assert.equal(cfg.model, 'byte/auto')
  assert.equal(cfg.provider.byte.options.baseURL, 'https://admin.bytevion.com/v1')
  assert.equal(cfg.provider.byte.options.apiKey, '{env:BYTE_API_KEY}')
})

test('build() snapshot for claude-code wires the anthropic env + settings', () => {
  const r = findIntegration('claude-code')!.build(CTX)
  assert.deepEqual(r.env, [
    ['ANTHROPIC_BASE_URL', 'https://admin.bytevion.com'],
    ['ANTHROPIC_AUTH_TOKEN', 'byte_sk_live_TESTKEY'],
  ])
  const cfg = r.settingsFile!.apply({ env: { KEEP: '1' } })
  assert.equal(cfg.env.KEEP, '1')
  assert.equal(cfg.env.ANTHROPIC_BASE_URL, 'https://admin.bytevion.com')
})

test('findIntegration resolves by alias and is case-insensitive', () => {
  assert.equal(findIntegration('oc')?.key, 'opencode')
  assert.equal(findIntegration('Claude')?.key, 'claude-code')
  assert.equal(findIntegration('AVANTE.NVIM')?.key, 'avante-nvim')
  assert.equal(findIntegration('nope-not-real'), undefined)
})
