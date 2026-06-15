import assert from 'node:assert/strict'
import { test } from 'node:test'

import { parseConfig, stringifyConfig } from './config-formats'
import { findIntegration, listIntegrations, maskKey } from './integrations'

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
  // A user's own openai model must NOT be treated as Byte's (its title is not "Byte").
  const start = { theme: 'dark', models: [{ title: 'gpt-4', provider: 'openai', model: 'gpt-4' }] }
  let out = pear.apply(start)
  assert.equal(out.theme, 'dark')
  assert.ok(out.models.some((m: any) => m.title === 'gpt-4'), 'kept existing model')
  assert.ok(out.models.some((m: any) => m.title === 'Byte'), 'added byte model with a stable title')
  out = pear.apply(out)
  assert.equal(out.models.filter((m: any) => m.title === 'Byte').length, 1, 'idempotent: one byte entry')
})

// BV-045: re-wiring with a DIFFERENT --model must update the single Byte entry in place, not
// append a second stale entry carrying the old key/model (the dedupe identity is now the fixed
// title "Byte", not the model-bearing title).
test('continue/pearai re-wire with a new model updates in place (no 2nd stale entry)', () => {
  const pear = findIntegration('pearai')!.build({ ...CTX, modelAlias: 'auto' }).settingsFile!
  let cfg = pear.apply({})
  const pear2 = findIntegration('pearai')!.build({ ...CTX, modelAlias: 'deepseek' }).settingsFile!
  cfg = pear2.apply(cfg)
  const byteEntries = cfg.models.filter((m: any) => m.title === 'Byte')
  assert.equal(byteEntries.length, 1, 'still exactly one Byte entry after a model change')
  assert.equal(byteEntries[0].model, 'deepseek', 'the model was updated in place')

  const cont = findIntegration('continue')!.build({ ...CTX, modelAlias: 'auto' }).settingsFile!
  let ccfg = cont.apply({})
  const cont2 = findIntegration('continue')!.build({ ...CTX, modelAlias: 'deepseek' }).settingsFile!
  ccfg = cont2.apply(ccfg)
  const cByte = ccfg.models.filter((m: any) => m.name === 'Byte')
  assert.equal(cByte.length, 1, 'continue: one Byte entry after a model change')
  assert.equal(cByte[0].model, 'deepseek', 'continue: model updated in place')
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

test('build() snapshot for opencode writes the literal key into the 0600 config (zero-friction)', () => {
  const r = findIntegration('opencode')!.build(CTX)
  // No shell-export step: the key lands in the config file integrate writes at 0600.
  assert.deepEqual(r.env, [])
  const cfg = r.settingsFile!.apply({})
  assert.equal(cfg.$schema, 'https://opencode.ai/config.json')
  assert.equal(cfg.model, 'byte/auto')
  assert.equal(cfg.provider.byte.options.baseURL, 'https://admin.bytevion.com/v1')
  assert.equal(cfg.provider.byte.options.apiKey, 'byte_sk_live_TESTKEY')
})

test('opencode keeps the {env:...} form for dry/manual runs (placeholder key)', () => {
  const r = findIntegration('opencode')!.build({ ...CTX, byteKey: 'byte' })
  assert.deepEqual(r.env, [['BYTE_API_KEY', 'byte']])
  const cfg = r.settingsFile!.apply({})
  assert.equal(cfg.provider.byte.options.apiKey, '{env:BYTE_API_KEY}')
})

test('build() snapshot for claude-code wires the anthropic env + settings', () => {
  const r = findIntegration('claude-code')!.build(CTX)
  assert.deepEqual(r.env, [
    ['ANTHROPIC_BASE_URL', 'https://admin.bytevion.com'],
    ['ANTHROPIC_AUTH_TOKEN', 'byte_sk_live_TESTKEY'],
    ['ANTHROPIC_MODEL', 'auto'],
    ['ANTHROPIC_SMALL_FAST_MODEL', 'auto'],
  ])
  const cfg = r.settingsFile!.apply({ env: { KEEP: '1' } })
  assert.equal(cfg.env.KEEP, '1')
  assert.equal(cfg.env.ANTHROPIC_BASE_URL, 'https://admin.bytevion.com')
  assert.equal(cfg.env.ANTHROPIC_MODEL, 'auto')
  assert.equal(cfg.env.ANTHROPIC_SMALL_FAST_MODEL, 'auto')
})

test('findIntegration resolves by alias and is case-insensitive', () => {
  assert.equal(findIntegration('oc')?.key, 'opencode')
  assert.equal(findIntegration('Claude')?.key, 'claude-code')
  assert.equal(findIntegration('AVANTE.NVIM')?.key, 'avante-nvim')
  assert.equal(findIntegration('nope-not-real'), undefined)
})

// =======================================================================================
// BV-068: the Byte key must NOT appear in full in on-screen instructions / suggested command
// lines (scrollback, shell history, screen-share). It is masked on instructions; the full key
// stays only in the explicit env block (the [key, value] pairs) and --json.
// =======================================================================================

test('maskKey elides the middle of a real key but passes through placeholders/short values', () => {
  assert.equal(maskKey('byte_sk_live_TESTKEY'), 'byte_sk_...TKEY')
  assert.equal(maskKey('byte'), 'byte', 'the dry placeholder is readable')
  assert.equal(maskKey(''), '')
  assert.equal(maskKey('short'), 'short', 'too short to usefully mask')
})

test('GUI/manual-paste integrations show the FULL key so the integration is usable', () => {
  // `integrate` exists to hand the user a working config. GUI/config-field harnesses have no env
  // block to carry the key, so the instruction line MUST show the real key (the user pastes it into
  // an app field, not a shell). Masking it made the integration impossible (the Cline report).
  for (const key of ['cline', 'cursor', 'roo', 'windsurf', 'kilo', 'tabby', 'cody']) {
    const integ = findIntegration(key)
    if (!integ) continue
    const joined = integ.build(CTX).instructions.join('\n')
    assert.ok(joined.includes(CTX.byteKey), `${key}: instructions must show the full usable key`)
    assert.ok(!joined.includes(maskKey(CTX.byteKey)), `${key}: instructions must not show the masked key`)
  }
})

test('open-interpreter shows the full key in its command, and the env block carries it too', () => {
  const oi = findIntegration('open-interpreter')!.build(CTX)
  const joined = oi.instructions.join('\n')
  assert.ok(joined.includes(CTX.byteKey), 'the runnable command shows the full, usable key')
  assert.ok(oi.env.some(([, v]) => v === CTX.byteKey), 'the env block carries the full key')
})

test('the env block (and key-bearing config writers) keep the FULL key, never masked', () => {
  // claude-code env + opencode/aider/gptme writers must persist the real secret, not a mask.
  const cc = findIntegration('claude-code')!.build(CTX)
  assert.ok(cc.env.some(([k, v]) => k === 'ANTHROPIC_AUTH_TOKEN' && v === CTX.byteKey))
  const aiderCfg = findIntegration('aider')!.build(CTX).settingsFile!.apply({})
  assert.equal(aiderCfg['openai-api-key'], CTX.byteKey, 'aider config gets the real key')
  const gptmeCfg = findIntegration('gptme')!.build(CTX).settingsFile!.apply({})
  assert.equal(gptmeCfg.env.OPENAI_API_KEY, CTX.byteKey, 'gptme config gets the real key')
})
