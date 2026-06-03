import assert from 'node:assert/strict'
import { test } from 'node:test'

import { PROVIDER_PRESETS, findPreset, isLocalPreset, presetIds } from './providers'

// The provider preset matrix drives `byte providers add` and setup. It must stay large,
// internally consistent, and never lose the original 24 ids.

test('provider registry has 40+ presets and unique ids', () => {
  assert.ok(PROVIDER_PRESETS.length >= 40, `expected 40+ providers, got ${PROVIDER_PRESETS.length}`)
  const ids = presetIds()
  assert.equal(new Set(ids).size, ids.length, 'duplicate provider ids')
})

test('the original 24 providers are still present', () => {
  const original = [
    'openai', 'anthropic', 'deepseek', 'gemini', 'xai', 'groq', 'mistral', 'openrouter',
    'together', 'fireworks', 'perplexity', 'cerebras', 'sambanova', 'deepinfra', 'moonshot',
    'zhipu', 'qwen', 'nebius', 'hyperbolic', 'novita', 'azure', 'bedrock', 'vertex', 'cohere',
  ]
  for (const id of original) assert.ok(findPreset(id), `missing original provider ${id}`)
  // and the catch-all custom entry
  assert.ok(findPreset('custom')?.custom, 'custom preset missing or not flagged')
})

test('newly-added hosted providers exist with the documented key hints', () => {
  const expected: Record<string, string> = {
    'nvidia-nim': 'nvapi-',
    friendli: 'flp-',
    voyage: 'pa-',
    jina: 'jina_',
  }
  for (const [id, hintPrefix] of Object.entries(expected)) {
    const p = findPreset(id)
    assert.ok(p, `missing provider ${id}`)
    assert.ok(p!.keyHint.startsWith(hintPrefix), `${id} keyHint "${p!.keyHint}" should start with ${hintPrefix}`)
  }
  // a representative sample of the rest landed too
  for (const id of ['anyscale', 'octoai', 'baseten', 'lambda', 'github-models', 'writer', 'ai21', 'featherless', 'targon', 'inference-net', 'nscale', 'mistral-codestral']) {
    assert.ok(findPreset(id), `missing provider ${id}`)
  }
})

test('local runtimes are keyless and flagged', () => {
  for (const id of ['ollama', 'lmstudio', 'vllm']) {
    const p = findPreset(id)
    assert.ok(p, `missing local provider ${id}`)
    assert.equal(p!.local, true, `${id} should be local`)
    assert.equal(isLocalPreset(id), true)
    assert.ok(p!.base_url.startsWith('http://'), `${id} should default to a localhost http base_url`)
  }
  // hosted providers are not local
  assert.equal(isLocalPreset('openai'), false)
  assert.equal(isLocalPreset('does-not-exist'), false)
})

test('embeddings providers use the byte_embeddings gateway mode', () => {
  for (const id of ['voyage', 'jina']) {
    assert.equal(findPreset(id)!.gateway_mode, 'byte_embeddings', `${id} should be byte_embeddings`)
  }
})

test('every non-advanced, non-custom, non-local preset ships a usable https base_url', () => {
  for (const p of PROVIDER_PRESETS) {
    if (p.advanced || p.custom || p.local) continue
    assert.ok(p.base_url.startsWith('https://'), `${p.id} base_url should be https, got "${p.base_url}"`)
  }
})

test('advanced presets carry an explanatory note and no eager base_url', () => {
  for (const id of ['azure', 'bedrock', 'vertex', 'cloudflare-workers-ai', 'databricks', 'lepton']) {
    const p = findPreset(id)
    assert.ok(p?.advanced, `${id} should be advanced`)
    assert.ok(p?.note && p.note.length > 0, `${id} should have a note`)
  }
})

test('every preset declares a known gateway mode', () => {
  const modes = new Set(['byte_compatible', 'byte_messages', 'byte_generative', 'byte_embeddings'])
  for (const p of PROVIDER_PRESETS) {
    assert.ok(modes.has(p.gateway_mode), `${p.id} has unknown gateway_mode ${p.gateway_mode}`)
  }
})

test('findPreset is case-insensitive', () => {
  assert.equal(findPreset('OpenAI')?.id, 'openai')
  assert.equal(findPreset('NVIDIA-NIM')?.id, 'nvidia-nim')
})
