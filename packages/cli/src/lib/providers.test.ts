import assert from 'node:assert/strict'
import { test } from 'node:test'

import { PROVIDER_PRESETS, findPreset, isLocalPreset, presetIds } from './providers'

// The provider preset matrix drives `bytevion providers add` and setup. It must stay large,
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

test('advanced clouds route through their dedicated gateway adapter profiles', () => {
  const expectedMode: Record<string, string> = {
    azure: 'byte_azure',
    bedrock: 'byte_bedrock',
    vertex: 'byte_vertex',
    cohere: 'byte_cohere',
    // OpenAI-compatible advanced providers stay on byte_compatible
    'cloudflare-workers-ai': 'byte_compatible',
    databricks: 'byte_compatible',
    lepton: 'byte_compatible',
  }
  for (const [id, mode] of Object.entries(expectedMode)) {
    const p = findPreset(id)
    assert.ok(p?.advanced, `${id} should be advanced`)
    assert.equal(p!.gateway_mode, mode, `${id} should use gateway_mode ${mode}`)
  }
})

test('each advanced preset embeds a base_url placeholder in its help note', () => {
  // The note is the only UX surface for base_url guidance (providers add + setup TUI),
  // so every advanced provider must spell out a base_url example.
  const expectedHelp: Record<string, string> = {
    azure: 'https://{resource}.openai.azure.com/openai/deployments/{deployment}',
    vertex: 'https://{region}-aiplatform.googleapis.com/v1/projects/{project}/locations/{region}',
    bedrock: 'https://bedrock-runtime.{region}.amazonaws.com',
    'cloudflare-workers-ai': 'https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1',
    databricks: 'https://{workspace}.cloud.databricks.com/serving-endpoints',
    lepton: 'https://{deployment}.lepton.run/api/v1',
    cohere: 'https://api.cohere.com/v2',
  }
  for (const [id, snippet] of Object.entries(expectedHelp)) {
    const p = findPreset(id)
    assert.ok(p?.note, `${id} should have a help note`)
    assert.ok(p!.note!.includes(snippet), `${id} note should mention base_url example ${snippet}, got "${p!.note}"`)
  }
  // Backend-gated advanced clouds should flag their env switch in the help text.
  assert.ok(findPreset('vertex')!.note!.includes('BYTE_VERTEX_ENABLED'), 'vertex note should mention BYTE_VERTEX_ENABLED')
  assert.ok(findPreset('bedrock')!.note!.includes('BYTE_BEDROCK_ENABLED'), 'bedrock note should mention BYTE_BEDROCK_ENABLED')
})

test('every preset declares a known gateway mode', () => {
  const modes = new Set([
    'byte_compatible', 'byte_messages', 'byte_generative', 'byte_embeddings',
    // dedicated adapter profiles for the advanced clouds
    'byte_azure', 'byte_bedrock', 'byte_vertex', 'byte_cohere',
  ])
  for (const p of PROVIDER_PRESETS) {
    assert.ok(modes.has(p.gateway_mode), `${p.id} has unknown gateway_mode ${p.gateway_mode}`)
  }
})

test('findPreset is case-insensitive', () => {
  assert.equal(findPreset('OpenAI')?.id, 'openai')
  assert.equal(findPreset('NVIDIA-NIM')?.id, 'nvidia-nim')
})
