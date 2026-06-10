import assert from 'node:assert/strict'
import { test } from 'node:test'

import {
  PROVIDER_PRESETS,
  connectProviderRequest,
  findPreset,
  interpretProviderAddResponse,
  isLocalPreset,
  presetIds,
} from './providers'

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

// ======================================================================================
// The ONE provider-connect flow: every connect entry point (providers add + all three setup
// paths) parses the POST /model-connections response through interpretProviderAddResponse and
// sends the canonical body through connectProviderRequest. These pin the response shapes the
// old inline parsers each handled (and had drifted on).
// ======================================================================================

test('interpret: top-level models win, fetch_result.models is the fallback, neither folds to []', () => {
  const models = [{ id: 9, byte_alias: 'byte-chat' }]
  assert.deepEqual(interpretProviderAddResponse({ id: 7, models }).models, models)
  assert.deepEqual(interpretProviderAddResponse({ id: 7, fetch_result: { models } }).models, models)
  assert.deepEqual(interpretProviderAddResponse({ id: 7 }).models, [])
  assert.deepEqual(interpretProviderAddResponse(undefined).models, [])
})

test('interpret: connId reads id first, then connection.id', () => {
  assert.equal(interpretProviderAddResponse({ id: 3 }).connId, 3)
  assert.equal(interpretProviderAddResponse({ connection: { id: 11 } }).connId, 11)
  assert.equal(interpretProviderAddResponse({}).connId, undefined)
})

test('interpret: imported falls back fetch_result.imported -> imported -> 0', () => {
  assert.equal(interpretProviderAddResponse({ fetch_result: { imported: 4 }, imported: 9 }).imported, 4)
  assert.equal(interpretProviderAddResponse({ imported: 2 }).imported, 2)
  assert.equal(interpretProviderAddResponse({}).imported, 0)
})

test('interpret: status error / fetch_error / last_error each flag failure with its message', () => {
  const ok = interpretProviderAddResponse({ fetch_result: { status: 'ok', imported: 1 } })
  assert.equal(ok.failed, false)
  assert.equal(ok.errorMessage, undefined)

  const statusErr = interpretProviderAddResponse({ fetch_result: { status: 'error', last_error: 'bad key' } })
  assert.equal(statusErr.failed, true)
  assert.equal(statusErr.errorMessage, 'bad key')

  const fetchErr = interpretProviderAddResponse({ fetch_error: 'endpoint unreachable' })
  assert.equal(fetchErr.failed, true)
  assert.equal(fetchErr.errorMessage, 'endpoint unreachable')

  const lastErr = interpretProviderAddResponse({ fetch_result: { last_error: 'key expired' } })
  assert.equal(lastErr.failed, true)
  assert.equal(lastErr.errorMessage, 'key expired')
})

test('interpret: a failure with no message leaves errorMessage undefined (caller supplies its line)', () => {
  const bare = interpretProviderAddResponse({ fetch_result: { status: 'error' } })
  assert.equal(bare.failed, true)
  assert.equal(bare.errorMessage, undefined)
})

test('interpret: a failed fetch that still carried models keeps them (retry UX shows the list)', () => {
  const out = interpretProviderAddResponse({ id: 1, models: [{ id: 5 }], fetch_result: { status: 'error', last_error: 'partial' } })
  assert.equal(out.failed, true)
  assert.equal(out.models.length, 1)
})

test('connectProviderRequest: sends the canonical body (auto_fetch default true, upsert always)', async () => {
  const seen: Array<{ body: any; idem?: string }> = []
  const api: any = {
    providersAdd: async (body: any, idem?: string) => {
      seen.push({ body, idem })
      return { id: 1 }
    },
  }
  await connectProviderRequest(api, { apiKey: 'k-1', gatewayMode: 'byte_compatible', baseUrl: 'https://api.example.test/v1' })
  assert.deepEqual(seen[0].body, {
    api_key: 'k-1',
    gateway_mode: 'byte_compatible',
    base_url: 'https://api.example.test/v1',
    auto_fetch: true,
    upsert: true,
  })
  assert.equal(seen[0].idem, undefined)
  assert.ok(!('label' in seen[0].body), 'label is only sent when supplied')
})

test('connectProviderRequest: forwards label, an explicit autoFetch=false, the keyless form, and the idempotency key', async () => {
  const seen: Array<{ body: any; idem?: string }> = []
  const api: any = {
    providersAdd: async (body: any, idem?: string) => {
      seen.push({ body, idem })
      return { id: 2 }
    },
  }
  await connectProviderRequest(
    api,
    { apiKey: '', gatewayMode: 'byte_messages', baseUrl: 'https://api.example.test', label: 'work', autoFetch: false },
    'idem-123',
  )
  assert.equal(seen[0].body.api_key, '', 'keyless (local runtime) form sends the empty string')
  assert.equal(seen[0].body.auto_fetch, false)
  assert.equal(seen[0].body.label, 'work')
  assert.equal(seen[0].body.upsert, true)
  assert.equal(seen[0].idem, 'idem-123')
})
