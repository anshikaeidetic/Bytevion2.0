import type { ByteApi } from './api'

// Preset matrix for the top native LLM providers. Each maps to a Byte gateway mode
// (byte_compatible = OpenAI /v1/chat/completions, byte_messages = Anthropic /v1/messages,
// byte_generative = Gemini, byte_embeddings = OpenAI-style /v1/embeddings). The advanced
// clouds get dedicated adapter profiles on the gateway: byte_azure (Azure OpenAI),
// byte_bedrock (AWS Bedrock), byte_vertex (Google Vertex AI), byte_cohere (Cohere v2).
// Base URLs verified against provider docs (2025-2026).
export interface ProviderPreset {
  id: string
  label: string
  base_url: string
  gateway_mode: string
  keyHint: string
  advanced?: boolean
  custom?: boolean
  local?: boolean
  note?: string
  // Optional capability tags + a coarse pricing hint, used to seed model capabilities
  // and the cost view when a provider is connected. Purely additive metadata.
  caps?: string[]
  pricingHint?: string
}

export const PROVIDER_PRESETS: ProviderPreset[] = [
  // --- existing 24 (unchanged) ---
  { id: 'openai', label: 'OpenAI', base_url: 'https://api.openai.com/v1', gateway_mode: 'byte_compatible', keyHint: 'sk-…', caps: ['chat', 'tools', 'vision', 'embeddings'], pricingHint: 'standard' },
  { id: 'anthropic', label: 'Anthropic (Claude)', base_url: 'https://api.anthropic.com/v1', gateway_mode: 'byte_messages', keyHint: 'sk-ant-…', caps: ['chat', 'tools', 'vision'], pricingHint: 'standard' },
  { id: 'deepseek', label: 'DeepSeek', base_url: 'https://api.deepseek.com', gateway_mode: 'byte_compatible', keyHint: 'sk-…', caps: ['chat', 'tools'], pricingHint: 'low' },
  { id: 'gemini', label: 'Google Gemini', base_url: 'https://generativelanguage.googleapis.com/v1beta', gateway_mode: 'byte_generative', keyHint: 'AIza…', caps: ['chat', 'tools', 'vision'], pricingHint: 'standard' },
  { id: 'xai', label: 'xAI (Grok)', base_url: 'https://api.x.ai/v1', gateway_mode: 'byte_compatible', keyHint: 'xai-…', caps: ['chat', 'tools', 'vision'], pricingHint: 'standard' },
  { id: 'groq', label: 'Groq', base_url: 'https://api.groq.com/openai/v1', gateway_mode: 'byte_compatible', keyHint: 'gsk_…', caps: ['chat', 'tools'], pricingHint: 'low' },
  { id: 'mistral', label: 'Mistral', base_url: 'https://api.mistral.ai/v1', gateway_mode: 'byte_compatible', keyHint: '…', caps: ['chat', 'tools', 'embeddings'], pricingHint: 'low' },
  { id: 'openrouter', label: 'OpenRouter', base_url: 'https://openrouter.ai/api/v1', gateway_mode: 'byte_compatible', keyHint: 'sk-or-…', caps: ['chat', 'tools', 'vision'], pricingHint: 'varies' },
  { id: 'together', label: 'Together AI', base_url: 'https://api.together.xyz/v1', gateway_mode: 'byte_compatible', keyHint: '…', caps: ['chat', 'tools', 'embeddings'], pricingHint: 'low' },
  { id: 'fireworks', label: 'Fireworks AI', base_url: 'https://api.fireworks.ai/inference/v1', gateway_mode: 'byte_compatible', keyHint: 'fw_…', caps: ['chat', 'tools', 'embeddings'], pricingHint: 'low' },
  { id: 'perplexity', label: 'Perplexity', base_url: 'https://api.perplexity.ai', gateway_mode: 'byte_compatible', keyHint: 'pplx-…', caps: ['chat', 'search'], pricingHint: 'standard' },
  { id: 'cerebras', label: 'Cerebras', base_url: 'https://api.cerebras.ai/v1', gateway_mode: 'byte_compatible', keyHint: '…', caps: ['chat', 'tools'], pricingHint: 'low' },
  { id: 'sambanova', label: 'SambaNova', base_url: 'https://api.sambanova.ai/v1', gateway_mode: 'byte_compatible', keyHint: '…', caps: ['chat', 'tools'], pricingHint: 'low' },
  { id: 'deepinfra', label: 'DeepInfra', base_url: 'https://api.deepinfra.com/v1/openai', gateway_mode: 'byte_compatible', keyHint: '…', caps: ['chat', 'tools', 'embeddings'], pricingHint: 'low' },
  { id: 'moonshot', label: 'Moonshot (Kimi)', base_url: 'https://api.moonshot.ai/v1', gateway_mode: 'byte_compatible', keyHint: 'sk-…', caps: ['chat', 'tools'], pricingHint: 'low' },
  { id: 'zhipu', label: 'Zhipu (GLM)', base_url: 'https://open.bigmodel.cn/api/paas/v4', gateway_mode: 'byte_compatible', keyHint: '…', caps: ['chat', 'tools'], pricingHint: 'low' },
  { id: 'qwen', label: 'Alibaba Qwen (DashScope)', base_url: 'https://dashscope-intl.aliyuncs.com/compatible-mode/v1', gateway_mode: 'byte_compatible', keyHint: 'sk-…', caps: ['chat', 'tools'], pricingHint: 'low' },
  { id: 'nebius', label: 'Nebius AI Studio', base_url: 'https://api.studio.nebius.com/v1', gateway_mode: 'byte_compatible', keyHint: '…', caps: ['chat', 'tools', 'embeddings'], pricingHint: 'low' },
  { id: 'hyperbolic', label: 'Hyperbolic', base_url: 'https://api.hyperbolic.xyz/v1', gateway_mode: 'byte_compatible', keyHint: '…', caps: ['chat', 'tools'], pricingHint: 'low' },
  { id: 'novita', label: 'Novita AI', base_url: 'https://api.novita.ai/openai', gateway_mode: 'byte_compatible', keyHint: '…', caps: ['chat', 'tools'], pricingHint: 'low' },

  // --- new OpenAI-compatible hosted providers ---
  { id: 'anyscale', label: 'Anyscale Endpoints', base_url: 'https://api.endpoints.anyscale.com/v1', gateway_mode: 'byte_compatible', keyHint: 'esecret_…', caps: ['chat', 'tools'], pricingHint: 'low' },
  { id: 'octoai', label: 'OctoAI', base_url: 'https://text.octoai.run/v1', gateway_mode: 'byte_compatible', keyHint: '…', caps: ['chat', 'tools'], pricingHint: 'low' },
  { id: 'baseten', label: 'Baseten', base_url: 'https://inference.baseten.co/v1', gateway_mode: 'byte_compatible', keyHint: '…', caps: ['chat', 'tools'], pricingHint: 'low' },
  { id: 'lambda', label: 'Lambda Inference', base_url: 'https://api.lambda.ai/v1', gateway_mode: 'byte_compatible', keyHint: 'secret_…', caps: ['chat', 'tools'], pricingHint: 'low' },
  { id: 'nvidia-nim', label: 'NVIDIA NIM', base_url: 'https://integrate.api.nvidia.com/v1', gateway_mode: 'byte_compatible', keyHint: 'nvapi-…', caps: ['chat', 'tools', 'vision'], pricingHint: 'standard' },
  { id: 'github-models', label: 'GitHub Models', base_url: 'https://models.github.ai/inference', gateway_mode: 'byte_compatible', keyHint: 'github_pat_…', caps: ['chat', 'tools'], pricingHint: 'free-tier' },
  { id: 'writer', label: 'Writer (Palmyra)', base_url: 'https://api.writer.com/v1', gateway_mode: 'byte_compatible', keyHint: '…', caps: ['chat', 'tools'], pricingHint: 'standard' },
  { id: 'ai21', label: 'AI21 (Jamba)', base_url: 'https://api.ai21.com/studio/v1', gateway_mode: 'byte_compatible', keyHint: '…', caps: ['chat', 'tools'], pricingHint: 'standard' },
  { id: 'friendli', label: 'FriendliAI', base_url: 'https://api.friendli.ai/serverless/v1', gateway_mode: 'byte_compatible', keyHint: 'flp-…', caps: ['chat', 'tools'], pricingHint: 'low' },
  { id: 'featherless', label: 'Featherless AI', base_url: 'https://api.featherless.ai/v1', gateway_mode: 'byte_compatible', keyHint: 'rc_…', caps: ['chat', 'tools'], pricingHint: 'flat' },
  { id: 'targon', label: 'Targon', base_url: 'https://api.targon.com/v1', gateway_mode: 'byte_compatible', keyHint: 'sn4_…', caps: ['chat', 'tools'], pricingHint: 'low' },
  { id: 'inference-net', label: 'Inference.net', base_url: 'https://api.inference.net/v1', gateway_mode: 'byte_compatible', keyHint: 'inference-…', caps: ['chat', 'tools'], pricingHint: 'low' },
  { id: 'nscale', label: 'nscale', base_url: 'https://inference.api.nscale.com/v1', gateway_mode: 'byte_compatible', keyHint: '…', caps: ['chat', 'tools'], pricingHint: 'low' },
  { id: 'mistral-codestral', label: 'Mistral Codestral', base_url: 'https://codestral.mistral.ai/v1', gateway_mode: 'byte_compatible', keyHint: '…', caps: ['chat', 'fim', 'code'], pricingHint: 'low' },

  // --- local runtimes (no key required) ---
  { id: 'ollama', label: 'Ollama (local)', base_url: 'http://localhost:11434/v1', gateway_mode: 'byte_compatible', keyHint: 'no key', local: true, caps: ['chat', 'tools'], pricingHint: 'free', note: 'Local runtime, no API key needed. Defaults to http://localhost:11434/v1.' },
  { id: 'lmstudio', label: 'LM Studio (local)', base_url: 'http://localhost:1234/v1', gateway_mode: 'byte_compatible', keyHint: 'no key', local: true, caps: ['chat', 'tools'], pricingHint: 'free', note: 'Local runtime, no API key needed. Start the LM Studio server (default port 1234).' },
  { id: 'vllm', label: 'vLLM (local/self-hosted)', base_url: 'http://localhost:8000/v1', gateway_mode: 'byte_compatible', keyHint: 'no key', local: true, caps: ['chat', 'tools'], pricingHint: 'free', note: 'Self-hosted OpenAI-compatible server, no key by default. Point base_url at your vLLM host.' },

  // --- embeddings-only providers (byte_embeddings gateway mode) ---
  { id: 'voyage', label: 'Voyage AI (embeddings)', base_url: 'https://api.voyageai.com/v1', gateway_mode: 'byte_embeddings', keyHint: 'pa-…', caps: ['embeddings', 'rerank'], pricingHint: 'low' },
  { id: 'jina', label: 'Jina AI (embeddings)', base_url: 'https://api.jina.ai/v1', gateway_mode: 'byte_embeddings', keyHint: 'jina_…', caps: ['embeddings', 'rerank'], pricingHint: 'low' },

  // --- advanced: dedicated gateway adapter profiles; surfaced with a clear note + base_url
  // placeholder, not one-click. Azure/Bedrock/Vertex/Cohere route through byte_azure/
  // byte_bedrock/byte_vertex/byte_cohere; the rest stay OpenAI-compatible (byte_compatible). ---
  { id: 'azure', label: 'Azure OpenAI', base_url: '', gateway_mode: 'byte_azure', keyHint: 'your key', advanced: true, caps: ['chat', 'tools', 'vision', 'embeddings'], pricingHint: 'standard', note: 'Azure uses an api-key header. Set base_url to https://{resource}.openai.azure.com/openai/deployments/{deployment}.' },
  { id: 'bedrock', label: 'AWS Bedrock', base_url: '', gateway_mode: 'byte_bedrock', keyHint: 'AWS creds', advanced: true, caps: ['chat', 'tools'], pricingHint: 'standard', note: 'Region-based; set base_url to the region or https://bedrock-runtime.{region}.amazonaws.com (backend-gated by BYTE_BEDROCK_ENABLED).' },
  { id: 'vertex', label: 'Google Vertex AI', base_url: '', gateway_mode: 'byte_vertex', keyHint: 'service account', advanced: true, caps: ['chat', 'tools', 'vision'], pricingHint: 'standard', note: 'Set base_url to https://{region}-aiplatform.googleapis.com/v1/projects/{project}/locations/{region} (backend-gated by BYTE_VERTEX_ENABLED).' },
  { id: 'cohere', label: 'Cohere', base_url: 'https://api.cohere.com/v2', gateway_mode: 'byte_cohere', keyHint: '…', advanced: true, caps: ['chat', 'embeddings', 'rerank'], pricingHint: 'standard', note: 'Cohere v2 API; default base_url is https://api.cohere.com/v2.' },
  { id: 'cloudflare-workers-ai', label: 'Cloudflare Workers AI', base_url: '', gateway_mode: 'byte_compatible', keyHint: 'cf token', advanced: true, caps: ['chat', 'tools'], pricingHint: 'low', note: 'OpenAI-compatible. Set base_url to https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1.' },
  { id: 'databricks', label: 'Databricks (Foundation Models)', base_url: '', gateway_mode: 'byte_compatible', keyHint: 'dapi…', advanced: true, caps: ['chat', 'tools', 'embeddings'], pricingHint: 'standard', note: 'OpenAI-compatible. Set base_url to your workspace endpoint https://{workspace}.cloud.databricks.com/serving-endpoints.' },
  { id: 'lepton', label: 'Lepton AI', base_url: '', gateway_mode: 'byte_compatible', keyHint: '…', advanced: true, caps: ['chat', 'tools'], pricingHint: 'low', note: 'OpenAI-compatible. Set base_url to your deployment URL, e.g. https://{deployment}.lepton.run/api/v1.' },

  // --- catch-all custom OpenAI-compatible endpoint ---
  { id: 'custom', label: 'Custom (OpenAI-compatible)', base_url: '', gateway_mode: 'byte_compatible', keyHint: '…', custom: true },
]

export function findPreset(id: string): ProviderPreset | undefined {
  return PROVIDER_PRESETS.find((p) => p.id === id.toLowerCase())
}

export function presetIds(): string[] {
  return PROVIDER_PRESETS.map((p) => p.id)
}

// True when a provider needs no upstream API key (local runtimes). Lets `providers add`
// skip the key prompt/requirement for ollama/lmstudio/vllm without special-casing ids.
export function isLocalPreset(id: string): boolean {
  return Boolean(findPreset(id)?.local)
}

// ---------------------------------------------------------------------------------------
// Model modality classification for the default-model picker.
//
// The "default model" a tool is wired to must be a CHAT/completion model. Imported model
// lists also include image/realtime/video/search/embedding endpoints that would silently
// fail (or do the wrong thing) if wired as a coding-tool default. classifyModel tags those
// so the picker can deprioritize/flag them; it never HIDES a model (never-worse: an
// unrecognized model is treated as chat-capable and stays selectable, untagged).
// ---------------------------------------------------------------------------------------
export type ModelModality = 'chat' | 'image' | 'realtime' | 'video' | 'search' | 'embedding'

// Non-chat modalities, in the order we test for them. Keyword lists are matched against an
// explicit modality/kind/type field first, then against the model id/alias as a fallback.
const NON_CHAT_MODALITIES: Array<{ modality: Exclude<ModelModality, 'chat'>; keywords: string[] }> = [
  { modality: 'embedding', keywords: ['embedding', 'embed', 'rerank', 'reranker'] },
  { modality: 'image', keywords: ['image', 'vision-gen', 'dall-e', 'dalle', 'imagen', 'stable-diffusion', 'flux', 'gpt-image'] },
  { modality: 'realtime', keywords: ['realtime', 'audio', 'transcribe', 'whisper', 'tts', 'speech', 'voice'] },
  { modality: 'video', keywords: ['video', 'sora', 'veo', 'runway'] },
  { modality: 'search', keywords: ['search', 'retrieval', 'web-search'] },
]

// Resolve a model's modality. An explicit field wins; otherwise a keyword scan of the
// id/alias decides. Defaults to 'chat' when there is no signal.
export function classifyModel(m: any): ModelModality {
  const declared = String(m?.modality ?? m?.kind ?? m?.type ?? m?.model_type ?? m?.category ?? '').toLowerCase()
  const haystacks = [declared, String(m?.model_id ?? '').toLowerCase(), String(m?.byte_alias ?? '').toLowerCase()]
  // An explicitly declared chat model is chat regardless of a misleading name.
  if (declared === 'chat' || declared === 'text' || declared === 'completion' || declared === 'language') return 'chat'
  for (const { modality, keywords } of NON_CHAT_MODALITIES) {
    if (keywords.some((kw) => haystacks.some((h) => h.includes(kw)))) return modality
  }
  return 'chat'
}

export function isChatModel(m: any): boolean {
  return classifyModel(m) === 'chat'
}

export interface ModelPickOption {
  value: string
  label: string
  hint: string
  chat: boolean
}

// Build select options for the default-model picker: chat models first, then non-chat
// models tagged with their modality so a user is never silently steered onto a model that
// cannot serve completions. Stable within each group (preserves import order).
//
// BYTE-1: the LABEL is the human-readable upstream model id (e.g. `gpt-4o-mini`) so the list
// reads like the provider's own catalog instead of opaque byte aliases. The selectable VALUE
// stays the byte_alias (what the gateway routes on), and the hint carries the alias plus a
// non-chat tag, so nothing the picker returns changes, only what the user reads.
export function modelPickOptions(models: any[]): ModelPickOption[] {
  const decorate = (m: any): ModelPickOption => {
    const modality = classifyModel(m)
    const chat = modality === 'chat'
    const alias = m.byte_alias
    const label = m.model_id ?? alias
    // Hint shows the alias the value resolves to; non-chat models also flag their modality so
    // the user understands why a familiar-looking name is deprioritized.
    const hint = chat ? alias : `${alias} · ${modality}, not a chat model`
    return { value: alias, label, hint, chat }
  }
  const decorated = models.map(decorate)
  return [...decorated.filter((o) => o.chat), ...decorated.filter((o) => !o.chat)]
}

// ---------------------------------------------------------------------------------------
// ONE provider-connect flow. Every path that connects an upstream provider (`providers add`,
// the setup wizard port, setup's interactive clack flow, setup's non-interactive flow) sends
// the SAME canonical body through connectProviderRequest and reads the response through
// interpretProviderAddResponse, so the request contract and the response parsing can never
// drift between entry points again.
// ---------------------------------------------------------------------------------------

export interface ProviderConnectRequest {
  // '' is the deliberate keyless form (local runtimes): the backend stores a keyless
  // connection rather than rejecting a missing field.
  apiKey: string
  gatewayMode: string
  baseUrl?: string
  // Connection label; only sent when non-empty.
  label?: string
  // Import the model list on connect. Defaults to true (every setup path wants the models).
  autoFetch?: boolean
}

// What a connect response means, extracted once. Shapes accepted (old and new servers):
//   models    top-level `models`, falling back to `fetch_result.models`
//   connId    top-level `id`, falling back to `connection.id`
//   imported  `fetch_result.imported`, falling back to top-level `imported`, else 0
//   failed    `fetch_result.status === 'error'` OR a truthy `fetch_error` / `fetch_result.last_error`
//   errorMessage  `fetch_result.last_error` || `fetch_error`, only when failed; callers supply
//                 their own context-appropriate fallback line when neither field carries text
export interface ProviderConnectOutcome {
  models: any[]
  connId?: number
  imported: number
  failed: boolean
  errorMessage?: string
}

export function interpretProviderAddResponse(res: any): ProviderConnectOutcome {
  const fetchResult = res?.fetch_result ?? {}
  const models: any[] = res?.models ?? fetchResult.models ?? []
  const connId = res?.id ?? res?.connection?.id
  const imported = fetchResult.imported ?? res?.imported ?? 0
  const failed = fetchResult.status === 'error' || Boolean(res?.fetch_error) || Boolean(fetchResult.last_error)
  const errorMessage = failed ? String(fetchResult.last_error || res?.fetch_error || '') || undefined : undefined
  return { models, connId, imported, failed, errorMessage }
}

// POST the canonical connect body. upsert is ALWAYS true: re-running any connect path updates
// the matching connection in place, never a duplicate. An optional Idempotency-Key makes the
// write retry-safe (the server dedupes replays). Returns the raw response so callers that
// surface it verbatim (`providers add --json`) keep their contract; parse it with
// interpretProviderAddResponse.
export function connectProviderRequest(api: ByteApi, req: ProviderConnectRequest, idempotencyKey?: string): Promise<any> {
  const body: Record<string, unknown> = {
    api_key: req.apiKey,
    gateway_mode: req.gatewayMode,
    base_url: req.baseUrl,
    auto_fetch: req.autoFetch ?? true,
    upsert: true,
  }
  if (req.label) body.label = req.label
  return api.providersAdd(body, idempotencyKey)
}
