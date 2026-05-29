// Preset matrix for the top native LLM providers. Each maps to a Byte gateway mode
// (byte_compatible = OpenAI /v1/chat/completions, byte_messages = Anthropic /v1/messages,
// byte_generative = Gemini). Base URLs verified against provider docs (2025–2026).
export interface ProviderPreset {
  id: string
  label: string
  base_url: string
  gateway_mode: string
  keyHint: string
  advanced?: boolean
  custom?: boolean
  note?: string
}

export const PROVIDER_PRESETS: ProviderPreset[] = [
  { id: 'openai', label: 'OpenAI', base_url: 'https://api.openai.com/v1', gateway_mode: 'byte_compatible', keyHint: 'sk-…' },
  { id: 'anthropic', label: 'Anthropic (Claude)', base_url: 'https://api.anthropic.com/v1', gateway_mode: 'byte_messages', keyHint: 'sk-ant-…' },
  { id: 'deepseek', label: 'DeepSeek', base_url: 'https://api.deepseek.com', gateway_mode: 'byte_compatible', keyHint: 'sk-…' },
  { id: 'gemini', label: 'Google Gemini', base_url: 'https://generativelanguage.googleapis.com/v1beta', gateway_mode: 'byte_generative', keyHint: 'AIza…' },
  { id: 'xai', label: 'xAI (Grok)', base_url: 'https://api.x.ai/v1', gateway_mode: 'byte_compatible', keyHint: 'xai-…' },
  { id: 'groq', label: 'Groq', base_url: 'https://api.groq.com/openai/v1', gateway_mode: 'byte_compatible', keyHint: 'gsk_…' },
  { id: 'mistral', label: 'Mistral', base_url: 'https://api.mistral.ai/v1', gateway_mode: 'byte_compatible', keyHint: '…' },
  { id: 'openrouter', label: 'OpenRouter', base_url: 'https://openrouter.ai/api/v1', gateway_mode: 'byte_compatible', keyHint: 'sk-or-…' },
  { id: 'together', label: 'Together AI', base_url: 'https://api.together.xyz/v1', gateway_mode: 'byte_compatible', keyHint: '…' },
  { id: 'fireworks', label: 'Fireworks AI', base_url: 'https://api.fireworks.ai/inference/v1', gateway_mode: 'byte_compatible', keyHint: 'fw_…' },
  { id: 'perplexity', label: 'Perplexity', base_url: 'https://api.perplexity.ai', gateway_mode: 'byte_compatible', keyHint: 'pplx-…' },
  { id: 'cerebras', label: 'Cerebras', base_url: 'https://api.cerebras.ai/v1', gateway_mode: 'byte_compatible', keyHint: '…' },
  { id: 'sambanova', label: 'SambaNova', base_url: 'https://api.sambanova.ai/v1', gateway_mode: 'byte_compatible', keyHint: '…' },
  { id: 'deepinfra', label: 'DeepInfra', base_url: 'https://api.deepinfra.com/v1/openai', gateway_mode: 'byte_compatible', keyHint: '…' },
  { id: 'moonshot', label: 'Moonshot (Kimi)', base_url: 'https://api.moonshot.ai/v1', gateway_mode: 'byte_compatible', keyHint: 'sk-…' },
  { id: 'zhipu', label: 'Zhipu (GLM)', base_url: 'https://open.bigmodel.cn/api/paas/v4', gateway_mode: 'byte_compatible', keyHint: '…' },
  { id: 'qwen', label: 'Alibaba Qwen (DashScope)', base_url: 'https://dashscope-intl.aliyuncs.com/compatible-mode/v1', gateway_mode: 'byte_compatible', keyHint: 'sk-…' },
  { id: 'nebius', label: 'Nebius AI Studio', base_url: 'https://api.studio.nebius.com/v1', gateway_mode: 'byte_compatible', keyHint: '…' },
  { id: 'hyperbolic', label: 'Hyperbolic', base_url: 'https://api.hyperbolic.xyz/v1', gateway_mode: 'byte_compatible', keyHint: '…' },
  { id: 'novita', label: 'Novita AI', base_url: 'https://api.novita.ai/openai', gateway_mode: 'byte_compatible', keyHint: '…' },
  // Advanced: not a simple base_url + bearer key; surfaced with a clear note, not one-click.
  { id: 'azure', label: 'Azure OpenAI', base_url: '', gateway_mode: 'byte_compatible', keyHint: 'your key', advanced: true, note: 'Provide your deployment URL; Azure uses an api-key header.' },
  { id: 'bedrock', label: 'AWS Bedrock', base_url: '', gateway_mode: 'byte_compatible', keyHint: 'AWS creds', advanced: true, note: 'Requires AWS SigV4 signing — not yet one-click.' },
  { id: 'vertex', label: 'Google Vertex AI', base_url: '', gateway_mode: 'byte_generative', keyHint: 'service account', advanced: true, note: 'Requires an OAuth2 service account — not yet one-click.' },
  { id: 'cohere', label: 'Cohere', base_url: 'https://api.cohere.com/v2', gateway_mode: 'byte_compatible', keyHint: '…', advanced: true, note: 'Cohere v2 API shape may need a bridge.' },
  { id: 'custom', label: 'Custom (OpenAI-compatible)', base_url: '', gateway_mode: 'byte_compatible', keyHint: '…', custom: true },
]

export function findPreset(id: string): ProviderPreset | undefined {
  return PROVIDER_PRESETS.find((p) => p.id === id.toLowerCase())
}

export function presetIds(): string[] {
  return PROVIDER_PRESETS.map((p) => p.id)
}
