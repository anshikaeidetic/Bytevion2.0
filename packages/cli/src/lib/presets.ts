// The optimization modes a Byte org can run in, in plain language. `value` matches the
// backend `default_mode`; order is the recommended order (maximum first).
export interface PresetCard {
  value: string
  label: string
  hint: string
  blurb: string
}

export const PRESET_CARDS: PresetCard[] = [
  {
    value: 'maximum',
    label: 'Maximum - everything on (recommended)',
    hint: 'best savings + quality',
    blurb: 'Every production-safe optimization runs on every request: full caching, compression, routing, and quality guards.',
  },
  {
    value: 'max_savings',
    label: 'Maximum savings',
    hint: 'cheapest',
    blurb: 'Leans hardest on caching, compression, and cheaper routing to cut spend the most.',
  },
  {
    value: 'balanced',
    label: 'Balanced',
    hint: 'savings + speed',
    blurb: 'A middle ground: strong savings without the deepest latency-adding passes.',
  },
  {
    value: 'lowest_latency',
    label: 'Lowest latency',
    hint: 'fastest',
    blurb: 'Skips the heavier passes so responses come back as fast as possible.',
  },
  {
    value: 'reliability_first',
    label: 'Reliability first',
    hint: 'most robust',
    blurb: 'Prioritizes verification, repair, and fallbacks over maximum savings.',
  },
  {
    value: 'manual',
    label: 'Custom',
    hint: 'every layer is yours to toggle with opt set',
    blurb: 'No preset lock: each layer stays exactly where you set it. Use `bytevion opt set <layer> on|off` to control individual optimizations.',
  },
]

export const PRESET_VALUES = PRESET_CARDS.map((c) => c.value)

// The presets that lock the individual layers (everything except the custom `manual` mode).
// While one of these is active, `opt set` toggles are overridden on every request by the
// preset, so the user must switch to `manual` first to control layers individually.
export const LOCKING_PRESET_VALUES = PRESET_VALUES.filter((v) => v !== 'manual')

export function presetCard(value: string): PresetCard | undefined {
  return PRESET_CARDS.find((c) => c.value === value)
}

// One-line, plain-language description per optimization layer, keyed by the layer `key`
// returned in the `opt show` payload. Shown next to each layer so the on/off dots are
// self-explanatory without `--json`.
export const OPTIMIZATION_DESCRIPTIONS: Record<string, string> = {
  verified_reuse: 'Skip the provider when Byte already has verified work for the same request.',
  context_distill: 'Reduce long noisy context once Byte can prove the request stayed intact.',
  rag_budget_controller: 'Rank retrieval chunks and keep only the evidence that fits the request budget.',
  tool_contract_gate: 'Send only the safe, auto-selected tool schemas the request actually needs.',
  output_bound: 'Shape generation length downward only when verification covers it.',
  repair_not_retry: 'Run one bounded repair before paying for a full retry.',
  savings_ledger: 'Sign every Direct-vs-Byte outcome, including no-opportunity and negative deltas.',
  gateway_slo_scheduler: 'Classify requests, track queue wait, and coalesce duplicate work.',
  batch_offline: 'Run queued batch jobs through the same Byte runtime and ledger.',
  runtime_evidence: 'Use provider and prefix evidence when the runtime reports it.',
  provider_payload_compiler: 'Send minimal, provider-specific request bodies.',
  session_memory: 'Carry stable workspace facts across chats without carrying secrets.',
  verifier_receipts_v2: 'Validate structure, grounding, and format before promoting reuse.',
  streaming_coalescing: 'Fan out duplicate streams from one leader request.',
  tool_result_cache: 'Reuse deterministic tool results within safe scope and TTL.',
  adaptive_calibration: 'Disable any action that repeatedly regresses for this workspace.',
  capability_route_planner: 'Track native model capability and observed local performance.',
  output_contract_compiler: 'Compile concise response contracts without clipping full artifacts.',
  reasoning_budget_gate: 'Calibrate reasoning budgets before counting any savings.',
  claim_level_cascade: 'Calibrate claim-level model selection before counting savings.',
  prediction_prepared_tokens: 'Calibrate provider prediction hints before counting savings.',
  provider_arbitrage: 'Route to the cheapest provider channel for the same model weights.',
  reasoning_intelligence: 'Classify prompt difficulty and allocate precise thinking budgets.',
  stream_interceptor: 'Terminate streams when the useful content is structurally complete.',
  prefix_immutability: 'Guarantee byte-identical prefixes to maximize provider cache hits.',
  token_economics: 'Convert expensive output tokens into cheaper input tokens.',
  voice_silence_gate: 'Trim silence before sending audio so you pay only for speech.',
  video_transcript_router: 'Answer transcript-answerable video questions without uploading frames.',
  media_cache: 'Serve repeated media questions from cache with zero provider cost on hits.',
  av_provider_arbitrage: 'Route audio and video to the cheapest provider that meets quality.',
}

// Concise description for a layer, looked up by its `key`.
export function optimizationDescription(key: string | undefined): string | undefined {
  if (!key) return undefined
  return OPTIMIZATION_DESCRIPTIONS[key]
}
