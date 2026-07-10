export type JsonRecord = Record<string, unknown>;
export type ChatRole = "system" | "user" | "assistant";

export interface User {
  id: string;
  email: string;
  role: string;
  org_id?: number;
}

export interface Organization {
  id: string | number;
  name: string;
  slug: string;
  plan: string;
  token_limit?: number;
}

export interface AuthResponse {
  access_token: string;
  refresh_token?: string;
  token_type: string;
  user: User;
  org: Organization;
}

export interface AttachmentRecord {
  id: string;
  filename: string;
  mime_type: string;
  file_kind: string;
  size_bytes: number;
  status: string;
  error_code: string;
  token_estimate: number;
  section_count: number;
  created_at?: string | null;
}

// The four-ledger revenue block (Wave 3+). Every field is optional so an older server that
// does not yet emit `revenue` never breaks the dashboard; readers default each to 0.
export interface RevenueBlock {
  pass_through_usd?: number;
  platform_usd?: number;
  platform_fee_usd?: number;
  bcu_usd?: number;
  bcu_fee_usd?: number;
  premium_usd?: number;
  value_share_usd?: number;
  customer_bill_usd?: number;
  gross_billings_usd?: number;
  net_revenue_usd?: number;
  byte_supplier_cost_usd?: number;
  byte_supplier_cost_micro_usd?: number;
  [key: string]: unknown;
}

export interface DashboardSummary {
  total_requests: number;
  cache_hit_rate: number;
  avg_latency_ms: number;
  total_savings_usd: number;
  total_cost_usd: number;
  total_tokens_in: number;
  total_tokens_out: number;
  pricing_counts?: Record<string, number>;
  error_rate: number;
  // Pricing & unit-economics additions (read with a 0/empty default for backward compat).
  revenue?: RevenueBlock;
  effective_price_per_mtok?: number;
  verified_savings_requests?: number;
  sampled_savings_requests?: number;
  estimated_savings_requests?: number;
  harness_requests?: number;
  harness_optimized_requests?: number;
  harness_optimization_rate_pct?: number;
  harness_wins?: number;
  harness_errors?: number;
}

export interface MetricsSummary extends DashboardSummary {
  p50_latency_ms?: number;
  p95_latency_ms?: number;
  p99_latency_ms?: number;
}

export interface UsageBucket {
  timestamp: string;
  requests: number;
  served_from_cache: number;
  tokens_in: number;
  tokens_out: number;
  tokens_saved: number;
  cost_raw_usd: number;
  cost_byte_usd: number;
  savings_usd: number;
  would_have_paid_usd: number;
  provider_cached_discount_usd: number;
  avg_latency_ms: number;
  cache_hit_rate: number;
  customer_bill_usd: number;
}

export interface UsageTimeseries {
  granularity: string;
  series: UsageBucket[];
}

export interface HealthResponse {
  status: string;
  database?: string;
  gateway?: string;
  engine?: string | Record<string, unknown>;
  kv_cache?: string | Record<string, unknown>;
  signup_disabled?: boolean;
  [key: string]: unknown;
}

export interface RuntimeResponse {
  logo?: string | null;
  icon?: string | null;
  engine?: string[];
  sandbox?: string[];
  modules?: string[];
  [key: string]: unknown;
}

export interface ModelConnection {
  id: string;
  label: string;
  gateway_mode: string;
  gateway_label?: string;
  status: string;
  models_fetched?: number;
  last_fetch_at?: string | null;
  secret_last4?: string | null;
  last_error?: string | null;
  created_at?: string;
}

export interface ProviderModel {
  id: string;
  connection_id?: string;
  model_id: string;
  byte_alias?: string | null;
  display_label: string;
  enabled: boolean;
  compare_enabled: boolean;
  pricing_status?: string;
  input_price_per_million?: number | null;
  output_price_per_million?: number | null;
  context_window?: number | null;
  auto_pair_role?: string | null;
  auto_pair_ready?: boolean;
  updated_at?: string;
}

export interface ApiKeyRecord {
  id: string;
  name: string;
  key_prefix?: string;
  active: boolean;
  preset?: string | null;
  last_used_at?: string | null;
  expires_at?: string | null;
  created_at?: string;
}

export interface ApiKeyCreateResponse {
  key: string;
  record: ApiKeyRecord;
}

export interface ChatSession {
  id: string;
  title: string;
  mode: "chat" | "compare" | "code";
  created_at?: string;
  updated_at?: string;
}

export interface ChatMessage {
  id: string;
  role: ChatRole;
  content: string;
  panel?: "byte" | "direct";
  model_used?: string | null;
  latency_ms?: number | null;
  tokens_in?: number | null;
  tokens_out?: number | null;
  cost_usd?: number | null;
  cache_hit?: boolean | null;
  request_id?: number | null;
  byte_metrics?: JsonRecord | null;
  created_at?: string;
  // Attached files captured at send time so the user can see which files the
  // assistant's answer was grounded on.
  attachments?: AttachmentRecord[];
}

export interface CompareTurnMessage {
  role: ChatRole;
  content: string;
}

// Compare-mode stream payload. `messages` stays the byte-flavored transcript that every
// server understands; servers with per-lane transcript support read `direct_messages` /
// `byte_messages` so each lane replays its OWN prior answers instead of one shared history.
export interface CompareStreamRequest {
  model: string;
  messages: CompareTurnMessage[];
  direct_messages?: CompareTurnMessage[];
  byte_messages?: CompareTurnMessage[];
  attachment_ids?: string[];
  optimization_overrides?: { preset?: string };
}

export interface RequestSummary {
  id: string;
  status: string;
  model?: string;
  surface?: string;
  client_integration?: string;
  client_key_name?: string;
  client_key_prefix?: string;
  client_key_preset?: string;
  optimization_preset?: string;
  client_scope?: JsonRecord;
  cache_hit?: boolean;
  latency_ms?: number;
  tokens_in?: number;
  tokens_out?: number;
  cost_usd?: number;
  triad_state?: string;
  triad_mode?: string;
  triad_win?: boolean;
  triad_reason?: string;
  accuracy_state?: string;
  cost_state?: string;
  latency_state?: string;
  actual_cost_delta_usd?: number;
  actual_latency_delta_ms?: number;
  actual_tokens_saved?: number;
  signed_cost_delta_usd?: number;
  signed_latency_delta_ms?: number;
  method_ids?: string[];
  method_family?: string;
  opportunity_state?: string;
  attribution?: JsonRecord;
  cost_reduction_pct?: number;
  latency_reduction_pct?: number;
  quality_gate_state?: string;
  single_model_savings_usd?: number;
  same_model_savings_usd?: number;
  multi_model_savings_usd?: number;
  discard_reason?: string;
  tool_contract_status?: string;
  tools_before?: number;
  tools_after?: number;
  schema_tokens_avoided?: number;
  rag_budget_status?: string;
  retrieval_chunks_before?: number;
  retrieval_chunks_after?: number;
  retrieval_tokens_before?: number;
  retrieval_tokens_after?: number;
  retrieval_tokens_saved?: number;
  repair_status?: string;
  repair_attempts?: number;
  repair_cost_usd?: number;
  slo_class?: string;
  queue_wait_ms?: number;
  coalesced_requests?: number;
  batch_job_id?: string;
  savings_ledger_state?: string;
  no_opportunity_reason?: string;
  action_router_state?: string;
  activated_actions?: string[];
  skipped_actions?: JsonRecord[];
  shared_preflight_ms?: number;
  routed_action_overhead_ms?: number;
  fast_thought_state?: string;
  long_context_policy?: string;
  activated_cost_delta?: JsonRecord;
  single_model_governor_status?: string;
  model_capability_profile?: JsonRecord;
  cacheable_prefix_tokens?: number;
  reasoning_budget_state?: string;
  evidence_sketch_status?: string;
  evidence_sketch_coverage?: number;
  deterministic_prework_status?: string;
  output_governor_status?: string;
  early_close_status?: string;
  cancelled_output_tokens?: number;
  provider_payload_compiler_status?: string;
  payload_bytes_before?: number;
  payload_bytes_after?: number;
  payload_bytes_avoided?: number;
  payload_tokens_avoided?: number;
  session_memory_status?: string;
  session_memory_tokens_saved?: number;
  memory_facts_used?: number;
  tool_result_cache_status?: string;
  tool_result_cache_hit?: boolean;
  tool_result_tokens_saved?: number;
  stream_coalesced_subscribers?: number;
  capability_route_reason?: string;
  capability_score?: number;
  calibration_policy_version?: number;
  output_contract_tokens_saved?: number;
  verifier_receipt_status?: string;
  verifier_receipt_count?: number;
  quality_fallback_state?: string;
  quality_fallback_reason?: string;
  decision_trace?: JsonRecord;
  ttft_ms?: number;
  total_latency_ms?: number;
  created_at?: string;
}

export interface RequestListResponse {
  total: number;
  page: number;
  limit: number;
  requests: RequestSummary[];
}

export interface OptimizationLayer {
  key: string;
  title: string;
  plain_label?: string;
  help?: string;
  enabled: boolean;
  status: string;
  reason?: string | null;
  activation_condition?: string | null;
  last_evidence?: JsonRecord | null;
  last_used_at?: string | null;
  measured?: JsonRecord;
  setup?: JsonRecord;
  // "platform" marks an env-managed instrument: the gateway controls it, PATCH rejects its
  // key, so the UI shows a badge instead of an org toggle.
  managed_by?: string;
}

export interface OptimizationsResponse {
  settings: JsonRecord;
  auto_pair?: JsonRecord;
  summary?: JsonRecord;
  cache_policy?: JsonRecord;
  layers: OptimizationLayer[];
  groups?: { key: string; title: string; layers: OptimizationLayer[] }[];
  preset_mode_gates?: JsonRecord[];
  byte_methods?: JsonRecord;
}

export interface BatchJob {
  id: string;
  status: string;
  model: string;
  surface?: string;
  messages?: JsonRecord[];
  metadata?: JsonRecord;
  result_content?: string;
  metrics?: JsonRecord;
  error_code?: string;
  request_id?: string | number | null;
  created_at?: string;
  updated_at?: string;
  completed_at?: string | null;
}

export interface LiveStats {
  rps: number;
  cache_hit_rate: number;
  avg_latency_ms: number;
  tokens_per_sec: number;
  active_requests: number;
}

export interface MediaBaselineDelta {
  provider: string;
  alias: string;
  cost_usd: number | null;
  latency_ms: number | null;
  signed_cost_delta: number | null;
  signed_latency_delta: number | null;
  accuracy_score: number | null;
}

export interface MediaProbeRecord {
  id: string;
  request_id: number | null;
  modality: string;
  qclass: string;
  provider_chosen: string;
  byte_cost_usd: number;
  byte_latency_ms: number;
  single_model: MediaBaselineDelta;
  multi_model: MediaBaselineDelta;
  dominance_status: "win" | "partial_win" | "tie" | "loss" | "neutral";
  accuracy_method: string;
  judge_model: string;
  created_at?: string | null;
}

export interface MediaProbeSummaryRow {
  id: string;
  modality: string;
  qclass: string;
  provider_chosen: string;
  dominance_status: "win" | "partial_win" | "tie" | "loss" | "neutral";
  single_model_signed_cost_delta: number | null;
  single_model_signed_latency_delta: number | null;
  multi_model_signed_cost_delta: number | null;
  multi_model_signed_latency_delta: number | null;
  created_at?: string | null;
}

export interface MediaDominanceSummary {
  total_probes: number;
  single_model_win_rate: number | null;
  multi_model_win_rate: number | null;
  both_sides_win_rate: number | null;
  recent: MediaProbeSummaryRow[];
}

export interface MediaPresetDescriptor {
  slug: string;
  label: string;
  blurb: string;
}

export interface MediaOptimizationsResponse {
  voice_silence_gate_enabled: boolean;
  voice_segment_reuse_enabled: boolean;
  voice_embed_rag_enabled: boolean;
  voice_rescore_enabled: boolean;
  voice_confidence_gate_enabled: boolean;
  video_scene_segmenter_enabled: boolean;
  video_chapter_index_enabled: boolean;
  video_keyframe_gate_enabled: boolean;
  video_transcript_router_enabled: boolean;
  video_token_compactor_enabled: boolean;
  av_provider_arbitrage_enabled: boolean;
  av_dominance_probe_enabled: boolean;
  media_pipeline_override: "unset" | "on" | "off";
  presets: MediaPresetDescriptor[];
}

export interface VoiceTranscriptSummary {
  id: string;
  attachment_id: string;
  transcript_version: number;
  language: string;
  duration_ms: number;
  spoken_ms: number;
  model_tier: string;
  model_ref: string;
  confidence_mean: number;
  confidence_min: number;
  hallucination_score: number;
  segment_count: number;
  token_estimate: number;
  text: string;
  superseded_by: string | null;
  created_at?: string | null;
}

export interface VoiceSegment {
  seq: number;
  start_ms: number;
  end_ms: number;
  speaker_label: string;
  text: string;
  confidence: number;
  needs_rescore: boolean;
}

export interface VoiceSearchMatch {
  seq: number;
  start_ms: number;
  end_ms: number;
  text: string;
  score: number;
}

export interface VoiceRouteDecision {
  id: number;
  request_id: number | null;
  attachment_id: string;
  tier_chosen: number;
  tier_escalated_from: number;
  escalation_reason: string;
  provider_chosen: string;
  provider_latency_ms: number;
  byte_overhead_ms: number;
  direct_cost_estimate_usd: number;
  byte_cost_usd: number;
  cost_delta_usd: number;
  latency_delta_ms: number;
  wer_delta: number;
  dominance_status: string;
  created_at?: string | null;
}

export interface VideoChapter {
  id: number;
  ordinal: number;
  start_ms: number;
  end_ms: number;
  title: string;
  summary: string;
}

export interface VideoScene {
  id: number;
  ordinal: number;
  start_ms: number;
  end_ms: number;
  mean_motion: number;
  peak_motion: number;
  keyframe_count: number;
}

export interface VideoKeyframe {
  id: number;
  scene_id: number;
  frame_index: number;
  timestamp_ms: number;
  bytes_uri: string;
  phash: string;
  ocr_text: string;
  blur_score: number;
  width: number;
  height: number;
}

export interface VideoRouteDecision {
  id: number;
  request_id: number | null;
  chosen_tier: number;
  chosen_provider: string;
  question_class: string;
  transcript_confidence: number;
  ocr_density: number;
  motion_density: number;
  frames_uploaded: number;
  tokens_avoided: number;
  decision_reason: string;
  created_at?: string | null;
}

export interface ImagePreflight {
  id: number;
  attachment_id: string;
  width: number;
  height: number;
  format: string;
  size_bytes_original: number;
  size_bytes_normalized: number;
  phash_8x8: string;
  dhash_8x8: string;
  classification: string;
  classification_confidence: number;
  edge_density: number;
  color_entropy: number;
  aspect_ratio: number;
  dominant_color_hex: string;
  ocr_density: number;
  ocr_lines: number;
  ocr_text_length: number;
  preview_uri: string;
  created_at?: string | null;
}

export interface ImageOcr {
  attachment_id: string;
  text: string;
  density: number;
  lines: number;
  character_count: number;
}

export interface ImageRouteDecision {
  id: number;
  request_id: number | null;
  chosen_tier: number;
  chosen_provider: string;
  chosen_alias: string;
  question_class: string;
  image_class: string;
  ocr_density: number;
  used_ocr_only_path: boolean;
  bytes_uploaded: number;
  bytes_avoided: number;
  cost_delta_usd: number;
  latency_delta_ms: number;
  dominance_status: string;
  decision_reason: string;
  created_at?: string | null;
}

export interface ImageQuestionResponse {
  attachment_id: string;
  tier: number;
  answer: string;
  provider_alias: string;
  provider_label?: string;
  model_ref?: string;
  question_class: string;
  image_class: string;
  bytes_uploaded: number;
  bytes_avoided: number;
  provider_latency_ms?: number;
  used_ocr_only_path: boolean;
  reason: string;
}
