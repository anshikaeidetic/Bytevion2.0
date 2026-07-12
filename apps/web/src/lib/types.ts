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
  retention_days?: number;
  raw_content_retention?: boolean;
  base_currency?: string;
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
  pricing_status?: string;
  input_price_per_million?: number | null;
  output_price_per_million?: number | null;
  context_window?: number | null;
  updated_at?: string;
}

export interface ApiKeyRecord {
  id: string;
  name: string;
  key_prefix?: string;
  active: boolean;
  harness: string;
  model_alias: string;
  principal_id: string;
  team_id: string;
  cost_center_id: string;
  key_type: "person" | "service";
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
}

export interface RequestSummary {
  id: string;
  status: string;
  model?: string;
  surface?: string;
  client_integration?: string;
  client_key_name?: string;
  client_key_prefix?: string;
  client_harness?: string;
  client_model_alias?: string;
  client_scope?: JsonRecord;
  latency_ms?: number;
  ttft_ms?: number;
  provider_latency_ms?: number;
  byte_overhead_ms?: number;
  tokens_in?: number;
  tokens_out?: number;
  cost_usd?: number;
  raw_cost_usd?: number;
  byte_cost_usd?: number;
  savings_usd?: number;
  savings_pct?: number;
  cost_reduction_pct?: number;
  measurement_basis?: string;
  usage_source?: string;
  pricing_status?: string;
  quality_gate_state?: string;
  quality_result?: string;
  method_ids?: string[];
  method_family?: string;
  opportunity_state?: string;
  no_opportunity_reason?: string;
  attribution?: JsonRecord;
  endpoint_identity?: string;
  endpoint_identity_match?: boolean;
  provider_call_skipped?: boolean;
  cache_layer?: string;
  physical_input_tokens_removed?: number;
  cache_skipped_input_tokens?: number;
  cache_skipped_output_tokens?: number;
  provider_cached_input_tokens?: number;
  provider_cache_write_input_tokens?: number;
  provider_cached_discount_usd?: number;
  coalesced_requests?: number;
  batch_job_id?: string;
  created_at?: string;
}
export interface RequestListResponse {
  total: number;
  page: number;
  limit: number;
  requests: RequestSummary[];
}

export interface IntegrationDefinition {
  key: string;
  title: string;
  protocol: "chat" | "messages";
  file_name: string;
  content_type: string;
  instructions: string[];
  template: string;
}

export interface OptimizationMethod {
  method_id: string;
  label: string;
  eligible_requests: number;
  applied_requests: number;
  measured_savings_usd: number;
  physical_input_tokens_removed: number;
  cache_skipped_input_tokens: number;
  provider_cached_input_tokens: number;
  provider_cache_write_input_tokens: number;
  overhead_ms: number;
  state_nodes: number;
  delta_nodes: number;
  checkpoint_nodes: number;
  anchored_blocks: number;
  verified_reconstructions: number;
}

export interface OptimizationCertification {
  id: number;
  provider_family: string;
  model_revision: string;
  native_surface: string;
  modality: string;
  context_regime: string;
  method_id: string;
  activation_state: "observing" | "active" | "demoted";
  samples: number;
  cost_reduction_lcb_pct: number;
  ttft_delta_ucb_ms: number;
  p50_delta_ucb_ms: number;
  p95_delta_ucb_ms: number;
  quality_regressions: number;
  failure_reason: string;
}

export interface OptimizationsResponse {
  policy: {
    name: string;
    version: string;
    target_cost_reduction_lcb_pct: number;
    latency_contract: string;
    traffic_basis: string;
  };
  summary: {
    paired_samples: number;
    eligible_samples: number;
    eligibility_rate_pct: number;
    weighted_cost_reduction_pct: number;
    cost_reduction_lcb_pct: number;
    slo_passing: boolean;
    direct_cost_usd: number;
    byte_cost_usd: number;
    certification_cells: number;
    active_certification_cells: number;
    observing_certification_cells: number;
    demoted_certification_cells: number;
    quality_regressions: number;
    endpoint_identity_violations: number;
    usage_untrusted_samples: number;
  };
  latency: Record<string, number>;
  cache_lattice: {
    prefix_cells: number;
    observations: number;
    survival_rate_pct: number;
    content_retained: boolean;
  };
  methods: OptimizationMethod[];
  certifications: OptimizationCertification[];
  no_opportunity_reasons: { reason: string; count: number }[];
}

export interface PrincipalRecord {
  id: string;
  display_name: string;
  email: string;
  principal_type: "person" | "service";
  active: boolean;
}

export interface TeamRecord {
  id: string;
  name: string;
  manager_principal_id: string;
  active: boolean;
}

export interface CostCenterRecord {
  id: string;
  code: string;
  name: string;
  active: boolean;
}

export interface ConnectorRecord {
  id: string;
  provider: string;
  name: string;
  base_url: string;
  scopes: string[];
  config: JsonRecord;
  enabled: boolean;
  status: string;
  has_secret: boolean;
  last_sync_at?: string | null;
  last_error: string;
  created_at?: string | null;
}

export interface AnalyticsOverview {
  period: { start: string; end: string };
  spend: {
    byte_traffic_usd: number;
    direct_counterfactual_usd: number;
    external_usd: number;
    total_observed_usd: number;
    savings_usd: number;
  };
  slo: {
    weighted_cost_reduction_pct: number;
    cost_reduction_lcb_pct: number;
    target_lcb_pct: number;
    passing: boolean;
  };
  requests: {
    total: number;
    optimized: number;
    eligibility_rate_pct: number;
    quality_regressions: number;
    endpoint_mismatches: number;
  };
  source_freshness: {
    latest_external_event?: string | null;
    connected_sources: number;
  };
}

export interface SpendAnalytics {
  period: { start: string; end: string };
  total_usd: number;
  forecast_usd: number;
  trend_pct: number;
  by_vendor: { vendor: string; cost_usd: number }[];
  daily: { date: string; cost_usd: number }[];
  anomalies: { date: string; cost_usd: number; baseline_usd: number; severity: string }[];
  unconverted_rows: number;
  attribution: {
    request: number;
    user_hour: number;
    workspace_day: number;
    invoice_only: number;
    average_confidence: number;
  };
}

export interface BudgetRecord {
  id: string;
  name: string;
  scope_type: string;
  scope_id: string;
  period: string;
  amount: number;
  currency: string;
  warning_threshold_pct: number;
  critical_threshold_pct: number;
  active: boolean;
  spent: number;
  remaining: number;
  percent_used: number;
  state: string;
  period_start: string;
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
}

export interface VoiceSearchMatch {
  seq: number;
  start_ms: number;
  end_ms: number;
  text: string;
  score: number;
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
