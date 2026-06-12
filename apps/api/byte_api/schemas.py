from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, PrivateAttr, field_validator, model_validator


class EndpointCreate(BaseModel):
    label: str = Field(min_length=2, max_length=160)
    endpoint_url: str = Field(min_length=8)
    secret_key: str = Field(min_length=1)
    adapter_profile: str = "byte_adapter"


class EndpointOut(BaseModel):
    id: int
    label: str
    adapter_profile: str
    status: str
    secret_last4: str
    created_at: str


class AliasCreate(BaseModel):
    endpoint_id: int
    alias: str = Field(min_length=1, max_length=120)
    model_ref: str = Field(min_length=1)
    input_price_per_million: float = 0.0
    output_price_per_million: float = 0.0


class AliasOut(BaseModel):
    id: int
    endpoint_id: int
    alias: str
    enabled: bool
    input_price_per_million: float
    output_price_per_million: float
    created_at: str


class EngineProfileCreate(BaseModel):
    slug: str = Field(default="byte-provider-fallback", pattern=r"^[a-z0-9][a-z0-9_-]{0,79}$")
    label: str = Field(default="Byte Provider Fallback", min_length=1, max_length=160)
    backend: str = Field(default="byte_provider", pattern=r"^(byte_provider|byte_structured|custom)$")
    enabled: bool = True
    alias: str = Field(default="byte-provider-fallback", max_length=120)
    adapter_profile: str = Field(default="byte_compatible", max_length=80)
    provider_base_url: str = Field(default="", max_length=160)
    model_ref: str = Field(default="", max_length=4096)
    secret_key: str = Field(default="", max_length=4096)
    rank: int = Field(default=100, ge=1, le=10000)
    reason_policy: str = Field(default="retryable_native_error", max_length=80)
    preview_token_cap: int = Field(default=8192, ge=1, le=262144)
    concurrency_cap: int = Field(default=64, ge=1, le=4096)
    streaming_enabled: bool = True
    claim_gate: bool = True


class EngineProfileOut(BaseModel):
    id: int
    slug: str
    label: str
    backend: str
    enabled: bool
    alias: str
    adapter_profile: str
    endpoint_id: int | None
    configured: bool
    ready: bool
    base_url_state: str
    model_state: str
    plan_kind: str
    rank: int
    reason_policy: str
    preview_token_cap: int
    concurrency_cap: int
    streaming_enabled: bool
    claim_gate: bool
    params: dict[str, Any]
    fingerprint: str
    status: str
    created_at: str


class EngineLaunchPlanOut(BaseModel):
    status: str
    configured: bool
    ready: bool
    slug: str
    label: str
    backend: str
    alias: str
    adapter_profile: str
    base_url_state: str
    model_state: str
    plan_kind: str
    rank: int
    reason_policy: str
    preview_token_cap: int
    concurrency_cap: int
    streaming_enabled: bool
    claim_gate: bool
    params: dict[str, Any]
    fingerprint: str


class EngineRunOut(EngineLaunchPlanOut):
    managed: bool
    pid: int | None
    uptime_seconds: int
    last_error: str


class KeyCreate(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    preset: Literal["balanced", "max_savings", "lowest_latency", "reliability_first", "maximum", "manual"] | None = None
    optimization_overrides: dict[str, Any] | None = None


class KeyRotate(BaseModel):
    # Optional preset carried onto the rotated key (the CLI sends --preset). When omitted the
    # rotated key keeps whatever preset it already had, so an empty/absent body is unchanged.
    preset: Literal["balanced", "max_savings", "lowest_latency", "reliability_first", "maximum", "manual"] | None = None


class KeyOut(BaseModel):
    id: int
    name: str
    key_prefix: str
    preset: str | None = None
    active: bool
    last_used_at: str | None = None
    expires_at: str | None = None
    created_at: str


class KeyCreateOut(BaseModel):
    key: str
    record: KeyOut


def _parse_inline_image_ref(url: str) -> dict[str, Any] | None:
    """Parse an OpenAI-style image reference into a provider-agnostic descriptor.

    Accepts data URLs (`data:image/png;base64,...`) and remote URLs. Returns a
    `{"b64", "media_type"}` or `{"url"}` dict, or None when the reference is unusable.
    """
    url = (url or "").strip()
    if not url:
        return None
    if url.startswith("data:"):
        header, _, data = url.partition(",")
        if not data or ";base64" not in header:
            return None
        media_type = header[5:].split(";", 1)[0] or "image/jpeg"
        return {"b64": data, "media_type": media_type}
    if url.startswith(("http://", "https://")):
        return {"url": url}
    return None


class ByteMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    # Accept both plain text and the OpenAI/Anthropic multimodal content array.
    # The validator flattens the array to text (so the whole optimization pipeline
    # keeps seeing a string) and stashes the images on a private attr that
    # prepare_chat_payload reads — never serialized back to the provider.
    content: str | list[dict[str, Any]] | None = None
    # Tool-call round-trips: an assistant turn may carry tool_calls (with empty
    # content), and a tool-result turn carries tool_call_id (+ optional name).
    # All optional so ordinary chat turns serialize unchanged via
    # model_dump(exclude_none=True), which drops these keys when unset.
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    name: str | None = None
    _byte_images: list[dict[str, Any]] = PrivateAttr(default_factory=list)

    @model_validator(mode="after")
    def _flatten_multimodal_content(self) -> ByteMessage:
        if not isinstance(self.content, list):
            return self
        texts: list[str] = []
        images: list[dict[str, Any]] = []
        for part in self.content:
            if isinstance(part, str):
                texts.append(part)
                continue
            if not isinstance(part, dict):
                continue
            kind = str(part.get("type") or "")
            if kind in {"text", "input_text"}:
                texts.append(str(part.get("text") or ""))
            elif kind in {"image_url", "input_image"}:
                ref = part.get("image_url")
                ref_url = ref.get("url") if isinstance(ref, dict) else ref
                parsed = _parse_inline_image_ref(str(ref_url or ""))
                if parsed:
                    images.append(parsed)
            elif kind == "image":
                source = part.get("source")
                if isinstance(source, dict):
                    source_type = str(source.get("type") or "")
                    if source_type == "base64" and source.get("data"):
                        images.append({"b64": str(source["data"]), "media_type": str(source.get("media_type") or "image/jpeg")})
                    elif source_type == "url":
                        parsed = _parse_inline_image_ref(str(source.get("url") or ""))
                        if parsed:
                            images.append(parsed)
        self.content = "\n".join(text for text in texts if text).strip()
        self._byte_images = images
        return self


class OptimizationOverrides(BaseModel):
    preset: Literal["balanced", "max_savings", "lowest_latency", "reliability_first", "maximum", "manual"] | None = None
    cache_mode: Literal["normal", "semantic", "hybrid"] | None = None
    routing: bool | None = None
    compression: bool | None = None
    context_reuse: bool | None = None
    provider_cache_signals: bool | None = None
    native_outcomes: bool | None = None
    provider_fallback: bool | None = None
    code_context_optimizer: bool | None = None
    prefix_cache: bool | None = None
    response_cache: bool | None = None
    semantic_reuse: bool | None = None
    verified_reuse: bool | None = None
    step_reuse: bool | None = None
    dictionary_compression: bool | None = None
    code_delta: bool | None = None
    tool_contract: bool | None = None
    output_contract: bool | None = None
    deep_context: bool | None = None
    work_graph: bool | None = None
    answer_change_detector: bool | None = None
    claim_level_cascade: bool | None = None
    deterministic_verifier: bool | None = None
    reasoning_governor: bool | None = None
    typed_context: bool | None = None
    section_reuse: bool | None = None
    context_distill: bool | None = None
    rag_budget_controller: bool | None = None
    tool_contract_gate: bool | None = None
    output_bound: bool | None = None
    repair_not_retry: bool | None = None
    savings_ledger: bool | None = None
    gateway_slo_scheduler: bool | None = None
    batch_offline: bool | None = None
    runtime_evidence: bool | None = None
    multi_model_routing: bool | None = None
    reasoning_budget_gate: bool | None = None
    prediction_prepared_tokens: bool | None = None
    provider_payload_compiler: bool | None = None
    session_memory: bool | None = None
    verifier_receipts_v2: bool | None = None
    streaming_coalescing: bool | None = None
    tool_result_cache: bool | None = None
    adaptive_calibration: bool | None = None
    capability_route_planner: bool | None = None
    output_contract_compiler: bool | None = None


class AttachmentOut(BaseModel):
    id: str
    filename: str
    mime_type: str
    file_kind: str
    size_bytes: int
    status: str
    error_code: str
    token_estimate: int
    section_count: int
    dense_status: str = "pending"
    dense_token_estimate: int = 0
    created_at: str | None = None


class ChatRequest(BaseModel):
    model: str
    # At least one message is required (OpenAI rejects an empty list 400). A
    # system-only or assistant-only list is also rejected below, because there
    # is no turn for the model to answer -- without this the gateway would
    # invent an unsolicited reply (and bill for it).
    messages: list[ByteMessage] = Field(min_length=1)
    temperature: float | None = None
    max_tokens: int | None = None
    # OpenAI's newer chat/completions field. Accept it as a strict alias for
    # max_tokens so clients (and the reasoning models that only send
    # max_completion_tokens) are honoured; the model_validator below folds it
    # into max_tokens so the whole pipeline keeps reading one field.
    max_completion_tokens: int | None = None
    stream: bool | None = None
    top_p: float | None = None
    stop: str | list[str] | None = None
    response_format: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    # OpenAI requires `store=true` for `metadata` to be accepted on Chat
    # Completions. Plumbed end-to-end through `_append_generation_fields` ->
    # `_generation` so callers can opt in to retention + metadata together.
    store: bool | None = None
    optimization_overrides: OptimizationOverrides | None = None
    attachment_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_messages_and_token_alias(self) -> ChatRequest:
        # max_completion_tokens is an alias for max_tokens. When only the alias
        # is sent, fold it into max_tokens so the optimization/budget pipeline
        # (which reads max_tokens everywhere) sees the cap; an explicit
        # max_tokens always wins if both are present.
        if self.max_tokens is None and self.max_completion_tokens is not None:
            self.max_tokens = self.max_completion_tokens
        # Require a real turn for the model to answer. system/assistant turns
        # alone are not a request -- only a user (or a tool-result) turn is.
        # This mirrors the OpenAI contract and stops the model hallucinating an
        # unsolicited (billed) reply on a degenerate message list.
        if not any(message.role in {"user", "tool"} for message in self.messages):
            raise ValueError("BYTE_MESSAGES_NO_USER_TURN")
        return self


class ChatCompleteOut(BaseModel):
    content: str
    byte: dict[str, Any]


class RequestOut(BaseModel):
    id: int
    surface: str
    alias: str
    status: str
    latency_ms: int
    tokens_in: int
    tokens_out: int
    cost_usd: float
    raw_cost_usd: float = 0.0
    byte_cost_usd: float = 0.0
    savings_usd: float = 0.0
    routing_savings_usd: float = 0.0
    compression_savings_usd: float = 0.0
    cache_savings_usd: float = 0.0
    runtime_savings_usd: float = 0.0
    unattributed_savings_usd: float = 0.0
    single_model_savings_usd: float = 0.0
    same_model_savings_usd: float = 0.0
    multi_model_savings_usd: float = 0.0
    method_ids: list[str] = Field(default_factory=list)
    method_family: str = ""
    opportunity_state: str = ""
    attribution: dict[str, Any] = Field(default_factory=dict)
    cost_reduction_pct: float = 0.0
    latency_reduction_pct: float = 0.0
    quality_gate_state: str = "not_measured"
    discard_reason: str = ""
    baseline_alias: str = ""
    byte_alias: str = ""
    ttft_ms: int = 0
    latency_saved_ms: int = 0
    native_outcome_status: str = ""
    context_reuse_state: str = ""
    provider_cache_state: str = ""
    cached_input_tokens: int = 0
    price_snapshot_id: str = ""
    pricing_status: str = "pending"
    usage_source: str = "estimated"
    input_price_per_million: float = 0.0
    output_price_per_million: float = 0.0
    billing_currency: str = "USD"
    route_layer: str
    cache_layer: str
    cache_mode: str = "hybrid"
    kv_policy: str
    kv_hit_tokens: int
    exact_hit_tokens: int = 0
    semantic_hit_tokens: int = 0
    semantic_similarity: float = 0.0
    provider_cached_tokens: int = 0
    provider_cached_discount_usd: float = 0.0
    context_trimmed_tokens: int = 0
    context_trim_source: str = ""
    prompt_tokens_saved: int = 0
    dictionary_tokens_saved: int = 0
    context_tokens_saved: int = 0
    deep_context_status: str = ""
    deep_context_chunks_scanned: int = 0
    deep_context_chunks_selected: int = 0
    deep_context_tokens_saved: int = 0
    deep_context_manifest_tokens: int = 0
    deep_context_reason: str = ""
    step_tokens_saved: int = 0
    output_tokens_avoided: int = 0
    output_contract_status: str = ""
    semantic_risk_state: str = ""
    quality_guard_state: str = "not_measured"
    quality_guard_score: float = 0.0
    quality_reasons: list[str] = Field(default_factory=list)
    dominance_status: str = "neutral"
    stage_timings_ms: dict[str, int] = Field(default_factory=dict)
    provider_latency_ms: int = 0
    byte_overhead_ms: int = 0
    cost_delta_usd: float = 0.0
    latency_delta_ms: int = 0
    token_delta: int = 0
    dominant_savings_usd: float = 0.0
    kv_miss_tokens: int
    kv_hit_rate: float
    kv_saved_ttft_ms: int
    kv_transfer_ms: int
    kv_compression_ratio: float = 1.0
    kv_compression_method: str = ""
    kv_quality_floor: str = ""
    router_profile: str
    router_kind: str
    selected_alias: str
    decision_score: float
    threshold: float
    compressor_profile: str
    compression_status: str
    original_tokens: int
    compressed_tokens: int
    compression_ratio: float
    compressor_latency_ms: int
    fallback_attempts: int = 0
    fallback_alias: str = ""
    fallback_reason: str = ""
    fallback_status: str = ""
    context_optimizer_status: str = ""
    context_optimizer_reason: str = ""
    context_optimizer_original_tokens: int = 0
    context_optimizer_optimized_tokens: int = 0
    context_optimizer_tokens_saved: int = 0
    context_optimizer_latency_ms: int = 0
    typed_context_status: str = ""
    typed_context_tokens_saved: int = 0
    typed_context_manifest_tokens: int = 0
    work_graph_status: str = ""
    claims_reused: int = 0
    claims_invalidated: int = 0
    claims_generated: int = 0
    delta_only_tokens: int = 0
    verification_status: str = ""
    cascade_savings_usd: float = 0.0
    reasoning_budget_tokens: int = 0
    action_router_state: str = ""
    activated_actions: list[str] = Field(default_factory=list)
    skipped_actions: list[dict[str, Any]] = Field(default_factory=list)
    action_router_decision: dict[str, Any] = Field(default_factory=dict)
    shared_preflight_ms: int = 0
    routed_action_overhead_ms: int = 0
    fast_thought_state: str = ""
    long_context_policy: str = ""
    activated_cost_delta: dict[str, Any] = Field(default_factory=dict)
    provider_call_skipped: bool = False
    input_tokens_removed: int = 0
    schema_tokens_avoided: int = 0
    tool_contract_status: str = ""
    tools_before: int = 0
    tools_after: int = 0
    rag_budget_status: str = ""
    retrieval_chunks_before: int = 0
    retrieval_chunks_after: int = 0
    retrieval_tokens_before: int = 0
    retrieval_tokens_after: int = 0
    retrieval_tokens_saved: int = 0
    repair_cost_usd: float = 0.0
    slo_class: str = ""
    queue_wait_ms: int = 0
    coalesced_requests: int = 0
    batch_job_id: str = ""
    savings_ledger_state: str = ""
    no_opportunity_reason: str = ""
    response_cache_status: str = ""
    code_delta_status: str = ""
    prediction_prepared_tokens: int = 0
    triad_state: str = ""
    triad_mode: str = ""
    triad_win: bool = False
    triad_reason: str = ""
    accuracy_state: str = ""
    cost_state: str = ""
    latency_state: str = ""
    projected_cost_delta_usd: float = 0.0
    projected_latency_delta_ms: int = 0
    projected_tokens_saved: int = 0
    actual_cost_delta_usd: float = 0.0
    actual_latency_delta_ms: int = 0
    actual_tokens_saved: int = 0
    byte_added_tokens: int = 0
    reused_output_tokens: int = 0
    generated_output_tokens: int = 0
    repair_attempts: int = 0
    repair_status: str = ""
    work_class_hash: str = ""
    triad_evidence: dict[str, Any] = Field(default_factory=dict)
    single_model_governor_status: str = ""
    model_capability_profile: dict[str, Any] = Field(default_factory=dict)
    cacheable_prefix_tokens: int = 0
    reasoning_budget_state: str = ""
    evidence_sketch_status: str = ""
    evidence_sketch_coverage: float = 0.0
    deterministic_prework_status: str = ""
    output_governor_status: str = ""
    early_close_status: str = ""
    cancelled_output_tokens: int = 0
    provider_payload_compiler_status: str = ""
    payload_bytes_before: int = 0
    payload_bytes_after: int = 0
    payload_bytes_avoided: int = 0
    payload_tokens_avoided: int = 0
    session_memory_status: str = ""
    session_memory_tokens_saved: int = 0
    memory_facts_used: int = 0
    tool_result_cache_status: str = ""
    tool_result_cache_hit: bool = False
    tool_result_tokens_saved: int = 0
    stream_coalesced_subscribers: int = 0
    capability_route_reason: str = ""
    capability_score: float = 0.0
    calibration_policy_version: int = 1
    output_contract_tokens_saved: int = 0
    verifier_receipt_status: str = ""
    verifier_receipt_count: int = 0
    quality_fallback_state: str = ""
    quality_fallback_reason: str = ""
    decision_trace: dict[str, Any] = Field(default_factory=dict)
    error_code: str
    created_at: str


class RouterProfileCreate(BaseModel):
    slug: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,79}$")
    label: str = Field(min_length=1, max_length=160)
    router_kind: str = "byte_matrix"
    efficient_alias: str = Field(min_length=1, max_length=120)
    strong_alias: str = Field(min_length=1, max_length=120)
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    artifact_ref: str = ""
    artifact_config: dict[str, Any] = Field(default_factory=dict)


class RouterProfileOut(BaseModel):
    id: int
    slug: str
    label: str
    router_kind: str
    router_label: str
    efficient_alias: str
    strong_alias: str
    threshold: float
    artifact_ref: str
    status: str
    created_at: str


class RouterDecisionRequest(BaseModel):
    profile_slug: str = Field(min_length=1, max_length=80)
    messages: list[ByteMessage] = Field(min_length=1)


class RouterDecisionOut(BaseModel):
    profile_slug: str
    router_kind: str
    router_label: str
    selected_alias: str
    selected_lane: str
    decision_score: float
    threshold: float
    prompt_tokens: int
    prompt_hash: str


class CalibrationCreate(BaseModel):
    profile_slug: str = Field(min_length=1, max_length=80)
    target_strong_route_pct: float = Field(default=0.5, ge=0.0, le=1.0)
    samples: list[str] = Field(min_length=1)


class CalibrationOut(BaseModel):
    id: int
    profile_slug: str
    target_strong_route_pct: float
    threshold: float
    sample_count: int
    metrics: dict[str, Any]
    status: str
    created_at: str


class EvaluationCreate(BaseModel):
    profile_slug: str = Field(min_length=1, max_length=80)
    benchmark_label: str = "Byte Bench"
    samples: list[str] = Field(min_length=1)


class EvaluationOut(BaseModel):
    id: int
    profile_slug: str
    benchmark_label: str
    sample_count: int
    metrics: dict[str, Any]
    chart: list[dict[str, Any]]
    status: str
    created_at: str


class WorkflowRunOut(BaseModel):
    id: int
    workflow_key: str
    status: str
    summary: dict[str, Any]
    created_at: str


class SandboxProfileCreate(BaseModel):
    slug: str = Field(default="default", pattern=r"^[a-z0-9][a-z0-9_-]{0,79}$")
    label: str = Field(default="Byte Sandbox Default", min_length=1, max_length=160)
    enabled: bool = True
    max_files: int = Field(default=8, ge=1, le=32)
    max_file_bytes: int = Field(default=65536, ge=1, le=1_048_576)
    max_stdin_bytes: int = Field(default=16384, ge=0, le=1_048_576)
    max_args: int = Field(default=32, ge=0, le=128)
    compile_timeout_ms: int = Field(default=10000, ge=100, le=60000)
    run_timeout_ms: int = Field(default=3000, ge=100, le=60000)
    compile_cpu_time_ms: int = Field(default=10000, ge=100, le=60000)
    run_cpu_time_ms: int = Field(default=3000, ge=100, le=60000)
    compile_memory_limit: int = Field(default=536870912, ge=-1)
    run_memory_limit: int = Field(default=268435456, ge=-1)
    output_preview_chars: int = Field(default=4096, ge=0, le=65536)


class SandboxProfileOut(SandboxProfileCreate):
    id: int
    status: str
    created_at: str


class SandboxFile(BaseModel):
    name: str | None = Field(default=None, max_length=120)
    content: str = Field(max_length=1_048_576)
    encoding: Literal["utf8", "base64", "hex"] = "utf8"

    @field_validator("name")
    @classmethod
    def safe_name(cls, value: str | None) -> str | None:
        if value in (None, ""):
            return None
        if "/" in value or "\\" in value or ".." in value:
            raise ValueError("BYTE_SANDBOX_FILENAME_INVALID")
        allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")
        if any(char not in allowed for char in value):
            raise ValueError("BYTE_SANDBOX_FILENAME_INVALID")
        return value


class SandboxExecuteCreate(BaseModel):
    profile_slug: str = Field(default="default", min_length=1, max_length=80)
    language: str = Field(min_length=1, max_length=80)
    version: str = Field(default="*", min_length=1, max_length=80)
    files: list[SandboxFile] = Field(min_length=1, max_length=32)
    stdin: str = Field(default="", max_length=1_048_576)
    args: list[str] = Field(default_factory=list, max_length=128)
    compile_timeout: int | None = Field(default=None, ge=100, le=60000)
    run_timeout: int | None = Field(default=None, ge=100, le=60000)
    compile_cpu_time: int | None = Field(default=None, ge=100, le=60000)
    run_cpu_time: int | None = Field(default=None, ge=100, le=60000)
    compile_memory_limit: int | None = Field(default=None, ge=-1)
    run_memory_limit: int | None = Field(default=None, ge=-1)


class SandboxRuntimeOut(BaseModel):
    language: str
    version: str
    aliases: list[str]


class SandboxStageOut(BaseModel):
    stdout: str
    stderr: str
    output: str
    code: int | None = None
    signal: str | None = None
    message: str | None = None
    status: str | None = None
    cpu_time: int
    wall_time: int
    memory: int


class SandboxExecuteOut(BaseModel):
    id: int
    profile_slug: str
    status: str
    language: str
    version: str
    run: SandboxStageOut | None = None
    compile: SandboxStageOut | None = None
    byte: dict[str, Any]


class SandboxRunOut(BaseModel):
    id: int
    profile_slug: str
    language: str
    version: str
    status: str
    run_status: str
    compile_status: str
    exit_code: int
    signal: str
    latency_ms: int
    file_count: int
    input_bytes: int
    stdout_bytes: int
    stderr_bytes: int
    output_bytes: int
    request_hash: str
    error_code: str
    created_at: str


class CompressorProfileCreate(BaseModel):
    slug: str = Field(default="default", pattern=r"^[a-z0-9][a-z0-9_-]{0,79}$")
    label: str = Field(default="Byte Default", min_length=1, max_length=160)
    enabled: bool = True
    target_rate: float = Field(default=0.5, ge=0.05, le=1.0)
    force_tokens: list[str] = Field(default_factory=lambda: ["\n", "?"])


class CompressorProfileOut(BaseModel):
    id: int
    slug: str
    label: str
    enabled: bool
    target_rate: float
    force_tokens: list[str]
    status: str
    created_at: str


class CompressorPreviewCreate(BaseModel):
    profile_slug: str = Field(default="default", min_length=1, max_length=80)
    messages: list[ByteMessage] = Field(min_length=1)


class CompressorPreviewOut(BaseModel):
    profile_slug: str
    status: str
    original_tokens: int
    compressed_tokens: int
    compression_ratio: float
    saved_tokens: int
    latency_ms: int
    messages: list[ByteMessage]


class KVCachePolicyCreate(BaseModel):
    slug: str = Field(default="default", pattern=r"^[a-z0-9][a-z0-9_-]{0,79}$")
    label: str = Field(default="Byte KV Default", min_length=1, max_length=160)
    enabled: bool = True
    chunk_tokens: int = Field(default=256, ge=32, le=4096)
    hot_context_tokens: int = Field(default=4096, ge=0)
    warm_context_tokens: int = Field(default=32768, ge=0)
    archive_context_tokens: int = Field(default=262144, ge=0)
    provider_cache_tokens: int = Field(default=0, ge=0)
    admission_min_tokens: int = Field(default=16, ge=1, le=4096)
    ttl_seconds: int = Field(default=3600, ge=60, le=2_592_000)


class KVCachePolicyOut(BaseModel):
    id: int
    slug: str
    label: str
    enabled: bool
    chunk_tokens: int
    hot_context_tokens: int
    warm_context_tokens: int
    archive_context_tokens: int
    provider_cache_tokens: int
    admission_min_tokens: int
    ttl_seconds: int
    status: str
    created_at: str


class KVCachePlanCreate(BaseModel):
    policy_slug: str = Field(default="default", min_length=1, max_length=80)
    alias: str = Field(min_length=1, max_length=120)
    messages: list[ByteMessage] = Field(min_length=1)


class KVCachePlanOut(BaseModel):
    policy_slug: str
    alias: str
    prompt_hash: str
    chunk_count: int
    hit_chunks: int
    miss_chunks: int
    total_tokens: int
    hit_tokens: int
    miss_tokens: int
    hit_rate: float
    ttft_saved_ms: int
    transfer_ms: int
    kv_footprint_mb: float
    compressed_kv_footprint_mb: float = 0.0
    kv_compression_ratio: float = 1.0
    kv_compression_method: str = ""
    kv_quality_floor: str = ""
    provider_cache_tokens: int = 0
    context_reuse_state: str = ""
    provider_cache_state: str = ""
    cached_input_tokens: int = 0
    cache_savings_source: str = ""
    placement: list[dict[str, Any]]


class KVCacheEventOut(BaseModel):
    id: int
    policy_slug: str
    alias: str
    surface: str
    prompt_hash: str
    chunk_count: int
    hit_chunks: int
    miss_chunks: int
    total_tokens: int
    hit_tokens: int
    miss_tokens: int
    hit_rate: float
    ttft_saved_ms: int
    transfer_ms: int
    kv_footprint_mb: float
    compressed_kv_footprint_mb: float = 0.0
    kv_compression_ratio: float = 1.0
    kv_compression_method: str = ""
    kv_quality_floor: str = ""
    provider_cache_tokens: int = 0
    context_reuse_state: str = ""
    provider_cache_state: str = ""
    cached_input_tokens: int = 0
    cache_savings_source: str = ""
    placement: list[dict[str, Any]]
    created_at: str
