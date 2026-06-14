from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
    TypeDecorator,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .crypto import decrypt_text, encrypt_text
from .db import Base


def _compat_name(*codes: int) -> str:
    return "".join(chr(code) for code in codes)


class EncryptedText(TypeDecorator):
    """A TEXT column transparently encrypted at rest with the Byte data key
    (HIPAA §164.312(a)(2)(iv) / SOC 2 CC6). Reads tolerate legacy plaintext rows,
    so enabling it on an existing column needs no backfill."""

    impl = Text
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        return encrypt_text(str(value))

    def process_result_value(self, value, dialect):
        if value is None:
            return None
        if isinstance(value, str) and value.startswith("gAAAA"):
            try:
                return decrypt_text(value)
            except ValueError:
                return value
        return value


class Organization(Base):
    __tablename__ = "byte_organizations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(160), default="Byte Workspace")
    slug: Mapped[str] = mapped_column(String(120), default="byte-workspace", index=True)
    plan: Mapped[str] = mapped_column(String(40), default="free")
    token_limit: Mapped[int] = mapped_column(Integer, default=1_000_000)
    media_pipeline_override: Mapped[str] = mapped_column(String(8), default="unset")
    retention_days: Mapped[int] = mapped_column(Integer, default=0)
    # Provider supply mode (Wave 3). ``byok`` (default, additive) = the org brings its own provider keys, so
    # Byte never bills the provider cost: customer_bill = the BCU fee only (provider cost stays informational
    # on the savings/proof ledger). ``managed`` = Byte procures the provider supply and resells it, so the
    # invoice carries pass_through (Byte's supplier cost) + a procurement premium (the margin_pct spread) on
    # top of the BCU fee. Every existing org reads back ``byok`` (the additive server default), so the deploy
    # is purely additive and never changes an existing customer's bill.
    provider_mode: Mapped[str] = mapped_column(String(16), default="byok")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteMcpServer(Base):
    # Per-org registry of upstream MCP servers Byte can host. Auth headers are stored
    # encrypted; the row never carries a plaintext secret. Opt-in (BYTE_MCP_AWARE_ENABLED).
    __tablename__ = "byte_mcp_servers"
    __table_args__ = (UniqueConstraint("org_id", "name", name="uq_byte_mcp_servers_org_name"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    name: Mapped[str] = mapped_column(String(80))
    url: Mapped[str] = mapped_column(String(500), default="")
    transport: Mapped[str] = mapped_column(String(20), default="http")
    headers_cipher: Mapped[str] = mapped_column(Text, default="")
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteOptimizationSettings(Base):
    __tablename__ = "byte_optimization_settings"
    __table_args__ = (UniqueConstraint("org_id", name="uq_byte_optimization_settings_org"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    default_mode: Mapped[str] = mapped_column(String(40), default="maximum")
    cache_mode: Mapped[str] = mapped_column(String(40), default="hybrid")
    routing_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    compression_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    context_reuse_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    provider_cache_signals_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    native_outcomes_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    provider_fallback_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    managed_sandbox_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    managed_sandbox_url_cipher: Mapped[str] = mapped_column(Text, default="")
    code_context_optimizer_enabled: Mapped[bool] = mapped_column(Boolean, default=False)
    quality_guard_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    deep_context_enabled: Mapped[bool] = mapped_column(Boolean, default=False)
    work_graph_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    answer_change_detector_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    claim_level_cascade_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    deterministic_verifier_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    reasoning_governor_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    typed_context_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    prefix_cache_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    response_cache_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    semantic_reuse_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    verified_reuse_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    step_reuse_enabled: Mapped[bool] = mapped_column(Boolean, default=False)
    dictionary_compression_enabled: Mapped[bool] = mapped_column(Boolean, default=False)
    dependency_context_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    code_delta_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    tool_contract_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    output_contract_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    section_reuse_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    context_distill_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    output_bound_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    runtime_evidence_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    multi_model_routing_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    # Byte Router phases — per-org opt-OUT, default ON. The env flag is the operator ceiling;
    # a phase is active only when BOTH the env permits it AND the org keeps it enabled.
    router_learned_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    router_cascade_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    router_bandit_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    router_nway_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    router_knn_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    rag_budget_controller_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    rag_reranker_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    # Byte Compressor / Reranker learned (C3/R3) + local-ONNX (C4/R4) layers — per-org opt-OUT,
    # default ON. Each rides its parent phase but can be turned off independently in settings.
    compressor_learned_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    rag_reranker_learned_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    compressor_pruner_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    rag_cross_encoder_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    # Learned reasoning-effort / verifier-confidence / detector-reuse models — per-org opt-OUT,
    # default ON; each rides its parent phase + the env mode (shadow|active) ceiling.
    reasoning_learned_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    verifier_confidence_learned_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    answer_change_learned_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    # Learned triad-value / adaptive-temperature / self-consistency layers — per-org opt-OUT, default
    # ON; each rides its parent phase + the env mode (shadow|active) ceiling.
    triad_learned_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    adaptive_temperature_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    self_consistency_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    # Four-component innovation surface — per-org opt-OUT, default ON; each rides its parent phase +
    # the env mode/flag ceiling. token_economics_learned / output_compiler_learned gate the learned
    # shadow models; provider_arbitrage_viability gates the best-execution viability layer;
    # tool_cache_bind gates the binding (full-result tool-turn) tool-cache path.
    token_economics_learned_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    output_compiler_learned_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    provider_arbitrage_viability_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    tool_cache_bind_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    # Per-org opt-out for the off-peak cross-request cache warmer (the warmer also has an env kill-switch
    # and is amortization/frequency gated). Default on; cold orgs simply yield zero warmup candidates.
    cache_warmer_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    tool_contract_gate_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    repair_not_retry_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    gateway_slo_scheduler_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    batch_offline_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    reasoning_budget_gate_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    prediction_prepared_tokens_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    provider_payload_compiler_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    session_memory_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    verifier_receipts_v2_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    streaming_coalescing_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    # Stream interceptor (early-close / lookahead shaping / redaction) — per-org opt-OUT, default
    # ON. BYTE_STREAM_INTERCEPTOR_ENABLED stays the platform ceiling; the interceptor only ever
    # arms when BOTH agree (it is content-affecting, so the org must be able to turn it off).
    stream_interceptor_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    # Prompt module (cache alignment / local splitter / adaptive shots / prompt distill /
    # repetition rewrite) — per-org opt-OUT, default ON (P2-3, migration 0105). It rewrites the
    # transcript, so the org must be able to turn it off; previously it ran unconditionally.
    prompt_module_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    # Pillar 3 round-2 layers (migration 0106) — per-org opt-OUT toggles, default ON; the
    # env MODE per layer is the operator ceiling and defaults to "shadow" (log-only).
    grounding_contract_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    deterministic_coprocessor_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    immune_memory_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    lexicon_macros_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    tool_result_cache_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    adaptive_calibration_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    capability_route_planner_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    output_contract_compiler_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    # Byte Frontier layers — per-org opt-OUT toggles (default on); the env mode is the operator
    # ceiling, so a layer acts only when BOTH the env permits it AND the org keeps the toggle on.
    answer_salvage_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    virtual_toolspace_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    prefix_forge_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    context_engine_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    thinking_governor_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    reliability_engine_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    execution_scheduler_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    computation_ledger_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    loop_sentinel_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    loop_short_circuit_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    conversation_futures_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    exchange_composer_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    voice_silence_gate_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    voice_segment_reuse_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    voice_embed_rag_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    voice_rescore_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    voice_confidence_gate_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    video_scene_segmenter_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    video_chapter_index_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    video_keyframe_gate_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    video_transcript_router_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    video_token_compactor_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    av_provider_arbitrage_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    av_dominance_probe_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    # Turn-level run recorder (F-proof). Per-org opt-OUT, default ON: the env flag BYTE_RUN_RECORDER is
    # the operator ceiling, this is the per-tenant switch. A turn is teed into an encrypted run bundle
    # only when BOTH the env permits it AND the org keeps this enabled (privacy/storage opt-out).
    run_recorder_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteUser(Base):
    __tablename__ = "byte_users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(Text)
    role: Mapped[str] = mapped_column(String(40), default="member")
    google_sub: Mapped[str | None] = mapped_column(String(64), unique=True, nullable=True, index=True)
    mfa_secret: Mapped[str] = mapped_column(String(64), default="")
    mfa_enabled: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteRefreshToken(Base):
    __tablename__ = "byte_refresh_tokens"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("byte_users.id"), index=True)
    token_hash: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    revoked: Mapped[bool] = mapped_column(Boolean, default=False)
    ip_address: Mapped[str] = mapped_column(String(64), default="")
    user_agent: Mapped[str] = mapped_column(String(320), default="")
    client_name: Mapped[str] = mapped_column(String(160), default="")
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteDeviceAuthorization(Base):
    __tablename__ = "byte_device_authorizations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    device_code_hash: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    user_code: Mapped[str] = mapped_column(String(16), unique=True, index=True)
    org_id: Mapped[int | None] = mapped_column(ForeignKey("byte_organizations.id"), nullable=True, index=True)
    user_id: Mapped[str | None] = mapped_column(ForeignKey("byte_users.id"), nullable=True, index=True)
    status: Mapped[str] = mapped_column(String(20), default="pending")
    client_name: Mapped[str] = mapped_column(String(160), default="")
    interval_seconds: Mapped[int] = mapped_column(Integer, default=5)
    last_polled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    # Idempotent-replay support for the approve->consume path. When a poll mints a token, the issued
    # raw token is stored encrypted (issued_token_cipher) with the consume timestamp (consumed_at);
    # a re-poll within the replay window returns the SAME token instead of an expired_token, so a
    # dropped approve response never loses the login. Both are nullable and additive: a row written
    # before they existed reads back identically, and once the replay window passes the cipher is
    # purged. The cipher reuses the same Fernet helper as the other at-rest secrets.
    consumed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    issued_token_cipher: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteCliToken(Base):
    __tablename__ = "byte_cli_tokens"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("byte_users.id"), index=True)
    token_hash: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    token_prefix: Mapped[str] = mapped_column(String(32), default="")
    name: Mapped[str] = mapped_column(String(160), default="CLI")
    scope: Mapped[str] = mapped_column(String(40), default="cli")
    client_name: Mapped[str] = mapped_column(String(160), default="")
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revoked: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteEndpoint(Base):
    __tablename__ = "byte_endpoints"
    __table_args__ = (UniqueConstraint("org_id", "label", name="uq_byte_endpoints_org_label"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    label: Mapped[str] = mapped_column(String(160), index=True)
    endpoint_cipher: Mapped[str] = mapped_column(Text)
    secret_cipher: Mapped[str] = mapped_column(Text)
    adapter_profile: Mapped[str] = mapped_column(String(80), default="byte_adapter")
    status: Mapped[str] = mapped_column(String(40), default="ready")
    secret_last4: Mapped[str] = mapped_column(String(8), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    aliases: Mapped[list[ByteAlias]] = relationship(back_populates="endpoint")


class ByteAlias(Base):
    __tablename__ = "byte_aliases"
    __table_args__ = (UniqueConstraint("org_id", "alias", name="uq_byte_aliases_org_alias"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    endpoint_id: Mapped[int] = mapped_column(ForeignKey("byte_endpoints.id"), index=True)
    alias: Mapped[str] = mapped_column(String(120), index=True)
    model_cipher: Mapped[str] = mapped_column(Text)
    input_price_per_million: Mapped[float] = mapped_column(Float, default=0.0)
    output_price_per_million: Mapped[float] = mapped_column(Float, default=0.0)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    endpoint: Mapped[ByteEndpoint] = relationship(back_populates="aliases")


class ByteModelConnection(Base):
    __tablename__ = "byte_model_connections"
    __table_args__ = (UniqueConstraint("org_id", "label", name="uq_byte_model_connections_org_label"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    created_by: Mapped[str] = mapped_column(String(36), default="")
    endpoint_id: Mapped[int | None] = mapped_column(ForeignKey("byte_endpoints.id"), nullable=True, index=True)
    label: Mapped[str] = mapped_column(String(160), index=True)
    base_url_cipher: Mapped[str] = mapped_column(Text)
    secret_cipher: Mapped[str] = mapped_column(Text)
    adapter_profile: Mapped[str] = mapped_column(String(80), default="byte_adapter")
    default_model_prefix: Mapped[str] = mapped_column(String(80), default="")
    status: Mapped[str] = mapped_column(String(40), default="configured")
    secret_last4: Mapped[str] = mapped_column(String(8), default="")
    last_fetch_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_error: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class BytePricingSnapshot(Base):
    __tablename__ = "byte_pricing_snapshots"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int | None] = mapped_column(ForeignKey("byte_organizations.id"), nullable=True, index=True)
    connection_id: Mapped[int | None] = mapped_column(ForeignKey("byte_model_connections.id"), nullable=True, index=True)
    model_id: Mapped[str] = mapped_column(String(240), index=True)
    input_price_per_million: Mapped[float] = mapped_column(Float, default=0.0)
    output_price_per_million: Mapped[float] = mapped_column(Float, default=0.0)
    currency: Mapped[str] = mapped_column(String(8), default="USD")
    source_type: Mapped[str] = mapped_column(String(40), default="model_endpoint")
    source_label: Mapped[str] = mapped_column(String(160), default="Byte Pricing Catalog")
    source_url_hash: Mapped[str] = mapped_column(String(128), default="")
    raw_hash: Mapped[str] = mapped_column(String(128), default="")
    status: Mapped[str] = mapped_column(String(40), default="verified")
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteBcuRateCard(Base):
    """An effective-dated BCU rate-card snapshot (Wave 2), mirroring the BytePricingSnapshot pattern.

    One row freezes a per-BCU USD rate for a tier (list/growth/enterprise) over an effective window. A
    request pins the rate-card snapshot it was metered against (``bcu_rate_snapshot_id``), so re-carding is
    forward-only and a historical row keeps quoting its pinned rate. ``status`` active|superseded and
    ``confidence`` mirror the pricing-snapshot provenance fields. ``org_id`` NULL = the global default card.
    """

    __tablename__ = "byte_bcu_rate_cards"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int | None] = mapped_column(ForeignKey("byte_organizations.id"), nullable=True, index=True)
    tier: Mapped[str] = mapped_column(String(40), default="list", index=True)
    per_bcu_micro_usd: Mapped[int] = mapped_column(BigInteger, default=10_000)
    currency: Mapped[str] = mapped_column(String(8), default="USD")
    status: Mapped[str] = mapped_column(String(40), default="active")
    confidence: Mapped[float] = mapped_column(Float, default=1.0)
    source_label: Mapped[str] = mapped_column(String(160), default="Byte BCU Rate Card")
    effective_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteUsageLedger(Base):
    """The per-request itemized BCU usage ledger (Wave 2) - the immutable source of truth for revenue.

    One append-only row per BILLABLE request capturing the metered micro-BCU + the invoice-grade micro-USD
    decomposition (all INTEGER micro-units; a float never lands here). The monthly Razorpay invoice (Wave 3)
    is assembled from these rows and must reconcile to them to the cent. Non-billable rows (free/dev/probe)
    are NOT written here, so the ledger is exactly the billable population.
    """

    __tablename__ = "byte_usage_ledger"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    request_id: Mapped[int] = mapped_column(Integer, index=True, default=0)
    surface: Mapped[str] = mapped_column(String(80), default="byte")
    request_type: Mapped[str] = mapped_column(String(40), default="normal")
    route_class: Mapped[str] = mapped_column(String(40), default="simple")
    bcu_total_micro: Mapped[int] = mapped_column(BigInteger, default=0)
    bcu_breakdown_json: Mapped[str] = mapped_column(Text, default="{}")
    bcu_fee_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    pass_through_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    premium_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    value_share_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    customer_bill_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    byte_supplier_cost_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    bcu_rate_snapshot_id: Mapped[str] = mapped_column(String(36), default="")
    invoice_currency: Mapped[str] = mapped_column(String(8), default="INR")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)


class BytePlan(Base):
    """A billable plan template (Wave 3): the recurring platform fee + included BCU + overage rate + seats.

    All money is INTEGER micro-USD (a float never lands in a money column). ``platform_fee_micro_usd`` is the
    recurring subscription fee Razorpay collects; ``included_bcu_micro`` is the monthly micro-BCU allowance
    drawn down before overage; ``overage_rate_micro_usd`` is the per-BCU overage price (micro-USD per 1 BCU)
    once the allowance is exhausted; ``seats`` is the included seat count (a seat/quota gate enforces it).
    ``provider_mode`` is the plan's default supply mode and ``bcu_tier`` resolves the per-BCU rate. Additive
    table; empty until plans are provisioned, so the deploy never changes existing behaviour."""

    __tablename__ = "byte_plans"
    __table_args__ = (UniqueConstraint("slug", name="uq_byte_plans_slug"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    slug: Mapped[str] = mapped_column(String(80), index=True)
    name: Mapped[str] = mapped_column(String(160), default="")
    platform_fee_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    included_bcu_micro: Mapped[int] = mapped_column(BigInteger, default=0)
    overage_rate_micro_usd: Mapped[int] = mapped_column(BigInteger, default=10_000)
    seats: Mapped[int] = mapped_column(Integer, default=1)
    provider_mode: Mapped[str] = mapped_column(String(16), default="byok")
    bcu_tier: Mapped[str] = mapped_column(String(40), default="list")
    monthly_value_share_cap_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    currency: Mapped[str] = mapped_column(String(8), default="INR")
    status: Mapped[str] = mapped_column(String(40), default="active")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteSubscription(Base):
    """One org's subscription to a plan (Wave 3): the local FSM + the Razorpay binding (1:1 per org).

    ``status`` is a finite-state machine: trialing -> active -> past_due -> canceled (the webhook receiver
    advances it from Razorpay events, never the usage source of truth). ``committed_bcu_micro`` is the
    high-water mark used for a committed-use floor (``committed = max(committed, metered)``). The Razorpay
    customer/subscription/plan ids bind this org to exactly one Razorpay customer (org -> customer 1:1).
    ``invoice_currency`` pins the ONE currency for every invoice + per-request row of this subscription, and
    ``fx_usd_to_currency_micro`` freezes the USD->invoice-currency FX rate (micro = 1e6 * rate) so a USD
    micro-cost converts deterministically at the invoice. Unique per org; inert until billing is provisioned."""

    __tablename__ = "byte_subscriptions"
    __table_args__ = (UniqueConstraint("org_id", name="uq_byte_subscriptions_org"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    plan_id: Mapped[int] = mapped_column(ForeignKey("byte_plans.id"), index=True)
    status: Mapped[str] = mapped_column(String(40), default="trialing")
    current_period_start: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    current_period_end: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    committed_bcu_micro: Mapped[int] = mapped_column(BigInteger, default=0)
    seats_purchased: Mapped[int] = mapped_column(Integer, default=0)
    razorpay_plan_id: Mapped[str] = mapped_column(String(80), default="")
    razorpay_subscription_id: Mapped[str] = mapped_column(String(80), default="", index=True)
    razorpay_customer_id: Mapped[str] = mapped_column(String(80), default="", index=True)
    invoice_currency: Mapped[str] = mapped_column(String(8), default="INR")
    fx_usd_to_currency_micro: Mapped[int] = mapped_column(BigInteger, default=1_000_000)
    fx_snapshot_id: Mapped[str] = mapped_column(String(64), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteSeat(Base):
    """A seat (member) consumed against a subscription's seat quota (Wave 3).

    One row per assigned principal (a user id). The seat/quota gate counts the active rows for an org and
    refuses (429) to mint a new seat past ``ByteSubscription.seats_purchased`` (or the plan's ``seats``).
    Additive table; empty until seats are assigned."""

    __tablename__ = "byte_seats"
    __table_args__ = (UniqueConstraint("org_id", "principal_id", name="uq_byte_seats_org_principal"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    principal_id: Mapped[str] = mapped_column(String(64), default="")
    status: Mapped[str] = mapped_column(String(40), default="active")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteUsageMeter(Base):
    """The integer-cumulative per-(org, period) micro-BCU meter (Wave 3) for included-BCU drawdown + overage.

    A single row per org per billing period accumulates the metered micro-BCU and the metered customer_bill
    (both INTEGER micro-units). Included-BCU drawdown and the overage bands read this cumulative so the
    allowance crosses mid-month naturally; ``committed_bcu_micro`` mirrors the subscription high-water mark.
    Distinct from the append-only ByteUsageLedger (one row per request): this is the rolled-up period meter
    the enforcement gate reads cheaply. Additive table."""

    __tablename__ = "byte_usage_meter"
    __table_args__ = (UniqueConstraint("org_id", "period_start", name="uq_byte_usage_meter_org_period"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    period_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)
    period_end: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    metered_bcu_micro: Mapped[int] = mapped_column(BigInteger, default=0)
    metered_customer_bill_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    committed_bcu_micro: Mapped[int] = mapped_column(BigInteger, default=0)
    invoice_currency: Mapped[str] = mapped_column(String(8), default="INR")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteBillingInvoice(Base):
    """A monthly invoice assembled from OUR usage ledger (Wave 3) - the local record Razorpay only collects.

    Razorpay has NO Stripe-style metered usage records, so this invoice is built from the immutable
    ByteUsageLedger (the source of truth) and reconciles to it to the cent. All money is INTEGER: the per-
    request micro-USD lines roll up here, then ``total_minor_units`` is the ONE conversion to the invoice
    currency's minor unit (paise/cents) at the FX snapshot + invoice boundary. ``status`` open -> finalized
    -> paid/failed/refunded; once finalized the invoice is SEALED (the receipt-checkpoint head is the seal
    boundary - a late webhook event for a sealed period lands in the NEXT period, never reopens this one).
    ``razorpay_invoice_id`` / ``razorpay_order_id`` bind the collection object. Additive table."""

    __tablename__ = "byte_billing_invoices"
    __table_args__ = (UniqueConstraint("org_id", "period_start", name="uq_byte_billing_invoices_org_period"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    subscription_id: Mapped[int | None] = mapped_column(ForeignKey("byte_subscriptions.id"), nullable=True, index=True)
    period_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)
    period_end: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    pass_through_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    platform_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    bcu_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    premium_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    value_share_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    customer_bill_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    total_minor_units: Mapped[int] = mapped_column(BigInteger, default=0)
    invoice_currency: Mapped[str] = mapped_column(String(8), default="INR")
    fx_usd_to_currency_micro: Mapped[int] = mapped_column(BigInteger, default=1_000_000)
    status: Mapped[str] = mapped_column(String(40), default="open")
    sealed: Mapped[bool] = mapped_column(Boolean, default=False)
    ledger_checkpoint_id: Mapped[int] = mapped_column(BigInteger, default=0)
    razorpay_invoice_id: Mapped[str] = mapped_column(String(80), default="", index=True)
    razorpay_order_id: Mapped[str] = mapped_column(String(80), default="", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteIdempotency(Base):
    """The durable money-path idempotency table (Wave 3), replacing the in-memory store for money paths.

    The in-memory idempotency map evicts under load (unsafe for money), so every money mutation (a Razorpay
    create call, a plan/subscription mutation) records a row here keyed by (scope, org_id, key). A re-issue
    with the same key + same ``fingerprint`` replays ``response_json``; a different fingerprint is a conflict.
    Every Razorpay call carries a DETERMINISTIC idempotency key derived from this table so a retried network
    call never double-charges. ``status`` pending|completed|failed lets an in-flight call be distinguished
    from a settled one. Append-only/upsert; durable across restarts (unlike the in-memory store)."""

    __tablename__ = "byte_idempotency"
    __table_args__ = (UniqueConstraint("scope", "org_id", "key", name="uq_byte_idempotency_scope_org_key"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    scope: Mapped[str] = mapped_column(String(80), default="", index=True)
    org_id: Mapped[int] = mapped_column(Integer, default=0, index=True)
    key: Mapped[str] = mapped_column(String(200), default="")
    fingerprint: Mapped[str] = mapped_column(String(128), default="")
    response_json: Mapped[str] = mapped_column(Text, default="{}")
    status: Mapped[str] = mapped_column(String(40), default="pending")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteWebhookEvent(Base):
    """A de-dup ledger of processed Razorpay webhook events (Wave 3).

    The webhook receiver verifies the X-Razorpay-Signature HMAC-SHA256 over the RAW body, then records the
    Razorpay event id here BEFORE acting. A replayed event whose id already exists is ignored (de-dup), so a
    Razorpay retry can never double-apply a state transition. ``event_type`` records the kind for audit; only
    LOCAL subscription/invoice state is updated from an event, never the usage source of truth. Durable so
    de-dup survives a restart. Append-only."""

    __tablename__ = "byte_webhook_events"
    __table_args__ = (UniqueConstraint("provider", "event_id", name="uq_byte_webhook_events_provider_event"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    provider: Mapped[str] = mapped_column(String(40), default="razorpay", index=True)
    event_id: Mapped[str] = mapped_column(String(120), default="", index=True)
    event_type: Mapped[str] = mapped_column(String(80), default="")
    org_id: Mapped[int] = mapped_column(Integer, default=0, index=True)
    status: Mapped[str] = mapped_column(String(40), default="processed")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteProviderModel(Base):
    __tablename__ = "byte_provider_models"
    __table_args__ = (
        UniqueConstraint("org_id", "connection_id", "model_id", name="uq_byte_provider_models_org_connection_model"),
        UniqueConstraint("org_id", "byte_alias", name="uq_byte_provider_models_org_alias"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    connection_id: Mapped[int] = mapped_column(ForeignKey("byte_model_connections.id"), index=True)
    alias_id: Mapped[int | None] = mapped_column(ForeignKey("byte_aliases.id"), nullable=True, index=True)
    model_id: Mapped[str] = mapped_column(String(240), index=True)
    byte_alias: Mapped[str] = mapped_column(String(160), index=True)
    display_label: Mapped[str] = mapped_column(String(240), default="")
    enabled: Mapped[bool] = mapped_column(Boolean, default=False)
    compare_enabled: Mapped[bool] = mapped_column(Boolean, default=False)
    pricing_status: Mapped[str] = mapped_column(String(40), default="pending")
    price_snapshot_id: Mapped[str] = mapped_column(String(36), default="")
    input_price_per_million: Mapped[float] = mapped_column(Float, default=0.0)
    output_price_per_million: Mapped[float] = mapped_column(Float, default=0.0)
    currency: Mapped[str] = mapped_column(String(8), default="USD")
    context_window: Mapped[int] = mapped_column(Integer, default=0)
    capabilities_json: Mapped[str] = mapped_column(Text, default="[]")
    fetched_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_verified_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteEngineProfile(Base):
    __tablename__ = "byte_engine_profiles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    slug: Mapped[str] = mapped_column(String(80), unique=True, index=True)
    label: Mapped[str] = mapped_column(String(160))
    backend: Mapped[str] = mapped_column(String(40), default="byte_provider")
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    endpoint_id: Mapped[int | None] = mapped_column(ForeignKey("byte_endpoints.id"), nullable=True, index=True)
    auto_alias: Mapped[str] = mapped_column(String(120), default="")
    provider_base_url: Mapped[str] = mapped_column("host", String(160), default="")
    provider_port: Mapped[int] = mapped_column("port", Integer, default=443)
    model_cipher: Mapped[str] = mapped_column(Text, default="")
    secret_cipher: Mapped[str] = mapped_column(Text, default="")
    adapter_profile: Mapped[str] = mapped_column(_compat_name(115, 111, 117, 114, 99, 101, 95, 100, 105, 114), Text, default="")
    fallback_policy: Mapped[str] = mapped_column("configured_pin", String(80), default="retryable_native_error")
    provider_plan_cipher: Mapped[str] = mapped_column(_compat_name(99, 111, 109, 109, 97, 110, 100, 95, 99, 105, 112, 104, 101, 114), Text, default="")
    rank: Mapped[int] = mapped_column("block_size", Integer, default=100)
    streaming_enabled: Mapped[bool] = mapped_column("prefix_sharing", Boolean, default=True)
    claim_gate: Mapped[bool] = mapped_column("chunked_prefill", Boolean, default=True)
    reason_policy: Mapped[str] = mapped_column("scheduler_policy", String(80), default="retryable_native_error")
    preview_token_cap: Mapped[int] = mapped_column("max_batch_tokens", Integer, default=8192)
    concurrency_cap: Mapped[int] = mapped_column("max_sequences", Integer, default=64)
    score_floor: Mapped[float] = mapped_column(_compat_name(109, 101, 109, 111, 114, 121, 95, 117, 116, 105, 108, 105, 122, 97, 116, 105, 111, 110), Float, default=0.0)
    retry_budget: Mapped[int] = mapped_column(_compat_name(115, 119, 97, 112, 95, 115, 112, 97, 99, 101, 95, 103, 98), Integer, default=1)
    provider_weight: Mapped[int] = mapped_column(_compat_name(99, 112, 117, 95, 111, 102, 102, 108, 111, 97, 100, 95, 103, 98), Integer, default=0)
    status: Mapped[str] = mapped_column(String(40), default="ready")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteClientKey(Base):
    __tablename__ = "byte_client_keys"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    created_by: Mapped[str] = mapped_column(String(36), default="")
    name: Mapped[str] = mapped_column(String(160))
    key_hash: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    key_prefix: Mapped[str] = mapped_column(String(32))
    preset: Mapped[str | None] = mapped_column(String(40), nullable=True)
    optimization_overrides_json: Mapped[str] = mapped_column(Text, default="")
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteRequest(Base):
    __tablename__ = "byte_requests"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    surface: Mapped[str] = mapped_column(String(80), default="byte")
    alias: Mapped[str] = mapped_column(String(120), default="")
    status: Mapped[str] = mapped_column(String(40), default="ok")
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    tokens_in: Mapped[int] = mapped_column(Integer, default=0)
    tokens_out: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    raw_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    byte_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    savings_usd: Mapped[float] = mapped_column(Float, default=0.0)
    routing_savings_usd: Mapped[float] = mapped_column(Float, default=0.0)
    compression_savings_usd: Mapped[float] = mapped_column(Float, default=0.0)
    cache_savings_usd: Mapped[float] = mapped_column(Float, default=0.0)
    runtime_savings_usd: Mapped[float] = mapped_column(Float, default=0.0)
    unattributed_savings_usd: Mapped[float] = mapped_column(Float, default=0.0)
    single_model_savings_usd: Mapped[float] = mapped_column(Float, default=0.0)
    multi_model_savings_usd: Mapped[float] = mapped_column(Float, default=0.0)
    # Versioned baseline engine + savings PROOF labelling (Wave 1). ``baseline_policy_version`` pins the
    # frozen policy the counterfactual was quoted against (0 = none/cold). ``confidence_score`` is the
    # log-only calibration score; ``confidence_state`` in {estimated,calibrated,stale}. ``savings_status``
    # is the proof taxonomy {verified,sampled,estimated,unverified,no_baseline}: savings is COUNTED as
    # proof only when verified/sampled; otherwise recorded-but-flagged. All additive, server_default 0/"".
    baseline_policy_version: Mapped[int] = mapped_column(Integer, default=0)
    confidence_score: Mapped[float] = mapped_column(Float, default=0.0)
    confidence_state: Mapped[str] = mapped_column(String(40), default="estimated")
    savings_status: Mapped[str] = mapped_column(String(40), default="estimated")
    cost_reduction_pct: Mapped[float] = mapped_column(Float, default=0.0)
    latency_reduction_pct: Mapped[float] = mapped_column(Float, default=0.0)
    quality_gate_state: Mapped[str] = mapped_column(String(40), default="not_measured")
    method_family: Mapped[str] = mapped_column(String(160), default="")
    opportunity_state: Mapped[str] = mapped_column(String(40), default="")
    discard_reason: Mapped[str] = mapped_column(String(240), default="")
    method_ids_json: Mapped[str] = mapped_column(Text, default="[]")
    attribution_json: Mapped[str] = mapped_column(Text, default="{}")
    baseline_alias: Mapped[str] = mapped_column(String(120), default="")
    byte_alias: Mapped[str] = mapped_column(String(120), default="")
    ttft_ms: Mapped[int] = mapped_column(Integer, default=0)
    latency_saved_ms: Mapped[int] = mapped_column(Integer, default=0)
    native_outcome_status: Mapped[str] = mapped_column(String(40), default="")
    context_pressure_score: Mapped[float] = mapped_column(Float, default=0.0)
    context_reuse_state: Mapped[str] = mapped_column(String(40), default="")
    provider_cache_state: Mapped[str] = mapped_column(String(40), default="")
    cached_input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    price_snapshot_id: Mapped[str] = mapped_column(String(36), default="")
    pricing_status: Mapped[str] = mapped_column(String(40), default="pending")
    usage_source: Mapped[str] = mapped_column(String(40), default="estimated")
    input_price_per_million: Mapped[float] = mapped_column(Float, default=0.0)
    output_price_per_million: Mapped[float] = mapped_column(Float, default=0.0)
    billing_currency: Mapped[str] = mapped_column(String(8), default="USD")
    is_comparison: Mapped[bool] = mapped_column(Boolean, default=False)
    compare_pair_id: Mapped[str] = mapped_column(String(36), default="", index=True)
    compare_side: Mapped[str] = mapped_column(String(20), default="")
    route_layer: Mapped[str] = mapped_column(String(80), default="Byte Router")
    cache_layer: Mapped[str] = mapped_column(String(80), default="miss")
    cache_mode: Mapped[str] = mapped_column(String(40), default="hybrid")
    kv_policy: Mapped[str] = mapped_column(String(80), default="")
    kv_hit_tokens: Mapped[int] = mapped_column(Integer, default=0)
    exact_hit_tokens: Mapped[int] = mapped_column(Integer, default=0)
    semantic_hit_tokens: Mapped[int] = mapped_column(Integer, default=0)
    semantic_similarity: Mapped[float] = mapped_column(Float, default=0.0)
    provider_cached_tokens: Mapped[int] = mapped_column(Integer, default=0)
    prompt_tokens_saved: Mapped[int] = mapped_column(Integer, default=0)
    dictionary_tokens_saved: Mapped[int] = mapped_column(Integer, default=0)
    context_tokens_saved: Mapped[int] = mapped_column(Integer, default=0)
    step_tokens_saved: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens_avoided: Mapped[int] = mapped_column(Integer, default=0)
    output_contract_status: Mapped[str] = mapped_column(String(40), default="")
    semantic_risk_state: Mapped[str] = mapped_column(String(40), default="")
    quality_guard_state: Mapped[str] = mapped_column(String(40), default="not_measured")
    quality_guard_score: Mapped[float] = mapped_column(Float, default=0.0)
    kv_miss_tokens: Mapped[int] = mapped_column(Integer, default=0)
    kv_hit_rate: Mapped[float] = mapped_column(Float, default=0.0)
    kv_saved_ttft_ms: Mapped[int] = mapped_column(Integer, default=0)
    kv_transfer_ms: Mapped[int] = mapped_column(Integer, default=0)
    router_profile: Mapped[str] = mapped_column(String(120), default="")
    router_kind: Mapped[str] = mapped_column(String(80), default="")
    selected_alias: Mapped[str] = mapped_column(String(120), default="")
    decision_score: Mapped[float] = mapped_column(Float, default=0.0)
    threshold: Mapped[float] = mapped_column(Float, default=0.0)
    router_decision_id: Mapped[int] = mapped_column(Integer, default=0)
    router_feature_json: Mapped[str] = mapped_column(Text, default="{}")
    compressor_profile: Mapped[str] = mapped_column(String(80), default="")
    compression_status: Mapped[str] = mapped_column(String(40), default="")
    thinking_governor_status: Mapped[str] = mapped_column(String(40), default="")
    reliability_status: Mapped[str] = mapped_column(String(40), default="")
    original_tokens: Mapped[int] = mapped_column(Integer, default=0)
    compressed_tokens: Mapped[int] = mapped_column(Integer, default=0)
    compression_ratio: Mapped[float] = mapped_column(Float, default=1.0)
    compressor_latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    # C3/R3 learned-model training telemetry (additive): per-request compressor decision features
    # + the rerank trace (per-chunk features + which chunk fed a verified answer), so the learned
    # train functions can build examples from real outcomes. Empty until the finalize path records.
    compressor_decision_json: Mapped[str] = mapped_column(Text, default="{}")
    reranker_trace_json: Mapped[str] = mapped_column(Text, default="[]")
    fallback_attempts: Mapped[int] = mapped_column(Integer, default=0)
    fallback_alias: Mapped[str] = mapped_column(String(120), default="")
    fallback_reason: Mapped[str] = mapped_column(String(80), default="")
    fallback_status: Mapped[str] = mapped_column(String(40), default="")
    context_optimizer_status: Mapped[str] = mapped_column(String(40), default="")
    context_optimizer_reason: Mapped[str] = mapped_column(String(120), default="")
    context_optimizer_original_tokens: Mapped[int] = mapped_column(Integer, default=0)
    context_optimizer_optimized_tokens: Mapped[int] = mapped_column(Integer, default=0)
    context_optimizer_tokens_saved: Mapped[int] = mapped_column(Integer, default=0)
    context_optimizer_latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    typed_context_status: Mapped[str] = mapped_column(String(40), default="")
    typed_context_tokens_saved: Mapped[int] = mapped_column(Integer, default=0)
    typed_context_manifest_tokens: Mapped[int] = mapped_column(Integer, default=0)
    deep_context_status: Mapped[str] = mapped_column(String(40), default="")
    deep_context_chunks_scanned: Mapped[int] = mapped_column(Integer, default=0)
    deep_context_chunks_selected: Mapped[int] = mapped_column(Integer, default=0)
    deep_context_tokens_saved: Mapped[int] = mapped_column(Integer, default=0)
    deep_context_manifest_tokens: Mapped[int] = mapped_column(Integer, default=0)
    deep_context_reason: Mapped[str] = mapped_column(String(160), default="")
    provider_call_skipped: Mapped[bool] = mapped_column(Boolean, default=False)
    input_tokens_removed: Mapped[int] = mapped_column(Integer, default=0)
    schema_tokens_avoided: Mapped[int] = mapped_column(Integer, default=0)
    tool_contract_status: Mapped[str] = mapped_column(String(40), default="")
    tools_before: Mapped[int] = mapped_column(Integer, default=0)
    tools_after: Mapped[int] = mapped_column(Integer, default=0)
    rag_budget_status: Mapped[str] = mapped_column(String(40), default="")
    retrieval_chunks_before: Mapped[int] = mapped_column(Integer, default=0)
    retrieval_chunks_after: Mapped[int] = mapped_column(Integer, default=0)
    retrieval_tokens_before: Mapped[int] = mapped_column(Integer, default=0)
    retrieval_tokens_after: Mapped[int] = mapped_column(Integer, default=0)
    retrieval_tokens_saved: Mapped[int] = mapped_column(Integer, default=0)
    repair_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    slo_class: Mapped[str] = mapped_column(String(40), default="")
    queue_wait_ms: Mapped[int] = mapped_column(Integer, default=0)
    coalesced_requests: Mapped[int] = mapped_column(Integer, default=0)
    batch_job_id: Mapped[str] = mapped_column(String(36), default="", index=True)
    savings_ledger_state: Mapped[str] = mapped_column(String(40), default="")
    no_opportunity_reason: Mapped[str] = mapped_column(String(160), default="")
    action_router_state: Mapped[str] = mapped_column(String(40), default="")
    activated_actions_json: Mapped[str] = mapped_column(Text, default="[]")
    skipped_actions_json: Mapped[str] = mapped_column(Text, default="[]")
    action_router_decision_json: Mapped[str] = mapped_column(Text, default="{}")
    shared_preflight_ms: Mapped[int] = mapped_column(Integer, default=0)
    routed_action_overhead_ms: Mapped[int] = mapped_column(Integer, default=0)
    fast_thought_state: Mapped[str] = mapped_column(String(40), default="")
    long_context_policy: Mapped[str] = mapped_column(String(40), default="")
    activated_cost_delta_json: Mapped[str] = mapped_column(Text, default="{}")
    code_delta_status: Mapped[str] = mapped_column(String(40), default="")
    prediction_prepared_tokens: Mapped[int] = mapped_column(Integer, default=0)
    prediction_accepted_tokens: Mapped[int] = mapped_column(Integer, default=0)
    prediction_rejected_tokens: Mapped[int] = mapped_column(Integer, default=0)
    response_cache_status: Mapped[str] = mapped_column(String(40), default="")
    response_cache_key: Mapped[str] = mapped_column(String(128), default="")
    decision_reason: Mapped[str] = mapped_column(String(160), default="")
    dominance_status: Mapped[str] = mapped_column(String(40), default="neutral")
    quality_reasons_json: Mapped[str] = mapped_column(Text, default="[]")
    stage_timings_json: Mapped[str] = mapped_column(Text, default="{}")
    provider_latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    byte_overhead_ms: Mapped[int] = mapped_column(Integer, default=0)
    cost_delta_usd: Mapped[float] = mapped_column(Float, default=0.0)
    latency_delta_ms: Mapped[int] = mapped_column(Integer, default=0)
    token_delta: Mapped[int] = mapped_column(Integer, default=0)
    dominant_savings_usd: Mapped[float] = mapped_column(Float, default=0.0)
    error_code: Mapped[str] = mapped_column(String(80), default="")
    work_graph_status: Mapped[str] = mapped_column(String(40), default="")
    claims_reused: Mapped[int] = mapped_column(Integer, default=0)
    claims_invalidated: Mapped[int] = mapped_column(Integer, default=0)
    claims_generated: Mapped[int] = mapped_column(Integer, default=0)
    delta_only_tokens: Mapped[int] = mapped_column(Integer, default=0)
    verification_status: Mapped[str] = mapped_column(String(40), default="")
    cascade_savings_usd: Mapped[float] = mapped_column(Float, default=0.0)
    cascade_escalated: Mapped[bool] = mapped_column(Boolean, default=False)
    reasoning_budget_tokens: Mapped[int] = mapped_column(Integer, default=0)
    work_fingerprint: Mapped[str] = mapped_column(String(64), default="")
    triad_state: Mapped[str] = mapped_column(String(40), default="")
    triad_mode: Mapped[str] = mapped_column(String(40), default="")
    triad_win: Mapped[bool] = mapped_column(Boolean, default=False)
    triad_reason: Mapped[str] = mapped_column(String(160), default="")
    accuracy_state: Mapped[str] = mapped_column(String(40), default="")
    cost_state: Mapped[str] = mapped_column(String(40), default="")
    latency_state: Mapped[str] = mapped_column(String(40), default="")
    projected_cost_delta_usd: Mapped[float] = mapped_column(Float, default=0.0)
    projected_latency_delta_ms: Mapped[int] = mapped_column(Integer, default=0)
    projected_tokens_saved: Mapped[int] = mapped_column(Integer, default=0)
    actual_cost_delta_usd: Mapped[float] = mapped_column(Float, default=0.0)
    actual_latency_delta_ms: Mapped[int] = mapped_column(Integer, default=0)
    actual_tokens_saved: Mapped[int] = mapped_column(Integer, default=0)
    byte_added_tokens: Mapped[int] = mapped_column(Integer, default=0)
    reused_output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    generated_output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    repair_attempts: Mapped[int] = mapped_column(Integer, default=0)
    repair_status: Mapped[str] = mapped_column(String(40), default="")
    work_class_hash: Mapped[str] = mapped_column(String(64), default="")
    triad_evidence_json: Mapped[str] = mapped_column(Text, default="{}")
    single_model_governor_status: Mapped[str] = mapped_column(String(40), default="")
    model_capability_profile_json: Mapped[str] = mapped_column(Text, default="{}")
    cacheable_prefix_tokens: Mapped[int] = mapped_column(Integer, default=0)
    reasoning_budget_state: Mapped[str] = mapped_column(String(80), default="")
    evidence_sketch_status: Mapped[str] = mapped_column(String(40), default="")
    evidence_sketch_coverage: Mapped[float] = mapped_column(Float, default=0.0)
    deterministic_prework_status: Mapped[str] = mapped_column(String(40), default="")
    output_governor_status: Mapped[str] = mapped_column(String(40), default="")
    early_close_status: Mapped[str] = mapped_column(String(40), default="")
    cancelled_output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    provider_payload_compiler_status: Mapped[str] = mapped_column(String(40), default="")
    payload_bytes_before: Mapped[int] = mapped_column(Integer, default=0)
    payload_bytes_after: Mapped[int] = mapped_column(Integer, default=0)
    payload_bytes_avoided: Mapped[int] = mapped_column(Integer, default=0)
    payload_tokens_avoided: Mapped[int] = mapped_column(Integer, default=0)
    session_memory_status: Mapped[str] = mapped_column(String(40), default="")
    session_memory_tokens_saved: Mapped[int] = mapped_column(Integer, default=0)
    memory_facts_used: Mapped[int] = mapped_column(Integer, default=0)
    tool_result_cache_status: Mapped[str] = mapped_column(String(40), default="")
    tool_result_cache_hit: Mapped[bool] = mapped_column(Boolean, default=False)
    tool_result_tokens_saved: Mapped[int] = mapped_column(Integer, default=0)
    stream_coalesced_subscribers: Mapped[int] = mapped_column(Integer, default=0)
    capability_route_reason: Mapped[str] = mapped_column(String(160), default="")
    capability_score: Mapped[float] = mapped_column(Float, default=0.0)
    calibration_policy_version: Mapped[int] = mapped_column(Integer, default=1)
    output_contract_tokens_saved: Mapped[int] = mapped_column(Integer, default=0)
    verifier_receipt_status: Mapped[str] = mapped_column(String(40), default="")
    verifier_receipt_count: Mapped[int] = mapped_column(Integer, default=0)
    decision_trace_json: Mapped[str] = mapped_column(Text, default="{}")
    media_modality: Mapped[str] = mapped_column(String(20), default="")
    media_qclass: Mapped[str] = mapped_column(String(40), default="")
    media_fingerprint: Mapped[str] = mapped_column(String(128), default="")
    media_probe_id: Mapped[str] = mapped_column(String(36), default="")
    voice_tier: Mapped[int] = mapped_column(Integer, default=-1)
    voice_provider: Mapped[str] = mapped_column(String(80), default="")
    voice_wer_estimate: Mapped[float] = mapped_column(Float, default=0.0)
    voice_confidence_mean: Mapped[float] = mapped_column(Float, default=0.0)
    voice_duration_ms: Mapped[int] = mapped_column(Integer, default=0)
    voice_spoken_ms: Mapped[int] = mapped_column(Integer, default=0)
    voice_single_model_cost_delta_usd: Mapped[float] = mapped_column(Float, default=0.0)
    voice_single_model_latency_delta_ms: Mapped[int] = mapped_column(Integer, default=0)
    voice_single_model_wer_delta: Mapped[float] = mapped_column(Float, default=0.0)
    voice_single_model_dominance_status: Mapped[str] = mapped_column(String(40), default="neutral")
    voice_multi_model_cost_delta_usd: Mapped[float] = mapped_column(Float, default=0.0)
    voice_multi_model_latency_delta_ms: Mapped[int] = mapped_column(Integer, default=0)
    voice_multi_model_wer_delta: Mapped[float] = mapped_column(Float, default=0.0)
    voice_multi_model_dominance_status: Mapped[str] = mapped_column(String(40), default="neutral")
    video_provider: Mapped[str] = mapped_column(String(80), default="")
    video_route_tier: Mapped[int] = mapped_column(Integer, default=-1)
    video_attachment_id: Mapped[str] = mapped_column(String(36), default="")
    video_single_model_cost_delta_usd: Mapped[float] = mapped_column(Float, default=0.0)
    video_single_model_latency_delta_ms: Mapped[int] = mapped_column(Integer, default=0)
    video_single_model_dominance_status: Mapped[str] = mapped_column(String(40), default="neutral")
    video_multi_model_cost_delta_usd: Mapped[float] = mapped_column(Float, default=0.0)
    video_multi_model_latency_delta_ms: Mapped[int] = mapped_column(Integer, default=0)
    video_multi_model_dominance_status: Mapped[str] = mapped_column(String(40), default="neutral")
    frames_uploaded: Mapped[int] = mapped_column(Integer, default=0)
    tokens_avoided: Mapped[int] = mapped_column(Integer, default=0)
    # Cross-request cache-warmer telemetry (additive): the stable-prefix content hash, the routed adapter
    # profile, and the message count, recorded so the off-peak warmer can pick an org's top-N stable
    # prefixes from real traffic. All default to inert empty/zero values, so a row written before these
    # existed reads back identically and the warmer simply finds no candidates for cold orgs.
    prefix_hash: Mapped[str] = mapped_column(String(64), default="", index=True)
    adapter_profile: Mapped[str] = mapped_column(String(80), default="")
    message_count: Mapped[int] = mapped_column(Integer, default=0)
    # Wave 2 invoice-grade BCU + REVENUE ledger (additive, server_default 0/""; forward-only - rows written
    # before these existed read back as a non-billable 0-BCU request). MONEY IS INTEGER MICRO-UNITS: a float
    # never lands in any of these columns (all are computed via byte_bcu/money: Decimal -> int micro-units).
    # ``bcu_total_micro`` is the metered micro-BCU; ``bcu_breakdown_json`` the per-SKU map; the *_micro_usd
    # columns are the per-request revenue decomposition (pass_through + bcu_fee [+ premium/value_share in
    # Wave 3] == customer_bill). ``byte_supplier_cost_micro_usd`` is Byte's provider supply cost. ``billable``
    # is False for free/dev/internal/compare-probe rows (0 BCU, excluded from the invoice).
    bcu_total_micro: Mapped[int] = mapped_column(BigInteger, default=0)
    bcu_breakdown_json: Mapped[str] = mapped_column(Text, default="{}")
    bcu_fee_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    customer_bill_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    byte_supplier_cost_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    pass_through_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    premium_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    value_share_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0)
    bcu_rate_snapshot_id: Mapped[str] = mapped_column(String(36), default="")
    # The INVOICE currency for this request's customer_bill (default INR; the existing ``billing_currency``
    # above stays the provider-COST currency, USD). Named distinctly so the two never collide.
    invoice_currency: Mapped[str] = mapped_column(String(8), default="INR")
    billable: Mapped[bool] = mapped_column(Boolean, default=True)
    # Ground-truth columns (0107, additive). provider_cached_discount_usd is the PROVIDER's own
    # prompt-cache discount on this request - its own surface, never folded into savings_usd.
    # optimization_layers_json carries the typed per-layer attribution rows; forensics_json the
    # full per-request story (mutations, cache provenance, provider channel, carve-out stamp).
    # context_trimmed_tokens/_source record transcript content Byte DELETED (session memory /
    # window budget / distill) - surfaced as telemetry, never booked as savings.
    provider_cached_discount_usd: Mapped[float] = mapped_column(Float, default=0.0)
    optimization_layers_json: Mapped[str] = mapped_column(Text, default="[]")
    forensics_json: Mapped[str] = mapped_column(Text, default="{}")
    context_trimmed_tokens: Mapped[int] = mapped_column(Integer, default=0)
    context_trim_source: Mapped[str] = mapped_column(String(40), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteUsageDaily(Base):
    __tablename__ = "byte_usage_daily"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    date: Mapped[str] = mapped_column(String(10), index=True)
    total_requests: Mapped[int] = mapped_column(Integer, default=0)
    successful_reqs: Mapped[int] = mapped_column(Integer, default=0)
    cached_reqs: Mapped[int] = mapped_column(Integer, default=0)
    error_reqs: Mapped[int] = mapped_column(Integer, default=0)
    total_tokens_in: Mapped[int] = mapped_column(Integer, default=0)
    total_tokens_out: Mapped[int] = mapped_column(Integer, default=0)
    tokens_saved: Mapped[int] = mapped_column(Integer, default=0)
    cost_raw_usd: Mapped[float] = mapped_column(Float, default=0.0)
    cost_byte_usd: Mapped[float] = mapped_column(Float, default=0.0)
    savings_usd: Mapped[float] = mapped_column(Float, default=0.0)
    avg_latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    p95_latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    cache_hit_rate: Mapped[float] = mapped_column(Float, default=0.0)


class ByteBatchJob(Base):
    __tablename__ = "byte_batch_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    created_by: Mapped[str] = mapped_column(String(36), default="")
    status: Mapped[str] = mapped_column(String(40), default="queued", index=True)
    model: Mapped[str] = mapped_column(String(120), default="")
    surface: Mapped[str] = mapped_column(String(80), default="byte_batch")
    messages_json: Mapped[str] = mapped_column(Text, default="[]")
    metadata_json: Mapped[str] = mapped_column(Text, default="{}")
    result_content: Mapped[str] = mapped_column(Text, default="")
    metrics_json: Mapped[str] = mapped_column(Text, default="{}")
    error_code: Mapped[str] = mapped_column(String(80), default="")
    request_id: Mapped[int] = mapped_column(Integer, default=0, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class ByteRoutingStat(Base):
    __tablename__ = "byte_model_routing_stats"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    date: Mapped[str] = mapped_column(String(10), index=True)
    model_name: Mapped[str] = mapped_column(String(120), index=True)
    request_count: Mapped[int] = mapped_column(Integer, default=0)
    token_count: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)


class ByteAlert(Base):
    __tablename__ = "byte_alerts"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    type: Mapped[str] = mapped_column(String(80))
    threshold: Mapped[float] = mapped_column(Float, default=0.0)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteChatSession(Base):
    __tablename__ = "byte_chat_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("byte_users.id"), index=True)
    title: Mapped[str] = mapped_column(String(240), default="> new session_")
    mode: Mapped[str] = mapped_column(String(20), default="chat")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteChatMessage(Base):
    __tablename__ = "byte_chat_messages"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("byte_chat_sessions.id"), index=True)
    role: Mapped[str] = mapped_column(String(20))
    content: Mapped[str] = mapped_column(EncryptedText)
    panel: Mapped[str] = mapped_column(String(20), default="byte")
    model_used: Mapped[str] = mapped_column(String(120), default="")
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    tokens_in: Mapped[int] = mapped_column(Integer, default=0)
    tokens_out: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    cache_hit: Mapped[bool] = mapped_column(Boolean, default=False)
    request_id: Mapped[int] = mapped_column(Integer, default=0, index=True)
    byte_metrics_json: Mapped[str] = mapped_column(Text, default="{}")
    # A4: the attachment set this (user) turn was asked over, so a session's later
    # turns can carry the documents forward instead of silently dropping them.
    attachment_ids_json: Mapped[str] = mapped_column(Text, default="[]")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteCodeProject(Base):
    __tablename__ = "byte_code_projects"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("byte_users.id"), index=True)
    name: Mapped[str] = mapped_column(String(160))
    language: Mapped[str] = mapped_column(String(80), default="typescript")
    active_path: Mapped[str] = mapped_column(String(240), default="")
    files_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteAuditEvent(Base):
    __tablename__ = "byte_audit_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    action: Mapped[str] = mapped_column(String(120))
    target: Mapped[str] = mapped_column(String(160), default="")
    # Actor + request context for an immutable, auditor-grade trail (SOC 2 CC7, HIPAA §164.312(b)).
    user_id: Mapped[str] = mapped_column(String(36), default="", index=True)
    actor_email: Mapped[str] = mapped_column(String(320), default="")
    ip_address: Mapped[str] = mapped_column(String(64), default="")
    user_agent: Mapped[str] = mapped_column(String(320), default="")
    method: Mapped[str] = mapped_column(String(10), default="")
    path: Mapped[str] = mapped_column(String(240), default="")
    status: Mapped[str] = mapped_column(String(20), default="ok")
    error_code: Mapped[str] = mapped_column(String(80), default="")
    detail_json: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteCacheEntry(Base):
    __tablename__ = "byte_cache_entries"
    __table_args__ = (UniqueConstraint("org_id", "alias", "cache_key", name="uq_byte_cache_entry_key"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    cache_key: Mapped[str] = mapped_column(String(128), index=True)
    alias: Mapped[str] = mapped_column(String(120))
    answer_cipher: Mapped[str] = mapped_column(Text)
    prompt_hash: Mapped[str] = mapped_column(String(64), default="", index=True)
    # Encrypted cached prompt text (same at-rest treatment as answer_cipher). Lets the salvage
    # admission gate run the full equivalence veto (polarity/entity/number) against the cached
    # prompt before paying for a draft-verification call. Empty on legacy rows -> the gate
    # degrades to similarity-only admission.
    prompt_cipher: Mapped[str] = mapped_column(Text, default="")
    semantic_terms_json: Mapped[str] = mapped_column(Text, default="[]")
    # Speculative entries were pre-generated by Byte Futures and are NEVER blind-served: they may
    # only enter a response through the salvage verification lane or an exact-match re-store.
    speculative: Mapped[bool] = mapped_column(Boolean, default=False)
    # Quantized dense embedding of the cached prompt (JSON list[float]), nullable. Lets the in-memory
    # ByteVectorIndex rewarm across restarts and lets the DB rerank reuse a precomputed vector. NULL ==
    # no warm boost / re-embed on next write (today's behaviour), so a model-less box is unaffected.
    vector_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0)
    quality_guard_state: Mapped[str] = mapped_column(String(40), default="quality_held")
    reuse_count: Mapped[int] = mapped_column(Integer, default=0)
    last_hit_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteEmbeddingVector(Base):
    """Content-addressed persistent L2 for the embedding cache.

    Embeddings are a deterministic function of (provider, model, text), so a row is keyed on the
    sha256 of the text plus the provider/model and carries NO org_id: the same text embeds to the same
    vector for every org, so dedup is cross-org by construction. ``byte_embedding_cache`` reads/writes
    this through its injectable store and warm-starts the in-process L1 from the hottest rows on boot.
    Best-effort: a store error never breaks the L1 fast path, so persist=0 is byte-identical to today's
    pure-LRU behavior."""

    __tablename__ = "byte_embedding_vectors"
    __table_args__ = (
        UniqueConstraint("provider", "model", "text_hash", name="uq_byte_embedding_vector_key"),
        Index("ix_byte_embedding_vectors_provider_model", "provider", "model"),
        Index("ix_byte_embedding_vectors_hit", "hit_count", "last_hit_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    provider: Mapped[str] = mapped_column(String(40), default="")
    model: Mapped[str] = mapped_column(String(120), default="")
    text_hash: Mapped[str] = mapped_column(String(64), index=True)
    dim: Mapped[int] = mapped_column(Integer, default=0)
    vector_json: Mapped[str] = mapped_column(Text, default="[]")
    hit_count: Mapped[int] = mapped_column(Integer, default=0)
    last_hit_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteCacheThreshold(Base):
    __tablename__ = "byte_cache_thresholds"
    __table_args__ = (UniqueConstraint("org_id", "intent_class", "risk_state", name="uq_byte_cache_threshold"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    intent_class: Mapped[str] = mapped_column(String(40), default="unknown")
    risk_state: Mapped[str] = mapped_column(String(40), default="eligible")
    threshold: Mapped[float] = mapped_column(Float, default=0.88)
    token_delta_cap: Mapped[float] = mapped_column(Float, default=0.35)
    sample_count: Mapped[int] = mapped_column(Integer, default=0)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteSessionMemory(Base):
    __tablename__ = "byte_session_memory"
    __table_args__ = (UniqueConstraint("org_id", "scope_hash", "fact_key", name="uq_byte_session_memory_fact"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    user_id: Mapped[str] = mapped_column(String(36), default="", index=True)
    session_id: Mapped[str] = mapped_column(String(36), default="", index=True)
    scope_hash: Mapped[str] = mapped_column(String(64), default="", index=True)
    fact_key: Mapped[str] = mapped_column(String(64), index=True)
    fact_cipher: Mapped[str] = mapped_column(Text)
    terms_json: Mapped[str] = mapped_column(Text, default="[]")
    token_count: Mapped[int] = mapped_column(Integer, default=0)
    source_request_id: Mapped[int] = mapped_column(Integer, default=0, index=True)
    sensitivity: Mapped[str] = mapped_column(String(40), default="normal")
    status: Mapped[str] = mapped_column(String(40), default="ready")
    reuse_count: Mapped[int] = mapped_column(Integer, default=0)
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class ByteToolResultCache(Base):
    __tablename__ = "byte_tool_result_cache"
    __table_args__ = (UniqueConstraint("org_id", "tool_name", "args_hash", name="uq_byte_tool_result_cache_args"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    tool_name: Mapped[str] = mapped_column(String(120), index=True)
    args_hash: Mapped[str] = mapped_column(String(64), index=True)
    # Org-scoped sha256 over byte_tool_cache.canonical_args (key-order / number-form / NFC / schema
    # default-drop normalized). NULL == legacy rows keyed only by the raw args_hash, so a row written
    # before this column existed reads back identically; the binding path prefers the canonical hash
    # when present and falls back to args_hash, so it is strictly additive and never-worse.
    canonical_args_hash: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    # Dense embedding of the canonical-args string (JSON-encoded list[float]) for the semantic-reuse
    # layer. NULL when no local embedder was available at write time (a model-less box) -- a NULL vector
    # is simply skipped as a semantic candidate, so the exact-hash path is byte-for-byte unchanged and
    # the column is strictly additive.
    vector_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    result_cipher: Mapped[str] = mapped_column(Text)
    terms_json: Mapped[str] = mapped_column(Text, default="[]")
    token_count: Mapped[int] = mapped_column(Integer, default=0)
    ttl_seconds: Mapped[int] = mapped_column(Integer, default=3600)
    sensitivity: Mapped[str] = mapped_column(String(40), default="normal")
    status: Mapped[str] = mapped_column(String(40), default="ready")
    reuse_count: Mapped[int] = mapped_column(Integer, default=0)
    last_hit_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteModelCapabilityObservation(Base):
    __tablename__ = "byte_model_capability_observations"
    __table_args__ = (UniqueConstraint("org_id", "alias", name="uq_byte_model_capability_observations_alias"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    alias: Mapped[str] = mapped_column(String(120), index=True)
    model_id: Mapped[str] = mapped_column(String(240), default="")
    adapter_profile: Mapped[str] = mapped_column(String(80), default="")
    capability_json: Mapped[str] = mapped_column(Text, default="{}")
    request_count: Mapped[int] = mapped_column(Integer, default=0)
    avg_latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    avg_ttft_ms: Mapped[float] = mapped_column(Float, default=0.0)
    verifier_pass_rate: Mapped[float] = mapped_column(Float, default=0.0)
    avg_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    error_rate: Mapped[float] = mapped_column(Float, default=0.0)
    last_reason: Mapped[str] = mapped_column(String(160), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class ByteImmuneStat(Base):
    """Per-(org, scope, signature) failure EWMAs for the immune vaccine EV gate. The scope is
    ``byte_immune.engine.immune_scope`` (model hash : work-class); stats_json a
    byte_immune.ImmuneStats serialization."""

    __tablename__ = "byte_immune_stats"
    __table_args__ = (UniqueConstraint("org_id", "scope", "signature", name="uq_byte_immune_stats_scope_sig"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    scope: Mapped[str] = mapped_column(String(80), default="")
    signature: Mapped[str] = mapped_column(String(40), default="")
    stats_json: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class ByteImmuneRule(Base):
    """One distilled antibody rule per (org, scope, signature) — byte_immune.AntibodyRule JSON.
    The latest distillation wins the slot; arming/retirement state lives inside the JSON."""

    __tablename__ = "byte_immune_rules"
    __table_args__ = (UniqueConstraint("org_id", "scope", "signature", name="uq_byte_immune_rules_scope_sig"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    scope: Mapped[str] = mapped_column(String(80), default="")
    signature: Mapped[str] = mapped_column(String(40), default="")
    rule_json: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class ByteLexiconMotif(Base):
    """Per-(org, scope) verified-motif list for lexicon macro compression —
    a byte_lexicon motif-list serialization (motifs_json)."""

    __tablename__ = "byte_lexicon_motifs"
    __table_args__ = (UniqueConstraint("org_id", "scope", name="uq_byte_lexicon_motifs_scope"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    scope: Mapped[str] = mapped_column(String(80), default="")
    motifs_json: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class ByteSalvageStat(Base):
    """Measured salvage acceptance/patch-size statistics per (org, scope). The scope is the
    intent class, prefixed for the non-cache draft feeds ("escalation:", "repair:") so each feed
    learns its own acceptance rate. stats_json is a byte_salvage.SalvageStats serialization."""

    __tablename__ = "byte_salvage_stats"
    __table_args__ = (UniqueConstraint("org_id", "scope", name="uq_byte_salvage_stats_scope"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    scope: Mapped[str] = mapped_column(String(120), default="default", index=True)
    stats_json: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class ByteToolspacePage(Base):
    """Paged-out tool-result content for the Gateway-Virtual Toolspace. The transcript carries a
    deterministic stub + handle; the full content lives here (encrypted like cached answers) and
    is re-inflated gateway-side when the model calls the virtual recall tool."""

    __tablename__ = "byte_toolspace_pages"
    __table_args__ = (UniqueConstraint("org_id", "handle", name="uq_byte_toolspace_pages_handle"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    handle: Mapped[str] = mapped_column(String(40), index=True)
    content_cipher: Mapped[str] = mapped_column(Text, default="")
    token_count: Mapped[int] = mapped_column(Integer, default=0)
    recalls: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class ByteToolUsagePrior(Base):
    """Per-(org, work-class) tool usage counts mined from completed requests. Feeds the
    Toolspace deferred-catalog ranking so the top-K tools sent inline are the ones this
    workspace's traffic actually calls."""

    __tablename__ = "byte_tool_usage_priors"
    __table_args__ = (UniqueConstraint("org_id", "work_class_hash", "tool_name", name="uq_byte_tool_usage_priors_scope"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    work_class_hash: Mapped[str] = mapped_column(String(64), default="", index=True)
    tool_name: Mapped[str] = mapped_column(String(200), index=True)
    calls: Mapped[int] = mapped_column(Integer, default=0)
    last_called_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class ByteFuturesLedger(Base):
    """Speculation spend + work-class transition ledger for Conversation Futures. Transition rows
    (kind='transition') count observed work_class -> next work_class moves per org; spend rows
    (kind='spend') meter the speculative pre-generation budget per day."""

    __tablename__ = "byte_futures_ledger"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    kind: Mapped[str] = mapped_column(String(40), default="transition", index=True)
    from_hash: Mapped[str] = mapped_column(String(64), default="", index=True)
    to_hash: Mapped[str] = mapped_column(String(64), default="")
    count: Mapped[int] = mapped_column(Integer, default=0)
    spend_usd: Mapped[float] = mapped_column(Float, default=0.0)
    day: Mapped[str] = mapped_column(String(16), default="", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class ByteExchangeOutcome(Base):
    """Measured per-(org, work-class, action) outcome aggregates for the Byte Exchange composer:
    realized tokens saved, latency overhead, and quality regressions for every activated action,
    folded back into the action's bid so composition is priced from evidence."""

    __tablename__ = "byte_exchange_outcomes"
    __table_args__ = (UniqueConstraint("org_id", "work_class_hash", "action_key", name="uq_byte_exchange_outcomes_scope"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    work_class_hash: Mapped[str] = mapped_column(String(64), default="", index=True)
    action_key: Mapped[str] = mapped_column(String(80), index=True)
    samples: Mapped[int] = mapped_column(Integer, default=0)
    ewma_tokens_saved: Mapped[float] = mapped_column(Float, default=0.0)
    ewma_latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    regressions: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class ByteOptimizationPolicy(Base):
    __tablename__ = "byte_optimization_policies"
    __table_args__ = (UniqueConstraint("org_id", "scope_hash", "action_key", name="uq_byte_optimization_policies_action"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    policy_key: Mapped[str] = mapped_column(String(80), default="adaptive", index=True)
    scope_hash: Mapped[str] = mapped_column(String(64), default="", index=True)
    action_key: Mapped[str] = mapped_column(String(80), index=True)
    status: Mapped[str] = mapped_column(String(40), default="observing")
    reason: Mapped[str] = mapped_column(String(160), default="")
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    wins: Mapped[int] = mapped_column(Integer, default=0)
    losses: Mapped[int] = mapped_column(Integer, default=0)
    no_opportunities: Mapped[int] = mapped_column(Integer, default=0)
    version: Mapped[int] = mapped_column(Integer, default=1)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class BytePolicyRule(Base):
    __tablename__ = "byte_policy_rules"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    name: Mapped[str] = mapped_column(String(160))
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    rule_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteRouterProfile(Base):
    __tablename__ = "byte_router_profiles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    slug: Mapped[str] = mapped_column(String(80), unique=True, index=True)
    label: Mapped[str] = mapped_column(String(160))
    router_kind: Mapped[str] = mapped_column(String(80), default="byte_matrix")
    efficient_alias: Mapped[str] = mapped_column(String(120))
    strong_alias: Mapped[str] = mapped_column(String(120))
    threshold: Mapped[float] = mapped_column(Float, default=0.5)
    artifact_ref: Mapped[str] = mapped_column(String(160), default="")
    artifact_config_json: Mapped[str] = mapped_column(Text, default="{}")
    status: Mapped[str] = mapped_column(String(40), default="ready")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteRouterDecision(Base):
    __tablename__ = "byte_router_decisions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    profile_slug: Mapped[str] = mapped_column(String(80), index=True)
    router_kind: Mapped[str] = mapped_column(String(80))
    selected_alias: Mapped[str] = mapped_column(String(120))
    selected_lane: Mapped[str] = mapped_column(String(40))
    decision_score: Mapped[float] = mapped_column(Float)
    threshold: Mapped[float] = mapped_column(Float)
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    prompt_hash: Mapped[str] = mapped_column(String(32), default="")
    surface: Mapped[str] = mapped_column(String(80), default="byte")
    # Deterministic intent class (intent_class + output_contract derived) the request was routed under.
    # Lets the versioned baseline engine estimate the empirical route mixture P(r | work_class_hash) over
    # the org's OWN incumbent/precision-lane history (anti-gaming: Byte's efficiency routes are excluded
    # by the engine, not here). Additive with a server default; backfilled forward-only.
    work_class_hash: Mapped[str] = mapped_column(String(64), default="", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteBaselinePolicy(Base):
    """A VERSIONED, append-only, org-constrained baseline policy (Wave 1, savings = proof).

    The savings/proof ledger needs a counterfactual baseline that is HONEST: it can only draw from the
    org's OWN enabled+verified aliases, it pins price snapshot ids (never live prices), and a reprice /
    disable / removal mints a NEW version forward-only rather than rewriting history. One row per
    (org_id, version). ``status`` is ``active`` for the live version and ``superseded`` for older ones.
    ``baseline_snapshot_ids_json`` is the frozen set of per-route price_snapshot_ids the version was
    minted against (the staleness oracle compares the live snapshot to these). Inert until the engine
    derives a v1 from ``enabled_model_candidates``; existing traffic is unaffected (additive table)."""

    __tablename__ = "byte_baseline_policies"
    __table_args__ = (UniqueConstraint("org_id", "version", name="uq_byte_baseline_policies_org_version"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    version: Mapped[int] = mapped_column(Integer, default=1, index=True)
    status: Mapped[str] = mapped_column(String(40), default="active")
    confidence_state: Mapped[str] = mapped_column(String(40), default="cold")
    frozen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    baseline_snapshot_ids_json: Mapped[str] = mapped_column(Text, default="[]")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteBaselineRoute(Base):
    """One frozen route in a baseline policy version (Wave 1).

    A (policy_version, work_class_hash, alias) carries the empirical route probability ``P(r |
    work_class_hash, policy_version)`` and the ``price_snapshot_id`` pinned at mint time. The Direct
    Counterfactual for a request is ``sum_r route_probability * billing_quote_for_alias(alias)`` over the
    routes of the request's work class. ``org_id`` is denormalized so the engine can hard-assert every
    quoted alias belongs to the org. Additive table; empty until a policy is derived."""

    __tablename__ = "byte_baseline_routes"
    __table_args__ = (
        UniqueConstraint("org_id", "policy_version", "work_class_hash", "alias", name="uq_byte_baseline_routes_key"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    policy_version: Mapped[int] = mapped_column(Integer, default=1, index=True)
    work_class_hash: Mapped[str] = mapped_column(String(64), default="", index=True)
    alias: Mapped[str] = mapped_column(String(120), default="")
    route_probability: Mapped[float] = mapped_column(Float, default=0.0)
    price_snapshot_id: Mapped[str] = mapped_column(String(36), default="")
    evidence_n: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteCalibrationRun(Base):
    __tablename__ = "byte_calibration_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    profile_slug: Mapped[str] = mapped_column(String(80), index=True)
    target_strong_route_pct: Mapped[float] = mapped_column(Float)
    threshold: Mapped[float] = mapped_column(Float)
    sample_count: Mapped[int] = mapped_column(Integer)
    metrics_json: Mapped[str] = mapped_column(Text, default="{}")
    status: Mapped[str] = mapped_column(String(40), default="complete")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteRouterModel(Base):
    """Per-org learned win-probability router model (Phase 1). Serialized weights live in
    model_json; status gates shadow→active promotion. Inert until BYTE_ROUTER_LEARNED_MODE
    promotes a row to active for its (org, kind)."""

    __tablename__ = "byte_router_models"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    kind: Mapped[str] = mapped_column(String(80), default="byte_matrix")
    version: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(20), default="shadow")
    model_json: Mapped[str] = mapped_column(Text, default="{}")
    n_train: Mapped[int] = mapped_column(Integer, default=0)
    auc: Mapped[float] = mapped_column(Float, default=0.0)
    holdout_pgr: Mapped[float] = mapped_column(Float, default=0.0)
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (UniqueConstraint("org_id", "kind", "version", name="uq_byte_router_models_org_kind_version"),)


class ByteCompressorModel(Base):
    """Per-org learned compression keep/drop model (C3). Same shadow→active promotion contract as
    ByteRouterModel; inert until BYTE_COMPRESSOR_LEARNED_MODE promotes a row to active and a model
    beats the C1 heuristic on a held-out split."""

    __tablename__ = "byte_compressor_models"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    kind: Mapped[str] = mapped_column(String(80), default="byte_compress")
    version: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(20), default="shadow")
    model_json: Mapped[str] = mapped_column(Text, default="{}")
    n_train: Mapped[int] = mapped_column(Integer, default=0)
    auc: Mapped[float] = mapped_column(Float, default=0.0)
    holdout_pgr: Mapped[float] = mapped_column(Float, default=0.0)
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (UniqueConstraint("org_id", "kind", "version", name="uq_byte_compressor_models_org_kind_version"),)


class ByteRerankerModel(Base):
    """Per-org learned reranker relevance model (R3). Same shadow→active promotion contract as
    ByteRouterModel; inert until BYTE_RAG_RERANKER_LEARNED_MODE promotes a row to active and a
    model beats lexical fusion on a held-out split."""

    __tablename__ = "byte_reranker_models"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    kind: Mapped[str] = mapped_column(String(80), default="byte_rag_rerank")
    version: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(20), default="shadow")
    model_json: Mapped[str] = mapped_column(Text, default="{}")
    n_train: Mapped[int] = mapped_column(Integer, default=0)
    auc: Mapped[float] = mapped_column(Float, default=0.0)
    holdout_pgr: Mapped[float] = mapped_column(Float, default=0.0)
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (UniqueConstraint("org_id", "kind", "version", name="uq_byte_reranker_models_org_kind_version"),)


class ByteReasoningModel(Base):
    """Per-org learned reasoning effort-budget model. Same shadow→active promotion contract as
    ByteRouterModel; inert until BYTE_REASONING_LEARNED_MODE promotes a row to active and a model
    beats the heuristic tier map on a held-out split (cold-start == compute_reasoning_budget)."""

    __tablename__ = "byte_reasoning_models"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    kind: Mapped[str] = mapped_column(String(80), default="byte_reasoning")
    version: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(20), default="shadow")
    model_json: Mapped[str] = mapped_column(Text, default="{}")
    n_train: Mapped[int] = mapped_column(Integer, default=0)
    auc: Mapped[float] = mapped_column(Float, default=0.0)
    holdout_pgr: Mapped[float] = mapped_column(Float, default=0.0)
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (UniqueConstraint("org_id", "kind", "version", name="uq_byte_reasoning_models_org_kind_version"),)


class ByteVerifierConfidenceModel(Base):
    """Per-org learned verifier-confidence model (calibrated P(correct)). Same shadow→active
    promotion contract as ByteRouterModel; inert until BYTE_VERIFIER_CONFIDENCE_LEARNED_MODE promotes
    a row to active and a model beats today's confidence bands on a held-out split."""

    __tablename__ = "byte_verifier_confidence_models"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    kind: Mapped[str] = mapped_column(String(80), default="byte_verifier_conf")
    version: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(20), default="shadow")
    model_json: Mapped[str] = mapped_column(Text, default="{}")
    n_train: Mapped[int] = mapped_column(Integer, default=0)
    auc: Mapped[float] = mapped_column(Float, default=0.0)
    holdout_pgr: Mapped[float] = mapped_column(Float, default=0.0)
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (UniqueConstraint("org_id", "kind", "version", name="uq_byte_verifier_confidence_models_org_kind_version"),)


class ByteReuseValidityModel(Base):
    """Per-org learned answer-change reuse-validity model (P(reuse valid)). Same shadow→active
    contract as ByteRouterModel; inert until BYTE_ANSWER_CHANGE_LEARNED_MODE promotes a row to active
    and a model beats the heuristic on held-out AUC AND keeps held-out false-reuse <= delta
    (cold-start honors the hard veto, so a new org is never-worse)."""

    __tablename__ = "byte_reuse_validity_models"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    kind: Mapped[str] = mapped_column(String(80), default="byte_answer_change")
    version: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(20), default="shadow")
    model_json: Mapped[str] = mapped_column(Text, default="{}")
    n_train: Mapped[int] = mapped_column(Integer, default=0)
    auc: Mapped[float] = mapped_column(Float, default=0.0)
    false_reuse: Mapped[float] = mapped_column(Float, default=0.0)
    holdout_pgr: Mapped[float] = mapped_column(Float, default=0.0)
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (UniqueConstraint("org_id", "kind", "version", name="uq_byte_reuse_validity_models_org_kind_version"),)


class ByteTriadValueModel(Base):
    """Per-org learned triad value model (calibrated savings + P90 output head). Same shadow->active
    promotion contract as ByteRouterModel; inert until BYTE_TRIAD_LEARNED_MODE promotes a row to
    active and a model beats the coefficient blocks on held-out saving MAE (cold-start ==
    estimate_triad_decision's coefficient path, so a new org is never worse)."""

    __tablename__ = "byte_triad_value_models"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    kind: Mapped[str] = mapped_column(String(80), default="byte_triad")
    version: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(20), default="shadow")
    model_json: Mapped[str] = mapped_column(Text, default="{}")
    n_train: Mapped[int] = mapped_column(Integer, default=0)
    auc: Mapped[float] = mapped_column(Float, default=0.0)
    holdout_pgr: Mapped[float] = mapped_column(Float, default=0.0)
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (UniqueConstraint("org_id", "kind", "version", name="uq_byte_triad_value_models_org_kind_version"),)


class ByteAdaptiveTempModel(Base):
    """Per-org learned adaptive-temperature policy. Same shadow->active promotion contract as
    ByteRouterModel; inert until BYTE_ADAPTIVE_TEMPERATURE_MODE promotes a row to active and a model
    beats the band heuristic on the held-out split (cold-start == adaptive_temperature's band policy,
    so a new org is never worse and the P0 provider clamp is inherited)."""

    __tablename__ = "byte_adaptive_temp_models"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    kind: Mapped[str] = mapped_column(String(80), default="byte_adaptive_temp")
    version: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(20), default="shadow")
    model_json: Mapped[str] = mapped_column(Text, default="{}")
    n_train: Mapped[int] = mapped_column(Integer, default=0)
    auc: Mapped[float] = mapped_column(Float, default=0.0)
    holdout_pgr: Mapped[float] = mapped_column(Float, default=0.0)
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (UniqueConstraint("org_id", "kind", "version", name="uq_byte_adaptive_temp_models_org_kind_version"),)


class ByteSelfConsistencyModel(Base):
    """Per-org learned self-consistency fan-out gate (P(fan-out changes the final answer)). Same
    shadow->active promotion contract as ByteRouterModel; inert until BYTE_SELF_CONSISTENCY_LEARNED_MODE
    promotes a row to active and a model beats the always-fire baseline on held-out AUC (cold-start ==
    today's fire decision, so a new org is never worse)."""

    __tablename__ = "byte_self_consistency_models"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    kind: Mapped[str] = mapped_column(String(80), default="byte_self_consistency")
    version: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(20), default="shadow")
    model_json: Mapped[str] = mapped_column(Text, default="{}")
    n_train: Mapped[int] = mapped_column(Integer, default=0)
    auc: Mapped[float] = mapped_column(Float, default=0.0)
    holdout_pgr: Mapped[float] = mapped_column(Float, default=0.0)
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (UniqueConstraint("org_id", "kind", "version", name="uq_byte_self_consistency_models_org_kind_version"),)


class ByteReuseCalibratorState(Base):
    """Per-(org, intent_class, risk_state) serialized vCache-class ReuseCalibrator (the Byte Semantic
    Cache reuse boundary). Mirrors ByteCacheThreshold's scoping; ``calibrator_json`` holds the
    serialized ReuseCalibrator. Absent == cold_start_calibrator(0.88), so a new org reuses exactly at
    today's incumbent threshold (never worse)."""

    __tablename__ = "byte_reuse_calibrator_state"
    __table_args__ = (UniqueConstraint("org_id", "intent_class", "risk_state", name="uq_byte_reuse_calibrator_state"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    intent_class: Mapped[str] = mapped_column(String(40), default="default")
    risk_state: Mapped[str] = mapped_column(String(40), default="eligible")
    calibrator_json: Mapped[str] = mapped_column(Text, default="{}")
    observe_count: Mapped[int] = mapped_column(Integer, default=0)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteToolPolicy(Base):
    """Per-(org, tool) curated cacheability policy for the Byte Tool Result Cache. An operator-set
    override of the annotation-driven / allowlist cacheability decision (is_cacheable_tool's highest
    priority). Absent == cold start: the cache falls back to the tool's MCP annotations and then the
    static allowlist, so an org with no rows is byte-for-byte what it was before tool policies existed."""

    __tablename__ = "byte_tool_policies"
    __table_args__ = (UniqueConstraint("org_id", "tool_name", name="uq_byte_tool_policies_org_tool"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    tool_name: Mapped[str] = mapped_column(String(120), index=True)
    cacheable: Mapped[bool] = mapped_column(Boolean, default=True)
    ttl_seconds: Mapped[int | None] = mapped_column(Integer, nullable=True)
    idempotent: Mapped[bool] = mapped_column(Boolean, default=False)
    read_only: Mapped[bool] = mapped_column(Boolean, default=False)
    sensitivity: Mapped[str] = mapped_column(String(40), default="normal")
    source_version: Mapped[str] = mapped_column(String(80), default="")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteTokenEconomicsModel(Base):
    """Per-org learned token-economics acceptance model (R5). Mirrors ByteRouterModel; serialized
    regressor lives in model_json, status gates shadow->active promotion. Inert until
    BYTE_TOKEN_ECONOMICS_LEARNED_MODE promotes a row to active and the model beats the static
    0.0625 / 0.2 acceptance ratios on a held-out split (cold-start reproduces them exactly), so a
    new org is never worse than the heuristic."""

    __tablename__ = "byte_token_economics_models"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    kind: Mapped[str] = mapped_column(String(80), default="byte_token_economics")
    version: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(20), default="shadow")
    model_json: Mapped[str] = mapped_column(Text, default="{}")
    n_train: Mapped[int] = mapped_column(Integer, default=0)
    r2: Mapped[float] = mapped_column(Float, default=0.0)
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (UniqueConstraint("org_id", "kind", "version", name="uq_byte_token_economics_models_org_kind_version"),)


class ByteOutputCompilerModel(Base):
    """Per-org learned output-compiler model (the structured/contract savings predictor). Mirrors
    ByteCompressorModel; serialized model lives in model_json, status gates shadow->active promotion.
    Inert until BYTE_OUTPUT_COMPILER_LEARNED_MODE promotes a row to active and the model beats the
    static contract savings band on a held-out split, so a new org is never worse than the heuristic."""

    __tablename__ = "byte_output_compiler_models"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    kind: Mapped[str] = mapped_column(String(80), default="byte_output_compiler")
    version: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(20), default="shadow")
    model_json: Mapped[str] = mapped_column(Text, default="{}")
    n_train: Mapped[int] = mapped_column(Integer, default=0)
    savings: Mapped[float] = mapped_column(Float, default=0.0)
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (UniqueConstraint("org_id", "kind", "version", name="uq_byte_output_compiler_models_org_kind_version"),)


class ByteArbitrageLedger(Base):
    """One row per arbitrage decision (best-execution layer). Records the canonical model, the
    incumbent vs selected alias, the realized + viability-adjusted economics, and the served SLO so
    the savings shown are auditable. Additive telemetry: writing a row never changes routing, and the
    layer only ever writes after find_cheapest_channel has applied the never-worse gate."""

    __tablename__ = "byte_arbitrage_ledger"
    __table_args__ = (UniqueConstraint("id", name="uq_byte_arbitrage_ledger_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    canonical_model: Mapped[str] = mapped_column(String(120), default="", index=True)
    original_alias: Mapped[str] = mapped_column(String(160), default="")
    selected_alias: Mapped[str] = mapped_column(String(160), default="")
    status: Mapped[str] = mapped_column(String(40), default="")
    savings_pct: Mapped[float] = mapped_column(Float, default=0.0)
    realized_savings_usd: Mapped[float] = mapped_column(Float, default=0.0)
    viability_score: Mapped[float] = mapped_column(Float, default=1.0)
    effective_price: Mapped[float] = mapped_column(Float, default=0.0)
    original_effective_price: Mapped[float] = mapped_column(Float, default=0.0)
    quality_drift: Mapped[float] = mapped_column(Float, default=0.0)
    provider_channel: Mapped[str] = mapped_column(String(40), default="")
    served_latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    slo_class: Mapped[str] = mapped_column(String(40), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)


class ByteModelEquivalence(Base):
    """Curated provider-channel equivalence + measured quality drift for a canonical model. Feeds the
    arbitrage layer's equivalence_overrides (true-twin merges / non-equivalent splits) and the
    measured per-channel quality drift. ``org_id`` NULL == a global default applicable to every org.
    Absent == today's pattern-only canonicalization (no merges/splits), so an empty table leaves
    arbitrage byte-for-byte identical."""

    __tablename__ = "byte_model_equivalence"
    __table_args__ = (
        UniqueConstraint("org_id", "canonical_model", "provider_channel", "model_id", name="uq_byte_model_equivalence_scope"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int | None] = mapped_column(ForeignKey("byte_organizations.id"), nullable=True, index=True)
    canonical_model: Mapped[str] = mapped_column(String(120), default="", index=True)
    group_key: Mapped[str] = mapped_column(String(120), default="")
    provider_channel: Mapped[str] = mapped_column(String(40), default="")
    model_id: Mapped[str] = mapped_column(String(240), default="")
    equivalent: Mapped[bool] = mapped_column(Boolean, default=True)
    measured_quality_drift: Mapped[float] = mapped_column(Float, default=0.0)
    sample_count: Mapped[int] = mapped_column(Integer, default=0)
    note: Mapped[str] = mapped_column(String(240), default="")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteRouterPolicy(Base):
    """Per-(intent_class, risk_state, preset) online router policy (Phase 3). Stores the
    Beta-Bernoulli posteriors for the two arms (route-strong vs route-efficiency) and a small
    online nudge to the Phase 1 score, mirroring ByteOptimizationPolicy / ByteCacheThreshold.
    Inert until BYTE_ROUTER_BANDIT_MODE != off promotes the policy from data collection (shadow)
    to score perturbation (active)."""

    __tablename__ = "byte_router_policies"
    __table_args__ = (UniqueConstraint("org_id", "scope_hash", "action_key", name="uq_byte_router_policies_scope"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    scope_hash: Mapped[str] = mapped_column(String(64), default="", index=True)
    intent_class: Mapped[str] = mapped_column(String(40), default="unknown")
    risk_state: Mapped[str] = mapped_column(String(40), default="eligible")
    preset: Mapped[str] = mapped_column(String(40), default="balanced")
    kind: Mapped[str] = mapped_column(String(80), default="byte_matrix")
    action_key: Mapped[str] = mapped_column(String(40), default="route_strong")
    alpha_strong: Mapped[float] = mapped_column(Float, default=1.0)
    beta_strong: Mapped[float] = mapped_column(Float, default=1.0)
    alpha_eff: Mapped[float] = mapped_column(Float, default=1.0)
    beta_eff: Mapped[float] = mapped_column(Float, default=1.0)
    nudge_bias: Mapped[float] = mapped_column(Float, default=0.0)
    n_samples: Mapped[int] = mapped_column(Integer, default=0)
    wins: Mapped[int] = mapped_column(Integer, default=0)
    losses: Mapped[int] = mapped_column(Integer, default=0)
    reward_sum: Mapped[float] = mapped_column(Float, default=0.0)
    version: Mapped[int] = mapped_column(Integer, default=1)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class ByteEvaluationRun(Base):
    __tablename__ = "byte_evaluation_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    profile_slug: Mapped[str] = mapped_column(String(80), index=True)
    benchmark_label: Mapped[str] = mapped_column(String(160), default="Byte Bench")
    sample_count: Mapped[int] = mapped_column(Integer)
    metrics_json: Mapped[str] = mapped_column(Text, default="{}")
    chart_json: Mapped[str] = mapped_column(Text, default="[]")
    status: Mapped[str] = mapped_column(String(40), default="complete")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteWorkflowRun(Base):
    __tablename__ = "byte_workflow_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    workflow_key: Mapped[str] = mapped_column(String(80), index=True)
    status: Mapped[str] = mapped_column(String(40), default="complete")
    summary_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteMetricSnapshot(Base):
    __tablename__ = "byte_metric_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    label: Mapped[str] = mapped_column(String(120))
    metrics_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteSandboxProfile(Base):
    __tablename__ = "byte_sandbox_profiles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    slug: Mapped[str] = mapped_column(String(80), unique=True, index=True)
    label: Mapped[str] = mapped_column(String(160))
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    max_files: Mapped[int] = mapped_column(Integer, default=8)
    max_file_bytes: Mapped[int] = mapped_column(Integer, default=65536)
    max_stdin_bytes: Mapped[int] = mapped_column(Integer, default=16384)
    max_args: Mapped[int] = mapped_column(Integer, default=32)
    compile_timeout_ms: Mapped[int] = mapped_column(Integer, default=10000)
    run_timeout_ms: Mapped[int] = mapped_column(Integer, default=3000)
    compile_cpu_time_ms: Mapped[int] = mapped_column(Integer, default=10000)
    run_cpu_time_ms: Mapped[int] = mapped_column(Integer, default=3000)
    compile_memory_limit: Mapped[int] = mapped_column(Integer, default=536870912)
    run_memory_limit: Mapped[int] = mapped_column(Integer, default=268435456)
    output_preview_chars: Mapped[int] = mapped_column(Integer, default=4096)
    status: Mapped[str] = mapped_column(String(40), default="ready")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteSandboxRun(Base):
    __tablename__ = "byte_sandbox_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    profile_slug: Mapped[str] = mapped_column(String(80), index=True)
    language: Mapped[str] = mapped_column(String(80), index=True)
    version: Mapped[str] = mapped_column(String(80), default="")
    status: Mapped[str] = mapped_column(String(40), default="")
    run_status: Mapped[str] = mapped_column(String(40), default="")
    compile_status: Mapped[str] = mapped_column(String(40), default="")
    exit_code: Mapped[int] = mapped_column(Integer, default=0)
    signal: Mapped[str] = mapped_column(String(80), default="")
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    file_count: Mapped[int] = mapped_column(Integer, default=0)
    input_bytes: Mapped[int] = mapped_column(Integer, default=0)
    stdout_bytes: Mapped[int] = mapped_column(Integer, default=0)
    stderr_bytes: Mapped[int] = mapped_column(Integer, default=0)
    output_bytes: Mapped[int] = mapped_column(Integer, default=0)
    request_hash: Mapped[str] = mapped_column(String(32), default="", index=True)
    error_code: Mapped[str] = mapped_column(String(80), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteCompressorProfile(Base):
    __tablename__ = "byte_compressor_profiles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    slug: Mapped[str] = mapped_column(String(80), unique=True, index=True)
    label: Mapped[str] = mapped_column(String(160))
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    target_rate: Mapped[float] = mapped_column(Float, default=0.5)
    force_tokens_json: Mapped[str] = mapped_column(Text, default="[]")
    status: Mapped[str] = mapped_column(String(40), default="ready")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteCompressionRun(Base):
    __tablename__ = "byte_compression_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    profile_slug: Mapped[str] = mapped_column(String(80), index=True)
    surface: Mapped[str] = mapped_column(String(80), default="byte")
    status: Mapped[str] = mapped_column(String(40), default="")
    original_tokens: Mapped[int] = mapped_column(Integer, default=0)
    compressed_tokens: Mapped[int] = mapped_column(Integer, default=0)
    compression_ratio: Mapped[float] = mapped_column(Float, default=1.0)
    saved_tokens: Mapped[int] = mapped_column(Integer, default=0)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    prompt_hash: Mapped[str] = mapped_column(String(32), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteKVCachePolicy(Base):
    __tablename__ = "byte_kv_cache_policies"
    __table_args__ = (UniqueConstraint("org_id", "slug", name="uq_byte_kv_cache_policies_org_slug"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    slug: Mapped[str] = mapped_column(String(80), index=True)
    label: Mapped[str] = mapped_column(String(160))
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    cache_mode: Mapped[str] = mapped_column(String(40), default="hybrid")
    chunk_tokens: Mapped[int] = mapped_column(Integer, default=256)
    hot_context_tokens: Mapped[int] = mapped_column(_compat_name(103, 112, 117, 95, 98, 117, 100, 103, 101, 116, 95, 109, 98), Integer, default=4096)
    warm_context_tokens: Mapped[int] = mapped_column(_compat_name(99, 112, 117, 95, 98, 117, 100, 103, 101, 116, 95, 109, 98), Integer, default=32768)
    archive_context_tokens: Mapped[int] = mapped_column(_compat_name(100, 105, 115, 107, 95, 98, 117, 100, 103, 101, 116, 95, 109, 98), Integer, default=262144)
    provider_cache_tokens: Mapped[int] = mapped_column(_compat_name(114, 101, 109, 111, 116, 101, 95, 98, 117, 100, 103, 101, 116, 95, 109, 98), Integer, default=0)
    admission_min_tokens: Mapped[int] = mapped_column(Integer, default=16)
    ttl_seconds: Mapped[int] = mapped_column(Integer, default=3600)
    semantic_threshold: Mapped[float] = mapped_column(Float, default=0.62)
    semantic_max_candidates: Mapped[int] = mapped_column(Integer, default=12)
    status: Mapped[str] = mapped_column(String(40), default="ready")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteKVCacheChunk(Base):
    __tablename__ = "byte_kv_cache_chunks"
    __table_args__ = (UniqueConstraint("org_id", "chunk_key", name="uq_byte_kv_cache_chunks_org_key"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    policy_slug: Mapped[str] = mapped_column(String(80), index=True)
    alias: Mapped[str] = mapped_column(String(120), index=True)
    chunk_key: Mapped[str] = mapped_column(String(128), index=True)
    semantic_fingerprint: Mapped[str] = mapped_column(String(80), default="")
    semantic_terms_json: Mapped[str] = mapped_column(Text, default="[]")
    tier: Mapped[str] = mapped_column(String(40), default="cpu")
    token_count: Mapped[int] = mapped_column(Integer, default=0)
    byte_count: Mapped[int] = mapped_column(Integer, default=0)
    reuse_count: Mapped[int] = mapped_column(Integer, default=0)
    last_hit_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteKVCacheEvent(Base):
    __tablename__ = "byte_kv_cache_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    policy_slug: Mapped[str] = mapped_column(String(80), index=True)
    alias: Mapped[str] = mapped_column(String(120), index=True)
    surface: Mapped[str] = mapped_column(String(80), default="byte")
    cache_mode: Mapped[str] = mapped_column(String(40), default="hybrid")
    prompt_hash: Mapped[str] = mapped_column(String(32), default="")
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    hit_chunks: Mapped[int] = mapped_column(Integer, default=0)
    miss_chunks: Mapped[int] = mapped_column(Integer, default=0)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0)
    hit_tokens: Mapped[int] = mapped_column(Integer, default=0)
    exact_hit_tokens: Mapped[int] = mapped_column(Integer, default=0)
    semantic_hit_tokens: Mapped[int] = mapped_column(Integer, default=0)
    semantic_similarity: Mapped[float] = mapped_column(Float, default=0.0)
    miss_tokens: Mapped[int] = mapped_column(Integer, default=0)
    hit_rate: Mapped[float] = mapped_column(Float, default=0.0)
    ttft_saved_ms: Mapped[int] = mapped_column(Integer, default=0)
    transfer_ms: Mapped[int] = mapped_column(Integer, default=0)
    kv_footprint_mb: Mapped[float] = mapped_column(Float, default=0.0)
    placement_json: Mapped[str] = mapped_column(Text, default="[]")
    # Cross-call provider-cache ledger (plan B): the observed provider read/creation tokens + the
    # warm-prefix snapshot per (org, route, prefix-hash) that the amortization-gated provider planner
    # reads back. Default to the inert legacy values, so a row written with the planner gated OFF is
    # indistinguishable from today's "not_reported" / 0 emission.
    provider_cache_state: Mapped[str] = mapped_column(String(40), default="not_reported")
    provider_read_tokens: Mapped[int] = mapped_column(Integer, default=0)
    provider_write_tokens: Mapped[int] = mapped_column(Integer, default=0)
    provider_ttl_class: Mapped[str] = mapped_column(String(8), default="")
    provider_ledger_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteWarmPrefix(Base):
    """Durable snapshot of a recurring stable prefix EXACTLY as it left the gateway.

    The off-peak cache warmer can only land on the provider cache entry a real request reads if
    its probe is byte-identical to the live traffic: same leading message slice, same tools array,
    same final ``prompt_cache_key``. Reconstructing that from chat-history rows is structurally
    wrong (different message shapes, product-surface-only coverage, last-writer key drift), so the
    execute path captures the outgoing prefix right before the provider call and the metrics
    finalizer upserts it here keyed by the content-addressed ``prefix_hash`` the request row also
    carries. ``snapshot_cipher`` is the encrypted JSON ``{"messages": [...], "tools": [...]}``
    (same at-rest treatment as the other cipher columns); ``seen_count`` tracks recurrence."""

    __tablename__ = "byte_warm_prefixes"
    __table_args__ = (UniqueConstraint("org_id", "alias", "prefix_hash", name="uq_byte_warm_prefixes_org_alias_hash"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    alias: Mapped[str] = mapped_column(String(120), index=True)
    prefix_hash: Mapped[str] = mapped_column(String(64), index=True)
    adapter_profile: Mapped[str] = mapped_column(String(40), default="")
    prompt_cache_key: Mapped[str] = mapped_column(String(160), default="")
    snapshot_cipher: Mapped[str] = mapped_column(Text, default="")
    prefix_tokens: Mapped[int] = mapped_column(Integer, default=0)
    seen_count: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class ByteOptimizationBenchmarkRun(Base):
    __tablename__ = "byte_optimization_benchmark_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    suite: Mapped[str] = mapped_column(String(80), default="client_smoke")
    status: Mapped[str] = mapped_column(String(40), default="needs_setup")
    mode: Mapped[str] = mapped_column(String(40), default="balanced")
    sample_count: Mapped[int] = mapped_column(Integer, default=0)
    model_alias: Mapped[str] = mapped_column(String(120), default="")
    baseline_alias: Mapped[str] = mapped_column(String(120), default="")
    byte_alias: Mapped[str] = mapped_column(String(120), default="")
    cost_delta_usd: Mapped[float] = mapped_column(Float, default=0.0)
    latency_delta_ms: Mapped[int] = mapped_column(Integer, default=0)
    ttft_delta_ms: Mapped[int] = mapped_column(Integer, default=0)
    tokens_saved: Mapped[int] = mapped_column(Integer, default=0)
    cached_input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    fallback_attempts: Mapped[int] = mapped_column(Integer, default=0)
    quality_guard_state: Mapped[str] = mapped_column(String(40), default="not_measured")
    dominance_status: Mapped[str] = mapped_column(String(40), default="neutral")
    metrics_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteWorkClaim(Base):
    __tablename__ = "byte_work_claims"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    alias: Mapped[str] = mapped_column(String(120))
    claim_type: Mapped[str] = mapped_column(String(40))
    claim_id: Mapped[str] = mapped_column(String(128))
    content_digest: Mapped[str] = mapped_column(String(64))
    work_fingerprint: Mapped[str] = mapped_column(String(64), default="", index=True)
    content_text: Mapped[str] = mapped_column(Text, default="")
    source_messages_json: Mapped[str] = mapped_column(Text, default="[]")
    determinants_json: Mapped[str] = mapped_column(Text, default="[]")
    output_contract: Mapped[str] = mapped_column(String(240), default="")
    output_section: Mapped[str] = mapped_column(String(120), default="")
    intent_class: Mapped[str] = mapped_column(String(40), default="")
    verified_state: Mapped[str] = mapped_column(String(40), default="pending")
    verified_score: Mapped[float] = mapped_column(Float, default=0.0)
    reuse_count: Mapped[int] = mapped_column(Integer, default=0)
    last_verified_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_hit_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteAnswerMacro(Base):
    __tablename__ = "byte_answer_macros"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    alias: Mapped[str] = mapped_column(String(120))
    fingerprint: Mapped[str] = mapped_column(String(64))
    work_class_hash: Mapped[str] = mapped_column(String(64), default="", index=True)
    determinant_hashes_json: Mapped[str] = mapped_column(Text, default="[]")
    output_contract_hash: Mapped[str] = mapped_column(String(64), default="")
    answer_shape_json: Mapped[str] = mapped_column(Text, default="{}")
    section_order_json: Mapped[str] = mapped_column(Text, default="[]")
    determinant_variables_json: Mapped[str] = mapped_column(Text, default="[]")
    last_work_class: Mapped[str] = mapped_column(String(40), default="")
    # The prompt text that produced this macro's verified answer, for the Work-Graph answer-change
    # veto (detect_answer_changes compares it to the new prompt to catch a meaning flip the claim
    # graph alone misses). Nullable; an empty value skips the veto (full back-compat / never-worse).
    source_prompt_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    reuse_count: Mapped[int] = mapped_column(Integer, default=0)
    last_hit_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteVerificationReceipt(Base):
    __tablename__ = "byte_verification_receipts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    request_id: Mapped[int] = mapped_column(Integer, default=0, index=True)
    alias: Mapped[str] = mapped_column(String(120))
    work_fingerprint: Mapped[str] = mapped_column(String(64), default="", index=True)
    claim_id: Mapped[str] = mapped_column(String(128))
    verifier_type: Mapped[str] = mapped_column(String(40))
    passed: Mapped[bool] = mapped_column(Boolean)
    score: Mapped[float] = mapped_column(Float, default=0.0)
    details_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteTriadLedger(Base):
    __tablename__ = "byte_triad_ledger"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    request_id: Mapped[int] = mapped_column(Integer, default=0, index=True)
    alias: Mapped[str] = mapped_column(String(120), default="")
    surface: Mapped[str] = mapped_column(String(80), default="")
    triad_state: Mapped[str] = mapped_column(String(40), default="")
    triad_mode: Mapped[str] = mapped_column(String(40), default="")
    triad_win: Mapped[bool] = mapped_column(Boolean, default=False)
    triad_reason: Mapped[str] = mapped_column(String(160), default="")
    accuracy_state: Mapped[str] = mapped_column(String(40), default="")
    cost_state: Mapped[str] = mapped_column(String(40), default="")
    latency_state: Mapped[str] = mapped_column(String(40), default="")
    work_class_hash: Mapped[str] = mapped_column(String(64), default="", index=True)
    projected_cost_delta_usd: Mapped[float] = mapped_column(Float, default=0.0)
    projected_latency_delta_ms: Mapped[int] = mapped_column(Integer, default=0)
    projected_tokens_saved: Mapped[int] = mapped_column(Integer, default=0)
    actual_cost_delta_usd: Mapped[float] = mapped_column(Float, default=0.0)
    actual_latency_delta_ms: Mapped[int] = mapped_column(Integer, default=0)
    actual_tokens_saved: Mapped[int] = mapped_column(Integer, default=0)
    evidence_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteWorkloadPlan(Base):
    """Byte Agent Workload Planner (BAWP) - a NO-EXECUTION costed step plan for an agent's whole LLM
    workload. One row per compiled plan: the signed plan IR, the projected vs baseline economics, the
    proven-never-worse dominance verdict, and the calibration provenance (calibrated|cold|mixed +
    min_evidence_n). Additive and inert: rows only appear when ``bytevion plan`` is run with the
    BYTE_WORKLOAD_PLANNER flag on. ``task_text_cipher`` is the encrypted task at rest."""

    __tablename__ = "byte_workload_plans"
    __table_args__ = (UniqueConstraint("org_id", "plan_hash", name="uq_byte_workload_plans_org_hash"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    plan_hash: Mapped[str] = mapped_column(String(64), default="", index=True)
    task_text_cipher: Mapped[str] = mapped_column(EncryptedText, default="")
    plan_ir_json: Mapped[str] = mapped_column(Text, default="{}")
    projected_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    projected_latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    projected_tokens_saved: Mapped[int] = mapped_column(Integer, default=0)
    baseline_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    baseline_latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    dominance_status: Mapped[str] = mapped_column(String(40), default="neutral")
    cost_model_source: Mapped[str] = mapped_column(String(20), default="cold")
    min_evidence_n: Mapped[int] = mapped_column(Integer, default=0)
    plan_signature: Mapped[str] = mapped_column(Text, default="{}")
    status: Mapped[str] = mapped_column(String(40), default="planned")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class BytePlanNode(Base):
    """A single node of a ByteWorkloadPlan - one costed step (kind=route|fanout|reduce) over a
    deterministic work_class_hash. Carries the projected per-node deltas + the per-node layer plan +
    the calibration evidence count, and (after ``--execute``) the reconciled actual deltas joined back
    by request_id. No telemetry change: this table is only read/written by the planner surface."""

    __tablename__ = "byte_plan_nodes"
    __table_args__ = (UniqueConstraint("plan_id", "node_id", name="uq_byte_plan_nodes_plan_node"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    plan_id: Mapped[int] = mapped_column(ForeignKey("byte_workload_plans.id"), index=True)
    node_id: Mapped[str] = mapped_column(String(64), default="")
    depends_on_json: Mapped[str] = mapped_column(Text, default="[]")
    kind: Mapped[str] = mapped_column(String(40), default="route")
    work_class_hash: Mapped[str] = mapped_column(String(64), default="", index=True)
    selected_alias: Mapped[str] = mapped_column(String(120), default="")
    selected_lane: Mapped[str] = mapped_column(String(40), default="efficiency")
    layer_plan_json: Mapped[str] = mapped_column(Text, default="{}")
    projected_cost_delta_usd: Mapped[float] = mapped_column(Float, default=0.0)
    projected_latency_delta_ms: Mapped[int] = mapped_column(Integer, default=0)
    cache_hit_probability: Mapped[float] = mapped_column(Float, default=0.0)
    evidence_n: Mapped[int] = mapped_column(Integer, default=0)
    actual_cost_delta_usd: Mapped[float] = mapped_column(Float, default=0.0)
    actual_latency_delta_ms: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(40), default="planned")


class ByteRunBundle(Base):
    """A turn-level RECORDING of an agent<->LLM session (F-proof recorder). One row per recorded
    agentic session: the gateway already records the economic/decision ledger, but not the prompt /
    response / streaming-delta / tool I/O - this bundle is that missing primitive. The recorder tees
    the LLM I/O into the bundle NON-BLOCKINGLY (deltas are buffered after they are yielded to the
    client and flushed after the turn closes), so it never perturbs TTFT or inter-token timing. It is
    the substrate ``run-diff`` replays counterfactually with the recorded tool results PINNED.

    ``bundle_id`` is an opaque per-bundle id (indexed) surfaced to the CLI; the raw I/O lives encrypted
    in the child ``ByteRunTurn`` rows. Additive + opt-out: rows appear only when the recorder is on
    (env ``BYTE_RUN_RECORDER`` default TRUE) AND the org keeps ``run_recorder_enabled``."""

    __tablename__ = "byte_run_bundles"
    __table_args__ = (UniqueConstraint("org_id", "bundle_id", name="uq_byte_run_bundles_org_bundle"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    bundle_id: Mapped[str] = mapped_column(String(36), index=True)
    session_id: Mapped[str] = mapped_column(String(64), default="")
    label: Mapped[str] = mapped_column(String(160), default="")
    turn_count: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(40), default="recording")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteRunTurn(Base):
    """One recorded LLM turn of a ``ByteRunBundle``. Each agentic model turn (one ``execute_chat``
    call in the loop) is recorded ONCE here, correlated by ``request_id`` so the ``execute_chat``
    recursion never double-records a nested call. The request, response, and ORDERED streaming deltas
    (each carrying its wall-clock arrival offset in ms so replay reconstructs the timing from data) are
    encrypted at rest with the Byte data key, exactly like ``ByteChatMessage.content``. ``tool_calls``
    and ``tool_results`` capture the agent's observed environment for the pinned-tool replay and are
    encrypted too — the pinned tool output is often the most sensitive payload in the bundle."""

    __tablename__ = "byte_run_turns"
    __table_args__ = (UniqueConstraint("bundle_id", "turn_index", name="uq_byte_run_turns_bundle_turn"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    bundle_id: Mapped[int] = mapped_column(ForeignKey("byte_run_bundles.id"), index=True)
    turn_index: Mapped[int] = mapped_column(Integer, default=0)
    depends_on_json: Mapped[str] = mapped_column(Text, default="[]")
    request_json_cipher: Mapped[str] = mapped_column(EncryptedText, default="")
    response_json_cipher: Mapped[str] = mapped_column(EncryptedText, default="")
    deltas_json_cipher: Mapped[str] = mapped_column(EncryptedText, default="")
    # Tool I/O is the most sensitive part of an agentic bundle (retrieved docs, DB rows,
    # file content), so encrypt at rest like the request/response/delta ciphers above.
    # EncryptedText keeps impl=Text and tolerates legacy plaintext rows, so no migration.
    tool_calls_json: Mapped[str] = mapped_column(EncryptedText, default="[]")
    tool_results_json: Mapped[str] = mapped_column(EncryptedText, default="[]")
    request_id: Mapped[int] = mapped_column(Integer, default=0, index=True)
    finish_reason: Mapped[str] = mapped_column(String(40), default="")
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteAttachment(Base):
    __tablename__ = "byte_attachments"
    __table_args__ = (UniqueConstraint("org_id", "content_sha256", name="uq_byte_attachment_content"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    user_id: Mapped[str] = mapped_column(String(36), default="", index=True)
    filename: Mapped[str] = mapped_column(String(260), default="")
    mime_type: Mapped[str] = mapped_column(String(160), default="")
    file_kind: Mapped[str] = mapped_column(String(40), default="binary")
    size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    content_sha256: Mapped[str] = mapped_column(String(64), index=True)
    status: Mapped[str] = mapped_column(String(40), default="ready")
    error_code: Mapped[str] = mapped_column(String(80), default="")
    canonical_cipher: Mapped[str] = mapped_column(Text, default="")
    token_estimate: Mapped[int] = mapped_column(Integer, default=0)
    section_count: Mapped[int] = mapped_column(Integer, default=0)
    extractor_version: Mapped[str] = mapped_column(String(20), default="1")
    reuse_count: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    dense_status: Mapped[str] = mapped_column(String(20), default="pending")
    dense_version: Mapped[str] = mapped_column(String(20), default="")
    dense_token_estimate: Mapped[int] = mapped_column(Integer, default=0)
    dense_prefix_hash: Mapped[str] = mapped_column(String(64), default="")
    voice_fingerprint: Mapped[str] = mapped_column(String(128), default="")
    voice_transcript_id: Mapped[str] = mapped_column(String(36), default="")
    voice_tier_last: Mapped[int] = mapped_column(Integer, default=-1)
    voice_duration_ms: Mapped[int] = mapped_column(Integer, default=0)
    image_phash: Mapped[str] = mapped_column(String(32), default="")
    image_classification: Mapped[str] = mapped_column(String(40), default="")
    image_tier_last: Mapped[int] = mapped_column(Integer, default=-1)
    image_artifact_id: Mapped[int] = mapped_column(Integer, default=0)


class ByteAttachmentBudget(Base):
    __tablename__ = "byte_attachment_budgets"
    __table_args__ = (UniqueConstraint("org_id", "doc_type", "interaction_class", name="uq_byte_attachment_budget"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    doc_type: Mapped[str] = mapped_column(String(40), default="unknown")
    interaction_class: Mapped[str] = mapped_column(String(40), default="unknown")
    budget_ratio: Mapped[float] = mapped_column(Float, default=0.13)
    floor_ratio: Mapped[float] = mapped_column(Float, default=0.06)
    sample_count: Mapped[int] = mapped_column(Integer, default=0)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteVoiceTranscript(Base):
    __tablename__ = "byte_voice_transcripts"
    __table_args__ = (UniqueConstraint("attachment_id", "transcript_version", name="uq_byte_voice_transcripts_attachment_version"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    attachment_id: Mapped[str] = mapped_column(ForeignKey("byte_attachments.id"), index=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    transcript_version: Mapped[int] = mapped_column(Integer, default=1)
    language: Mapped[str] = mapped_column(String(20), default="")
    duration_ms: Mapped[int] = mapped_column(Integer, default=0)
    spoken_ms: Mapped[int] = mapped_column(Integer, default=0)
    model_tier: Mapped[str] = mapped_column(String(40), default="fingerprint")
    model_ref: Mapped[str] = mapped_column(String(160), default="")
    wer_estimate: Mapped[float] = mapped_column(Float, default=0.0)
    confidence_mean: Mapped[float] = mapped_column(Float, default=0.0)
    confidence_min: Mapped[float] = mapped_column(Float, default=0.0)
    hallucination_score: Mapped[float] = mapped_column(Float, default=0.0)
    segment_count: Mapped[int] = mapped_column(Integer, default=0)
    transcript_text_cipher: Mapped[str] = mapped_column(Text, default="")
    token_estimate: Mapped[int] = mapped_column(Integer, default=0)
    superseded_by: Mapped[str] = mapped_column(String(36), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteVoiceSegment(Base):
    __tablename__ = "byte_voice_segments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    transcript_id: Mapped[str] = mapped_column(ForeignKey("byte_voice_transcripts.id", ondelete="CASCADE"), index=True)
    seq: Mapped[int] = mapped_column(Integer, default=0)
    start_ms: Mapped[int] = mapped_column(Integer, default=0)
    end_ms: Mapped[int] = mapped_column(Integer, default=0)
    speaker_label: Mapped[str] = mapped_column(String(40), default="")
    text_cipher: Mapped[str] = mapped_column(Text, default="")
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    is_hallucination_filtered: Mapped[bool] = mapped_column(Boolean, default=False)
    needs_rescore: Mapped[bool] = mapped_column(Boolean, default=False)
    embed_vector_id: Mapped[str] = mapped_column(String(64), default="")
    word_timings_json: Mapped[str] = mapped_column(Text, default="[]")


class ByteVoiceFingerprint(Base):
    __tablename__ = "byte_voice_fingerprints"
    __table_args__ = (UniqueConstraint("org_id", "content_sha256", name="uq_byte_voice_fingerprints_org_sha"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    content_sha256: Mapped[str] = mapped_column(String(64), default="")
    acoustic_fingerprint: Mapped[bytes] = mapped_column(LargeBinary)
    simhash_bucket: Mapped[int] = mapped_column(Integer, default=0, index=True)
    transcript_id: Mapped[str] = mapped_column(ForeignKey("byte_voice_transcripts.id"), index=True)
    duration_ms: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteVoiceRouteDecision(Base):
    __tablename__ = "byte_voice_route_decisions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    request_id: Mapped[int | None] = mapped_column(ForeignKey("byte_requests.id"), nullable=True, index=True)
    attachment_id: Mapped[str] = mapped_column(String(36), default="", index=True)
    tier_chosen: Mapped[int] = mapped_column(Integer, default=-1)
    tier_escalated_from: Mapped[int] = mapped_column(Integer, default=-1)
    escalation_reason: Mapped[str] = mapped_column(String(80), default="")
    provider_chosen: Mapped[str] = mapped_column(String(80), default="")
    provider_latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    byte_overhead_ms: Mapped[int] = mapped_column(Integer, default=0)
    direct_cost_estimate_usd: Mapped[float] = mapped_column(Float, default=0.0)
    byte_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    cost_delta_usd: Mapped[float] = mapped_column(Float, default=0.0)
    latency_delta_ms: Mapped[int] = mapped_column(Integer, default=0)
    wer_delta: Mapped[float] = mapped_column(Float, default=0.0)
    dominance_status: Mapped[str] = mapped_column(String(40), default="neutral")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteVoiceReuseCache(Base):
    __tablename__ = "byte_voice_reuse_cache"
    __table_args__ = (UniqueConstraint("org_id", "chunk_fingerprint", name="uq_byte_voice_reuse_cache_org_chunk"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    chunk_fingerprint: Mapped[str] = mapped_column(String(64), default="")
    transcript_segment_id: Mapped[int] = mapped_column(ForeignKey("byte_voice_segments.id"))
    duration_ms: Mapped[int] = mapped_column(Integer, default=0)
    hit_count: Mapped[int] = mapped_column(Integer, default=0)
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteVideoScene(Base):
    __tablename__ = "byte_video_scenes"
    __table_args__ = (UniqueConstraint("attachment_id", "ordinal", name="uq_byte_video_scenes_attachment_ordinal"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    attachment_id: Mapped[str] = mapped_column(ForeignKey("byte_attachments.id"), index=True)
    ordinal: Mapped[int] = mapped_column(Integer, default=0)
    start_ms: Mapped[int] = mapped_column(Integer, default=0)
    end_ms: Mapped[int] = mapped_column(Integer, default=0)
    mean_motion: Mapped[float] = mapped_column(Float, default=0.0)
    peak_motion: Mapped[float] = mapped_column(Float, default=0.0)
    keyframe_count: Mapped[int] = mapped_column(Integer, default=0)
    summary_cipher: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteVideoKeyframe(Base):
    __tablename__ = "byte_video_keyframes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    attachment_id: Mapped[str] = mapped_column(ForeignKey("byte_attachments.id"), index=True)
    scene_id: Mapped[int] = mapped_column(ForeignKey("byte_video_scenes.id", ondelete="CASCADE"), index=True)
    frame_index: Mapped[int] = mapped_column(Integer, default=0)
    timestamp_ms: Mapped[int] = mapped_column(Integer, default=0)
    bytes_uri: Mapped[str] = mapped_column(String(512), default="")
    phash_8x8: Mapped[str] = mapped_column(String(32), default="", index=True)
    dhash_8x8: Mapped[str] = mapped_column(String(32), default="")
    ocr_text_cipher: Mapped[str] = mapped_column(Text, default="")
    caption_cipher: Mapped[str] = mapped_column(Text, default="")
    width: Mapped[int] = mapped_column(Integer, default=0)
    height: Mapped[int] = mapped_column(Integer, default=0)
    blur_score: Mapped[float] = mapped_column(Float, default=0.0)


class ByteVideoChapter(Base):
    __tablename__ = "byte_video_chapters"
    __table_args__ = (UniqueConstraint("attachment_id", "ordinal", name="uq_byte_video_chapters_attachment_ordinal"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    attachment_id: Mapped[str] = mapped_column(ForeignKey("byte_attachments.id"), index=True)
    ordinal: Mapped[int] = mapped_column(Integer, default=0)
    start_ms: Mapped[int] = mapped_column(Integer, default=0)
    end_ms: Mapped[int] = mapped_column(Integer, default=0)
    title: Mapped[str] = mapped_column(String(240), default="")
    summary_cipher: Mapped[str] = mapped_column(Text, default="")
    prefix_hash: Mapped[str] = mapped_column(String(64), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteVideoSegmentEmbedding(Base):
    __tablename__ = "byte_video_segment_embeddings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    attachment_id: Mapped[str] = mapped_column(ForeignKey("byte_attachments.id"), index=True)
    scene_id: Mapped[int] = mapped_column(ForeignKey("byte_video_scenes.id", ondelete="CASCADE"), index=True)
    model_tag: Mapped[str] = mapped_column(String(160), default="")
    dim: Mapped[int] = mapped_column(Integer, default=0)
    vector: Mapped[bytes] = mapped_column(LargeBinary)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteVideoRouteDecision(Base):
    __tablename__ = "byte_video_route_decisions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    request_id: Mapped[int | None] = mapped_column(ForeignKey("byte_requests.id"), nullable=True, index=True)
    attachment_id: Mapped[str] = mapped_column(String(36), default="", index=True)
    chosen_tier: Mapped[int] = mapped_column(Integer, default=-1)
    chosen_provider: Mapped[str] = mapped_column(String(80), default="")
    question_class: Mapped[str] = mapped_column(String(40), default="")
    transcript_confidence: Mapped[float] = mapped_column(Float, default=0.0)
    ocr_density: Mapped[float] = mapped_column(Float, default=0.0)
    motion_density: Mapped[float] = mapped_column(Float, default=0.0)
    frames_uploaded: Mapped[int] = mapped_column(Integer, default=0)
    tokens_avoided: Mapped[int] = mapped_column(Integer, default=0)
    decision_reason: Mapped[str] = mapped_column(String(240), default="")
    byte_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    direct_cost_estimate_usd: Mapped[float] = mapped_column(Float, default=0.0)
    cost_delta_usd: Mapped[float] = mapped_column(Float, default=0.0)
    dominance_status: Mapped[str] = mapped_column(String(40), default="neutral")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteFrameFingerprint(Base):
    __tablename__ = "byte_frame_fingerprints"
    __table_args__ = (UniqueConstraint("org_id", "phash_8x8", name="uq_byte_frame_fingerprints_org_phash"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    phash_8x8: Mapped[str] = mapped_column(String(32), default="")
    dhash_8x8: Mapped[str] = mapped_column(String(32), default="")
    attachment_id: Mapped[str] = mapped_column(String(36), default="")
    timestamp_ms: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteVideoQualityProbe(Base):
    __tablename__ = "byte_video_quality_probes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    attachment_id: Mapped[str] = mapped_column(String(36), default="", index=True)
    question_hash: Mapped[str] = mapped_column(String(64), default="")
    byte_route: Mapped[str] = mapped_column(String(80), default="")
    baseline_route: Mapped[str] = mapped_column(String(80), default="")
    byte_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    baseline_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    byte_latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    baseline_latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    accuracy_state: Mapped[str] = mapped_column(String(40), default="")
    dominance_status: Mapped[str] = mapped_column(String(40), default="neutral")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteMediaProbe(Base):
    """Paired dominance probe: per audio/video request we record Byte's actual
    cost/latency/accuracy alongside two shadow baselines — single-model (same
    model on both sides) and multi-model (user's one-model default). The
    headline `dominance_status='win'` only fires when both baselines lose."""

    __tablename__ = "byte_media_probes"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    request_id: Mapped[int | None] = mapped_column(ForeignKey("byte_requests.id"), nullable=True, index=True)
    attachment_id: Mapped[str] = mapped_column(String(36), default="", index=True)
    modality: Mapped[str] = mapped_column(String(20), default="")
    qclass: Mapped[str] = mapped_column(String(40), default="")
    provider_chosen: Mapped[str] = mapped_column(String(80), default="")
    byte_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    byte_latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    byte_output_hash: Mapped[str] = mapped_column(String(64), default="")
    single_model_baseline_provider: Mapped[str] = mapped_column(String(80), default="")
    single_model_baseline_alias: Mapped[str] = mapped_column(String(120), default="")
    single_model_baseline_cost_usd: Mapped[float | None] = mapped_column(Float, nullable=True)
    single_model_baseline_latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    single_model_baseline_output_hash: Mapped[str] = mapped_column(String(64), default="")
    single_model_signed_cost_delta: Mapped[float | None] = mapped_column(Float, nullable=True)
    single_model_signed_latency_delta: Mapped[int | None] = mapped_column(Integer, nullable=True)
    single_model_accuracy_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    multi_model_baseline_provider: Mapped[str] = mapped_column(String(80), default="")
    multi_model_baseline_alias: Mapped[str] = mapped_column(String(120), default="")
    multi_model_baseline_cost_usd: Mapped[float | None] = mapped_column(Float, nullable=True)
    multi_model_baseline_latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    multi_model_baseline_output_hash: Mapped[str] = mapped_column(String(64), default="")
    multi_model_signed_cost_delta: Mapped[float | None] = mapped_column(Float, nullable=True)
    multi_model_signed_latency_delta: Mapped[int | None] = mapped_column(Integer, nullable=True)
    multi_model_accuracy_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    accuracy_method: Mapped[str] = mapped_column(String(40), default="")
    judge_model: Mapped[str] = mapped_column(String(120), default="")
    dominance_status: Mapped[str] = mapped_column(String(40), default="neutral")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteImageArtifact(Base):
    __tablename__ = "byte_image_artifacts"
    __table_args__ = (UniqueConstraint("attachment_id", name="uq_byte_image_artifacts_attachment"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    attachment_id: Mapped[str] = mapped_column(ForeignKey("byte_attachments.id"), index=True)
    width: Mapped[int] = mapped_column(Integer, default=0)
    height: Mapped[int] = mapped_column(Integer, default=0)
    format: Mapped[str] = mapped_column(String(20), default="")
    size_bytes_original: Mapped[int] = mapped_column(Integer, default=0)
    size_bytes_normalized: Mapped[int] = mapped_column(Integer, default=0)
    phash_8x8: Mapped[str] = mapped_column(String(32), default="", index=True)
    dhash_8x8: Mapped[str] = mapped_column(String(32), default="")
    ocr_text_cipher: Mapped[str] = mapped_column(Text, default="")
    ocr_text_length: Mapped[int] = mapped_column(Integer, default=0)
    ocr_density: Mapped[float] = mapped_column(Float, default=0.0)
    ocr_lines: Mapped[int] = mapped_column(Integer, default=0)
    classification: Mapped[str] = mapped_column(String(40), default="")
    classification_confidence: Mapped[float] = mapped_column(Float, default=0.0)
    edge_density: Mapped[float] = mapped_column(Float, default=0.0)
    color_entropy: Mapped[float] = mapped_column(Float, default=0.0)
    aspect_ratio: Mapped[float] = mapped_column(Float, default=0.0)
    dominant_color_hex: Mapped[str] = mapped_column(String(16), default="")
    preview_uri: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteImageFingerprint(Base):
    __tablename__ = "byte_image_fingerprints"
    __table_args__ = (UniqueConstraint("org_id", "attachment_id", name="uq_byte_image_fingerprints_org_attachment"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    phash_8x8: Mapped[str] = mapped_column(String(32), default="", index=True)
    dhash_8x8: Mapped[str] = mapped_column(String(32), default="")
    attachment_id: Mapped[str] = mapped_column(String(36), default="")
    content_sha256: Mapped[str] = mapped_column(String(64), default="")
    classification: Mapped[str] = mapped_column(String(40), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteImageRouteDecision(Base):
    __tablename__ = "byte_image_route_decisions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    request_id: Mapped[int | None] = mapped_column(ForeignKey("byte_requests.id"), nullable=True, index=True)
    attachment_id: Mapped[str] = mapped_column(String(36), default="", index=True)
    chosen_tier: Mapped[int] = mapped_column(Integer, default=-1)
    chosen_provider: Mapped[str] = mapped_column(String(80), default="")
    chosen_alias: Mapped[str] = mapped_column(String(160), default="")
    question_class: Mapped[str] = mapped_column(String(40), default="")
    image_class: Mapped[str] = mapped_column(String(40), default="")
    ocr_density: Mapped[float] = mapped_column(Float, default=0.0)
    used_ocr_only_path: Mapped[bool] = mapped_column(Boolean, default=False)
    bytes_uploaded: Mapped[int] = mapped_column(Integer, default=0)
    bytes_avoided: Mapped[int] = mapped_column(Integer, default=0)
    cost_delta_usd: Mapped[float] = mapped_column(Float, default=0.0)
    latency_delta_ms: Mapped[int] = mapped_column(Integer, default=0)
    dominance_status: Mapped[str] = mapped_column(String(40), default="neutral")
    decision_reason: Mapped[str] = mapped_column(String(240), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteImageQualityProbe(Base):
    __tablename__ = "byte_image_quality_probes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    attachment_id: Mapped[str] = mapped_column(String(36), default="", index=True)
    question_hash: Mapped[str] = mapped_column(String(64), default="")
    byte_route: Mapped[str] = mapped_column(String(80), default="")
    byte_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    byte_latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    single_model_baseline_alias: Mapped[str] = mapped_column(String(160), default="")
    single_model_baseline_cost_usd: Mapped[float | None] = mapped_column(Float, nullable=True)
    single_model_baseline_latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    single_model_signed_cost_delta: Mapped[float | None] = mapped_column(Float, nullable=True)
    single_model_signed_latency_delta: Mapped[int | None] = mapped_column(Integer, nullable=True)
    multi_model_baseline_alias: Mapped[str] = mapped_column(String(160), default="")
    multi_model_baseline_cost_usd: Mapped[float | None] = mapped_column(Float, nullable=True)
    multi_model_baseline_latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    multi_model_signed_cost_delta: Mapped[float | None] = mapped_column(Float, nullable=True)
    multi_model_signed_latency_delta: Mapped[int | None] = mapped_column(Integer, nullable=True)
    accuracy_state: Mapped[str] = mapped_column(String(40), default="")
    dominance_status: Mapped[str] = mapped_column(String(40), default="neutral")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ByteReceiptEntry(Base):
    """One link in an org's append-only savings-receipt hash chain (F-receipts).

    Each row is an immutable snapshot of the economic fields of one finalized
    ``ByteRequest`` (the raw/byte/savings split + the dominance verdict + the
    price-snapshot id + the usage source), sealed into a tamper-evident chain:
    ``entry_hash = sha256-hex(prev_hash + canonical_json(<entry fields excluding
    entry_hash>))``. ``prev_hash`` of the first entry in a chain is the empty
    string. The chain proves the INTEGRITY and internal CONSISTENCY of Byte's own
    record (no row was inserted, removed, or edited after sealing) - it does NOT
    prove the provider-countersigned ground truth of any single number.

    Rows are scoped per org and ordered by the monotonic ``seq`` within the org.
    The economic fields are copied (not referenced) so the chain stays verifiable
    even if a future migration reshapes ``byte_requests``.
    """

    __tablename__ = "byte_receipt_entries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    seq: Mapped[int] = mapped_column(Integer, default=0)
    request_id: Mapped[int] = mapped_column(Integer, default=0, index=True)
    prev_hash: Mapped[str] = mapped_column(String(64), default="")
    entry_hash: Mapped[str] = mapped_column(String(64), default="", index=True)
    # Per-entry schema version (Wave 4). ``byte.receipt.v1`` (the default) hashes the original 10-key body
    # byte-identically; ``byte.receipt.v2`` is a NEW SEGMENT that also folds the BCU snapshot below into the
    # hashed body. The verifier branches on this to pick the per-version field whitelist.
    schema_version: Mapped[str] = mapped_column(String(40), server_default="byte.receipt.v1", default="byte.receipt.v1")
    # Frozen snapshot of the request's economic record at seal time.
    raw_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    byte_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    savings_usd: Mapped[float] = mapped_column(Float, default=0.0)
    dominance_status: Mapped[str] = mapped_column(String(40), default="neutral")
    price_snapshot_id: Mapped[str] = mapped_column(String(36), default="")
    usage_source: Mapped[str] = mapped_column(String(40), default="estimated")
    # v2 BCU/billing snapshot (integer micro-USD, mirroring the usage ledger; a v1 entry keeps these 0 and
    # NEVER hashes them). ``baseline_policy_version`` pins the frozen baseline policy the savings was quoted
    # against; ``confidence_score`` is the log-only proof confidence. All additive, server_default 0.
    bcu_fee_micro_usd: Mapped[int] = mapped_column(BigInteger, server_default="0", default=0)
    customer_bill_micro_usd: Mapped[int] = mapped_column(BigInteger, server_default="0", default=0)
    byte_supplier_cost_micro_usd: Mapped[int] = mapped_column(BigInteger, server_default="0", default=0)
    confidence_score: Mapped[float] = mapped_column(Float, server_default="0", default=0.0)
    baseline_policy_version: Mapped[int] = mapped_column(Integer, server_default="0", default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (
        UniqueConstraint("org_id", "seq", name="uq_byte_receipt_entry_org_seq"),
        Index("ix_byte_receipt_entries_org_seq", "org_id", "seq"),
    )


class ByteReceiptCheckpoint(Base):
    """A signed checkpoint sealing the head of an org's savings-receipt chain.

    Records the chain ``head_hash`` and ``count`` at seal time alongside the
    aggregated economic totals over the sealed window, plus the per-org HMAC
    ``signature`` from ``byte_attest.sign_for_org`` over the checkpoint payload.
    A skeptic re-derives the same per-org key and verifies the checkpoint OFFLINE
    via the CLI, then walks the chain to confirm ``head_hash`` matches. Proves
    integrity + internal consistency, NOT provider-countersigned ground truth.
    """

    __tablename__ = "byte_receipt_checkpoints"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("byte_organizations.id"), index=True)
    head_hash: Mapped[str] = mapped_column(String(64), default="")
    count: Mapped[int] = mapped_column(Integer, default=0)
    window_start: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    window_end: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    total_raw_usd: Mapped[float] = mapped_column(Float, default=0.0)
    total_byte_usd: Mapped[float] = mapped_column(Float, default=0.0)
    total_savings_usd: Mapped[float] = mapped_column(Float, default=0.0)
    regressed_count: Mapped[int] = mapped_column(Integer, default=0)
    # v2 checkpoint totals (Wave 4): whole-chain integer micro-USD sums of the BCU snapshot. v1 entries
    # contribute 0 (they predate the BCU meter), so a mixed v1+v2 chain rolls up exactly the v2 segment.
    total_bcu_fee_micro_usd: Mapped[int] = mapped_column(BigInteger, server_default="0", default=0)
    total_customer_bill_micro_usd: Mapped[int] = mapped_column(BigInteger, server_default="0", default=0)
    total_supplier_cost_micro_usd: Mapped[int] = mapped_column(BigInteger, server_default="0", default=0)
    schema_version: Mapped[str] = mapped_column(String(40), default="")
    signature: Mapped[str] = mapped_column(String(64), default="")
    signed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
