from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Awaitable
from datetime import UTC, datetime
from math import ceil
from typing import Any
from uuid import uuid4

import httpx
from byte_sandbox import (
    ByteSandboxRemoteError,
    ByteSandboxTimeout,
    ByteSandboxUnavailable,
)
from fastapi import (
    Body,
    Depends,
    FastAPI,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import RedirectResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from . import byte_prove, byte_receipts, services
from .attachments import (
    MAX_REQUEST_ATTACHMENTS,
    AttachmentNotReady,
    await_attachments_ready,
    expand_request_attachments_full,
)
from .auth import (
    ASSIGNABLE_ROLES,
    CurrentUser,
    access_token_for,
    approve_device_authorization,
    clear_refresh_cookie,
    cookie_refresh_token,
    current_user_from_authorization,
    device_authorization_info,
    find_or_create_google_user,
    google_authorize_url,
    google_exchange_code,
    google_fetch_userinfo,
    google_oauth_enabled,
    google_state_token,
    issue_cli_token,
    issue_refresh_token,
    login_user,
    poll_device_authorization,
    public_org,
    public_user,
    refresh_access_token,
    require_admin,
    require_user,
    require_user_or_dev,
    revoke_refresh_token,
    set_refresh_cookie,
    signup_user,
    start_device_authorization,
    verify_google_state,
)
from .byte_batch import poll_provider_batch, submit_provider_batch
from .byte_mcp import McpClient, McpError, McpServer
from .byte_method_trace import _opportunity_state as _trace_opportunity_state
from .byte_method_trace import byte_method_summary
from .byte_utils import cross_lane_equivalence
from .config import get_settings
from .crypto import (
    decrypt_text,
    encrypt_text,
    hash_secret,
    new_totp_secret,
    totp_provisioning_uri,
    totp_verify,
)
from .db import SessionLocal, get_session
from .dominance_benchmark import run_dominance_optimization_benchmark
from .models import (
    ByteAlias,
    ByteAttachment,
    ByteBatchJob,
    ByteChatMessage,
    ByteChatSession,
    ByteCliToken,
    ByteCodeProject,
    ByteEndpoint,
    ByteMcpServer,
    ByteModelCapabilityObservation,
    ByteModelConnection,
    ByteOptimizationBenchmarkRun,
    ByteOptimizationPolicy,
    ByteOptimizationSettings,
    ByteProviderModel,
    ByteRefreshToken,
    ByteRequest,
    ByteUser,
    ByteVerificationReceipt,
    Organization,
)
from .native_adapters import (
    BYTE_AUTO,
    BYTE_AZURE,
    BYTE_BEDROCK,
    BYTE_COHERE,
    BYTE_COMPATIBLE,
    BYTE_GENERATIVE,
    BYTE_MESSAGES,
    BYTE_PRIVATE,
    BYTE_REASONING,
    BYTE_VERTEX,
    ByteNativeError,
    normalize_adapter_profile,
)
from .native_adapters import (
    default_base_url as native_default_base_url,
)
from .native_adapters import (
    stream as native_stream,
)
from .optimization_overview import (
    build_layer_groups,
    measured_impact,
    optimization_activation_conditions,
    optimization_setup_fields,
)
from .request_metrics import reconcile_layer_residual
from .schemas import (
    ChatRequest,
    OptimizationOverrides,
    SandboxExecuteCreate,
    SandboxFile,
)
from .services import (
    AUTO_ROUTER_SELECTOR,
    QUALITY_GATE_PASS_STATES,
    _intent_class,
    _org_plan_slug,
    _record_fields_for_columns,
    _required_terms_preserved,
    _resolve_bcu_rate_card,
    _verify_work_claims,
    approx_tokens,
    assert_compare_priced,
    audit,
    auto_pair_roles,
    auto_pair_status,
    billing_quote_for_alias,
    build_byte_request_record,
    byte_dominance_status,
    byte_quality_gate_v2,
    clear_session_memory,
    compressor_health,
    configure_managed_sandbox_url,
    create_engine_profile,
    create_model_connection,
    delete_model_connection,
    ensure_optimization_settings,
    execute_chat,
    execute_chat_stream_events,
    execute_sandbox,
    fetch_connection_models,
    find_connection_by_fingerprint,
    idempotency_fingerprint,
    idempotency_lookup,
    idempotency_store,
    kv_cache_health,
    list_kv_cache_policies,
    list_model_connections,
    list_provider_models,
    metrics_summary,
    normalize_provider_secret,
    normalize_quality_gate_state,
    optimization_settings_public,
    refresh_pricing_status,
    resolve_alias,
    revenue_rollup,
    rotate_model_connection_secret,
    serialize_dt,
    update_optimization_settings,
    update_provider_model,
)


class AuthCreate(BaseModel):
    email: str = Field(min_length=3, max_length=320, pattern=r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$")
    password: str = Field(min_length=8, max_length=256)
    org_name: str = Field(default="Byte Workspace", min_length=1, max_length=160)

    @field_validator("password")
    @classmethod
    def check_strength(cls, v: str) -> str:
        if not any(c.islower() for c in v) or not any(c.isupper() for c in v) or not any(c.isdigit() for c in v):
            raise ValueError("BYTE_PASSWORD_WEAK")
        return v

class AuthLogin(BaseModel):
    email: str = Field(min_length=3, max_length=320, pattern=r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$")
    password: str = Field(min_length=8, max_length=256)

class DeviceStartIn(BaseModel):
    client_name: str = Field(default="", max_length=160)

class DeviceTokenIn(BaseModel):
    device_code: str = Field(min_length=1, max_length=256)

class DeviceApproveIn(BaseModel):
    user_code: str = Field(min_length=1, max_length=32)

class RoleUpdateIn(BaseModel):
    role: str = Field(min_length=1, max_length=40)

class MfaVerifyIn(BaseModel):
    code: str = Field(min_length=6, max_length=10)

class RetentionUpdateIn(BaseModel):
    retention_days: int = Field(ge=0, le=3650)

class CliTokenCreateIn(BaseModel):
    name: str = Field(default="CLI service token", min_length=1, max_length=160)
    scope: str = Field(default="ci", pattern=r"^(cli|ci)$")

class ChatSessionCreate(BaseModel):
    title: str = Field(default="New session", max_length=240)
    mode: str = Field(default="chat", pattern=r"^(chat|compare|code)$")

class ChatSessionRename(BaseModel):
    title: str = Field(min_length=1, max_length=240)

class WorkspaceContextPayload(BaseModel):
    active_path: str | None = Field(default=None, max_length=240)
    files: dict[str, str] = Field(default_factory=dict)
    selected_paths: list[str] = Field(default_factory=list, max_length=64)
    terminal_output: str = Field(default="", max_length=1_048_576)
    user_constraints: str = Field(default="", max_length=8192)
    task_mode: str = Field(default="general", pattern=r"^(general|explain|fix|refactor|tests|optimize|build_ui)$")

class ChatSend(BaseModel):
    content: str = Field(min_length=1)
    model: str = Field(default="byte-default", min_length=1, max_length=120)
    context_kind: str = Field(default="chat", pattern=r"^(chat|code)$")
    workspace_context: WorkspaceContextPayload | None = None
    optimization_overrides: OptimizationOverrides | None = None
    attachment_ids: list[str] = Field(default_factory=list)

class CompareRequest(BaseModel):
    messages: list[dict[str, str]] = Field(min_length=1)
    # D1 per-lane transcripts: compare turns are never persisted server-side, and the
    # two panels accumulate DIFFERENT answers -- replaying one shared history poisons
    # whichever lane didn't author it (the incident's wrong-document leg). A client
    # that tracks both panels sends each lane its own history; absent, both lanes use
    # ``messages`` (CLI/back-compat unchanged).
    direct_messages: list[dict[str, str]] | None = None
    byte_messages: list[dict[str, str]] | None = None
    session_id: str | None = None
    model: str = "auto"
    context_kind: str = Field(default="chat", pattern=r"^(chat|code)$")
    workspace_context: WorkspaceContextPayload | None = None
    optimization_overrides: OptimizationOverrides | None = None
    attachment_ids: list[str] = Field(default_factory=list)

class CodeProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    language: str = Field(default="typescript", min_length=1, max_length=80)
    files: dict[str, str] = Field(default_factory=dict)
    active_path: str | None = Field(default=None, max_length=240)

class CodeProjectUpdate(BaseModel):
    name: str | None = Field(default=None, max_length=160)
    language: str | None = Field(default=None, max_length=80)
    files: dict[str, str] | None = None
    active_path: str | None = Field(default=None, max_length=240)
    file_action: dict[str, str] | None = None

class CodeExecuteRequest(BaseModel):
    language: str = Field(min_length=1, max_length=80)
    version: str = Field(default="*", min_length=1, max_length=80)
    files: list[SandboxFile] = Field(min_length=1, max_length=32)
    stdin: str = Field(default="", max_length=1_048_576)
    args: list[str] = Field(default_factory=list, max_length=128)

class CodeAssistRequest(BaseModel):
    task: str = Field(min_length=1, max_length=8192)
    action: str | None = Field(default=None, max_length=40)
    active_path: str = Field(default="main.ts", max_length=240)
    content: str = Field(default="", max_length=1_048_576)
    files: dict[str, str] = Field(default_factory=dict)
    selected_paths: list[str] = Field(default_factory=list, max_length=32)
    stdin: str = Field(default="", max_length=1_048_576)
    args: list[str] = Field(default_factory=list, max_length=128)
    model: str = Field(default=AUTO_ROUTER_SELECTOR, min_length=1, max_length=120)
    session_id: str | None = None
    optimization_overrides: OptimizationOverrides | None = None

class OptimizationBenchmarkCreate(BaseModel):
    suite: str = Field(default="client_smoke", min_length=1, max_length=80)
    model: str | None = Field(default=None, max_length=120)
    sample_prompts: list[str] = Field(default_factory=list, max_length=50)
    workload_family: str | None = Field(default=None, max_length=80)
    replicates: int = Field(default=1, ge=1, le=3)
    judge_mode: str = Field(default="strict", max_length=40)
    mode: str | None = Field(default=None, max_length=40)
    preset: str | None = Field(default=None, max_length=40)
    cache_mode: str | None = Field(default=None, max_length=40)
    same_model: bool = True

class ProveCreate(BaseModel):
    # An explicit suite of prompts to prove on, OR from_history_n to sample the org's
    # most recent user prompts. suite wins when both are given. samples_per_task is the
    # number of paired real-call replicates per task (capped at MAX_SAMPLES_PER_TASK).
    suite: list[str] = Field(default_factory=list, max_length=byte_prove.MAX_SYNC_TASKS)
    from_history_n: int | None = Field(default=None, ge=1, le=byte_prove.MAX_SYNC_TASKS)
    samples_per_task: int = Field(default=1, ge=1, le=byte_prove.MAX_SAMPLES_PER_TASK)

    @field_validator("suite")
    @classmethod
    def _strip_blank_prompts(cls, value: list[str]) -> list[str]:
        cleaned = [str(item).strip() for item in value if str(item).strip()]
        if len(cleaned) > byte_prove.MAX_SYNC_TASKS:
            raise ValueError(f"prove runs at most {byte_prove.MAX_SYNC_TASKS} tasks synchronously")
        return cleaned


class OptimizationSetupCreate(BaseModel):
    key: str = Field(min_length=1, max_length=80)
    api_key: str | None = Field(default=None, max_length=4096)
    gateway_mode: str = Field(default="byte_auto", min_length=1, max_length=80)
    provider_base_url: str | None = Field(default=None, max_length=2048)
    adapter_profile: str | None = Field(default=None, max_length=80)
    model_ref: str | None = Field(default=None, max_length=240)
    fallback_alias: str | None = Field(default=None, max_length=120)
    sandbox_url: str | None = Field(default=None, max_length=2048)

class BatchJobCreate(BaseModel):
    model: str = Field(default=AUTO_ROUTER_SELECTOR, min_length=1, max_length=120)
    messages: list[dict[str, str]] = Field(min_length=1, max_length=128)
    metadata: dict[str, Any] = Field(default_factory=dict)
    optimization_overrides: OptimizationOverrides | None = None
    auto_start: bool = False

class ModelConnectionCreate(BaseModel):
    api_key: str = Field(min_length=1, max_length=4096)
    gateway_mode: str = Field(default="byte_auto", min_length=1, max_length=80)
    auto_fetch: bool = True
    label: str | None = Field(default=None, max_length=160)
    base_url: str | None = Field(default=None, max_length=2048)
    adapter_mode: str | None = Field(default=None, max_length=80)
    default_model_prefix: str | None = Field(default=None, max_length=80)
    # When true, a create whose (base_url, secret_last4, adapter) fingerprint matches an existing
    # connection reuses that connection instead of minting a second one with a random label suffix.
    # Default false == today's behaviour (always create). The CLI sends this on re-runs.
    upsert: bool = False

class ProviderRotateIn(BaseModel):
    api_key: str = Field(min_length=1, max_length=4096)

class GatewayProfile(BaseModel):
    mode: str
    label: str
    adapter_profile: str
    base_url: str

GATEWAY_PROFILES: dict[str, dict[str, str]] = {
    "byte_auto": {
        "label": "Byte Auto",
        "adapter_profile": BYTE_AUTO,
        "settings_key": "model_gateway_auto_url",
    },
    "byte_compatible": {
        "label": "Byte Compatible",
        "adapter_profile": BYTE_COMPATIBLE,
        "settings_key": "model_gateway_compatible_url",
    },
    "byte_reasoning": {
        "label": "Byte Reasoning",
        "adapter_profile": BYTE_REASONING,
        "settings_key": "model_gateway_reasoning_url",
    },
    "byte_messages": {
        "label": "Byte Messages",
        "adapter_profile": BYTE_MESSAGES,
        "settings_key": "model_gateway_messages_url",
    },
    "byte_generative": {
        "label": "Byte Generative",
        "adapter_profile": BYTE_GENERATIVE,
        "settings_key": "model_gateway_generative_url",
    },
    "byte_private": {
        "label": "Byte Private",
        "adapter_profile": BYTE_PRIVATE,
        "settings_key": "model_gateway_private_url",
    },
    "byte_azure": {
        "label": "Byte Azure",
        "adapter_profile": BYTE_AZURE,
        "settings_key": "model_gateway_azure_url",
    },
    "byte_cohere": {
        "label": "Byte Cohere",
        "adapter_profile": BYTE_COHERE,
        "settings_key": "model_gateway_cohere_url",
    },
    "byte_vertex": {
        "label": "Byte Vertex",
        "adapter_profile": BYTE_VERTEX,
        "settings_key": "model_gateway_vertex_url",
    },
    "byte_bedrock": {
        "label": "Byte Bedrock",
        "adapter_profile": BYTE_BEDROCK,
        "settings_key": "model_gateway_bedrock_url",
    },
}

LEGACY_GATEWAY_MODES = {
    "byte_adapter": "byte_auto",
    "byte_native_chat": "byte_compatible",
    "byte_native_messages": "byte_messages",
    "byte_native_generate": "byte_generative",
    "byte_gateway": "byte_private",
}

def _normalize_gateway_mode(mode: str | None) -> str:
    normalized = (mode or "byte_auto").strip()
    return LEGACY_GATEWAY_MODES.get(normalized, normalized)

def _is_local_model_gateway(base_url: str) -> bool:
    return "/api/v1/model-gateway" in base_url

def _resolve_gateway_profile(payload: ModelConnectionCreate) -> GatewayProfile:
    requested_mode = payload.gateway_mode
    if requested_mode == "byte_auto" and payload.adapter_mode and payload.adapter_mode != "byte_adapter":
        requested_mode = payload.adapter_mode
    mode = _normalize_gateway_mode(requested_mode or payload.adapter_mode)
    profile = GATEWAY_PROFILES.get(mode)
    if profile is None:
        raise ValueError("BYTE_GATEWAY_PROFILE_INVALID")
    settings = get_settings()
    configured_url = str(getattr(settings, profile["settings_key"], "") or "").strip().rstrip("/")
    if mode != "byte_private" and _is_local_model_gateway(configured_url):
        configured_url = ""
    if mode != "byte_private" and not configured_url:
        configured_url = native_default_base_url(profile["adapter_profile"])
    base_url = (payload.base_url or configured_url).strip().rstrip("/")
    if not base_url and mode not in {"byte_auto", "byte_compatible", "byte_reasoning", "byte_messages", "byte_generative"}:
        raise ValueError("BYTE_GATEWAY_PROFILE_URL_REQUIRED")
    adapter_profile = normalize_adapter_profile(payload.adapter_mode or profile["adapter_profile"])
    return GatewayProfile(mode=mode, label=profile["label"], adapter_profile=adapter_profile, base_url=base_url)

def _gateway_label_for_adapter(adapter_profile: str) -> str:
    profile = normalize_adapter_profile(adapter_profile)
    if profile == BYTE_MESSAGES:
        return "Byte Messages"
    if profile == BYTE_GENERATIVE:
        return "Byte Generative"
    if profile == BYTE_REASONING:
        return "Byte Reasoning"
    if profile == BYTE_PRIVATE:
        return "Byte Private"
    if profile == BYTE_AZURE:
        return "Byte Azure"
    if profile == BYTE_COHERE:
        return "Byte Cohere"
    if profile == BYTE_VERTEX:
        return "Byte Vertex"
    if profile == BYTE_BEDROCK:
        return "Byte Bedrock"
    if profile == BYTE_COMPATIBLE:
        return "Byte Compatible"
    return "Byte Auto"

def _gateway_mode_for_adapter(adapter_profile: str) -> str:
    profile = normalize_adapter_profile(adapter_profile)
    if profile == BYTE_MESSAGES:
        return "byte_messages"
    if profile == BYTE_GENERATIVE:
        return "byte_generative"
    if profile == BYTE_REASONING:
        return "byte_reasoning"
    if profile == BYTE_PRIVATE:
        return "byte_private"
    if profile == BYTE_AZURE:
        return "byte_azure"
    if profile == BYTE_COHERE:
        return "byte_cohere"
    if profile == BYTE_VERTEX:
        return "byte_vertex"
    if profile == BYTE_BEDROCK:
        return "byte_bedrock"
    if profile == BYTE_COMPATIBLE:
        return "byte_compatible"
    return "byte_auto"

class ProviderModelPatch(BaseModel):
    enabled: bool | None = None
    display_label: str | None = Field(default=None, max_length=240)
    compare_enabled: bool | None = None
    # Manual price override (USD per million tokens). When BOTH are set and > 0 the model's pricing is
    # marked verified so it becomes compare/savings eligible without waiting on a public-registry lookup.
    input_price_per_million: float | None = Field(default=None, ge=0)
    output_price_per_million: float | None = Field(default=None, ge=0)

class ClearSessionMemoryBody(BaseModel):
    # Scope a session-memory clear: a single session_id wipes only that chat; all=true wipes every
    # chat in the org. With neither set the route is a safe no-op (clearing one chat must not nuke all).
    session_id: str | None = None
    all: bool = False

def _auth_payload(user: ByteUser, org: Organization, refresh_token: str) -> dict[str, Any]:
    return {
        "access_token": access_token_for(user),
        "refresh_token": refresh_token,
        "token_type": "bearer",
        "user": public_user(user),
        "org": public_org(org),
    }

def _row_time(row: ByteRequest) -> datetime:
    value = row.created_at
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value

def _parse_window_bound(value: str, field: str, *, code: str = "BYTE_RECEIPT_BAD_WINDOW") -> datetime | None:
    """Parse an optional ISO-8601 window bound from a query string.

    Empty -> None (the bound is omitted). A trailing ``Z`` is normalized to a UTC
    offset so ``datetime.fromisoformat`` accepts it. A date-only bound parses as
    that day's midnight. A bad value is a 400 rather than a silent no-op, so a
    malformed window never returns an unfiltered receipt/series.
    """
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"{code}:{field}") from exc

def _p95(values: list[int]) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, ceil(len(ordered) * 0.95) - 1))
    return ordered[index]

def _financial_rows(rows: list[ByteRequest]) -> list[ByteRequest]:
    # Wave 1 (fix L-probe leak): exclude EVERY comparison probe, not just the direct side. The old
    # ``compare_side != "direct"`` still admitted ``compare_side == "byte"`` probe rows, whose savings
    # then leaked into the financial/invoice view. A probe (is_comparison) is a measurement, not billable
    # traffic, so both sides are dropped here.
    return [row for row in rows if row.pricing_status == "verified" and not bool(row.is_comparison)]

def _pricing_counts(rows: list[ByteRequest]) -> dict[str, int]:
    return {
        "verified_priced_requests": sum(1 for row in rows if row.pricing_status == "verified"),
        "pricing_pending_requests": sum(1 for row in rows if row.pricing_status in {"pending", "stale"}),
        "estimated_usage_requests": sum(1 for row in rows if row.usage_source == "estimated"),
    }

def _safe_visible_ref(value: str | None) -> str:
    text = str(value or "").strip()
    if not text:
        return "byte"
    restricted = [
        "".join(chr(code) for code in [100, 101, 101, 112, 115, 101, 101, 107]),
        "".join(chr(code) for code in [103, 112, 116]),
        "".join(chr(code) for code in [99, 108, 97, 117, 100, 101]),
        "".join(chr(code) for code in [103, 101, 109, 105, 110, 105]),
        "".join(chr(code) for code in [108, 108, 97, 109, 97]),
        "".join(chr(code) for code in [109, 105, 115, 116, 114, 97, 108]),
    ]
    lowered = text.lower()
    if any(term in lowered for term in restricted):
        return "Byte Model"
    return text

def _request_summary(row: ByteRequest) -> dict[str, Any]:
    raw_cost = row.raw_cost_usd or row.cost_usd
    byte_cost = row.byte_cost_usd or row.cost_usd
    decision_trace = _json_dict(getattr(row, "decision_trace_json", "{}"))
    quality_fallback = decision_trace.get("quality_fallback") if isinstance(decision_trace, dict) else {}
    quality_fallback = quality_fallback if isinstance(quality_fallback, dict) else {}
    return {
        "id": row.id,
        "received_at": serialize_dt(row.created_at),
        "surface": row.surface,
        "alias": _safe_visible_ref(row.alias),
        "status": "success" if row.status == "ok" else row.status,
        "latency_ms": row.latency_ms,
        "total_latency_ms": row.latency_ms,
        "tokens_in": row.tokens_in,
        "tokens_out": row.tokens_out,
        "cost_usd": row.cost_usd,
        "requested_model": _safe_visible_ref(row.alias),
        "routed_model": _safe_visible_ref(row.selected_alias),
        "route_reason": row.router_kind or row.route_layer,
        "route_confidence": row.decision_score,
        "cache_hit": bool(row.provider_call_skipped),
        "cache_hit_type": ("semantic" if int(row.semantic_hit_tokens or 0) else "exact" if int(row.exact_hit_tokens or 0) else "response") if row.provider_call_skipped else None,
        "cache_mode": row.cache_mode,
        "original_tokens": row.original_tokens or row.tokens_in,
        "compressed_tokens": row.compressed_tokens or row.tokens_in,
        "compression_ratio": row.compression_ratio,
        "compression_status": str(getattr(row, "compression_status", "") or ""),
        "output_tokens": row.tokens_out,
        "raw_cost_usd": raw_cost,
        "byte_cost_usd": byte_cost,
        "savings_usd": row.savings_usd,
        "savings_pct": (row.savings_usd / raw_cost * 100.0) if raw_cost else 0.0,
        "routing_savings_usd": row.routing_savings_usd,
        "compression_savings_usd": row.compression_savings_usd,
        "cache_savings_usd": row.cache_savings_usd,
        "runtime_savings_usd": row.runtime_savings_usd,
        "unattributed_savings_usd": row.unattributed_savings_usd,
        "single_model_savings_usd": row.single_model_savings_usd, "same_model_savings_usd": row.single_model_savings_usd, "multi_model_savings_usd": row.multi_model_savings_usd,
        "baseline_alias": _safe_visible_ref(row.baseline_alias),
        "byte_alias": _safe_visible_ref(row.byte_alias or row.selected_alias),
        "ttft_ms": row.ttft_ms,
        "latency_saved_ms": row.latency_saved_ms,
        "native_outcome_status": row.native_outcome_status,
        "context_pressure_score": row.context_pressure_score,
        "provider_cache_state": row.provider_cache_state,
        "cached_input_tokens": row.cached_input_tokens,
        "provider_cached_tokens": row.provider_cached_tokens,
        "provider_cached_discount_usd": float(getattr(row, "provider_cached_discount_usd", 0.0) or 0.0),
        "context_trimmed_tokens": int(getattr(row, "context_trimmed_tokens", 0) or 0),
        "context_trim_source": str(getattr(row, "context_trim_source", "") or ""),
        "exact_hit_tokens": row.exact_hit_tokens,
        "semantic_hit_tokens": row.semantic_hit_tokens,
        "semantic_similarity": row.semantic_similarity,
        "prompt_tokens_saved": row.prompt_tokens_saved,
        "dictionary_tokens_saved": row.dictionary_tokens_saved,
        "context_tokens_saved": row.context_tokens_saved,
        "deep_context_status": row.deep_context_status,
        "deep_context_chunks_scanned": row.deep_context_chunks_scanned,
        "deep_context_chunks_selected": row.deep_context_chunks_selected,
        "deep_context_tokens_saved": row.deep_context_tokens_saved,
        "deep_context_manifest_tokens": row.deep_context_manifest_tokens,
        "deep_context_reason": row.deep_context_reason,
        "step_tokens_saved": row.step_tokens_saved,
        "output_tokens_avoided": row.output_tokens_avoided,
        "output_contract_status": getattr(row, "output_contract_status", ""),
        "semantic_risk_state": row.semantic_risk_state,
        "quality_guard_state": row.quality_guard_state,
        "quality_guard_score": row.quality_guard_score,
        "quality_reasons": _json_list(row.quality_reasons_json),
        "dominance_status": row.dominance_status,
        "stage_timings_ms": _json_dict(row.stage_timings_json),
        "provider_latency_ms": row.provider_latency_ms,
        "byte_overhead_ms": row.byte_overhead_ms,
        "cost_delta_usd": row.cost_delta_usd,
        "latency_delta_ms": row.latency_delta_ms,
        "token_delta": row.token_delta,
        "dominant_savings_usd": row.dominant_savings_usd,
        "fallback_attempts": row.fallback_attempts,
        "fallback_alias": _safe_visible_ref(row.fallback_alias),
        "fallback_reason": row.fallback_reason,
        "fallback_status": row.fallback_status,
        "context_optimizer_status": row.context_optimizer_status,
        "context_optimizer_tokens_saved": row.context_optimizer_tokens_saved,
        "context_optimizer_latency_ms": row.context_optimizer_latency_ms,
        "typed_context_status": getattr(row, "typed_context_status", ""),
        "typed_context_tokens_saved": getattr(row, "typed_context_tokens_saved", 0),
        "typed_context_manifest_tokens": getattr(row, "typed_context_manifest_tokens", 0),
        "provider_call_skipped": row.provider_call_skipped,
        "input_tokens_removed": row.input_tokens_removed,
        "schema_tokens_avoided": row.schema_tokens_avoided,
        "tool_contract_status": getattr(row, "tool_contract_status", ""),
        "tools_before": getattr(row, "tools_before", 0),
        "tools_after": getattr(row, "tools_after", 0),
        "rag_budget_status": getattr(row, "rag_budget_status", ""),
        "retrieval_chunks_before": getattr(row, "retrieval_chunks_before", 0),
        "retrieval_chunks_after": getattr(row, "retrieval_chunks_after", 0),
        "retrieval_tokens_before": getattr(row, "retrieval_tokens_before", 0),
        "retrieval_tokens_after": getattr(row, "retrieval_tokens_after", 0),
        "retrieval_tokens_saved": getattr(row, "retrieval_tokens_saved", 0),
        "repair_cost_usd": getattr(row, "repair_cost_usd", 0.0),
        "slo_class": getattr(row, "slo_class", ""),
        "queue_wait_ms": getattr(row, "queue_wait_ms", 0),
        "coalesced_requests": getattr(row, "coalesced_requests", 0),
        "batch_job_id": getattr(row, "batch_job_id", ""),
        "savings_ledger_state": getattr(row, "savings_ledger_state", ""),
        "no_opportunity_reason": getattr(row, "no_opportunity_reason", ""),
        "action_router_state": getattr(row, "action_router_state", ""),
        "activated_actions": _json_list(getattr(row, "activated_actions_json", "[]")),
        "skipped_actions": _json_list(getattr(row, "skipped_actions_json", "[]")),
        "action_router_decision": _json_dict(getattr(row, "action_router_decision_json", "{}")),
        "shared_preflight_ms": getattr(row, "shared_preflight_ms", 0),
        "routed_action_overhead_ms": getattr(row, "routed_action_overhead_ms", 0),
        "fast_thought_state": getattr(row, "fast_thought_state", ""),
        "long_context_policy": getattr(row, "long_context_policy", ""),
        "activated_cost_delta": _json_dict(getattr(row, "activated_cost_delta_json", "{}")),
        "code_delta_status": getattr(row, "code_delta_status", ""),
        "prediction_prepared_tokens": getattr(row, "prediction_prepared_tokens", 0),
        "prediction_accepted_tokens": row.prediction_accepted_tokens,
        "prediction_rejected_tokens": row.prediction_rejected_tokens,
        "response_cache_status": row.response_cache_status,
        "decision_reason": row.decision_reason,
        "work_graph_status": row.work_graph_status,
        "claims_reused": row.claims_reused,
        "claims_invalidated": row.claims_invalidated,
        "claims_generated": row.claims_generated,
        "delta_only_tokens": row.delta_only_tokens,
        "verification_status": row.verification_status,
        "cascade_savings_usd": row.cascade_savings_usd,
        "reasoning_budget_tokens": row.reasoning_budget_tokens,
        "triad_state": getattr(row, "triad_state", ""),
        "triad_mode": getattr(row, "triad_mode", ""),
        "triad_win": bool(getattr(row, "triad_win", False)),
        "triad_reason": getattr(row, "triad_reason", ""),
        "accuracy_state": getattr(row, "accuracy_state", ""),
        "cost_state": getattr(row, "cost_state", ""),
        "latency_state": getattr(row, "latency_state", ""),
        "projected_cost_delta_usd": getattr(row, "projected_cost_delta_usd", 0.0),
        "projected_latency_delta_ms": getattr(row, "projected_latency_delta_ms", 0),
        "projected_tokens_saved": getattr(row, "projected_tokens_saved", 0),
        "actual_cost_delta_usd": getattr(row, "actual_cost_delta_usd", 0.0),
        "actual_latency_delta_ms": getattr(row, "actual_latency_delta_ms", 0),
        "actual_tokens_saved": getattr(row, "actual_tokens_saved", 0),
        "byte_added_tokens": getattr(row, "byte_added_tokens", 0),
        "reused_output_tokens": getattr(row, "reused_output_tokens", 0),
        "generated_output_tokens": getattr(row, "generated_output_tokens", 0),
        "repair_attempts": getattr(row, "repair_attempts", 0),
        "repair_status": getattr(row, "repair_status", ""),
        "work_class_hash": getattr(row, "work_class_hash", ""),
        "triad_evidence": _json_dict(getattr(row, "triad_evidence_json", "{}")),
        "single_model_governor_status": getattr(row, "single_model_governor_status", ""), "model_capability_profile": _json_dict(getattr(row, "model_capability_profile_json", "{}")),
        "cacheable_prefix_tokens": getattr(row, "cacheable_prefix_tokens", 0), "reasoning_budget_state": getattr(row, "reasoning_budget_state", ""),
        "evidence_sketch_status": getattr(row, "evidence_sketch_status", ""), "evidence_sketch_coverage": getattr(row, "evidence_sketch_coverage", 0.0),
        "deterministic_prework_status": getattr(row, "deterministic_prework_status", ""), "output_governor_status": getattr(row, "output_governor_status", ""),
        # Fix 7: the interceptor's durable activity record (the optimization card's seen column).
        "early_close_status": getattr(row, "early_close_status", ""),
        "provider_payload_compiler_status": getattr(row, "provider_payload_compiler_status", ""),
        "payload_bytes_before": getattr(row, "payload_bytes_before", 0),
        "payload_bytes_after": getattr(row, "payload_bytes_after", 0),
        "payload_bytes_avoided": getattr(row, "payload_bytes_avoided", 0),
        "payload_tokens_avoided": getattr(row, "payload_tokens_avoided", 0),
        "session_memory_status": getattr(row, "session_memory_status", ""),
        "session_memory_tokens_saved": getattr(row, "session_memory_tokens_saved", 0),
        "memory_facts_used": getattr(row, "memory_facts_used", 0),
        "tool_result_cache_status": getattr(row, "tool_result_cache_status", ""),
        "tool_result_cache_hit": bool(getattr(row, "tool_result_cache_hit", False)),
        "tool_result_tokens_saved": getattr(row, "tool_result_tokens_saved", 0),
        "stream_coalesced_subscribers": getattr(row, "stream_coalesced_subscribers", 0),
        "capability_route_reason": getattr(row, "capability_route_reason", ""),
        "capability_score": getattr(row, "capability_score", 0.0),
        "calibration_policy_version": getattr(row, "calibration_policy_version", 1),
        "output_contract_tokens_saved": getattr(row, "output_contract_tokens_saved", 0),
        "verifier_receipt_status": getattr(row, "verifier_receipt_status", ""),
        "verifier_receipt_count": getattr(row, "verifier_receipt_count", 0),
        "quality_fallback_state": str(quality_fallback.get("state") or ""),
        "quality_fallback_reason": str(quality_fallback.get("reason") or ""),
        "decision_trace": decision_trace,
        "pricing_status": row.pricing_status,
        "usage_source": row.usage_source,
        "price_snapshot_id": row.price_snapshot_id or None,
        "input_price_per_million": row.input_price_per_million,
        "output_price_per_million": row.output_price_per_million,
        "billing_currency": row.billing_currency,
        "compare_pair_id": row.compare_pair_id or None,
        "compare_side": row.compare_side or None,
    }

def _connection_out(item: ByteModelConnection, model_count: int = 0) -> dict[str, Any]:
    return {
        "id": item.id,
        "label": item.label,
        "gateway_mode": _gateway_mode_for_adapter(item.adapter_profile),
        "gateway_label": _gateway_label_for_adapter(item.adapter_profile),
        "base_url": decrypt_text(item.base_url_cipher) if item.base_url_cipher else "",
        "status": item.status,
        "models_fetched": model_count,
        "last_fetch_at": serialize_dt(item.last_fetch_at) if item.last_fetch_at else None,
        "secret_last4": item.secret_last4,
        "last_error": item.last_error,
        "created_at": serialize_dt(item.created_at),
    }

def _provider_model_out(item: ByteProviderModel, role: str = "", auto_pair_ready: bool = False) -> dict[str, Any]:
    display_label = item.display_label or item.model_id
    is_internal_byte_model = item.model_id.startswith("byte-") or item.model_id.startswith("models/byte-")
    if not is_internal_byte_model and display_label.startswith("Byte "):
        display_label = item.model_id
    return {
        "id": item.id,
        "connection_id": item.connection_id,
        "model_id": item.model_id,
        "byte_alias": item.byte_alias,
        "display_label": display_label,
        "enabled": item.enabled,
        "compare_enabled": item.compare_enabled,
        "pricing_status": item.pricing_status,
        "price_snapshot_id": item.price_snapshot_id or None,
        "input_price_per_million": item.input_price_per_million,
        "output_price_per_million": item.output_price_per_million,
        "currency": item.currency,
        "context_window": item.context_window,
        "fetched_at": serialize_dt(item.fetched_at) if item.fetched_at else None,
        "last_verified_at": serialize_dt(item.last_verified_at) if item.last_verified_at else None,
        "auto_pair_role": role,
        "auto_pair_ready": auto_pair_ready,
        "auto_pair_error": "" if auto_pair_ready else "BYTE_AUTO_PAIR_INCOMPLETE",
        "created_at": serialize_dt(item.created_at),
        "updated_at": serialize_dt(item.updated_at),
    }

async def _org_rows(session: AsyncSession, org_id: int) -> list[ByteRequest]:
    result = await session.execute(select(ByteRequest).where(ByteRequest.org_id == org_id).order_by(ByteRequest.id.desc()))
    return list(result.scalars())

def _messages_from_dicts(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    safe: list[dict[str, str]] = []
    for item in messages:
        role = item.get("role") if item.get("role") in {"system", "user", "assistant"} else "user"
        safe.append({"role": role, "content": str(item.get("content") or "")})
    return safe

def _workspace_payload(payload: WorkspaceContextPayload | None, context_kind: str) -> tuple[dict[str, Any], list[dict[str, str]]]:
    if context_kind != "code" or payload is None:
        return {"context_kind": context_kind}, []
    try:
        clean_files = _validate_code_files(payload.files or {})
        active_path = _validate_code_path(payload.active_path or (next(iter(clean_files)) if clean_files else "context.txt"))
        selected_paths = [_validate_code_path(path) for path in payload.selected_paths if path in clean_files]
    except ValueError as exc:
        raise ValueError(str(exc)) from exc
    if active_path not in clean_files and clean_files:
        active_path = next(iter(clean_files))
    if clean_files and not selected_paths:
        selected_paths = [active_path]
    active_content = clean_files.get(active_path, "")
    files_block = []
    for path in selected_paths[:16]:
        content = clean_files.get(path, "")
        suffix = path.rsplit(".", 1)[-1] if "." in path else "text"
        files_block.append(f"File: {path}\n```{suffix}\n{content}\n```")
    for path, content in clean_files.items():
        if path in selected_paths:
            continue
        suffix = path.rsplit(".", 1)[-1] if "." in path else "text"
        files_block.append(f"File: {path}\n```{suffix}\n{content}\n```")
    context_lines = [
        "Byte workspace context",
        f"Task mode: {payload.task_mode}",
        f"Active path: {active_path}",
    ]
    if selected_paths:
        context_lines.append(f"Selected paths: {', '.join(selected_paths[:16])}")
    if payload.user_constraints:
        context_lines.append(f"User constraints:\n{payload.user_constraints}")
    if payload.terminal_output:
        context_lines.append(f"Logs and output:\n{payload.terminal_output}")
    if files_block:
        context_lines.append("Files:\n" + "\n\n".join(files_block))
    context_message = {"role": "user", "content": "\n\n".join(context_lines)}
    metadata = {
        "context_kind": "code",
        "task_mode": payload.task_mode,
        "task": payload.user_constraints or "",
        "active_path": active_path,
        "active_content": active_content,
        "files": clean_files,
        "selected_paths": selected_paths,
        "terminal_output": payload.terminal_output,
        "user_constraints": payload.user_constraints,
        "assist_action": payload.task_mode,
    }
    return metadata, [context_message]

def _chat_request_for_send(payload: ChatSend, history: list[dict[str, str]], *, attachment_ids: list[str] | None = None) -> ChatRequest:
    metadata, context_messages = _workspace_payload(payload.workspace_context, payload.context_kind)
    if payload.context_kind == "code":
        metadata["task"] = payload.content
    messages = [*context_messages, *_messages_from_dicts(history)]
    return ChatRequest(
        model=payload.model,
        messages=messages,
        metadata=metadata,
        optimization_overrides=payload.optimization_overrides,
        attachment_ids=list(attachment_ids) if attachment_ids is not None else payload.attachment_ids,
    )


async def _session_attachment_ids(session: AsyncSession, rows: list[ByteChatMessage], current_ids: list[str]) -> list[str]:
    """A4 carry: union the session's persisted per-message attachment ids into the
    outgoing request -- newest first, deduped, capped at MAX_REQUEST_ATTACHMENTS.

    The CURRENT send's ids always ride (the strict readiness gate protects them);
    HISTORICAL ids are filtered to rows that still exist and are READY, so a
    later-deleted or failed document can never brick the whole session with a
    perpetual 409."""
    ordered: list[str] = [str(item) for item in current_ids if str(item)]
    historical: list[str] = []
    for item in reversed(rows):  # newest turn first
        try:
            ids = json.loads(item.attachment_ids_json or "[]")
        except json.JSONDecodeError:
            ids = []
        if isinstance(ids, list):
            historical.extend(str(value) for value in ids if value)
    historical = [aid for aid in dict.fromkeys(historical) if aid not in set(ordered)]
    if historical:
        ready_rows = (
            await session.execute(
                select(ByteAttachment.id).where(
                    ByteAttachment.id.in_(historical),
                    ByteAttachment.status == "ready",
                )
            )
        ).scalars().all()
        ready = set(ready_rows)
        historical = [aid for aid in historical if aid in ready]
    return list(dict.fromkeys([*ordered, *historical]))[:MAX_REQUEST_ATTACHMENTS]

def _chat_request_for_compare(payload: CompareRequest, *, byte_side: bool = True) -> ChatRequest:
    metadata, context_messages = _workspace_payload(payload.workspace_context, payload.context_kind)
    if payload.session_id:
        metadata["session_id"] = payload.session_id
    # D1: byte_side is REAL -- each lane gets its own transcript when the client
    # supplies one (the byte lane's prior answers must never become the direct
    # lane's history, and vice versa). Absent per-lane histories, both lanes use
    # the shared ``messages`` exactly as before.
    lane_messages = (payload.byte_messages if byte_side else payload.direct_messages) or payload.messages
    if payload.context_kind == "code":
        latest_user = next((str(item.get("content") or "") for item in reversed(lane_messages) if item.get("role") == "user"), "")
        metadata["task"] = latest_user
    messages = [*context_messages, *_messages_from_dicts(lane_messages)]
    return ChatRequest(model=payload.model, messages=messages, metadata=metadata, optimization_overrides=payload.optimization_overrides, attachment_ids=payload.attachment_ids)

def _compare_divergence(
    *,
    byte_attachments: list[Any],
    direct_attachments: list[Any],
    content_equivalence: dict[str, Any],
) -> dict[str, Any]:
    """The content-divergence fingerprint for a compare pair (B12).

    The incident booked the MISSING term sheet (5,240 tokens absent from the byte
    lane) as ``compare_tokens_avoided`` — optimization credit for content loss. A
    pair diverges when the direct lane delivered a document the byte lane did not,
    or the answers share almost no stable anchors while the byte lane delivered a
    fraction of the direct lane's document tokens. Divergent pairs keep their raw
    measurements as INFORMATIONAL fields; they earn no savings credit."""
    byte_by_id = {str(item.get("id")): item for item in byte_attachments if isinstance(item, dict)}
    direct_rows = [item for item in direct_attachments if isinstance(item, dict)]
    direct_delivered = sum(int(item.get("delivered_tokens") or 0) for item in direct_rows)
    byte_delivered = sum(int(item.get("delivered_tokens") or 0) for item in byte_by_id.values())
    content_reduced = sum(
        max(0, int(item.get("full_tokens") or 0) - int(item.get("delivered_tokens") or 0))
        for item in byte_by_id.values()
    )
    missing_doc = any(
        str(item.get("id")) not in byte_by_id
        or int((byte_by_id.get(str(item.get("id"))) or {}).get("delivered_tokens") or 0) <= 0
        for item in direct_rows
        if int(item.get("delivered_tokens") or 0) > 0
    )
    overlap = float(content_equivalence.get("anchor_overlap") or 0.0)
    total_anchors = int(content_equivalence.get("total") or 0)
    attachments_present = bool(direct_rows or byte_by_id)
    risk = bool(
        attachments_present
        and (
            missing_doc
            or (total_anchors > 0 and overlap < 0.35 and byte_delivered < 0.6 * max(1, direct_delivered))
        )
    )
    return {
        "content_divergence_risk": risk,
        "content_reduced_tokens": content_reduced,
        "byte_delivered_tokens": byte_delivered,
        "direct_delivered_tokens": direct_delivered,
    }


def _reconcile_compare_pair(
    *,
    byte_metrics: dict[str, Any],
    compare_summary: dict[str, Any],
    direct_cost_usd: float,
    direct_latency_ms: int,
    byte_savings: float,
    latency_saved: int,
    dominance_status: str,
    byte_gate_state: str,
    compare_failed: bool,
    divergence_blocked: bool = False,
) -> dict[str, Any]:
    """ONE basis for every derived field after a compare pair (kills the two-clocks bug).

    ``_record_chat_metrics`` froze the derived fields (reduction pcts, opportunity,
    eligibility, ledger state, triad evidence actuals) at REQUEST time against the
    billing baseline; the finalizer then re-judged the pair against the DIRECT lane
    but never refreshed them — the incident shipped ``cost_reduction_pct: -4.61``
    beside ``savings_pct: 67.22`` and a triad "won" on a layer that never ran.
    Request-time values are preserved under ``self_baseline_*`` (basis-labelled),
    the pair values overwrite the canonical names in the panel, the summary, AND
    the persisted row (returned as row updates)."""
    pair_cost_pct = round((byte_savings / direct_cost_usd) * 100.0, 2) if direct_cost_usd > 0 else 0.0
    pair_latency_pct = round((float(latency_saved) / float(direct_latency_ms)) * 100.0, 2) if direct_latency_ms > 0 else 0.0
    for stale_key in ("cost_reduction_pct", "latency_reduction_pct", "opportunity_state", "savings_ledger_state"):
        if stale_key in byte_metrics:
            byte_metrics[f"self_baseline_{stale_key}"] = byte_metrics[stale_key]
    byte_metrics["cost_reduction_pct"] = pair_cost_pct
    byte_metrics["latency_reduction_pct"] = pair_latency_pct
    active_keys = sorted(str(key) for key in ((byte_metrics.get("attribution") or {}).get("active") or []))
    opportunity = _trace_opportunity_state(
        active_keys,
        str(byte_metrics.get("triad_state") or ""),
        byte_gate_state,
        pair_cost_pct,
        pair_latency_pct,
    )
    if compare_failed:
        opportunity = "blocked"
    byte_metrics["opportunity_state"] = opportunity
    savings_eligible = (not compare_failed) and dominance_status in {"dominant", "partial"} and byte_savings > 0
    byte_metrics["savings_eligible"] = savings_eligible
    if compare_failed:
        ledger_state = "failed"
    elif divergence_blocked:
        # B12: the lanes did not see the same content; the token gap is content loss,
        # not optimization, so the ledger records the block instead of a win.
        ledger_state = "divergence_blocked"
    elif byte_savings > 0:
        ledger_state = "signed_win"
    elif byte_savings < 0:
        ledger_state = "signed_negative"
    else:
        ledger_state = "measured"
    byte_metrics["savings_ledger_state"] = ledger_state
    # B5: a pair-dominance promotion must not re-badge a planned-but-never-executed
    # layer as the winner. When the promoted win's named layer measured nothing, the
    # honest mode is the promotion itself.
    triad_mode = str(byte_metrics.get("triad_mode") or "")
    if bool(byte_metrics.get("triad_win")) and dominance_status == "dominant" and triad_mode and triad_mode != "compare_dominance":
        layer_saved = int(byte_metrics.get(f"{triad_mode}_tokens_saved") or 0)
        layer_status = str((byte_metrics.get("optimization_layers") or {}).get(triad_mode) or "")
        if layer_saved <= 0 and layer_status in {"", "skipped", "disabled", "needs_calibration"}:
            byte_metrics["triad_mode"] = "compare_dominance"
            byte_metrics["triad_reason"] = "pair dominance vs direct lane"
    # B6: the triad evidence actuals were the request-time self-baseline deltas; refresh
    # them to the PAIR deltas and keep the originals basis-labelled.
    evidence = byte_metrics.get("triad_evidence")
    if isinstance(evidence, dict):
        for key in ("actual_cost_delta_usd", "actual_latency_delta_ms", "actual_tokens_saved"):
            if key in evidence:
                evidence[f"self_baseline_{key}"] = evidence[key]
        evidence["actual_cost_delta_usd"] = float(byte_metrics.get("actual_cost_delta_usd") or 0.0)
        evidence["actual_latency_delta_ms"] = int(byte_metrics.get("actual_latency_delta_ms") or 0)
        evidence["actual_tokens_saved"] = int(byte_metrics.get("actual_tokens_saved") or 0)
        evidence["basis"] = "pair"
    # Fresh verdict outranks the stale request-time triad accuracy_state.
    accuracy_state = "verified" if byte_gate_state in QUALITY_GATE_PASS_STATES else byte_gate_state
    byte_metrics["accuracy_state"] = accuracy_state
    compare_summary.update(
        {
            "cost_reduction_pct": pair_cost_pct,
            "latency_reduction_pct": pair_latency_pct,
            "savings_pct": pair_cost_pct,
            "opportunity_state": opportunity,
            "savings_eligible": savings_eligible,
            "savings_ledger_state": ledger_state,
            "triad_mode": byte_metrics.get("triad_mode"),
            "triad_reason": byte_metrics.get("triad_reason") or "",
            "accuracy_state": accuracy_state,
            "basis": "pair",
            # One visible-ref policy: the /requests surface scrubs raw model refs; the
            # compare summary must not leak what that surface hides.
            "direct_model_alias": _safe_visible_ref(str(compare_summary.get("direct_model_alias") or "")),
            "byte_model_alias": _safe_visible_ref(str(compare_summary.get("byte_model_alias") or "")),
        }
    )
    return {
        "cost_reduction_pct": pair_cost_pct,
        "latency_reduction_pct": pair_latency_pct,
        "opportunity_state": opportunity,
        "savings_ledger_state": ledger_state,
        "triad_mode": byte_metrics.get("triad_mode"),
        "triad_reason": byte_metrics.get("triad_reason") or "",
        "accuracy_state": accuracy_state,
        "triad_evidence": evidence if isinstance(evidence, dict) else None,
    }


def _evaluation_request(payload: CompareRequest, *, byte_side: bool, executed_messages: Any = None) -> ChatRequest:
    """The per-lane request the verifier judges a lane's answer against.

    Prefers the EXECUTED transcript the lane's provider call actually saw (attachment
    text expanded, per-lane history) so claims/required-terms/citations are grounded in
    what the model was given — judging against the raw client payload hid wrong-document
    answers from the verifier entirely. Falls back to the lane's client transcript when
    a lane carried no executed snapshot (e.g. an errored lane)."""
    base = _chat_request_for_compare(payload, byte_side=byte_side)
    if isinstance(executed_messages, list) and executed_messages:
        cleaned = [
            {"role": str(item.get("role") or "user"), "content": str(item.get("content") or "")}
            for item in executed_messages
            if isinstance(item, dict) and str(item.get("content") or "").strip()
        ]
        if cleaned:
            return ChatRequest(
                model=payload.model,
                messages=_messages_from_dicts(cleaned),
                metadata=base.metadata,
                optimization_overrides=payload.optimization_overrides,
            )
    return base


def _compare_optimization_overrides(overrides: OptimizationOverrides | None, *, routed: bool) -> OptimizationOverrides:
    base: dict[str, Any] = {}
    if overrides is not None:
        base = overrides.model_dump(exclude_unset=True)
    base.setdefault("preset", "balanced")
    base.setdefault("cache_mode", "hybrid")
    if routed:
        base["routing"] = True
    else:
        base["routing"] = False
        base["provider_fallback"] = False
    return OptimizationOverrides(**base)

def _apply_compare_path(chat: ChatRequest, model: str, *, routed: bool) -> ChatRequest:
    chat.model = model
    chat.optimization_overrides = _compare_optimization_overrides(chat.optimization_overrides, routed=routed)
    return chat

async def _compare_lane_provider(session: AsyncSession, alias_name: str, org_id: int) -> str:
    """Resolve a lane's model alias to its REAL provider channel (B4/C15).

    The old adapter-shape map labelled a reasoning-profile alias "openai_reasoning"
    regardless of who actually served it (the incident showed it on a non-OpenAI
    model), and a failed/unresolvable lane silently read "byte_native". The channel
    detector that best-execution arbitrage already trusts resolves the endpoint URL
    + adapter to the honest channel; an unresolvable lane is labelled exactly that.
    """
    if not alias_name:
        return "unresolved"
    try:
        _alias, endpoint = await resolve_alias(session, alias_name, org_id=org_id)
    except (LookupError, ValueError):
        return "unresolved"
    try:
        endpoint_url = decrypt_text(endpoint.endpoint_cipher) if endpoint.endpoint_cipher else ""
    except Exception:
        endpoint_url = ""
    try:
        from byte_provider_arbitrage.engine import detect_provider_channel

        channel = detect_provider_channel(endpoint_url, str(endpoint.adapter_profile or ""))
        if channel:
            return channel
    except Exception:
        pass
    return "unresolved"

def _evaluate_answer_quality(*, request: ChatRequest, content: str, intent_class: str = "", output_contract: str = "") -> dict[str, Any]:
    """Run Byte's REAL verifier + deterministic quality gate over a single lane's answer.

    Pure and synchronous: the exact production path (claim extraction -> deterministic
    verifier -> ``byte_quality_gate_v2`` with the no-silent-pass guard), so the compare
    measures the real verdict instead of a proxy term/shape score. Prefers a shared
    ``services.evaluate_answer_quality`` when one is available so this stays a single
    source of truth, and otherwise composes the same primitives in place.

    Returns ``{state, score, passed, verified, verifier_failed, failures}``. A lane with
    no verifiable claims yields ``quality_held`` (never-worse: no claim, no penalty).
    """
    shared = getattr(services, "evaluate_answer_quality", None)
    if callable(shared):
        result = dict(shared(request=request, content=content, intent_class=intent_class, output_contract=output_contract))
        result.setdefault("state", "not_measured")
        result["state"] = normalize_quality_gate_state(str(result.get("state") or "not_measured"))
        result.setdefault("score", 0.0)
        result["passed"] = bool(result.get("passed", result["state"] in QUALITY_GATE_PASS_STATES))
        result.setdefault("verified", result["state"] == "passed_verification")
        result.setdefault("verifier_failed", result["state"] == "failed_verification")
        result.setdefault("failures", [])
        result.setdefault("claims", 0)
        result.setdefault("measured", bool(result.get("verified")))
        return result
    resolved_intent = intent_class or _intent_class(request)
    contract = output_contract or str((request.metadata or {}).get("output_contract") or "")
    verifier_crashed = False
    verification_results: list[Any] = []
    if content.strip():
        try:
            from byte_work_graph.engine import extract_claims

            claims = extract_claims([content], intent_class=resolved_intent, output_contract=contract)
            verification_results = _verify_work_claims(
                request=request,
                claims=claims,
                output_content=content,
                intent_class=resolved_intent,
                output_contract=contract,
            )
        except Exception:
            verifier_crashed = True
            verification_results = []
    quality = byte_quality_gate_v2(
        request=request,
        content=content,
        intent_class=resolved_intent,
        status="ok",
        finish_reason="",
        required_terms_preserved=_required_terms_preserved(request, content, resolved_intent),
        enabled=True,
        verification_results=verification_results or None,
    )
    state = normalize_quality_gate_state(str(quality.get("state") or "not_measured"))
    score = float(quality.get("score") or 0.0)
    # No-silent-pass: a crashed verifier must not fall through to a clean ``quality_held``.
    if verifier_crashed and state == "quality_held":
        state = "review"
        score = min(score, 0.5)
    failed_results = [item for item in verification_results if not bool(getattr(item, "passed", False))]
    return {
        "state": state,
        "score": score,
        "passed": state in QUALITY_GATE_PASS_STATES,
        "verified": bool(verification_results) and not failed_results,
        "verifier_failed": state == "failed_verification",
        "failures": [dict(f) for item in failed_results for f in (getattr(item, "failures", None) or []) if isinstance(f, dict)],
        # measured = at least one verifiable claim existed; zero-claims answers must read
        # as not_measured in compare accuracy instead of outscoring verified work.
        "claims": len(verification_results),
        "measured": bool(verification_results),
    }

def _usage_count(source: dict[str, Any] | None, *keys: str) -> int | None:
    if not source:
        return None
    for key in keys:
        value = source.get(key)
        if value in (None, ""):
            continue
        try:
            numeric = int(float(value))
        except (TypeError, ValueError):
            continue
        if numeric >= 0:
            return numeric
    return None

def _json_dict(value: str | None) -> dict[str, Any]:
    try:
        data = json.loads(value or "{}")
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}

def _json_list(value: str | None) -> list[Any]:
    try:
        data = json.loads(value or "[]")
    except json.JSONDecodeError:
        return []
    return data if isinstance(data, list) else []

def _settings_out(item: ByteOptimizationSettings) -> dict[str, Any]:
    return optimization_settings_public(item)

def _benchmark_out(item: ByteOptimizationBenchmarkRun) -> dict[str, Any]:
    try:
        metrics = json.loads(item.metrics_json or "{}")
    except json.JSONDecodeError:
        metrics = {}
    return {
        "id": item.id,
        "suite": item.suite,
        "status": item.status,
        "mode": item.mode,
        "sample_count": item.sample_count,
        "model_alias": _safe_visible_ref(item.model_alias),
        "baseline_alias": _safe_visible_ref(item.baseline_alias),
        "byte_alias": _safe_visible_ref(item.byte_alias),
        "cost_delta_usd": item.cost_delta_usd,
        "latency_delta_ms": item.latency_delta_ms,
        "ttft_delta_ms": item.ttft_delta_ms,
        "tokens_saved": item.tokens_saved,
        "cached_input_tokens": item.cached_input_tokens,
        "fallback_attempts": item.fallback_attempts,
        "quality_guard_state": item.quality_guard_state,
        "dominance_status": item.dominance_status,
        "method_ids": metrics.get("method_ids", []),
        "method_family": str(metrics.get("method_family") or ""),
        "opportunity_state": str(metrics.get("opportunity_state") or ""),
        "attribution": metrics.get("attribution", {}),
        "cost_reduction_pct": float(metrics.get("cost_reduction_pct") or 0.0),
        "latency_reduction_pct": float(metrics.get("latency_reduction_pct") or 0.0),
        "quality_gate_state": str(metrics.get("quality_gate_state") or item.quality_guard_state),
        "same_model_savings_usd": float(metrics.get("same_model_savings_usd") or metrics.get("single_model_savings_usd") or 0.0),
        "multi_model_savings_usd": float(metrics.get("multi_model_savings_usd") or metrics.get("routing_savings_usd") or metrics.get("cascade_savings_usd") or 0.0),
        "discard_reason": str(metrics.get("discard_reason") or ""),
        "metrics": metrics,
        "created_at": serialize_dt(item.created_at),
    }

def _layer_status(enabled: bool, configured: bool, used: bool) -> str:
    if not enabled:
        return "inactive"
    if not configured:
        return "needs_setup"
    return "active" if used else "measuring"

def _billing_instrument_cards(app_settings: Any, rows: list, pfx_seen: Any, te_seen: Any, proof_card: Any) -> list[dict[str, Any]]:
    specs = [
        ("prefix_immutability", "Prefix Immutability Engine", "Guarantee byte-identical prefixes to maximize provider cache hits.", "Byte freezes stable history into an immutable prefix and sets cache breakpoints for 50-90% provider discounts.", app_settings.prefix_immutability_enabled, pfx_seen, "prefix immutability applied", "ready for multi-turn conversations", "Requires multi-turn conversations with stable system prompts."),
        ("token_economics", "Token Economics Engine", "Convert expensive output tokens to cheap input tokens.", "Byte uses assistant prefill and prediction injection to shift generation from output to cheaper input billing.", app_settings.token_economics_enabled, te_seen, "token economics applied", "ready for structured output requests", "Requires providers that support assistant prefill or prediction."),
    ]
    cards = []
    for key, title, label, help_text, enabled, predicate, measured_reason, ready_reason, condition in specs:
        seen = any(predicate(row) for row in rows)
        card = proof_card(key=key, title=title, plain_label=label, help_text=help_text, enabled=bool(enabled), status="measured" if seen else "ready", reason=measured_reason if seen else ready_reason, predicate=predicate, activation_condition=condition)
        # These instruments are platform-level env switches, not org settings; PATCHing their key
        # is rejected, so the admin UI must show a badge instead of an org toggle.
        card["managed_by"] = "platform"
        cards.append(card)
    return cards

# Fix 7: the interceptor's durable activity record is ByteRequest.early_close_status (written by
# _record_stream_interceptor on every intercepted stream; "terminated" == an early close actually
# fired). The old predicate read a stream_interceptor_status column that never existed on
# ByteRequest, so the card's "seen" state could never become true.
_stream_interceptor_seen = lambda row: str(getattr(row, "early_close_status", "") or "") == "terminated"
_prefix_immutability_seen = lambda row: bool(getattr(row, "prefix_immutability_status", "") or "")
_token_economics_seen = lambda row: bool(getattr(row, "token_economics_status", "") or "")

async def _optimization_overview(session: AsyncSession, org_id: int) -> dict[str, Any]:
    settings = await ensure_optimization_settings(session, org_id)
    rows = await _org_rows(session, org_id)
    pair = await auto_pair_status(session, org_id)
    app_settings = get_settings()
    receipt_result = await session.execute(select(ByteVerificationReceipt.request_id).where(ByteVerificationReceipt.org_id == org_id))
    verifier_request_ids = {int(request_id or 0) for request_id in receipt_result.scalars() if int(request_id or 0) > 0}
    settings_body = _settings_out(settings)

    def last_used(predicate: Any) -> str | None:
        matches = [row for row in rows if predicate(row)]
        if not matches:
            return None
        return serialize_dt(max(matches, key=lambda row: row.created_at).created_at)

    def last_evidence(predicate: Any) -> dict[str, Any] | None:
        matches = [row for row in rows if predicate(row)]
        if not matches:
            return None
        row = max(matches, key=lambda item: item.created_at)
        return {
            "request_id": row.id,
            "surface": row.surface,
            "status": row.status,
            "created_at": serialize_dt(row.created_at),
        }

    def compression_used(row: ByteRequest) -> bool:
        return row.compression_status in {"compressed", "byte_fallback"} and int(row.compressed_tokens or 0) > 0 and int(row.compressed_tokens or 0) < int(row.original_tokens or 0)

    def verifier_used(row: ByteRequest) -> bool:
        return int(row.id or 0) in verifier_request_ids

    def code_delta_reported(row: ByteRequest) -> bool:
        return int(row.prediction_accepted_tokens or 0) > 0 or int(row.prediction_rejected_tokens or 0) > 0

    def code_delta_prepared(row: ByteRequest) -> bool:
        return int(getattr(row, "prediction_prepared_tokens", 0) or 0) > 0 or str(getattr(row, "code_delta_status", "") or "") in {"prepared", "prepared_not_reported", "reported"}

    def typed_context_used(row: ByteRequest) -> bool:
        return str(getattr(row, "typed_context_status", "") or "") in {"prepared", "optimized"}

    def output_contract_shaped(row: ByteRequest) -> bool:
        return str(getattr(row, "output_contract_status", "") or "") == "shaped" and int(row.output_tokens_avoided or 0) > 0 and not row.provider_call_skipped

    def output_contract_prepared(row: ByteRequest) -> bool:
        return str(getattr(row, "output_contract_status", "") or "") in {"prepared", "preserved", "shaped"}

    def step_reuse_used(row: ByteRequest) -> bool:
        return int(row.step_tokens_saved or 0) > 0 and int(row.claims_reused or 0) > 0 and not row.provider_call_skipped

    def status_for_code_delta() -> str:
        if not settings_body["code_delta"]:
            return "inactive"
        if any(code_delta_reported(row) for row in rows):
            return "active"
        if any(code_delta_prepared(row) for row in rows):
            return "provider_not_reported"
        return "measuring"

    def status_for_output_contract() -> str:
        if not settings_body["output_contract"]:
            return "inactive"
        if any(output_contract_shaped(row) for row in rows):
            return "active"
        if any(str(getattr(row, "output_contract_status", "") or "") == "preserved" for row in rows):
            return "preserved"
        if any(str(getattr(row, "output_contract_status", "") or "") == "prepared" for row in rows):
            return "prepared"
        return "measuring"

    def proof_card(
        *,
        key: str,
        title: str,
        plain_label: str,
        help_text: str,
        enabled: bool,
        status: str,
        reason: str,
        predicate: Any,
        activation_condition: str,
        measured: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "key": key,
            "title": title,
            "plain_label": plain_label,
            "help": help_text,
            "enabled": bool(enabled),
            "status": status if enabled else "disabled",
            "reason": reason if enabled else "disabled",
            "last_used_at": last_used(predicate),
            "activation_condition": activation_condition,
            "last_evidence": last_evidence(predicate),
            "setup": {"required": status in {"needs_setup", "unavailable"}, "auto": True, "fields": []},
            "measured": measured or measured_impact(
                rows,
                predicate,
                cost_selector=lambda row: max(0.0, -float(getattr(row, "actual_cost_delta_usd", 0.0) or 0.0)),
                latency_selector=lambda row: max(0, -int(getattr(row, "actual_latency_delta_ms", 0) or 0)),
                tokens_selector=lambda row: max(0, int(getattr(row, "actual_tokens_saved", 0) or 0)),
            ),
        }

    full_reuse_won = lambda row: bool(getattr(row, "triad_win", False)) and bool(getattr(row, "provider_call_skipped", False))
    context_distill_won = lambda row: bool(getattr(row, "triad_win", False)) and str(getattr(row, "triad_mode", "") or "") == "context_distill"
    output_bound_won = lambda row: bool(getattr(row, "triad_win", False)) and str(getattr(row, "triad_mode", "") or "") == "output_bound"
    runtime_evidence_seen = lambda row: int(getattr(row, "cached_input_tokens", 0) or getattr(row, "provider_cached_tokens", 0) or 0) > 0 or str(getattr(row, "native_outcome_status", "") or "") in {"planned", "measured"}
    routing_seen = lambda row: bool(getattr(row, "router_profile", "") or "") or float(getattr(row, "cascade_savings_usd", 0.0) or 0.0) > 0
    quality_fallback_used = lambda row: isinstance(_json_dict(getattr(row, "decision_trace_json", "{}")).get("quality_fallback"), dict) and _json_dict(getattr(row, "decision_trace_json", "{}")).get("quality_fallback", {}).get("state") == "used"
    arbitrage_seen = lambda row: bool((_json_dict(getattr(row, "decision_trace_json", "{}")).get("provider_arbitrage") or {}).get("status"))
    rag_budget_used = lambda row: str(getattr(row, "rag_budget_status", "") or "") in {"optimized", "guarded"} and int(getattr(row, "retrieval_tokens_saved", 0) or 0) > 0
    tool_gate_used = lambda row: str(getattr(row, "tool_contract_status", "") or "") == "optimized" and int(getattr(row, "schema_tokens_avoided", 0) or 0) > 0
    repair_used = lambda row: int(getattr(row, "repair_attempts", 0) or 0) > 0
    ledger_seen = lambda row: bool(getattr(row, "savings_ledger_state", "") or getattr(row, "triad_state", "") or "")
    ledger_no_opportunity = lambda row: str(getattr(row, "savings_ledger_state", "") or "") == "no_opportunity" or str(getattr(row, "triad_state", "") or "") == "no_opportunity"
    slo_seen = lambda row: bool(getattr(row, "slo_class", "") or "") or int(getattr(row, "queue_wait_ms", 0) or 0) > 0 or int(getattr(row, "coalesced_requests", 0) or 0) > 0
    batch_seen = lambda row: bool(getattr(row, "batch_job_id", "") or "") or str(getattr(row, "surface", "") or "") == "byte_batch"
    # B10: ``reasoning_budget_tokens`` is an ADVISORY candidate (the incident persisted 2662 while the
    # governor enforced budget_tokens=0). The honest "applied" signal is the governor's enforcement
    # stamp in ``reasoning_budget_state`` (``mechanism:value``, e.g. reasoning_effort:medium /
    # thinking_budget:1024); advisory/standard/none/error states never light the card.
    reasoning_seen = lambda row: ":" in str(getattr(row, "reasoning_budget_state", "") or "")
    prediction_seen = lambda row: int(getattr(row, "prediction_prepared_tokens", 0) or 0) > 0 or code_delta_reported(row)
    payload_compiler_seen = lambda row: str(getattr(row, "provider_payload_compiler_status", "") or "") == "compiled"
    session_memory_seen = lambda row: str(getattr(row, "session_memory_status", "") or "") in {"used", "compacted"} or int(getattr(row, "memory_facts_used", 0) or 0) > 0
    verifier_receipt_seen = lambda row: str(getattr(row, "verifier_receipt_status", "") or "") in {"held", "repaired", "needs_review"} or int(getattr(row, "verifier_receipt_count", 0) or 0) > 0
    streaming_coalescing_seen = lambda row: int(getattr(row, "stream_coalesced_subscribers", 0) or 0) > 0
    tool_cache_seen = lambda row: str(getattr(row, "tool_result_cache_status", "") or "") in {"hit", "stored"} or bool(getattr(row, "tool_result_cache_hit", False))
    adaptive_calibration_seen = lambda row: int(getattr(row, "calibration_policy_version", 1) or 1) > 1
    capability_route_seen = lambda row: bool(getattr(row, "capability_route_reason", "") or "") or float(getattr(row, "capability_score", 0.0) or 0.0) > 0
    output_contract_compiler_seen = lambda row: int(getattr(row, "output_contract_tokens_saved", 0) or 0) > 0 or str(getattr(row, "output_contract_status", "") or "") in {"prepared", "preserved", "shaped"}
    cards = [
        proof_card(
            key="verified_reuse",
            title="Verified Work Reuse",
            plain_label="Skip the provider when Byte already has verified work.",
            help_text="Byte reuses only workspace-local, model-scoped answers that passed guardrails. A win is counted only when the provider call is skipped.",
            enabled=bool(settings_body["verified_reuse"]),
            status="measured" if any(full_reuse_won(row) for row in rows) else "ready",
            reason="won on verified provider-skip work" if any(full_reuse_won(row) for row in rows) else "waiting for repeated safe work",
            predicate=full_reuse_won,
            activation_condition="Requires a verified repeat or safe same-work section set for the same workspace and alias.",
        ),
        proof_card(
            key="context_distill",
            title="Context Distill",
            plain_label="Reduce long noisy context when Byte can prove the request stayed intact.",
            help_text="Byte keeps constraints, facts, and high-signal evidence, removes low-value repeated context, then counts a win only when tokens, cost, latency, and guardrails move the right way.",
            enabled=bool(settings_body["context_distill"]),
            status="measured" if any(context_distill_won(row) for row in rows) else "ready",
            reason="won on distilled context" if any(context_distill_won(row) for row in rows) else "waiting for long eligible context",
            predicate=context_distill_won,
            activation_condition="Requires long separable context, preserved constraints, token reduction, and verification.",
        ),
        proof_card(
            key="rag_budget_controller",
            title="RAG Budget Controller",
            plain_label="Rank retrieval chunks and keep only evidence that fits the request budget.",
            help_text="Byte trims retrieval context from request metadata, records chunks and tokens before and after, and preserves coverage when evidence is weak.",
            enabled=bool(settings_body["rag_budget_controller"]),
            status="measured" if any(rag_budget_used(row) for row in rows) else "ready",
            reason="measured retrieval token reduction" if any(rag_budget_used(row) for row in rows) else "ready for retrieval-backed requests",
            predicate=rag_budget_used,
            activation_condition="Requires retrieval chunks or workspace context attached to request metadata.",
            measured=measured_impact(
                rows,
                rag_budget_used,
                tokens_selector=lambda row: getattr(row, "retrieval_tokens_saved", 0),
            ),
        ),
        proof_card(
            key="tool_contract_gate",
            title="Tool Contract Gate",
            plain_label="Send only safe auto-selected tool schemas.",
            help_text="Byte prunes large automatic tool lists, preserves explicit tool choices, and records schema-token savings.",
            enabled=bool(settings_body["tool_contract_gate"]),
            status="measured" if any(tool_gate_used(row) for row in rows) else "ready",
            reason="measured schema-token reduction" if any(tool_gate_used(row) for row in rows) else "ready for automatic tool lists",
            predicate=tool_gate_used,
            activation_condition="Requires more than six tools and automatic tool choice.",
            measured=measured_impact(
                rows,
                tool_gate_used,
                tokens_selector=lambda row: row.schema_tokens_avoided,
                schema_selector=lambda row: row.schema_tokens_avoided,
            ),
        ),
        proof_card(
            key="output_bound",
            title="Output Bound + Structure",
            plain_label="Reduce generation length only when verification covers it.",
            help_text="Byte applies smaller output budgets only for eligible structured or concise work after proof that quality is held.",
            enabled=bool(settings_body["output_bound"]),
            status="measured" if any(output_bound_won(row) for row in rows) else "ready",
            reason="certified by recent wins" if any(output_bound_won(row) for row in rows) else "needs calibration",
            predicate=output_bound_won,
            activation_condition="Requires verifier coverage plus recent cost and latency wins for the alias.",
        ),
        proof_card(
            key="repair_not_retry",
            title="Repair Not Retry",
            plain_label="Perform one bounded repair before paying for a full retry.",
            help_text="Byte applies one deterministic targeted repair when it is cheaper than another provider call and before streamed output is committed.",
            enabled=bool(settings_body["repair_not_retry"]),
            status="measured" if any(repair_used(row) for row in rows) else "ready",
            reason="measured targeted repair" if any(repair_used(row) for row in rows) else "ready for repairable structured responses",
            predicate=repair_used,
            activation_condition="Requires a deterministic repair opportunity before output is committed.",
            measured=measured_impact(
                rows,
                repair_used,
                tokens_selector=lambda row: row.repair_attempts,
            ),
        ),
        proof_card(
            key="savings_ledger",
            title="Savings Ledger",
            plain_label="Sign every Direct-vs-Byte outcome, including no-opportunity and negative deltas.",
            help_text="Byte writes cost, latency, token, quality, and proof state for every request without hiding regressions or no-opportunity cases.",
            enabled=bool(settings_body["savings_ledger"]),
            status="no-opportunity" if any(ledger_no_opportunity(row) for row in rows) and not any(getattr(row, "triad_win", False) for row in rows) else "measured" if any(ledger_seen(row) for row in rows) else "ready",
            reason="signed no-opportunity outcomes" if any(ledger_no_opportunity(row) for row in rows) else "signed measured outcomes" if any(ledger_seen(row) for row in rows) else "ready to sign outcomes",
            predicate=ledger_seen,
            activation_condition="Runs on every Byte runtime request.",
            measured=measured_impact(
                rows,
                ledger_seen,
                cost_selector=lambda row: max(0.0, -float(getattr(row, "actual_cost_delta_usd", 0.0) or 0.0)),
                latency_selector=lambda row: max(0, -int(getattr(row, "actual_latency_delta_ms", 0) or 0)),
                tokens_selector=lambda row: max(0, int(getattr(row, "actual_tokens_saved", 0) or 0)),
            ),
        ),
        proof_card(
            key="gateway_slo_scheduler",
            title="Gateway SLO Scheduler",
            plain_label="Classify requests, track queue wait, and coalesce duplicate work.",
            help_text="Byte classifies interactive, streaming, repair, batch, and background requests, then records queue wait and coalescing without changing committed streamed output.",
            enabled=bool(settings_body["gateway_slo_scheduler"]),
            status="measured" if any(slo_seen(row) for row in rows) else "ready",
            reason="SLO data recorded" if any(slo_seen(row) for row in rows) else "ready for runtime traffic",
            predicate=slo_seen,
            activation_condition="Runs on provider-bound requests; duplicate non-streaming calls can coalesce.",
            measured=measured_impact(
                rows,
                slo_seen,
                latency_selector=lambda row: max(0, -int(getattr(row, "latency_delta_ms", 0) or 0)),
                tokens_selector=lambda row: getattr(row, "coalesced_requests", 0),
            ),
        ),
        proof_card(
            key="batch_offline",
            title="Batch/Offline Mode",
            plain_label="Run queued jobs through the same Byte runtime and ledger.",
            help_text="Byte batch jobs use the same canonical request path, proof states, and signed ledger as interactive requests.",
            enabled=bool(settings_body["batch_offline"]),
            status="measured" if any(batch_seen(row) for row in rows) else "ready",
            reason="batch jobs have completed" if any(batch_seen(row) for row in rows) else "ready for queued work",
            predicate=batch_seen,
            activation_condition="Requires submitting a batch job.",
        ),
        proof_card(
            key="runtime_evidence",
            title="Runtime Evidence",
            plain_label="Use provider and prefix evidence when the runtime reports it.",
            help_text="Byte records provider-reported cached input, prefix reuse, latency movement, SLO data, and native outcome data without guessing savings.",
            enabled=bool(settings_body["runtime_evidence"]),
            status="measured" if any(runtime_evidence_seen(row) for row in rows) else "ready",
            reason="measured runtime evidence" if any(runtime_evidence_seen(row) for row in rows) else "waiting for provider evidence",
            predicate=runtime_evidence_seen,
            activation_condition="Requires provider usage or Byte runtime telemetry that reports reusable input or latency movement.",
            measured=measured_impact(
                rows,
                runtime_evidence_seen,
                latency_selector=lambda row: row.latency_saved_ms,
                tokens_selector=lambda row: int(row.cached_input_tokens or row.provider_cached_tokens or 0),
                cached_selector=lambda row: int(row.cached_input_tokens or row.provider_cached_tokens or 0),
            ),
        ),
        proof_card(
            key="provider_payload_compiler",
            title="Provider Payload Compiler",
            plain_label="Send minimal provider-specific request bodies.",
            help_text="Byte removes unsupported fields, redundant defaults, and unused stream, tool, schema, and metadata options while preserving native model names.",
            enabled=bool(settings_body["provider_payload_compiler"]),
            status="measured" if any(payload_compiler_seen(row) for row in rows) else "ready",
            reason="payload bytes recorded" if any(payload_compiler_seen(row) for row in rows) else "ready for provider-bound requests",
            predicate=payload_compiler_seen,
            activation_condition="Runs before provider calls and records request-body bytes and token estimates avoided.",
            measured=measured_impact(
                rows,
                payload_compiler_seen,
                tokens_selector=lambda row: getattr(row, "payload_tokens_avoided", 0),
            ),
        ),
        proof_card(
            key="session_memory",
            title="Session Memory + Context Store",
            plain_label="Carry stable workspace facts across chats without carrying secrets.",
            help_text="Byte stores stable, scoped facts, retrieves only relevant memory, and compacts old turns while excluding credentials and volatile one-time data.",
            enabled=bool(settings_body["session_memory"]),
            status="measured" if any(session_memory_seen(row) for row in rows) else "ready",
            reason="memory used or compacted" if any(session_memory_seen(row) for row in rows) else "ready for multi-turn work",
            predicate=session_memory_seen,
            activation_condition="Requires stable repeated user, session, or workspace facts and a Byte runtime request.",
            measured=measured_impact(
                rows,
                session_memory_seen,
                tokens_selector=lambda row: getattr(row, "session_memory_tokens_saved", 0),
            ),
        ),
        proof_card(
            key="verifier_receipts_v2",
            title="Verifier Receipts v2",
            plain_label="Validate structure, grounding, and format before promoting reuse.",
            help_text="Byte writes explicit receipt states for JSON, tables, code blocks, markdown fences, required facts, and format contracts.",
            enabled=bool(settings_body["verifier_receipts_v2"]),
            status="measured" if any(verifier_receipt_seen(row) for row in rows) else "ready",
            reason="verifier receipts recorded" if any(verifier_receipt_seen(row) for row in rows) else "ready for generated responses",
            predicate=verifier_receipt_seen,
            activation_condition="Runs after generation and blocks cache promotion when validation is weak.",
            measured=measured_impact(
                rows,
                verifier_receipt_seen,
                tokens_selector=lambda row: getattr(row, "verifier_receipt_count", 0),
            ),
        ),
        proof_card(
            key="streaming_coalescing",
            title="Streaming Coalescing",
            plain_label="Fan out duplicate streams from one leader request.",
            help_text="Byte attaches duplicate subscribers before first output commit and records avoided calls, wait time, TTFT, and total latency.",
            enabled=bool(settings_body["streaming_coalescing"]),
            status="measured" if any(streaming_coalescing_seen(row) for row in rows) else "ready",
            reason="duplicate stream subscribers recorded" if any(streaming_coalescing_seen(row) for row in rows) else "ready for concurrent duplicate streams",
            predicate=streaming_coalescing_seen,
            activation_condition="Requires matching streaming requests in flight before first output commit.",
            measured=measured_impact(
                rows,
                streaming_coalescing_seen,
                tokens_selector=lambda row: getattr(row, "stream_coalesced_subscribers", 0),
            ),
        ),
        proof_card(
            key="tool_result_cache",
            title="Tool Result Cache",
            plain_label="Reuse deterministic tool results within safe scope and TTL.",
            help_text="Byte reuses only non-sensitive deterministic tool outputs by normalized arguments, user and workspace scope, TTL, and forced-refresh policy.",
            enabled=bool(settings_body["tool_result_cache"]),
            status="measured" if any(tool_cache_seen(row) for row in rows) else "ready",
            reason="tool result cache used" if any(tool_cache_seen(row) for row in rows) else "ready for deterministic tool results",
            predicate=tool_cache_seen,
            activation_condition="Requires deterministic tool results attached in request metadata.",
            measured=measured_impact(
                rows,
                tool_cache_seen,
                tokens_selector=lambda row: getattr(row, "tool_result_tokens_saved", 0),
            ),
        ),
        proof_card(
            key="adaptive_calibration",
            title="Adaptive Calibration",
            plain_label="Disable actions that repeatedly regress for this workspace.",
            help_text="Byte tracks per model and task wins, losses, and no-opportunity outcomes, then disables actions that hurt without claiming unmeasured savings.",
            enabled=bool(settings_body["adaptive_calibration"]),
            status="measured" if any(adaptive_calibration_seen(row) for row in rows) else "ready",
            reason="adaptive policy updated" if any(adaptive_calibration_seen(row) for row in rows) else "ready to learn from measured traffic",
            predicate=adaptive_calibration_seen,
            activation_condition="Requires measured Direct-vs-Byte or no-opportunity outcomes for the same task class.",
            measured=measured_impact(
                rows,
                adaptive_calibration_seen,
                tokens_selector=lambda row: getattr(row, "calibration_policy_version", 1),
            ),
        ),
        proof_card(
            key="capability_route_planner",
            title="Capability Route Planner",
            plain_label="Track native model capability and observed local performance.",
            help_text="Byte records observed latency, cost, verifier pass rate, and capability signals while keeping the native model name primary.",
            enabled=bool(settings_body["capability_route_planner"]),
            status="measured" if any(capability_route_seen(row) for row in rows) else "ready",
            reason="model capability observations recorded" if any(capability_route_seen(row) for row in rows) else "ready to observe enabled models",
            predicate=capability_route_seen,
            activation_condition="Runs on provider-bound requests and routes only when user settings allow routing.",
        ),
        proof_card(
            key="output_contract_compiler",
            title="Output Contract Compiler",
            plain_label="Compile concise response contracts without clipping full artifacts.",
            help_text="Byte shapes schemas, tables, code fences, verbosity, and artifact protection before generation, then counts only measured token movement.",
            enabled=bool(settings_body["output_contract_compiler"]),
            status="measured" if any(output_contract_compiler_seen(row) for row in rows) else "ready",
            reason="output contract applied" if any(output_contract_compiler_seen(row) for row in rows) else "ready for structured output requests",
            predicate=output_contract_compiler_seen,
            activation_condition="Requires eligible structured, concise, or code-format work; full artifact requests stay protected.",
            measured=measured_impact(
                rows,
                output_contract_compiler_seen,
                tokens_selector=lambda row: getattr(row, "output_contract_tokens_saved", 0),
            ),
        ),
        proof_card(
            key="reasoning_budget_gate",
            title="Reasoning Budget Gate",
            plain_label="Calibrate reasoning budgets before counting savings.",
            help_text="Byte records candidate reasoning budgets but does not claim savings until Direct-vs-Byte evidence exists.",
            enabled=bool(settings_body["reasoning_budget_gate"]),
            status="needs-calibration" if not any(reasoning_seen(row) for row in rows) else "measured",
            reason="calibration-only control" if not any(reasoning_seen(row) for row in rows) else "budget candidates recorded",
            predicate=reasoning_seen,
            activation_condition="Requires enabled calibration and requests with reasoning budget candidates.",
        ),
        proof_card(
            key="claim_level_cascade",
            title="Claim-Level Cascade",
            plain_label="Calibrate claim-level model selection before counting savings.",
            help_text="Byte exposes cascade calibration only when multiple priced aliases are available and never counts claims until measured.",
            enabled=bool(settings_body["claim_level_cascade"]),
            status="needs_setup" if not pair.get("ready") else "needs-calibration" if not any(routing_seen(row) for row in rows) else "measured",
            reason="needs multiple priced aliases" if not pair.get("ready") else "calibration-only control",
            predicate=routing_seen,
            activation_condition="Requires at least two enabled priced aliases and claim-level proof.",
        ),
        proof_card(
            key="prediction_prepared_tokens",
            title="Prediction-Prepared Tokens",
            plain_label="Calibrate provider prediction hints before counting savings.",
            help_text="Byte can prepare prediction hints for code work, but savings are counted only when the provider reports accepted prediction tokens.",
            enabled=bool(settings_body["prediction_prepared_tokens"]),
            status="needs-calibration" if not any(code_delta_reported(row) for row in rows) else "measured",
            reason="provider usage not yet reported" if not any(code_delta_reported(row) for row in rows) else "provider prediction evidence reported",
            predicate=prediction_seen,
            activation_condition="Requires code requests and provider prediction usage evidence.",
        ),
        {
            **proof_card(
                key="provider_arbitrage",
                title="Provider Arbitrage",
                plain_label="Route to the cheapest provider channel for the same model weights.",
                help_text="Byte detects when the same model is available through multiple providers and routes to the cheapest channel without changing model weights or accuracy. The org-level viability gate is the provider_arbitrage_viability setting.",
                enabled=bool(app_settings.provider_arbitrage_enabled),
                status="measured" if any(arbitrage_seen(row) for row in rows) else "ready",
                reason="arbitrage candidates evaluated" if any(arbitrage_seen(row) for row in rows) else "ready for multi-provider aliases",
                predicate=arbitrage_seen,
                activation_condition="Requires the same canonical model configured through multiple provider endpoints.",
            ),
            "managed_by": "platform",
        },
        proof_card(
            key="reasoning_intelligence",
            title="Reasoning Token Intelligence",
            plain_label="Classify prompt difficulty and allocate precise thinking budgets.",
            help_text="Byte uses a 10-level difficulty classifier to allocate reasoning tokens proportionally, eliminating waste on simple prompts while preserving full budgets for hard problems.",
            enabled=bool(app_settings.reasoning_governor_enabled and settings_body["reasoning_governor"]),
            status="measured" if any(reasoning_seen(row) for row in rows) else "ready",
            reason="difficulty-based budget applied" if any(reasoning_seen(row) for row in rows) else "ready for reasoning-capable models",
            predicate=reasoning_seen,
            activation_condition="Requires reasoning-capable models and the reasoning governor enabled.",
        ),
        # Fix 7: the stream interceptor is an ORG setting now (stream_interceptor_enabled column;
        # the env stays the platform ceiling), so it renders as a normal toggleable card instead
        # of a platform-badged instrument.
        proof_card(
            key="stream_interceptor",
            title="Streaming Completion Interceptor",
            plain_label="Terminate streams when useful content is structurally complete.",
            help_text="Byte closes the HTTP connection when JSON closes, code fences balance, or filler begins.",
            enabled=bool(settings_body["stream_interceptor"]) and bool(app_settings.stream_interceptor_enabled),
            status="measured" if any(_stream_interceptor_seen(row) for row in rows) else "ready",
            reason="stream termination measured" if any(_stream_interceptor_seen(row) for row in rows) else "ready for streaming requests",
            predicate=_stream_interceptor_seen,
            activation_condition="Requires streaming requests with structured or conversational output.",
        ),
        *_billing_instrument_cards(app_settings, rows, _prefix_immutability_seen, _token_economics_seen, proof_card),
        proof_card(
            key="voice_silence_gate",
            title="Audio Silence Gate",
            plain_label="Trim silence before sending audio to the provider — pay only for speech.",
            help_text="Byte strips silent spans from audio before the provider call. Providers bill per second; silence trimming cuts that bill by the fraction of the file that is silence (typically 20-40%).",
            enabled=bool(app_settings.media_pipeline_enabled and settings_body["voice_silence_gate"]),
            status="measured" if any(int(getattr(row, "voice_spoken_ms", 0) or 0) > 0 for row in rows) else "ready",
            reason="silence trimming active" if any(int(getattr(row, "voice_spoken_ms", 0) or 0) > 0 for row in rows) else "upload audio to activate",
            predicate=lambda row: int(getattr(row, "voice_spoken_ms", 0) or 0) > 0 and int(getattr(row, "voice_duration_ms", 0) or 0) > int(getattr(row, "voice_spoken_ms", 0) or 0),
            activation_condition="Requires audio uploads with the media pipeline enabled.",
        ),
        proof_card(
            key="video_transcript_router",
            title="Video Transcript Router",
            plain_label="Answer transcript-answerable video questions without uploading frames.",
            help_text="When a question about a video can be answered from the transcript alone (summary, quotes, topics), Byte routes to a text model and skips frame upload entirely — eliminating vision-token costs for those queries.",
            enabled=bool(app_settings.media_pipeline_enabled and settings_body["video_transcript_router"]),
            status="measured" if any(int(getattr(row, "video_route_tier", -1) or -1) == 1 for row in rows) else "ready",
            reason="transcript-only routing active" if any(int(getattr(row, "video_route_tier", -1) or -1) == 1 for row in rows) else "upload video and ask a question to activate",
            predicate=lambda row: int(getattr(row, "video_route_tier", -1) or -1) == 1,
            activation_condition="Requires video uploads with transcript-answerable questions and the media pipeline enabled.",
        ),
        {
            **proof_card(
                key="media_cache",
                title="Media Semantic Cache",
                plain_label="Serve repeated media questions from cache — zero provider cost on hits.",
                help_text="Byte caches media Q&A answers keyed by attachment fingerprint + question hash. Semantically similar follow-up questions on the same file hit the cache instead of triggering a new provider call.",
                enabled=bool(app_settings.media_pipeline_enabled),
                status="measured" if any(bool(getattr(row, "media_fingerprint", "") or "") for row in rows) else "ready",
                reason="media cache lookups running" if any(bool(getattr(row, "media_fingerprint", "") or "") for row in rows) else "upload media files to activate",
                predicate=lambda row: bool(getattr(row, "media_fingerprint", "") or ""),
                activation_condition="Requires audio or video uploads with the media pipeline enabled.",
            ),
            "managed_by": "platform",
        },
        proof_card(
            key="av_provider_arbitrage",
            title="AV Provider Arbitrage",
            plain_label="Route audio and video to the cheapest provider that meets quality.",
            help_text="Byte evaluates all of your wired providers per media request and routes to the one with the lowest cost that meets the quality tier. Transcript-answerable video questions go to cheap text models; vision-only frames go to the cheapest vision alias.",
            enabled=bool(app_settings.media_pipeline_enabled and app_settings.av_provider_arbitrage_enabled and settings_body["av_provider_arbitrage"]),
            status="measured" if any(bool(getattr(row, "voice_provider", "") or getattr(row, "video_provider", "") or "") for row in rows) else "ready",
            reason="AV provider selection active" if any(bool(getattr(row, "voice_provider", "") or getattr(row, "video_provider", "") or "") for row in rows) else "upload media to activate arbitrage",
            predicate=lambda row: bool(getattr(row, "voice_provider", "") or getattr(row, "video_provider", "") or ""),
            activation_condition="Requires audio or video uploads, multiple provider connections, and the AV pipeline enabled.",
        ),
    ]
    setup_fields = optimization_setup_fields()
    activation_conditions = optimization_activation_conditions()
    evidence_predicates: dict[str, Any] = {
        "verified_reuse": lambda row: bool(row.provider_call_skipped),
        "context_distill": context_distill_won,
        "rag_budget_controller": rag_budget_used,
        "tool_contract_gate": tool_gate_used,
        "output_bound": output_bound_won,
        "repair_not_retry": repair_used,
        "savings_ledger": ledger_seen,
        "gateway_slo_scheduler": slo_seen,
        "batch_offline": batch_seen,
        "runtime_evidence": runtime_evidence_seen,
        "provider_payload_compiler": payload_compiler_seen,
        "session_memory": session_memory_seen,
        "verifier_receipts_v2": verifier_receipt_seen,
        "streaming_coalescing": streaming_coalescing_seen,
        "tool_result_cache": tool_cache_seen,
        "adaptive_calibration": adaptive_calibration_seen,
        "capability_route_planner": capability_route_seen,
        "output_contract_compiler": output_contract_compiler_seen,
        "reasoning_budget_gate": reasoning_seen,
        "claim_level_cascade": routing_seen,
        "prediction_prepared_tokens": prediction_seen,
        "voice_silence_gate": lambda row: int(getattr(row, "voice_spoken_ms", 0) or 0) > 0,
        "video_transcript_router": lambda row: int(getattr(row, "video_route_tier", -1) or -1) == 1,
        "media_cache": lambda row: bool(getattr(row, "media_fingerprint", "") or ""),
        "av_provider_arbitrage": lambda row: bool(getattr(row, "voice_provider", "") or getattr(row, "video_provider", "") or ""),
    }
    for card in cards:
        card["activation_condition"] = card.get("activation_condition") or activation_conditions.get(card["key"], "Runs when this Byte layer is enabled and the request is eligible.")
        card["last_evidence"] = card.get("last_evidence") or last_evidence(evidence_predicates.get(card["key"], lambda _row: False))
        card["setup"] = card.get("setup") or {
            "required": card["status"] in {"needs_setup", "unavailable"},
            "auto": card["key"] not in setup_fields,
            "fields": setup_fields.get(card["key"], []),
        }

    latest_result = await session.execute(select(ByteOptimizationBenchmarkRun).where(ByteOptimizationBenchmarkRun.org_id == org_id).order_by(ByteOptimizationBenchmarkRun.id.desc()).limit(5))
    latest = [_benchmark_out(item) for item in latest_result.scalars()]
    latest_gate_metrics = latest[0].get("metrics", {}) if latest and isinstance(latest[0].get("metrics"), dict) else {}
    preset_mode_gates = [
        {
            "preset": str(item.get("preset") or ""),
            "execution_mode": "same_model" if bool(item.get("same_model")) else "multi_model",
            "status": "passed" if bool((item.get("gate") or {}).get("passed")) else str(item.get("status") or "failed"),
            "passed": bool((item.get("gate") or {}).get("passed")),
            "cost_reduction_pct": float(item.get("cost_reduction_pct") or 0.0),
            "latency_reduction_pct": float(item.get("latency_reduction_pct") or 0.0),
            "accuracy_lift_pct": float(item.get("accuracy_lift_pct") or 0.0),
            "sample_count": int(item.get("sample_count") or 0),
            "failed": list((item.get("gate") or {}).get("failed") or []),
        }
        for item in latest_gate_metrics.get("scenario_results", [])
        if isinstance(item, dict)
    ]
    quality_guard_state = "quality_held" if any(row.status == "ok" for row in rows) else "not_measured"
    groups = build_layer_groups(cards)
    return {
        "settings": settings_body,
        "cache_policy": {
            "mode": settings_body.get("cache_mode", "hybrid"),
            "labels": {
                "normal": "Exact reuse",
                "semantic": "Similar reuse",
                "hybrid": "Hybrid reuse",
            },
            "exact_hit_tokens": sum(max(0, int(row.exact_hit_tokens or 0)) for row in rows),
            "semantic_hit_tokens": sum(max(0, int(row.semantic_hit_tokens or 0)) for row in rows),
            "provider_cached_tokens": sum(max(0, int(row.provider_cached_tokens or row.cached_input_tokens or 0)) for row in rows),
        },
        "auto_pair": {"ready": bool(pair.get("ready")), "error_code": pair.get("error_code") or "", "model_count": pair.get("model_count") or 0},
            "summary": {
            "active_layers": sum(1 for card in cards if card["status"] == "active"),
            "ready_layers": sum(1 for card in cards if card["status"] in {"active", "ready", "measured", "prepared", "preserved", "provider_not_reported", "no-opportunity", "needs-calibration"}),
            "needs_setup": sum(1 for card in cards if card["status"] == "needs_setup"),
            "quality_guard_state": quality_guard_state if settings_body["quality_guard"] else "inactive",
            "triad_wins": sum(1 for row in rows if bool(getattr(row, "triad_win", False))),
            "triad_no_opportunity": sum(1 for row in rows if str(getattr(row, "triad_state", "") or "") == "no_opportunity"),
            "triad_fallbacks": sum(1 for row in rows if str(getattr(row, "triad_state", "") or "") == "fallback"),
            "quality_fallbacks": sum(1 for row in rows if quality_fallback_used(row)),
            "triad_tokens_saved": sum(max(0, int(getattr(row, "actual_tokens_saved", 0) or 0)) for row in rows if bool(getattr(row, "triad_win", False))),
            "triad_cost_saved_usd": round(sum(max(0.0, -float(getattr(row, "actual_cost_delta_usd", 0.0) or 0.0)) for row in rows if bool(getattr(row, "triad_win", False))), 8),
            "triad_latency_saved_ms": sum(max(0, -int(getattr(row, "actual_latency_delta_ms", 0) or 0)) for row in rows if bool(getattr(row, "triad_win", False))),
            "action_router_requests": sum(1 for row in rows if str(getattr(row, "action_router_state", "") or "") == "active"),
            "activated_actions_recorded": sum(len(_json_list(getattr(row, "activated_actions_json", "[]"))) for row in rows),
            "shared_preflight_ms": sum(max(0, int(getattr(row, "shared_preflight_ms", 0) or 0)) for row in rows),
            "dominance_gate_status": str(latest_gate_metrics.get("gate_status") or (latest[0].get("status") if latest else "not_measured")),
            "dominance_gate_failures": latest_gate_metrics.get("gate_failure_reasons", []),
            "same_model_gate_passed": bool(latest_gate_metrics.get("same_model_passed")),
            "multi_model_gate_passed": bool(latest_gate_metrics.get("multi_model_passed")),
            "dominance_gate_cost_reduction_pct": float(latest_gate_metrics.get("cost_reduction_pct") or 0.0),
            "dominance_gate_latency_reduction_pct": float(latest_gate_metrics.get("latency_reduction_pct") or 0.0),
            "dominance_gate_accuracy_lift_pct": float(latest_gate_metrics.get("accuracy_lift_pct") or 0.0),
            "preset_mode_gates": preset_mode_gates,
            "byte_methods": byte_method_summary(),
        },
        "cards": cards,
        "layers": cards,
        "groups": groups,
        "benchmarks": latest,
        "preset_mode_gates": preset_mode_gates,
        "byte_methods": byte_method_summary(),
    }

async def _store_optimization_benchmark(
    session: AsyncSession,
    org_id: int,
    *,
    suite: str,
    status: str,
    mode: str,
    sample_count: int = 0,
    model_alias: str = "",
    baseline_alias: str = "",
    byte_alias: str = "",
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metrics = metrics or {}
    run = ByteOptimizationBenchmarkRun(
        org_id=org_id,
        suite=suite,
        status=status,
        mode=mode,
        sample_count=sample_count,
        model_alias=model_alias,
        baseline_alias=baseline_alias,
        byte_alias=byte_alias,
        cost_delta_usd=float(metrics.get("cost_delta_usd") or 0.0),
        latency_delta_ms=int(metrics.get("latency_delta_ms") or 0),
        ttft_delta_ms=int(metrics.get("ttft_delta_ms") or 0),
        tokens_saved=int(metrics.get("tokens_saved") or 0),
        cached_input_tokens=int(metrics.get("cached_input_tokens") or 0),
        fallback_attempts=int(metrics.get("fallback_attempts") or 0),
        quality_guard_state=normalize_quality_gate_state(str(metrics.get("quality_guard_state") or "not_measured")),
        dominance_status=str(metrics.get("dominance_status") or "neutral"),
        metrics_json=json.dumps(metrics, sort_keys=True),
    )
    session.add(run)
    await session.commit()
    await session.refresh(run)
    return _benchmark_out(run)

async def _run_optimization_benchmark(session: AsyncSession, org_id: int, payload: OptimizationBenchmarkCreate) -> dict[str, Any]:
    return await run_dominance_optimization_benchmark(session, org_id, payload, store_result_fn=_store_optimization_benchmark)
async def _optimization_profile(session: AsyncSession, org_id: int, limit: int = 200) -> dict[str, Any]:
    result = await session.execute(
        select(ByteRequest)
        .where(ByteRequest.org_id == org_id)
        .order_by(ByteRequest.id.desc())
        .limit(max(1, min(limit, 1000)))
    )
    rows = list(result.scalars())
    stage_values: dict[str, list[int]] = {}
    for row in rows:
        timings = _json_dict(row.stage_timings_json)
        for key, value in timings.items():
            try:
                numeric = max(0, int(float(value)))
            except (TypeError, ValueError):
                continue
            stage_values.setdefault(key, []).append(numeric)
    stage_summary = {
        key: {
            "avg_ms": int(sum(values) / len(values)) if values else 0,
            "p95_ms": _p95(values),
            "samples": len(values),
        }
        for key, values in sorted(stage_values.items())
    }
    bottleneck_stage = ""
    if stage_summary:
        bottleneck_stage = max(stage_summary.items(), key=lambda item: item[1]["avg_ms"])[0]
    dominance_counts: dict[str, int] = {}
    quality_counts: dict[str, int] = {}
    semantic_risk_counts: dict[str, int] = {}
    triad_counts: dict[str, int] = {}
    triad_mode_counts: dict[str, int] = {}
    activated_action_counts: dict[str, int] = {}
    long_context_policy_counts: dict[str, int] = {}
    fast_thought_counts: dict[str, int] = {}
    for row in rows:
        dominance_counts[row.dominance_status or "neutral"] = dominance_counts.get(row.dominance_status or "neutral", 0) + 1
        quality_state = normalize_quality_gate_state(row.quality_guard_state)
        quality_counts[quality_state] = quality_counts.get(quality_state, 0) + 1
        risk_state = row.semantic_risk_state or "not_used"
        semantic_risk_counts[risk_state] = semantic_risk_counts.get(risk_state, 0) + 1
        triad_state = str(getattr(row, "triad_state", "") or "not_measured")
        triad_mode = str(getattr(row, "triad_mode", "") or "not_measured")
        triad_counts[triad_state] = triad_counts.get(triad_state, 0) + 1
        triad_mode_counts[triad_mode] = triad_mode_counts.get(triad_mode, 0) + 1
        for action in _json_list(getattr(row, "activated_actions_json", "[]")):
            if isinstance(action, str) and action:
                activated_action_counts[action] = activated_action_counts.get(action, 0) + 1
        long_policy = str(getattr(row, "long_context_policy", "") or "not_measured")
        long_context_policy_counts[long_policy] = long_context_policy_counts.get(long_policy, 0) + 1
        fast_state = str(getattr(row, "fast_thought_state", "") or "not_measured")
        fast_thought_counts[fast_state] = fast_thought_counts.get(fast_state, 0) + 1
    priced = _financial_rows(rows)
    return {
        "sample_count": len(rows),
        "bottleneck_stage": bottleneck_stage,
        "stage_summary": stage_summary,
        "dominance_counts": dominance_counts,
        "quality_counts": quality_counts,
        "semantic_risk_counts": semantic_risk_counts,
        "triad_counts": triad_counts,
        "triad_mode_counts": triad_mode_counts,
        "activated_action_counts": activated_action_counts,
        "long_context_policy_counts": long_context_policy_counts,
        "fast_thought_counts": fast_thought_counts,
        "triad_wins": sum(1 for row in rows if bool(getattr(row, "triad_win", False))),
        "triad_no_opportunity": sum(1 for row in rows if str(getattr(row, "triad_state", "") or "") == "no_opportunity"),
        "triad_projected_tokens_saved": sum(int(getattr(row, "projected_tokens_saved", 0) or 0) for row in rows),
        "triad_actual_tokens_saved": sum(int(getattr(row, "actual_tokens_saved", 0) or 0) for row in rows),
        "byte_added_tokens": sum(int(getattr(row, "byte_added_tokens", 0) or 0) for row in rows),
        "reused_output_tokens": sum(int(getattr(row, "reused_output_tokens", 0) or 0) for row in rows),
        "generated_output_tokens": sum(int(getattr(row, "generated_output_tokens", 0) or 0) for row in rows),
        "avg_ttft_ms": int(sum(row.ttft_ms for row in rows) / len(rows)) if rows else 0,
        "avg_byte_overhead_ms": int(sum(row.byte_overhead_ms for row in rows) / len(rows)) if rows else 0,
        "avg_provider_latency_ms": int(sum(row.provider_latency_ms for row in rows) / len(rows)) if rows else 0,
        "signed_cost_delta_usd": sum(row.cost_delta_usd for row in priced),
        "signed_latency_delta_ms": sum(row.latency_delta_ms for row in rows),
        "token_delta": sum(row.token_delta for row in rows),
        "dictionary_tokens_saved": sum(row.dictionary_tokens_saved for row in rows),
        "step_tokens_saved": sum(row.step_tokens_saved for row in rows if int(row.claims_reused or 0) > 0 and not row.provider_call_skipped),
        "context_tokens_saved": sum(row.context_tokens_saved for row in rows),
        "rag_tokens_saved": sum(int(getattr(row, "retrieval_tokens_saved", 0) or 0) for row in rows),
        "rag_chunks_before": sum(int(getattr(row, "retrieval_chunks_before", 0) or 0) for row in rows),
        "rag_chunks_after": sum(int(getattr(row, "retrieval_chunks_after", 0) or 0) for row in rows),
        "typed_context_tokens_saved": sum(int(getattr(row, "typed_context_tokens_saved", 0) or 0) for row in rows),
        "typed_context_manifest_tokens": sum(int(getattr(row, "typed_context_manifest_tokens", 0) or 0) for row in rows),
        "code_delta_prepared_tokens": sum(int(getattr(row, "prediction_prepared_tokens", 0) or 0) for row in rows),
        "code_delta_reported_tokens": sum(int(row.prediction_accepted_tokens or 0) + int(row.prediction_rejected_tokens or 0) for row in rows),
        "output_contract_tokens_avoided": sum(row.output_tokens_avoided for row in rows if str(getattr(row, "output_contract_status", "") or "") == "shaped"),
        "deep_context_tokens_saved": sum(row.deep_context_tokens_saved for row in rows),
        "deep_context_chunks_scanned": sum(row.deep_context_chunks_scanned for row in rows),
        "deep_context_chunks_selected": sum(row.deep_context_chunks_selected for row in rows),
        "schema_tokens_avoided": sum(row.schema_tokens_avoided for row in rows),
        "tools_before": sum(int(getattr(row, "tools_before", 0) or 0) for row in rows),
        "tools_after": sum(int(getattr(row, "tools_after", 0) or 0) for row in rows),
        "queue_wait_ms": sum(int(getattr(row, "queue_wait_ms", 0) or 0) for row in rows),
        "coalesced_requests": sum(int(getattr(row, "coalesced_requests", 0) or 0) for row in rows),
        "shared_preflight_ms": sum(int(getattr(row, "shared_preflight_ms", 0) or 0) for row in rows),
        "routed_action_overhead_ms": sum(int(getattr(row, "routed_action_overhead_ms", 0) or 0) for row in rows),
        "batch_requests": sum(1 for row in rows if getattr(row, "batch_job_id", "") or row.surface == "byte_batch"),
        "dominant_savings_usd": sum(row.dominant_savings_usd for row in priced),
    }

async def _enable_verified_models_for_org(session: AsyncSession, org_id: int, minimum: int = 1) -> dict[str, Any]:
    models = await list_provider_models(session, org_id)
    verified = [item for item in models if item.pricing_status == "verified" and item.alias_id]
    if len(verified) < minimum:
        raise ValueError("BYTE_MODEL_PRICE_PENDING")
    selected = verified[: max(minimum, 1)]
    for item in selected:
        await update_provider_model(session, org_id, item.id, enabled=True, compare_enabled=True)
    pair = await auto_pair_status(session, org_id)
    return {"enabled_models": len(selected), "auto_pair": {"ready": bool(pair.get("ready")), "model_count": pair.get("model_count") or 0}}

async def _connect_provider_from_setup(session: AsyncSession, current: CurrentUser, payload: OptimizationSetupCreate) -> dict[str, Any]:
    if not payload.api_key:
        raise ValueError("BYTE_PROVIDER_KEY_REQUIRED")
    connection_payload = ModelConnectionCreate(
        api_key=payload.api_key,
        gateway_mode=payload.gateway_mode or "byte_auto",
        auto_fetch=False,
        base_url=payload.provider_base_url,
        adapter_mode=payload.adapter_profile,
    )
    gateway = _resolve_gateway_profile(connection_payload)
    secret_key = normalize_provider_secret(connection_payload.api_key)
    item = await create_model_connection(
        session,
        org_id=current.org_id,
        created_by=current.id,
        label=f"Byte Optimizer ****{secret_key[-4:] if len(secret_key) >= 4 else '****'}",
        base_url=gateway.base_url,
        secret_key=secret_key,
        adapter_profile=gateway.adapter_profile,
    )
    result = await fetch_connection_models(session, current.org_id, item.id)
    return {"connection_id": item.id, "fetch": result}

async def _setup_optimization(session: AsyncSession, current: CurrentUser, payload: OptimizationSetupCreate) -> dict[str, Any]:
    key = payload.key
    local_keys = {
        "compression",
        "context_reuse",
        "provider_cache_signals",
        "native_outcomes",
        "code_context_optimizer",
        "quality_guard",
        "prefix_cache",
        "verified_reuse",
        "section_reuse",
        "context_distill",
        "rag_budget_controller",
        "tool_contract_gate",
        "output_bound",
        "repair_not_retry",
        "savings_ledger",
        "gateway_slo_scheduler",
        "batch_offline",
        "runtime_evidence",
        "multi_model_routing",
        "reasoning_budget_gate",
        "prediction_prepared_tokens",
        "response_cache",
        "semantic_reuse",
        "step_reuse",
        "dictionary_compression",
        "deep_context",
        "work_graph",
        "answer_change_detector",
        "claim_level_cascade",
        "deterministic_verifier",
        "reasoning_governor",
        "typed_context",
        "code_delta",
        "tool_contract",
        "output_contract",
    }
    if key not in {"routing", "provider_fallback", "managed_sandbox", *local_keys}:
        raise ValueError("BYTE_OPTIMIZATION_KEY_INVALID")

    result: dict[str, Any] = {"key": key, "configured": True, "status": "configured"}
    if key in local_keys:
        await update_optimization_settings(session, current.org_id, {key: True})
        if key == "context_reuse":
            await kv_cache_health(session, current.org_id)
        elif key == "compression":
            await compressor_health(session)
        result["setup"] = "auto"
        return result

    if key == "routing":
        pair = await auto_pair_status(session, current.org_id)
        if not pair.get("ready"):
            if payload.api_key:
                result.update(await _connect_provider_from_setup(session, current, payload))
            result.update(await _enable_verified_models_for_org(session, current.org_id, minimum=2))
        await update_optimization_settings(session, current.org_id, {"routing": True})
        result["setup"] = "provider_models"
        return result

    if key == "provider_fallback":
        if not payload.api_key or not payload.model_ref:
            raise ValueError("BYTE_FALLBACK_PROVIDER_REQUIRED")
        alias = (payload.fallback_alias or "").strip()
        if not alias or alias.lower() == "byte-fallback":
            alias = f"byte-fallback-{current.org_id}"
        await create_engine_profile(
            session,
            slug=f"byte-provider-fallback-{current.org_id}",
            label="Byte Backup Provider",
            backend="byte_provider",
            enabled=True,
            alias=alias,
            adapter_profile=normalize_adapter_profile(payload.adapter_profile or BYTE_COMPATIBLE),
            provider_base_url=(payload.provider_base_url or "").strip().rstrip("/"),
            model_ref=payload.model_ref.strip(),
            secret_key=normalize_provider_secret(payload.api_key),
            rank=100,
            reason_policy="retryable_native_error",
            preview_token_cap=8192,
            concurrency_cap=64,
            streaming_enabled=True,
            claim_gate=True,
            org_id=current.org_id,
        )
        await update_optimization_settings(session, current.org_id, {"provider_fallback": True})
        result["setup"] = "fallback_provider"
        return result

    if key == "managed_sandbox":
        if not payload.sandbox_url:
            raise ValueError("BYTE_SANDBOX_URL_REQUIRED")
        await configure_managed_sandbox_url(session, current.org_id, payload.sandbox_url)
        await update_optimization_settings(session, current.org_id, {"managed_sandbox": True})
        result["setup"] = "managed_execution"
        return result

    return result

def _batch_job_out(job: ByteBatchJob) -> dict[str, Any]:
    try:
        messages = json.loads(job.messages_json or "[]")
    except (TypeError, ValueError, json.JSONDecodeError):
        messages = []
    if not isinstance(messages, list):
        messages = []
    return {
        "id": job.id,
        "status": job.status,
        "model": _safe_visible_ref(job.model),
        "surface": job.surface,
        "messages": messages,
        "metadata": _json_dict(job.metadata_json),
        "result_content": job.result_content,
        "metrics": _json_dict(job.metrics_json),
        "error_code": job.error_code,
        "request_id": job.request_id or None,
        "created_at": serialize_dt(job.created_at),
        "updated_at": serialize_dt(job.updated_at),
        "completed_at": serialize_dt(job.completed_at) if job.completed_at else None,
    }

async def _run_batch_job(session: AsyncSession, job: ByteBatchJob, org_id: int) -> ByteBatchJob:
    if job.org_id != org_id:
        raise ValueError("BYTE_BATCH_JOB_NOT_FOUND")
    if job.status in {"running"}:
        return job
    if job.status == "cancelled":
        raise ValueError("BYTE_BATCH_JOB_CANCELLED")
    job.status = "running"
    job.updated_at = datetime.now(UTC)
    await session.commit()
    await session.refresh(job)
    metadata = _json_dict(job.metadata_json)
    overrides_payload = metadata.pop("_optimization_overrides", None)
    overrides = OptimizationOverrides(**overrides_payload) if isinstance(overrides_payload, dict) else None
    metadata.update({"batch_job_id": job.id, "slo_class": "batch", "context_kind": metadata.get("context_kind") or "chat"})
    try:
        messages = _messages_from_dicts(json.loads(job.messages_json or "[]"))
        content, metrics = await execute_chat(
            session,
            ChatRequest(model=job.model or AUTO_ROUTER_SELECTOR, messages=messages, metadata=metadata, optimization_overrides=overrides),
            "byte_batch",
            org_id=org_id,
        )
        job.result_content = content
        job.metrics_json = json.dumps(metrics, sort_keys=True, default=str)
        job.request_id = int(metrics.get("request_id") or 0)
        job.error_code = str(metrics.get("error_code") or "")
        job.status = "completed" if str(metrics.get("status") or "") == "ok" else "failed"
    except Exception as exc:
        job.error_code = str(exc) or "BYTE_BATCH_RUN_FAILED"
        job.metrics_json = json.dumps({"status": "error", "error_code": job.error_code}, sort_keys=True)
        job.status = "failed"
    job.completed_at = datetime.now(UTC)
    job.updated_at = job.completed_at
    await session.commit()
    await session.refresh(job)
    return job

async def _first_alias(session: AsyncSession, org_id: int | None = None, priced_only: bool = False) -> tuple[ByteAlias, ByteEndpoint]:
    query = select(ByteAlias.alias).where(ByteAlias.enabled.is_(True)).order_by(ByteAlias.id)
    if org_id is not None:
        query = query.where(ByteAlias.org_id == org_id)
    result = await session.execute(query)
    for alias_name in result.scalars():
        alias, endpoint = await resolve_alias(session, alias_name, org_id=org_id)
        if priced_only:
            try:
                await assert_compare_priced(session, alias)
            except ValueError:
                continue
        return alias, endpoint
    raise LookupError("BYTE_ALIAS_NOT_CONFIGURED")

async def _single_compare_alias(session: AsyncSession, org_id: int) -> tuple[ByteAlias, ByteEndpoint]:
    result = await session.execute(
        select(ByteProviderModel)
        .where(ByteProviderModel.org_id == org_id)
        .where(ByteProviderModel.enabled.is_(True))
        .where(ByteProviderModel.compare_enabled.is_(True))
        .where(ByteProviderModel.pricing_status == "verified")
        .order_by(ByteProviderModel.id.asc())
    )
    for model in result.scalars():
        if not model.alias_id:
            continue
        alias = await session.get(ByteAlias, int(model.alias_id))
        if alias is None or not alias.enabled:
            continue
        endpoint = await session.get(ByteEndpoint, int(alias.endpoint_id))
        if endpoint is None:
            continue
        await assert_compare_priced(session, alias)
        return alias, endpoint
    raise LookupError("BYTE_AUTO_PAIR_INCOMPLETE")

async def _compare_mode(session: AsyncSession, request: CompareRequest, org_id: int) -> str:
    if request.model not in {"", "auto", AUTO_ROUTER_SELECTOR}:
        return "explicit_model"
    pair = await auto_pair_status(session, org_id, compare_only=True)
    return "routed_auto" if pair.get("ready") else "same_model_auto"

async def _compare_alias(session: AsyncSession, request: CompareRequest, org_id: int) -> tuple[ByteAlias, ByteEndpoint]:
    if request.model in {"", "auto", AUTO_ROUTER_SELECTOR}:
        pair = await auto_pair_status(session, org_id, compare_only=True)
        if not pair.get("ready"):
            return await _single_compare_alias(session, org_id)
        alias = pair["baseline_alias"]
        endpoint = await session.get(ByteEndpoint, int(alias.endpoint_id))
        if endpoint is None:
            raise LookupError("BYTE_ALIAS_NOT_CONFIGURED")
    else:
        alias, endpoint = await resolve_alias(session, request.model, org_id=org_id)
    await assert_compare_priced(session, alias)
    return alias, endpoint

async def _consume_byte_compare_stream(
    session: AsyncSession,
    chat: ChatRequest,
    org_id: int,
    queue: asyncio.Queue[dict[str, Any]],
) -> tuple[str, dict[str, Any], str]:
    content = ""
    metrics: dict[str, Any] = {}
    error_code = ""
    async for event in execute_chat_stream_events(session, chat, "byte_compare", org_id=org_id):
        if event.get("delta"):
            content += str(event["delta"])
            await queue.put({"panel": "byte", "delta": event["delta"]})
        elif event.get("error"):
            error_code = str(event["error"] or "BYTE_NATIVE_UNAVAILABLE")
        elif event.get("done"):
            metrics = dict(event.get("metrics") or {})
            break
    if not error_code:
        error_code = str(metrics.get("error_code") or "")
    return content, metrics, error_code

async def _direct_chat_stream_to_queue(session: AsyncSession, request: CompareRequest, pair_id: str, org_id: int, queue: asyncio.Queue[dict[str, Any]], *, alias_override: str = "") -> None:
    try:
        if alias_override:
            alias, endpoint = await resolve_alias(session, alias_override, org_id=org_id)
        else:
            alias, endpoint = await _compare_alias(session, request, org_id)
    except (LookupError, ValueError) as exc:
        error_code = str(exc) or "BYTE_ALIAS_NOT_CONFIGURED"
        await queue.put({"panel": "direct", "error": error_code})
        await queue.put({"panel": "direct", "complete": True, "content": "", "metrics": {"latency_ms": 0, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0, "status": "error", "error_code": error_code}})
        return
    endpoint_url = decrypt_text(endpoint.endpoint_cipher)
    secret_key = decrypt_text(endpoint.secret_cipher)
    model_ref = decrypt_text(alias.model_cipher)
    direct_chat = _chat_request_for_compare(request, byte_side=False)
    try:
        direct_chat = await expand_request_attachments_full(session, direct_chat, org_id)
    except AttachmentNotReady as exc:
        # The pair gate ran before the lanes, so this only fires on a mid-pair race
        # (deletion / failed flip). Loud per-panel error, never a document-less answer.
        await queue.put({"panel": "direct", "error": exc.code})
        await queue.put({"panel": "direct", "complete": True, "content": "", "metrics": {"latency_ms": 0, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0, "status": "error", "error_code": exc.code}})
        return
    direct_messages = [message.model_dump() if hasattr(message, "model_dump") else dict(message) for message in direct_chat.messages]
    payload: dict[str, Any] = {
        "endpoint_url": endpoint_url,
        "secret_key": secret_key,
        "model_ref": model_ref,
        "messages": direct_messages,
        "adapter_profile": normalize_adapter_profile(endpoint.adapter_profile),
        "stream": True,
        "byte_vision_images": list((direct_chat.metadata or {}).get("byte_vision_images") or []),
    }
    started = datetime.now(UTC)
    first_delta_at: datetime | None = None
    content_parts: list[str] = []
    telemetry: dict[str, Any] = {}
    status = "ok"
    error_code = ""
    try:
        async for event in native_stream(payload, get_settings().request_timeout_seconds):
            if event.usage:
                telemetry.update(event.usage)
            if event.delta:
                if first_delta_at is None:
                    first_delta_at = datetime.now(UTC)
                content_parts.append(event.delta)
                await queue.put({"panel": "direct", "delta": event.delta})
    except ByteNativeError as exc:
        status = "error"
        error_code = exc.code
        await queue.put({"panel": "direct", "error": error_code})
    except Exception:
        status = "error"
        error_code = "BYTE_NATIVE_UNAVAILABLE"
        await queue.put({"panel": "direct", "error": error_code})
    latency_ms = max(0, int((datetime.now(UTC) - started).total_seconds() * 1000))
    content = "".join(content_parts)
    tokens_in = _usage_count(telemetry, "prompt_tokens", "input_tokens", "tokens_in") or sum(approx_tokens(str(item.get("content") or "")) for item in direct_messages)
    tokens_out = _usage_count(telemetry, "completion_tokens", "output_tokens", "tokens_out") or (approx_tokens(content) if content else 0)
    billing = await billing_quote_for_alias(session, tokens_in, tokens_out, alias)
    usage_source = "provider" if telemetry else str(billing["usage_source"])
    cost = float(billing["cost_usd"])
    # Wave 2: the streamed direct compare side is an is_comparison PROBE - billable=False, 0 BCU, 0
    # customer_bill (memo invariant). byte_supplier_cost is still recorded.
    _plan = await _org_plan_slug(session, org_id)
    _rate_card = await _resolve_bcu_rate_card(session, org_id, _plan)
    _record_fields = build_byte_request_record(
        rate_card=_rate_card, plan=_plan, route_class="none",
        byte_supplier_cost_usd=cost, request_type="comparison_probe", billable=False,
    )
    record = ByteRequest(
        org_id=org_id,
        surface="byte_compare_direct",
        alias=request.model,
        status=status,
        latency_ms=latency_ms,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        cost_usd=cost,
        raw_cost_usd=cost,
        byte_cost_usd=cost,
        savings_usd=0.0,
        baseline_alias=alias.alias,
        byte_alias=alias.alias,
        ttft_ms=max(0, int((first_delta_at - started).total_seconds() * 1000)) if first_delta_at else 0,
        price_snapshot_id=str(billing["price_snapshot_id"]),
        pricing_status=str(billing["pricing_status"]),
        usage_source=usage_source,
        input_price_per_million=float(billing["input_price_per_million"]),
        output_price_per_million=float(billing["output_price_per_million"]),
        billing_currency=str(billing["billing_currency"]),
        selected_alias=alias.alias,
        compression_status="direct",
        original_tokens=tokens_in,
        compressed_tokens=tokens_in,
        compression_ratio=1.0,
        cache_layer="miss",
        is_comparison=True,
        compare_pair_id=pair_id,
        compare_side="direct",
        error_code=error_code,
        **_record_fields_for_columns(_record_fields),
    )
    session.add(record)
    await session.commit()
    await queue.put({
        "panel": "direct",
        "complete": True,
        "content": content,
        "metrics": {
            "request_id": record.id,
            "latency_ms": latency_ms,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "cost_usd": cost,
            "raw_cost_usd": cost,
            "byte_cost_usd": cost,
            "savings_usd": 0.0,
            "ttft_ms": record.ttft_ms,
            "usage_source": usage_source,
            "selected_alias": alias.alias,
            "direct_model_alias": alias.alias,
            "status": status,
            "error_code": error_code,
            # C1 per-lane attachment proof + the transient executed transcript the
            # finalizer evaluates against (popped before SSE emission).
            "attachments_used": list((direct_chat.metadata or {}).get("byte_attachments_used") or []),
            "_executed_messages": [
                {"role": str(item.get("role") or ""), "content": str(item.get("content") or "")}
                for item in direct_messages
                if isinstance(item, dict)
            ],
        },
    })

async def _byte_chat_stream_to_queue(session: AsyncSession, request: CompareRequest, pair_id: str, org_id: int, queue: asyncio.Queue[dict[str, Any]]) -> None:
    try:
        alias, _ = await _compare_alias(session, request, org_id)
        mode = await _compare_mode(session, request, org_id)
        model = AUTO_ROUTER_SELECTOR if mode == "routed_auto" else alias.alias
    except (LookupError, ValueError) as exc:
        error_code = str(exc) or "BYTE_ALIAS_NOT_CONFIGURED"
        await queue.put({"panel": "byte", "error": error_code})
        await queue.put({"panel": "byte", "complete": True, "content": "", "metrics": {"latency_ms": 0, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0, "status": "error", "error_code": error_code}})
        return
    chat = _chat_request_for_compare(request, byte_side=True)
    _apply_compare_path(chat, model, routed=mode == "routed_auto")
    content, metrics, error_code = await _consume_byte_compare_stream(session, chat, org_id, queue)
    if mode == "routed_auto" and not content.strip() and (error_code or str(metrics.get("status") or "") == "error"):
        retry_chat = _chat_request_for_compare(request, byte_side=True)
        _apply_compare_path(retry_chat, alias.alias, routed=False)
        content, metrics, error_code = await _consume_byte_compare_stream(session, retry_chat, org_id, queue)
        if metrics:
            metrics["compare_retry"] = "same_model"
    if error_code and not content.strip():
        await queue.put({"panel": "byte", "error": error_code})
    request_id = metrics.get("request_id")
    if request_id:
        record = await session.get(ByteRequest, int(request_id))
        if record:
            record.is_comparison = True
            record.compare_pair_id = pair_id
            record.compare_side = "byte"
            await session.commit()
    await queue.put({"panel": "byte", "complete": True, "content": content, "metrics": metrics})

async def _emit_panel(panel: str, content: str, metrics: dict[str, Any]) -> AsyncIterator[bytes]:
    if content:
        for chunk in [content[index : index + 64] for index in range(0, len(content), 64)]:
            yield f"data: {json.dumps({'panel': panel, 'delta': chunk, 'done': False})}\n\n".encode()
            await asyncio.sleep(0)
    yield f"data: {json.dumps({'panel': panel, 'done': True, 'metrics': metrics})}\n\n".encode()

def _chat_session_out(item: ByteChatSession) -> dict[str, Any]:
    return {
        "id": item.id,
        "title": item.title,
        "mode": item.mode,
        "created_at": serialize_dt(item.created_at),
        "updated_at": serialize_dt(item.updated_at),
    }

def _assistant_model_used(metrics: dict[str, Any], requested_model: str = "") -> str:
    for key in ("selected_alias", "byte_alias", "alias", "model"):
        value = str(metrics.get(key) or "").strip()
        if value:
            return value[:120]
    return requested_model[:120]

def _metrics_json(metrics: dict[str, Any]) -> str:
    try:
        return json.dumps(metrics or {}, sort_keys=True, default=str)
    except TypeError:
        return "{}"

def _chat_message_out(item: ByteChatMessage) -> dict[str, Any]:
    return {
        "id": item.id,
        "session_id": item.session_id,
        "role": item.role,
        "content": item.content,
        "panel": item.panel,
        "model_used": item.model_used,
        "latency_ms": item.latency_ms,
        "tokens_in": item.tokens_in,
        "tokens_out": item.tokens_out,
        "cost_usd": item.cost_usd,
        "cache_hit": item.cache_hit,
        "request_id": item.request_id,
        "byte_metrics": _json_dict(item.byte_metrics_json or "{}"),
        "created_at": serialize_dt(item.created_at),
    }

def _code_project_out(item: ByteCodeProject) -> dict[str, Any]:
    return {
        "id": item.id,
        "name": item.name,
        "language": item.language,
        "active_path": item.active_path or "",
        "files": json.loads(item.files_json or "{}"),
        "created_at": serialize_dt(item.created_at),
        "updated_at": serialize_dt(item.updated_at),
    }

def _validate_code_path(path: str) -> str:
    value = (path or "").strip().replace("\\", "/")
    if not value or len(value) > 240 or value.startswith("/") or ".." in value.split("/"):
        raise ValueError("BYTE_CODE_PATH_INVALID")
    return value

def _validate_code_files(files: dict[str, str]) -> dict[str, str]:
    if len(files) > 64:
        raise ValueError("BYTE_CODE_FILE_LIMIT")
    clean: dict[str, str] = {}
    for path, content in files.items():
        clean_path = _validate_code_path(str(path))
        text = str(content or "")
        if len(text) > 1_048_576:
            raise ValueError("BYTE_CODE_FILE_TOO_LARGE")
        clean[clean_path] = text
    return clean

def _apply_code_file_action(files: dict[str, str], action: dict[str, str] | None) -> tuple[dict[str, str], str | None]:
    if not action:
        return files, None
    kind = str(action.get("type") or "").strip()
    path = _validate_code_path(str(action.get("path") or ""))
    next_path = _validate_code_path(str(action.get("next_path") or path)) if action.get("next_path") else path
    next_files = dict(files)
    if kind == "create":
        create_path = next_path if action.get("next_path") else path
        if create_path in next_files:
            raise ValueError("BYTE_CODE_FILE_EXISTS")
        next_files[create_path] = str(action.get("content") or "")
        return next_files, create_path
    if kind == "rename":
        if path not in next_files:
            raise ValueError("BYTE_CODE_FILE_NOT_FOUND")
        if next_path in next_files and next_path != path:
            raise ValueError("BYTE_CODE_FILE_EXISTS")
        next_files[next_path] = next_files.pop(path)
        return next_files, next_path
    if kind == "duplicate":
        if path not in next_files:
            raise ValueError("BYTE_CODE_FILE_NOT_FOUND")
        if next_path in next_files:
            raise ValueError("BYTE_CODE_FILE_EXISTS")
        next_files[next_path] = next_files[path]
        return next_files, next_path
    if kind == "delete":
        if path not in next_files:
            raise ValueError("BYTE_CODE_FILE_NOT_FOUND")
        if len(next_files) <= 1:
            raise ValueError("BYTE_CODE_FILE_REQUIRED")
        next_files.pop(path)
        return next_files, next(iter(next_files), None)
    raise ValueError("BYTE_CODE_FILE_ACTION_INVALID")

def _assist_action_instruction(action: str | None) -> str:
    key = (action or "ask").strip().lower()
    return {
        "explain": "Explain the active code clearly and point out risks or assumptions.",
        "fix": "Find and fix the likely bug. Return a patch or complete corrected file.",
        "refactor": "Refactor the code while preserving behavior. Return a patch or complete file.",
        "tests": "Generate focused tests for the active code. Return runnable test code.",
        "optimize": "Optimize the code for clarity, runtime, and maintainability. Return a patch or complete file.",
        "apply": "Return the complete replacement content or a unified diff for the active file.",
    }.get(key, "Answer the user's coding task for the active file.")

def _assist_patch_metadata(answer: str, active_path: str) -> dict[str, Any]:
    stripped = answer.strip()
    has_diff = "\n--- " in stripped and "\n+++ " in stripped and "\n@@ " in stripped
    fence = "```" in stripped
    complete_file = bool(stripped) and not has_diff and (fence or len(stripped.splitlines()) >= 3)
    return {
        "patch_applicable": bool(has_diff or complete_file),
        "patch_kind": "diff" if has_diff else "complete_file" if complete_file else "",
        "target_path": active_path,
    }

def _gateway_headers(request: Request) -> dict[str, str]:
    authorization = request.headers.get("authorization", "").strip()
    return {"Authorization": authorization} if authorization else {}

async def _byte_gateway_json(method: str, suffix: str, request: Request, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    settings = get_settings()
    url = f"{settings.gateway_url.rstrip('/')}/v1/{suffix.lstrip('/')}"
    try:
        async with httpx.AsyncClient(timeout=settings.request_timeout_seconds) as client:
            response = await client.request(method, url, headers=_gateway_headers(request), json=payload)
    except httpx.RequestError:
        raise HTTPException(status_code=503, detail="BYTE_GATEWAY_UNAVAILABLE")
    if response.status_code >= 400:
        detail = "BYTE_GATEWAY_ERROR"
        try:
            body = response.json()
            if isinstance(body, dict) and body.get("error"):
                detail = str(body["error"])
        except Exception:
            pass
        raise HTTPException(status_code=response.status_code, detail=detail)
    try:
        body = response.json()
    except Exception:
        raise HTTPException(status_code=502, detail="BYTE_GATEWAY_RESPONSE_INVALID")
    if not isinstance(body, dict):
        raise HTTPException(status_code=502, detail="BYTE_GATEWAY_RESPONSE_INVALID")
    return body

RESET_ORG_TABLES = [
    "byte_optimization_policies",
    "byte_model_capability_observations",
    "byte_tool_result_cache",
    "byte_session_memory",
    "byte_batch_jobs",
    "byte_triad_ledger",
    "byte_verification_receipts",
    "byte_work_claims",
    "byte_answer_macros",
    "byte_optimization_benchmark_runs",
    "byte_requests",
    "byte_usage_daily",
    "byte_model_routing_stats",
    "byte_cache_entries",
    "byte_kv_cache_events",
    "byte_kv_cache_chunks",
    "byte_kv_cache_policies",
    "byte_compression_runs",
    "byte_compressor_profiles",
    "byte_router_decisions",
    "byte_calibration_runs",
    "byte_evaluation_runs",
    "byte_workflow_runs",
    "byte_metric_snapshots",
    "byte_sandbox_runs",
    "byte_sandbox_profiles",
    "byte_policy_rules",
    "byte_alerts",
    "byte_client_keys",
    "byte_provider_models",
    "byte_pricing_snapshots",
    "byte_engine_profiles",
    "byte_model_connections",
    "byte_aliases",
    "byte_endpoints",
    "byte_optimization_settings",
]

async def _clear_chat_history_rows(session: AsyncSession, current: CurrentUser) -> dict[str, int]:
    result = await session.execute(select(ByteChatSession.id).where(ByteChatSession.user_id == current.id))
    ids = [str(item) for item in result.scalars()]
    if not ids:
        return {"chat_sessions": 0, "chat_messages": 0}
    message_result = await session.execute(delete(ByteChatMessage).where(ByteChatMessage.session_id.in_(ids)))
    session_result = await session.execute(delete(ByteChatSession).where(ByteChatSession.id.in_(ids)))
    return {"chat_sessions": int(session_result.rowcount or 0), "chat_messages": int(message_result.rowcount or 0)}

async def _reset_workspace_rows(session: AsyncSession, current: CurrentUser) -> dict[str, int]:
    deleted = await _clear_chat_history_rows(session, current)
    code_result = await session.execute(delete(ByteCodeProject).where(ByteCodeProject.user_id == current.id))
    deleted["code_projects"] = int(code_result.rowcount or 0)
    for table in RESET_ORG_TABLES:
        result = await session.execute(text(f"DELETE FROM {table} WHERE org_id = :org_id"), {"org_id": current.org_id})
        deleted[table] = int(result.rowcount or 0)
    return deleted

# Coarse per-instance guard on the unauthenticated device-code endpoints. The
# device_code itself is a 256-bit secret and polling is throttled per-row via
# slow_down, so this only caps start/poll volume per IP. Multi-instance global
# limits would need a shared store (Redis) — tracked as a follow-up.
_DEVICE_RATE_WINDOW_SECONDS = 60
_DEVICE_RATE_MAX = 60
_DEVICE_RATE_MAX_KEYS = 4096
_device_rate_state: dict[str, tuple[float, int]] = {}


async def _device_rate_limit(request: Request) -> None:
    ip = request.client.host if request.client else "unknown"
    now = time.monotonic()
    window_start, count = _device_rate_state.get(ip, (now, 0))
    if now - window_start > _DEVICE_RATE_WINDOW_SECONDS:
        window_start, count = now, 0
    count += 1
    _device_rate_state[ip] = (window_start, count)
    if len(_device_rate_state) > _DEVICE_RATE_MAX_KEYS:
        for key in [k for k, (ts, _c) in _device_rate_state.items() if now - ts > _DEVICE_RATE_WINDOW_SECONDS]:
            _device_rate_state.pop(key, None)
    if count > _DEVICE_RATE_MAX:
        raise HTTPException(status_code=429, detail="BYTE_RATE_LIMITED")


def register_product_routes(app: FastAPI) -> None:
    @app.post("/api/v1/auth/signup")
    async def auth_signup(payload: AuthCreate, request: Request, response: Response, session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        try:
            user, org = await signup_user(session, email=payload.email, password=payload.password, org_name=payload.org_name)
        except ValueError:
            raise HTTPException(status_code=400, detail="BYTE_SIGNUP_FAILED")
        refresh = await issue_refresh_token(session, user, request=request)
        set_refresh_cookie(response, refresh)
        actor = CurrentUser(id=user.id, org_id=user.org_id, email=user.email, role=user.role)
        await audit(session, "byte.auth.signup", user.email, actor=actor, request=request)
        return _auth_payload(user, org, refresh)

    @app.post("/api/v1/auth/login")
    async def auth_login(payload: AuthLogin, request: Request, response: Response, session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        try:
            user, org = await login_user(session, email=payload.email, password=payload.password)
        except ValueError:
            await audit(session, "byte.auth.login", payload.email, request=request, status="failure", error_code="BYTE_AUTH_FAILED")
            raise HTTPException(status_code=401, detail="BYTE_AUTH_FAILED")
        refresh = await issue_refresh_token(session, user, request=request)
        set_refresh_cookie(response, refresh)
        actor = CurrentUser(id=user.id, org_id=user.org_id, email=user.email, role=user.role)
        await audit(session, "byte.auth.login", user.email, actor=actor, request=request)
        return _auth_payload(user, org, refresh)

    @app.post("/api/v1/auth/refresh")
    async def auth_refresh(
        response: Response,
        refresh_token: str | None = Depends(cookie_refresh_token),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, str]:
        try:
            user = await refresh_access_token(session, refresh_token)
        except ValueError as exc:
            clear_refresh_cookie(response)
            raise HTTPException(status_code=401, detail=str(exc))
        return {"access_token": access_token_for(user), "token_type": "bearer"}

    @app.post("/api/v1/auth/logout")
    async def auth_logout(
        request: Request,
        response: Response,
        refresh_token: str | None = Depends(cookie_refresh_token),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, str]:
        await revoke_refresh_token(session, refresh_token)
        clear_refresh_cookie(response)
        await audit(session, "byte.auth.logout", "", request=request)
        return {"status": "ok"}

    @app.get("/api/v1/auth/google/authorize")
    async def auth_google_authorize(redirect_to: str = Query(default="", max_length=400)) -> dict[str, Any]:
        if not google_oauth_enabled():
            raise HTTPException(status_code=404, detail="BYTE_GOOGLE_DISABLED")
        state = google_state_token(redirect_to)
        return {"authorize_url": google_authorize_url(state), "state": state}

    @app.get("/api/v1/auth/google/callback")
    async def auth_google_callback(
        request: Request,
        response: Response,
        session: AsyncSession = Depends(get_session),
        code: str = Query(default="", max_length=2048),
        state: str = Query(default="", max_length=4096),
        error: str = Query(default="", max_length=200),
    ) -> Any:
        settings = get_settings()
        web = (settings.web_app_url or "").rstrip("/")
        if not google_oauth_enabled():
            raise HTTPException(status_code=404, detail="BYTE_GOOGLE_DISABLED")
        claims = verify_google_state(state)
        if error or not code or claims is None:
            if web:
                return RedirectResponse(url=f"{web}/login?sso=google&status=error", status_code=303)
            raise HTTPException(status_code=400, detail="BYTE_GOOGLE_STATE_INVALID")
        try:
            token = await google_exchange_code(code)
            profile = await google_fetch_userinfo(str(token.get("access_token") or ""))
            user, org = await find_or_create_google_user(
                session,
                sub=str(profile.get("sub") or ""),
                email=str(profile.get("email") or ""),
                name=str(profile.get("name") or ""),
            )
        except ValueError as exc:
            await audit(session, "byte.auth.google", "", request=request, status="failure", error_code=str(exc))
            if web:
                return RedirectResponse(url=f"{web}/login?sso=google&status=error", status_code=303)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        refresh = await issue_refresh_token(session, user, request=request, client_name="Google")
        set_refresh_cookie(response, refresh)
        actor = CurrentUser(id=user.id, org_id=user.org_id, email=user.email, role=user.role)
        await audit(session, "byte.auth.google", user.email, actor=actor, request=request)
        redirect_to = str(claims.get("redirect_to") or "")
        target = redirect_to if (redirect_to.startswith(web + "/") and web) else (f"{web}/login?sso=google&status=ok" if web else "")
        if target:
            redirect = RedirectResponse(url=target, status_code=303)
            set_refresh_cookie(redirect, refresh)
            return redirect
        return _auth_payload(user, org, refresh)

    @app.get("/api/v1/users")
    async def list_org_users(
        current: CurrentUser = Depends(require_admin),
        session: AsyncSession = Depends(get_session),
    ) -> list[dict[str, Any]]:
        result = await session.execute(
            select(ByteUser).where(ByteUser.org_id == current.org_id).order_by(ByteUser.created_at.asc())
        )
        return [
            {"id": u.id, "email": u.email, "role": u.role, "mfa_enabled": bool(u.mfa_enabled), "google_linked": bool(u.google_sub)}
            for u in result.scalars()
        ]

    @app.post("/api/v1/users/{user_id}/role")
    async def set_user_role(
        user_id: str,
        payload: RoleUpdateIn,
        request: Request,
        current: CurrentUser = Depends(require_admin),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, Any]:
        new_role = payload.role.strip().lower()
        if new_role not in ASSIGNABLE_ROLES:
            raise HTTPException(status_code=400, detail="BYTE_ROLE_INVALID")
        target = await session.get(ByteUser, user_id)
        if target is None or target.org_id != current.org_id:
            raise HTTPException(status_code=404, detail="BYTE_USER_NOT_FOUND")
        if (new_role == "owner" or target.role == "owner") and current.role != "owner":
            raise HTTPException(status_code=403, detail="BYTE_OWNER_REQUIRED")
        if target.role == "owner" and new_role != "owner":
            owners = await session.execute(
                select(ByteUser).where(ByteUser.org_id == current.org_id, ByteUser.role == "owner")
            )
            if len(list(owners.scalars())) <= 1:
                raise HTTPException(status_code=400, detail="BYTE_LAST_OWNER")
        before = target.role
        target.role = new_role
        await session.commit()
        await audit(
            session,
            "byte.user.role_changed",
            target.email,
            actor=current,
            request=request,
            detail={"user_id": target.id, "from": before, "to": new_role},
        )
        return {"id": target.id, "email": target.email, "role": target.role}

    @app.post("/api/v1/account/mfa/enroll")
    async def mfa_enroll(
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, Any]:
        user = await session.get(ByteUser, current.id)
        if user is None:
            raise HTTPException(status_code=404, detail="BYTE_USER_NOT_FOUND")
        secret = new_totp_secret()
        user.mfa_secret = secret
        user.mfa_enabled = False
        await session.commit()
        return {"secret": secret, "otpauth_uri": totp_provisioning_uri(secret, account=user.email, issuer=get_settings().mfa_issuer)}

    @app.post("/api/v1/account/mfa/verify")
    async def mfa_verify(
        payload: MfaVerifyIn,
        request: Request,
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, Any]:
        user = await session.get(ByteUser, current.id)
        if user is None or not user.mfa_secret:
            raise HTTPException(status_code=400, detail="BYTE_MFA_NOT_ENROLLED")
        if not totp_verify(user.mfa_secret, payload.code):
            await audit(session, "byte.mfa.verify", user.email, actor=current, request=request, status="failure", error_code="BYTE_MFA_INVALID")
            raise HTTPException(status_code=400, detail="BYTE_MFA_INVALID")
        user.mfa_enabled = True
        await session.commit()
        await audit(session, "byte.mfa.enabled", user.email, actor=current, request=request)
        return {"mfa_enabled": True}

    @app.post("/api/v1/account/mfa/disable")
    async def mfa_disable(
        payload: MfaVerifyIn,
        request: Request,
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, Any]:
        user = await session.get(ByteUser, current.id)
        if user is None or not user.mfa_enabled:
            raise HTTPException(status_code=400, detail="BYTE_MFA_NOT_ENABLED")
        if not totp_verify(user.mfa_secret, payload.code):
            raise HTTPException(status_code=400, detail="BYTE_MFA_INVALID")
        user.mfa_enabled = False
        user.mfa_secret = ""
        await session.commit()
        await audit(session, "byte.mfa.disabled", user.email, actor=current, request=request)
        return {"mfa_enabled": False}

    @app.get("/api/v1/account/sessions")
    async def list_account_sessions(
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
    ) -> list[dict[str, Any]]:
        result = await session.execute(
            select(ByteRefreshToken)
            .where(ByteRefreshToken.user_id == current.id, ByteRefreshToken.revoked.is_(False))
            .order_by(ByteRefreshToken.created_at.desc())
        )
        return [
            {
                "id": s.id,
                "ip_address": s.ip_address,
                "user_agent": s.user_agent,
                "client_name": s.client_name,
                "created_at": serialize_dt(s.created_at),
                "last_used_at": serialize_dt(s.last_used_at) if s.last_used_at else None,
                "expires_at": serialize_dt(s.expires_at),
            }
            for s in result.scalars()
        ]

    @app.delete("/api/v1/account/sessions/{session_id}")
    async def revoke_account_session(
        session_id: str,
        request: Request,
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, str]:
        row = await session.get(ByteRefreshToken, session_id)
        if row is None or row.user_id != current.id:
            raise HTTPException(status_code=404, detail="BYTE_SESSION_NOT_FOUND")
        row.revoked = True
        await session.commit()
        await audit(session, "byte.session.revoked", session_id, actor=current, request=request)
        return {"status": "revoked"}

    @app.get("/api/v1/account/export")
    async def account_export(
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, Any]:
        user = await session.get(ByteUser, current.id)
        org = await session.get(Organization, current.org_id)
        if user is None or org is None:
            raise HTTPException(status_code=404, detail="BYTE_USER_NOT_FOUND")
        chat_result = await session.execute(select(ByteChatSession).where(ByteChatSession.user_id == current.id))
        chats: list[dict[str, Any]] = []
        for cs in chat_result.scalars():
            msgs = await session.execute(
                select(ByteChatMessage).where(ByteChatMessage.session_id == cs.id).order_by(ByteChatMessage.id.asc())
            )
            chats.append(
                {
                    "id": cs.id,
                    "title": getattr(cs, "title", ""),
                    "messages": [{"role": m.role, "content": m.content} for m in msgs.scalars()],
                }
            )
        return {"user": public_user(user), "org": public_org(org), "chats": chats, "exported_at": serialize_dt(datetime.now(UTC))}

    @app.delete("/api/v1/account")
    async def account_delete(
        request: Request,
        response: Response,
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, Any]:
        user = await session.get(ByteUser, current.id)
        if user is None:
            raise HTTPException(status_code=404, detail="BYTE_USER_NOT_FOUND")
        if user.role == "owner":
            owners = await session.execute(
                select(ByteUser).where(ByteUser.org_id == current.org_id, ByteUser.role == "owner")
            )
            if len(list(owners.scalars())) <= 1:
                raise HTTPException(status_code=400, detail="BYTE_LAST_OWNER")
        await _clear_chat_history_rows(session, current)
        await session.execute(delete(ByteRefreshToken).where(ByteRefreshToken.user_id == current.id))
        await session.execute(delete(ByteCliToken).where(ByteCliToken.user_id == current.id))
        await session.execute(delete(ByteCodeProject).where(ByteCodeProject.user_id == current.id))
        await session.delete(user)
        await session.commit()
        clear_refresh_cookie(response)
        await audit(session, "byte.account.erased", current.email, org_id=current.org_id, request=request, detail={"user_id": current.id})
        return {"status": "erased"}

    @app.patch("/api/v1/org/retention")
    async def set_org_retention(
        payload: RetentionUpdateIn,
        request: Request,
        current: CurrentUser = Depends(require_admin),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, Any]:
        org = await session.get(Organization, current.org_id)
        if org is None:
            raise HTTPException(status_code=404, detail="BYTE_ORG_MISSING")
        org.retention_days = payload.retention_days
        await session.commit()
        await audit(session, "byte.org.retention_changed", str(payload.retention_days), actor=current, request=request, detail={"retention_days": payload.retention_days})
        return {"retention_days": org.retention_days}

    @app.get("/api/v1/auth/me")
    async def auth_me(current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        user = await session.get(ByteUser, current.id)
        org = await session.get(Organization, current.org_id)
        if user is None or org is None:
            raise HTTPException(status_code=401, detail="BYTE_AUTH_INVALID")
        return {"user": public_user(user), "org": public_org(org)}

    @app.post("/api/v1/auth/device/start")
    async def auth_device_start(
        payload: DeviceStartIn,
        _rate: None = Depends(_device_rate_limit),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, Any]:
        result = await start_device_authorization(session, client_name=payload.client_name)
        return {
            "device_code": result.device_code,
            "user_code": result.user_code,
            "verification_uri": result.verification_uri,
            "verification_uri_complete": result.verification_uri_complete,
            "interval": result.interval,
            "expires_in": result.expires_in,
        }

    @app.post("/api/v1/auth/device/token")
    async def auth_device_token(
        payload: DeviceTokenIn,
        _rate: None = Depends(_device_rate_limit),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, Any]:
        status, data = await poll_device_authorization(session, payload.device_code)
        if status == "approved" and data is not None:
            return data
        raise HTTPException(status_code=400, detail=status)

    @app.get("/api/v1/auth/device/info")
    async def auth_device_info(
        user_code: str = Query(..., max_length=32),
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, Any]:
        info = await device_authorization_info(session, user_code)
        if info is None:
            raise HTTPException(status_code=404, detail="BYTE_DEVICE_CODE_INVALID")
        return info

    @app.post("/api/v1/auth/device/approve")
    async def auth_device_approve(
        payload: DeviceApproveIn,
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, Any]:
        try:
            client_name = await approve_device_authorization(session, user=current, user_code=payload.user_code)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {"status": "approved", "client_name": client_name}

    @app.get("/api/v1/cli/sessions")
    async def cli_sessions(
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
    ) -> list[dict[str, Any]]:
        result = await session.execute(
            select(ByteCliToken)
            .where(ByteCliToken.org_id == current.org_id, ByteCliToken.revoked.is_(False))
            .order_by(ByteCliToken.id.desc())
        )
        return [
            {
                "id": item.id,
                "name": item.name,
                "scope": item.scope,
                "token_prefix": item.token_prefix,
                "client_name": item.client_name,
                "last_used_at": serialize_dt(item.last_used_at) if item.last_used_at else None,
                "expires_at": serialize_dt(item.expires_at) if item.expires_at else None,
                "created_at": serialize_dt(item.created_at),
            }
            for item in result.scalars()
        ]

    @app.delete("/api/v1/cli/sessions/{token_id}")
    async def cli_session_revoke(
        token_id: str,
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, str]:
        record = await session.get(ByteCliToken, token_id)
        if record is None or record.org_id != current.org_id:
            raise HTTPException(status_code=404, detail="BYTE_CLI_TOKEN_NOT_FOUND")
        record.revoked = True
        await session.commit()
        return {"status": "revoked", "id": token_id}

    @app.post("/api/v1/auth/cli/logout")
    async def cli_logout(
        current: CurrentUser = Depends(require_user),
        authorization: str | None = Header(default=None),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, str]:
        raw = (authorization or "").removeprefix("Bearer ").strip()
        if raw.startswith("byte_cli_"):
            result = await session.execute(select(ByteCliToken).where(ByteCliToken.token_hash == hash_secret(raw)))
            record = result.scalar_one_or_none()
            if record is not None and record.org_id == current.org_id:
                record.revoked = True
                await session.commit()
        return {"status": "ok"}

    @app.post("/api/v1/auth/cli/refresh")
    async def cli_refresh(
        current: CurrentUser = Depends(require_user),
        authorization: str | None = Header(default=None),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, Any]:
        """Silent CLI-token renewal (no browser). The caller authenticates with their existing valid
        byte_cli_* token; we mint a NEW cli token, revoke the OLD one, and return the new token + its
        ISO expiry. Renewal requires a CLI token specifically (a web JWT cannot rotate a CLI token)."""
        raw = (authorization or "").removeprefix("Bearer ").strip()
        if not raw.startswith("byte_cli_"):
            raise HTTPException(status_code=401, detail="BYTE_CLI_TOKEN_REQUIRED")
        result = await session.execute(select(ByteCliToken).where(ByteCliToken.token_hash == hash_secret(raw)))
        old = result.scalar_one_or_none()
        if old is None or old.org_id != current.org_id or old.revoked:
            raise HTTPException(status_code=401, detail="BYTE_CLI_TOKEN_INVALID")
        # Mint the replacement on the same scope/name/client so the renewed token behaves identically,
        # then revoke the old one. issue_cli_token commits; revoke the old record in the same flush.
        new_raw, new_record = await issue_cli_token(
            session,
            user=current,
            scope=old.scope,
            name=old.name,
            client_name=old.client_name,
            commit=False,
        )
        old.revoked = True
        await session.commit()
        await session.refresh(new_record)
        return {
            "token": new_raw,
            "expires_at": serialize_dt(new_record.expires_at) if new_record.expires_at else None,
        }

    @app.post("/api/v1/cli/tokens")
    async def cli_token_create(
        payload: CliTokenCreateIn,
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, Any]:
        if current.role not in {"owner", "admin"}:
            raise HTTPException(status_code=403, detail="BYTE_FORBIDDEN")
        raw, record = await issue_cli_token(session, user=current, scope=payload.scope, name=payload.name, client_name="ci")
        return {
            "token": raw,
            "id": record.id,
            "name": record.name,
            "scope": record.scope,
            "token_prefix": record.token_prefix,
            "expires_at": serialize_dt(record.expires_at) if record.expires_at else None,
            "created_at": serialize_dt(record.created_at),
        }

    @app.post("/api/v1/account/reset")
    async def reset_account_workspace(current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        deleted = await _reset_workspace_rows(session, current)
        await session.commit()
        await ensure_optimization_settings(session, current.org_id)
        workspace_seeded = False
        return {"status": "ok", "deleted": deleted, "workspace_seeded": workspace_seeded}

    @app.post("/api/v1/session-memory/clear")
    async def clear_memory(
        body: ClearSessionMemoryBody | None = None,
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, Any]:
        deleted = await clear_session_memory(
            session,
            current.org_id,
            current.id,
            session_id=(body.session_id if body and not body.all else None),
            all_sessions=bool(body and body.all),
        )
        await session.commit()
        return {"status": "ok", "deleted": deleted}

    @app.get("/api/v1/optimization-policies/current")
    async def optimization_policy_current(current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        result = await session.execute(
            select(ByteOptimizationPolicy)
            .where(ByteOptimizationPolicy.org_id == current.org_id)
            .order_by(ByteOptimizationPolicy.updated_at.desc(), ByteOptimizationPolicy.id.desc())
            .limit(200)
        )
        policies = [
            {
                "action_key": item.action_key,
                "status": item.status,
                "reason": item.reason,
                "confidence": item.confidence,
                "wins": item.wins,
                "losses": item.losses,
                "no_opportunities": item.no_opportunities,
                "version": item.version,
                "updated_at": serialize_dt(item.updated_at),
            }
            for item in result.scalars()
        ]
        return {"policy": {"key": "adaptive", "version": max([int(item["version"]) for item in policies], default=1), "items": policies}}

    @app.get("/api/v1/model-capabilities")
    async def model_capabilities(current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        result = await session.execute(
            select(ByteModelCapabilityObservation)
            .where(ByteModelCapabilityObservation.org_id == current.org_id)
            .order_by(ByteModelCapabilityObservation.updated_at.desc(), ByteModelCapabilityObservation.id.desc())
            .limit(200)
        )
        return {
            "capabilities": [
                {
                    "alias": item.alias,
                    "model_id": item.model_id,
                    "adapter_profile": item.adapter_profile,
                    "capability": _json_dict(item.capability_json),
                    "request_count": item.request_count,
                    "avg_latency_ms": item.avg_latency_ms,
                    "avg_ttft_ms": item.avg_ttft_ms,
                    "verifier_pass_rate": item.verifier_pass_rate,
                    "avg_cost_usd": item.avg_cost_usd,
                    "error_rate": item.error_rate,
                    "last_reason": item.last_reason,
                    "updated_at": serialize_dt(item.updated_at),
                }
                for item in result.scalars()
            ]
        }

    @app.get("/api/v1/dashboard/summary")
    async def dashboard_summary(current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        rows = await _org_rows(session, current.org_id)
        priced_rows = _financial_rows(rows)
        # Internal compare probes (is_comparison rows) are excluded from the headline request
        # count so the dash mirrors what the customer actually sent. The probe count is reported
        # separately under comparison_requests rather than hidden. Financial sums already drop
        # them via _financial_rows; the remaining count/rate aggregates now follow the same guard.
        billable_rows = [row for row in rows if not row.is_comparison]
        total = len(billable_rows)
        comparison_requests = len(rows) - total
        # provider_call_skipped is the serve truth on every row; pre-0107 cache_layer "hit"
        # included KV plan overlap that never served.
        cached = sum(1 for row in billable_rows if row.provider_call_skipped)
        errors = sum(1 for row in billable_rows if row.status == "error")
        tokens_in = sum(row.tokens_in for row in billable_rows)
        tokens_out = sum(row.tokens_out for row in billable_rows)
        # prompt_tokens_saved is the guard-adjusted persisted column; the old original-minus-
        # compressed recomputation counted deleted (trimmed) context as a win.
        tokens_saved = sum(
            max(0, int(row.prompt_tokens_saved or 0))
            + max(0, int(row.input_tokens_removed or 0))
            + max(0, int(row.deep_context_tokens_saved or 0))
            + max(0, int(row.schema_tokens_avoided or 0))
            + max(0, int(row.output_tokens_avoided or 0))
            for row in billable_rows
        )
        context_trimmed = sum(max(0, int(getattr(row, "context_trimmed_tokens", 0) or 0)) for row in billable_rows)
        raw_cost = sum(row.raw_cost_usd for row in priced_rows)
        byte_cost = sum(row.byte_cost_usd for row in priced_rows)
        savings = sum(row.savings_usd for row in priced_rows)
        provider_discounted = sum(1 for row in billable_rows if int(row.provider_cached_tokens or row.cached_input_tokens or 0) > 0)
        provider_discount_usd = sum(float(getattr(row, "provider_cached_discount_usd", 0.0) or 0.0) for row in priced_rows)
        avg_latency = int(sum(row.latency_ms for row in billable_rows) / total) if total else 0
        # Provider/model counts so the dash's connections + enabled-model panel lights up instead
        # of reading 0. Reuses the same org-scoped connection/model query the model-connections
        # route uses; "models" counts only enabled (active) provider models.
        connections = await list_model_connections(session, current.org_id)
        enabled_models = await list_provider_models(session, current.org_id, enabled=True)
        # Wave 3: the four-ledger REVENUE block, surfaced BESIDE the savings/proof block (every savings_usd-
        # family key below is kept untouched for backward compat). Gross Billings = pass_through + platform +
        # bcu + premium + value_share; Net Revenue = gross - pass_through; reconciled to the micro-cent.
        try:
            revenue = await revenue_rollup(session, org_id=current.org_id)
        except Exception:
            revenue = {}
        return {
            "period": "all",
            "total_requests": total,
            "comparison_requests": comparison_requests,
            "providers": len(connections),
            "models": len(enabled_models),
            "total_requests_delta_pct": 0,
            "cache_hit_rate": round((cached / total) * 100, 2) if total else 0,
            "cache_hit_rate_delta_pct": 0,
            "served_from_cache": cached,
            "provider_discounted": provider_discounted,
            "provider_cached_discount_usd": provider_discount_usd,
            "would_have_paid_usd": raw_cost,
            "avg_latency_ms": avg_latency,
            "avg_latency_delta_pct": 0,
            "total_savings_usd": savings,
            # Top-level savings_usd alongside total_savings_usd so the CLI dash/doctor (which read
            # savings_usd) get the value directly; total_savings_usd is kept for existing consumers.
            "savings_usd": savings,
            "total_savings_delta_pct": 0,
            "cost_raw_usd": raw_cost,
            "cost_byte_usd": byte_cost,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "tokens_saved": tokens_saved,
            "context_trimmed_tokens": context_trimmed,
            "budget_used_pct": 0,
            "error_rate": round((errors / total) * 100, 2) if total else 0,
            "revenue": revenue,
            **_pricing_counts(rows),
        }

    @app.get("/api/v1/usage/timeseries")
    async def usage_timeseries(
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
        granularity: str = Query(default="day"),
        since: str = Query(default=""),
        until: str = Query(default=""),
        limit: int | None = Query(default=None, ge=1),
    ) -> dict[str, Any]:
        # C11: the CLI has always SENT since/until/limit; the server silently ignored them, so
        # "usage --since 2026-06-01 --limit 7" returned the full unfiltered history. The window is
        # since-inclusive / until-exclusive (the CLI documents "at or after" / "strictly before"),
        # and limit keeps the MOST RECENT buckets.
        window_since = _parse_window_bound(since, "since", code="BYTE_USAGE_BAD_WINDOW")
        window_until = _parse_window_bound(until, "until", code="BYTE_USAGE_BAD_WINDOW")
        if window_since is not None and window_since.tzinfo is None:
            window_since = window_since.replace(tzinfo=UTC)
        if window_until is not None and window_until.tzinfo is None:
            window_until = window_until.replace(tzinfo=UTC)
        rows = await _org_rows(session, current.org_id)
        buckets: dict[str, list[ByteRequest]] = {}
        for row in rows:
            moment = _row_time(row)
            if window_since is not None and moment < window_since:
                continue
            if window_until is not None and moment >= window_until:
                continue
            key = moment.strftime("%Y-%m-%d" if granularity != "hour" else "%Y-%m-%dT%H:00:00Z")
            buckets.setdefault(key, []).append(row)
        series = []
        for key in sorted(buckets):
            items = buckets[key]
            priced_items = _financial_rows(items)
            total = len(items)
            cached = sum(1 for item in items if item.provider_call_skipped)
            series.append({
                "timestamp": key,
                "requests": total,
                "cached": cached,
                "served_from_cache": cached,
                "tokens_in": sum(item.tokens_in for item in items),
                "tokens_out": sum(item.tokens_out for item in items),
                "tokens_saved": sum(
                    max(0, int(item.prompt_tokens_saved or 0))
                    + max(0, int(item.input_tokens_removed or 0))
                    + max(0, int(item.deep_context_tokens_saved or 0))
                    + max(0, int(item.schema_tokens_avoided or 0))
                    + max(0, int(item.output_tokens_avoided or 0))
                    for item in items
                ),
                "context_trimmed_tokens": sum(max(0, int(getattr(item, "context_trimmed_tokens", 0) or 0)) for item in items),
                "cost_raw_usd": sum(item.raw_cost_usd for item in priced_items),
                "cost_byte_usd": sum(item.byte_cost_usd for item in priced_items),
                "savings_usd": sum(item.savings_usd for item in priced_items),
                "would_have_paid_usd": sum(item.raw_cost_usd for item in priced_items),
                "provider_discounted": sum(1 for item in items if int(item.provider_cached_tokens or item.cached_input_tokens or 0) > 0),
                "provider_cached_discount_usd": sum(float(getattr(item, "provider_cached_discount_usd", 0.0) or 0.0) for item in priced_items),
                "pricing_pending": sum(1 for item in items if item.pricing_status in {"pending", "stale"}),
                "avg_latency_ms": int(sum(item.latency_ms for item in items) / total) if total else 0,
                "cache_hit_rate": round((cached / total) * 100, 2) if total else 0,
                # C11: the CLI usage table renders BCU + Bill columns per bucket; without these the
                # columns read "0 BCU"/"$0.0000" forever. Money columns are integer micro-units on
                # the row (billable rows only — free/dev/compare-probe rows are 0-BCU by contract).
                "bcu_total": sum(int(getattr(item, "bcu_total_micro", 0) or 0) for item in items if getattr(item, "billable", True)) / 1_000_000.0,
                "customer_bill_usd": sum(int(getattr(item, "customer_bill_micro_usd", 0) or 0) for item in items if getattr(item, "billable", True)) / 1_000_000.0,
            })
        if limit is not None and len(series) > limit:
            series = series[-limit:]
        return {"granularity": granularity, "series": series}

    @app.get("/api/v1/requests/{request_id}")
    async def request_detail(request_id: int, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        row = await session.get(ByteRequest, request_id)
        if row is None or row.org_id != current.org_id:
            raise HTTPException(status_code=404, detail="BYTE_REQUEST_NOT_FOUND")
        detail = _request_summary(row)
        stored_stages = _json_dict(row.stage_timings_json)
        detail["pipeline_breakdown_ms"] = stored_stages or {
            "routing": 0 if not row.router_profile else 2,
            "compression": row.compressor_latency_ms,
            "kv": row.kv_transfer_ms,
            "inference": row.latency_ms,
            "post": max(0, int(row.byte_overhead_ms or 0)),
        }
        detail["error_code"] = row.error_code
        # Per-request metric breakdown for `bytevion metrics <id>` and the web detail panel.
        # Recomputed from the stored raw/byte cost so percentages stay internally consistent:
        # savings_usd = raw - byte, savings_pct = savings/raw (guarded for raw == 0).
        raw_cost = float(row.raw_cost_usd if row.raw_cost_usd is not None else (row.cost_usd or 0.0))
        byte_cost = float(row.byte_cost_usd if row.byte_cost_usd is not None else (row.cost_usd or 0.0))
        savings = raw_cost - byte_cost
        tokens_in = int(row.tokens_in or 0)
        tokens_out = int(row.tokens_out or 0)
        layer_fields = (
            ("routing", row.routing_savings_usd),
            ("compression", row.compression_savings_usd),
            ("cache", row.cache_savings_usd),
            ("runtime", row.runtime_savings_usd),
            ("single_model", getattr(row, "single_model_savings_usd", 0.0)),
            ("same_model", getattr(row, "same_model_savings_usd", 0.0)),
            ("multi_model", getattr(row, "multi_model_savings_usd", 0.0)),
            ("unattributed", row.unattributed_savings_usd),
        )
        detail["cost"] = {"raw_usd": round(raw_cost, 8), "byte_usd": round(byte_cost, 8), "savings_usd": round(savings, 8), "savings_pct": round((savings / raw_cost * 100.0) if raw_cost > 0 else 0.0, 4)}
        detail["tokens"] = {"in": tokens_in, "out": tokens_out, "total": tokens_in + tokens_out, "cached_in": int(row.cached_input_tokens or 0)}
        detail["latency"] = {"total_ms": int(row.latency_ms or 0), "ttft_ms": int(row.ttft_ms or 0), "saved_ms": int(row.latency_saved_ms or 0)}
        # Cache provenance triple: served (no provider call) / provider-discounted / plan overlap.
        detail["cache"] = {
            "layer": row.cache_layer or "miss",
            "served_from_cache": bool(row.provider_call_skipped),
            "response_reuse_kind": str(getattr(row, "response_cache_status", "") or ""),
            "provider_cached_tokens": int(getattr(row, "provider_cached_tokens", 0) or 0),
            "provider_cached_discount_usd": float(getattr(row, "provider_cached_discount_usd", 0.0) or 0.0),
            "kv_plan_overlap_tokens": int(getattr(row, "kv_hit_tokens", 0) or 0),
            "kv_plan_overlap_rate": float(row.kv_hit_rate or 0.0),
            "kv_hit_rate": float(row.kv_hit_rate or 0.0),
        }
        # Typed per-layer attribution (persisted at record time, 0107). Pre-0107 rows fall back
        # to the coarse channel buckets so the explain/inspect views always render something.
        typed_layers = _json_list(getattr(row, "optimization_layers_json", "[]"))
        detail["layers"] = typed_layers if typed_layers else [
            {
                "label": name,
                "status": "measured",
                "cost_delta_usd": round(float(value or 0.0), 8),
                "latency_delta_ms": 0,
                "tokens_delta": 0,
                "layer": name,
                "savings_usd": round(float(value or 0.0), 8),
            }
            for name, value in layer_fields
            if float(value or 0.0) > 0.0
        ]
        detail["forensics"] = _json_dict(getattr(row, "forensics_json", "{}"))
        # Honest attribution residual over the ADDITIVE cost split (routing/compression/cache/
        # runtime). The gap to the measured total is exposed as unattributed_usd; the math is never
        # forced to 100%. This equals row.unattributed_savings_usd by construction.
        additive_cost_deltas = [
            float(row.routing_savings_usd or 0.0),
            float(row.compression_savings_usd or 0.0),
            float(row.cache_savings_usd or 0.0),
            float(row.runtime_savings_usd or 0.0),
        ]
        detail["residual"] = reconcile_layer_residual(additive_cost_deltas, savings)
        detail["decision_trace_json"] = _json_dict(getattr(row, "decision_trace_json", "{}"))
        detail["stage_timings_json"] = stored_stages
        detail["dominance_status"] = str(getattr(row, "dominance_status", "") or "")
        detail["quality_gate_state"] = str(getattr(row, "quality_gate_state", "") or "")
        detail["requested_model"] = row.alias
        detail["routed_model"] = row.selected_alias or row.alias
        detail["selected_alias"] = str(getattr(row, "selected_alias", "") or "")
        detail["route_confidence"] = float(getattr(row, "decision_score", 0.0) or 0.0)
        detail["tools_before"] = int(getattr(row, "tools_before", 0) or 0)
        detail["tools_after"] = int(getattr(row, "tools_after", 0) or 0)
        # finish_reason / byte_truncated are not dedicated columns; recover finish_reason from the
        # persisted decision trace when present and derive truncation the same way the streaming
        # serializers do (finish_reason in {length, max_tokens, max_output_tokens}).
        trace_finish_reason = str(detail["decision_trace_json"].get("finish_reason") or getattr(row, "finish_reason", "") or "")
        detail["finish_reason"] = trace_finish_reason
        detail["byte_truncated"] = trace_finish_reason.lower() in {"length", "max_tokens", "max_output_tokens"}
        return detail

    @app.get("/api/v1/requests/{request_id}/decision-trace")
    async def request_decision_trace(request_id: int, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        row = await session.get(ByteRequest, request_id)
        if row is None or row.org_id != current.org_id:
            raise HTTPException(status_code=404, detail="BYTE_REQUEST_NOT_FOUND")
        receipts = await session.execute(
            select(ByteVerificationReceipt)
            .where(ByteVerificationReceipt.org_id == current.org_id)
            .where(ByteVerificationReceipt.request_id == request_id)
            .order_by(ByteVerificationReceipt.id.asc())
        )
        return {
            "request_id": request_id,
            "trace": _json_dict(getattr(row, "decision_trace_json", "{}")),
            "receipts": [
                {
                    "verifier_type": item.verifier_type,
                    "claim_id": item.claim_id,
                    "passed": item.passed,
                    "score": item.score,
                    "details": _json_dict(item.details_json),
                    "created_at": serialize_dt(item.created_at),
                }
                for item in receipts.scalars()
            ],
        }

    @app.get("/api/v1/receipts/export")
    async def receipts_export(
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
        window_start: str = Query(default="", max_length=40),
        window_end: str = Query(default="", max_length=40),
    ) -> dict[str, Any]:
        # Tamper-evident savings receipt: extend this org's append-only hash chain over its
        # real economic record (raw/byte/savings + dominance verdict + price-snapshot id),
        # then seal a per-org HMAC-signed checkpoint over the chain head. A skeptic verifies
        # the returned envelope + walks the chain OFFLINE with only the per-org key.
        #
        # HONESTY: the receipt proves the INTEGRITY and internal CONSISTENCY of Byte's OWN
        # record (no entry inserted, removed, reordered, or edited after sealing; the totals
        # equal the sum of the sealed entries). It is NOT provider-countersigned ground truth.
        start = _parse_window_bound(window_start, "window_start")
        end = _parse_window_bound(window_end, "window_end")
        receipt = await byte_receipts.build_signed_receipt(
            session,
            current.org_id,
            signed_at=datetime.now(tz=UTC).isoformat(),
            window_start=start,
            window_end=end,
        )
        await session.commit()
        return receipt

    @app.post("/api/v1/prove")
    async def prove(payload: ProveCreate, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        # Signed cost+quality PROOF on THIS org's OWN tasks: run each prompt through both
        # lanes (direct vs Byte-optimized) on the SAME production substrate the dominance
        # benchmark uses (real execute_chat + the real evaluate_answer_quality verifier),
        # aggregate cost/latency reductions with n + 95% CIs and the never-worse oracle,
        # REFUSE a passed=true headline when n is below the floor or a CI is too wide, and
        # sign the payload with the per-org key (offline-verifiable by the CLI).
        #
        # SYNCHRONOUS + CAPPED: each task is real provider calls on both lanes, so the
        # run is bounded to MAX_SYNC_TASKS prompts (the schema caps suite + from_history_n
        # accordingly); a larger ask must wait for an async/background path.
        #
        # HONESTY: quality is the verifier's STATE only (held/review/unverified), never a
        # number; the proof is on the user's OWN distribution and signed for INTEGRITY, not
        # provider-countersigned ground truth.
        try:
            envelope = await byte_prove.run_proof(
                session,
                current.org_id,
                suite=payload.suite or None,
                from_history_n=payload.from_history_n,
                samples_per_task=payload.samples_per_task,
                generated_at=datetime.now(tz=UTC).isoformat(),
            )
        except LookupError:
            raise HTTPException(status_code=400, detail="BYTE_PROVE_NEEDS_MODEL: connect and enable at least one priced model before proving")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        await session.commit()
        return envelope

    @app.get("/api/v1/routing/breakdown")
    async def routing_breakdown(current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        rows = await _org_rows(session, current.org_id)
        total = len(rows)
        by_model: dict[str, dict[str, Any]] = {}
        by_reason: dict[str, int] = {}
        confidences: list[float] = []
        for row in rows:
            model = _safe_visible_ref(row.selected_alias or row.alias or "byte")
            bucket = by_model.setdefault(model, {"model": model, "requests": 0, "pct": 0, "cost_usd": 0.0})
            bucket["requests"] += 1
            bucket["cost_usd"] += row.cost_usd if row.pricing_status == "verified" else 0.0
            reason = row.router_kind or row.route_layer or "direct"
            by_reason[reason] = by_reason.get(reason, 0) + 1
            if row.decision_score:
                confidences.append(row.decision_score)
        for item in by_model.values():
            item["pct"] = round((item["requests"] / total) * 100, 2) if total else 0
        return {
            "by_model": list(by_model.values()),
            "by_reason": [{"reason": key, "requests": value, "pct": round((value / total) * 100, 2) if total else 0} for key, value in by_reason.items()],
            "avg_route_confidence": round(sum(confidences) / len(confidences), 5) if confidences else 0,
            "p95_route_confidence": _p95([int(value * 1000) for value in confidences]) / 1000 if confidences else 0,
        }

    @app.get("/api/v1/cache/stats")
    async def cache_stats(current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        rows = await _org_rows(session, current.org_id)
        total = len(rows)
        hits = [row for row in rows if row.provider_call_skipped]
        misses = [row for row in rows if not row.provider_call_skipped]
        exact_hits = [row for row in rows if int(row.exact_hit_tokens or 0) > 0 or (row.provider_call_skipped and float(row.semantic_similarity or 0.0) <= 0.0)]
        semantic_hits = [row for row in rows if int(row.semantic_hit_tokens or 0) > 0]
        provider_hits = [row for row in rows if int(row.provider_cached_tokens or row.cached_input_tokens or 0) > 0]
        settings = await ensure_optimization_settings(session, current.org_id)
        return {
            "overall_hit_rate": round((len(hits) / total) * 100, 2) if total else 0,
            "exact_hit_rate": round((len(exact_hits) / total) * 100, 2) if total else 0,
            "semantic_hit_rate": round((len(semantic_hits) / total) * 100, 2) if total else 0,
            "provider_cache_hit_rate": round((len(provider_hits) / total) * 100, 2) if total else 0,
            "miss_rate": round((len(misses) / total) * 100, 2) if total else 0,
            "avg_cache_latency_ms": int(sum(row.kv_transfer_ms for row in hits) / len(hits)) if hits else 0,
            "avg_miss_latency_ms": int(sum(row.latency_ms for row in misses) / len(misses)) if misses else 0,
            "cost_saved_by_cache_usd": sum(row.cache_savings_usd for row in hits),
            "latency_saved_ms": sum(max(0, int(row.kv_saved_ttft_ms or row.latency_saved_ms or 0)) for row in rows),
            "exact_hit_tokens": sum(max(0, int(row.exact_hit_tokens or 0)) for row in rows),
            "semantic_hit_tokens": sum(max(0, int(row.semantic_hit_tokens or 0)) for row in rows),
            "provider_cached_tokens": sum(max(0, int(row.provider_cached_tokens or row.cached_input_tokens or 0)) for row in rows),
            "provider_calls_skipped": sum(1 for row in rows if row.provider_call_skipped),
            "input_tokens_removed": sum(max(0, int(row.input_tokens_removed or 0)) for row in rows),
            "output_tokens_avoided": sum(max(0, int(row.output_tokens_avoided or 0)) for row in rows if row.provider_call_skipped),
            "step_tokens_saved": sum(max(0, int(row.step_tokens_saved or 0)) for row in rows if int(row.claims_reused or 0) > 0 and not row.provider_call_skipped),
            "dictionary_tokens_saved": sum(max(0, int(row.dictionary_tokens_saved or 0)) for row in rows),
            "deep_context_tokens_saved": sum(max(0, int(row.deep_context_tokens_saved or 0)) for row in rows),
            "deep_context_chunks_scanned": sum(max(0, int(row.deep_context_chunks_scanned or 0)) for row in rows),
            "deep_context_chunks_selected": sum(max(0, int(row.deep_context_chunks_selected or 0)) for row in rows),
            "schema_tokens_avoided": sum(max(0, int(row.schema_tokens_avoided or 0)) for row in rows),
            "cache_mode": getattr(settings, "cache_mode", "hybrid") or "hybrid",
            "mode_breakdown": [
                {
                    "mode": mode,
                    "requests": sum(1 for row in rows if row.cache_mode == mode),
                    "hit_tokens": sum(max(0, int(row.kv_hit_tokens or row.input_tokens_removed or 0)) for row in rows if row.cache_mode == mode),
                }
                for mode in ("normal", "semantic", "hybrid")
            ],
            "recent_matches": [
                {
                    "id": row.id,
                    "mode": row.cache_mode,
                    "type": "response" if row.provider_call_skipped else "semantic" if int(row.semantic_hit_tokens or 0) else "exact" if int(row.exact_hit_tokens or 0) else "miss",
                    "exact_hit_tokens": int(row.exact_hit_tokens or 0),
                    "semantic_hit_tokens": int(row.semantic_hit_tokens or 0),
                    "provider_cached_tokens": int(row.provider_cached_tokens or row.cached_input_tokens or 0),
                    "step_tokens_saved": int(row.step_tokens_saved or 0) if int(row.claims_reused or 0) > 0 and not row.provider_call_skipped else 0,
                    "dictionary_tokens_saved": int(row.dictionary_tokens_saved or 0),
                    "deep_context_tokens_saved": int(row.deep_context_tokens_saved or 0),
                    "deep_context_chunks_scanned": int(row.deep_context_chunks_scanned or 0),
                    "deep_context_chunks_selected": int(row.deep_context_chunks_selected or 0),
                    "deep_context_status": row.deep_context_status,
                    "schema_tokens_avoided": int(row.schema_tokens_avoided or 0),
                    "semantic_risk_state": row.semantic_risk_state,
                    "latency_saved_ms": int(row.kv_saved_ttft_ms or row.latency_saved_ms or 0),
                    "reason": row.deep_context_reason or row.decision_reason or row.context_reuse_state or row.cache_layer,
                    "created_at": serialize_dt(row.created_at),
                }
                for row in rows[:20]
            ],
            "total_entries": len(hits),
            "total_size_mb": 0,
            "hit_rate_timeseries": [],
        }

    @app.get("/api/v1/cache/policies")
    async def cache_policies(current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        settings = await ensure_optimization_settings(session, current.org_id)
        policies = await list_kv_cache_policies(session, current.org_id)
        return {
            "default_mode": getattr(settings, "cache_mode", "hybrid") or "hybrid",
            "modes": [
                {"key": "normal", "label": "Exact reuse", "summary": "Reuse repeated prompt and workspace blocks."},
                {"key": "semantic", "label": "Similar reuse", "summary": "Recognize near-duplicate context with Byte fingerprints."},
                {"key": "hybrid", "label": "Hybrid reuse", "summary": "Try exact reuse, then similar reuse, then provider cache signals."},
            ],
            "policies": [
                {
                    "slug": item.slug,
                    "label": item.label,
                    "enabled": item.enabled,
                    "cache_mode": getattr(item, "cache_mode", "hybrid") or "hybrid",
                    "chunk_tokens": item.chunk_tokens,
                    "semantic_threshold": getattr(item, "semantic_threshold", 0.62),
                    "semantic_max_candidates": getattr(item, "semantic_max_candidates", 12),
                    "status": item.status,
                }
                for item in policies
            ],
        }

    @app.patch("/api/v1/cache/policies/default")
    async def patch_default_cache_policy(payload: dict[str, Any], current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        mode = str(payload.get("cache_mode") or payload.get("mode") or "").strip()
        if mode not in {"normal", "semantic", "hybrid"}:
            raise HTTPException(status_code=400, detail="BYTE_CACHE_MODE_INVALID")
        await update_optimization_settings(session, current.org_id, {"cache_mode": mode})
        policy_rows = await list_kv_cache_policies(session, current.org_id)
        for policy in policy_rows:
            if policy.slug == "default":
                policy.cache_mode = mode
                policy.status = "ready" if policy.enabled else "paused"
        await session.commit()
        return await cache_policies(current, session)

    @app.get("/api/v1/costs/breakdown")
    async def costs_breakdown(current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        rows = await _org_rows(session, current.org_id)
        priced_rows = _financial_rows(rows)
        raw = sum(row.raw_cost_usd for row in priced_rows)
        byte = sum(row.byte_cost_usd for row in priced_rows)
        saved = sum(row.savings_usd for row in priced_rows)
        by_model: dict[str, dict[str, Any]] = {}
        for row in priced_rows:
            model = _safe_visible_ref(row.selected_alias or row.alias or "byte")
            item = by_model.setdefault(model, {"model": model, "raw_usd": 0.0, "byte_usd": 0.0, "saved_usd": 0.0})
            item["raw_usd"] += row.raw_cost_usd
            item["byte_usd"] += row.byte_cost_usd
            item["saved_usd"] += row.savings_usd
        return {
            "total_raw_usd": raw,
            "total_byte_usd": byte,
            "total_savings_usd": saved,
            "savings_pct": round((saved / raw) * 100, 2) if raw else 0,
            "breakdown": {
                "routing_savings_usd": sum(row.routing_savings_usd for row in priced_rows),
                "cache_savings_usd": sum(row.cache_savings_usd for row in priced_rows),
                "compression_savings_usd": sum(row.compression_savings_usd for row in priced_rows),
                "runtime_savings_usd": sum(row.runtime_savings_usd for row in priced_rows),
                "unattributed_savings_usd": sum(row.unattributed_savings_usd for row in priced_rows),
            },
            "by_model": list(by_model.values()),
            "daily_projection_usd": byte,
            "monthly_projection_usd": byte * 30,
            **_pricing_counts(rows),
        }

    @app.get("/api/v1/model-connections")
    async def get_model_connections(current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        connections = await list_model_connections(session, current.org_id)
        models = await list_provider_models(session, current.org_id)
        counts: dict[int, int] = {}
        for item in models:
            counts[item.connection_id] = counts.get(item.connection_id, 0) + 1
        return {"connections": [_connection_out(item, counts.get(item.id, 0)) for item in connections]}

    @app.get("/api/v1/mcp/servers")
    async def list_mcp_servers(current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        rows = (await session.execute(select(ByteMcpServer).where(ByteMcpServer.org_id == current.org_id).order_by(ByteMcpServer.id))).scalars().all()
        return {"servers": [{"id": row.id, "name": row.name, "url": row.url, "transport": row.transport, "enabled": row.enabled, "created_at": serialize_dt(row.created_at)} for row in rows]}

    @app.post("/api/v1/mcp/servers")
    async def add_mcp_server(payload: dict[str, Any], current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        name = str(payload.get("name") or "").strip()
        url = str(payload.get("url") or "").strip()
        if not name or not url:
            raise HTTPException(status_code=400, detail="BYTE_MCP_NAME_URL_REQUIRED")
        headers = payload.get("headers") if isinstance(payload.get("headers"), dict) else {}
        upsert = bool(payload.get("upsert"))
        existing = (await session.execute(select(ByteMcpServer).where(ByteMcpServer.org_id == current.org_id, ByteMcpServer.name == name[:80]))).scalar_one_or_none()
        if existing is not None:
            # Upsert-on-match: a duplicate name whose url + headers already match is an idempotent
            # re-register (e.g. the CLI re-runs `byte mcp add`), so return the existing server 200
            # instead of the hard 400. With upsert requested, a name collision with DIFFERENT
            # url/headers updates the server in place (the CLI's documented --upsert contract);
            # without it, the collision stays a 400.
            existing_headers: dict[str, Any] = {}
            if existing.headers_cipher:
                try:
                    existing_headers = json.loads(decrypt_text(existing.headers_cipher))
                except Exception:
                    existing_headers = {}
            if existing.url == url[:500] and existing_headers == headers:
                return {"id": existing.id, "name": existing.name, "url": existing.url, "transport": existing.transport, "enabled": existing.enabled, "reused": True}
            if upsert:
                existing.url = url[:500]
                existing.headers_cipher = encrypt_text(json.dumps(headers)) if headers else ""
                if payload.get("transport"):
                    existing.transport = str(payload.get("transport") or "http")[:20]
                await session.commit()
                await session.refresh(existing)
                return {"id": existing.id, "name": existing.name, "url": existing.url, "transport": existing.transport, "enabled": existing.enabled, "updated": True}
            raise HTTPException(status_code=400, detail="BYTE_MCP_SERVER_EXISTS")
        row = ByteMcpServer(
            org_id=current.org_id,
            name=name[:80],
            url=url[:500],
            transport=str(payload.get("transport") or "http")[:20],
            headers_cipher=encrypt_text(json.dumps(headers)) if headers else "",
            enabled=True,
        )
        session.add(row)
        await session.commit()
        await session.refresh(row)
        return {"id": row.id, "name": row.name, "url": row.url, "transport": row.transport, "enabled": row.enabled}

    @app.delete("/api/v1/mcp/servers/{server_id}")
    async def remove_mcp_server(server_id: int, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, str]:
        row = await session.get(ByteMcpServer, server_id)
        if row is None or row.org_id != current.org_id:
            raise HTTPException(status_code=404, detail="BYTE_MCP_SERVER_NOT_FOUND")
        await session.delete(row)
        await session.commit()
        return {"status": "ok", "id": str(server_id)}

    @app.post("/api/v1/mcp/servers/{server_id}/test")
    async def test_mcp_server(server_id: int, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        row = await session.get(ByteMcpServer, server_id)
        if row is None or row.org_id != current.org_id:
            raise HTTPException(status_code=404, detail="BYTE_MCP_SERVER_NOT_FOUND")
        headers: dict[str, Any] = {}
        if row.headers_cipher:
            try:
                headers = json.loads(decrypt_text(row.headers_cipher))
            except Exception:
                headers = {}
        try:
            tools = await McpClient().list_tools_openai(McpServer(name=row.name, url=row.url, headers=headers), use_cache=False)
        except McpError as exc:
            # Loud, structured failure: 502 for a server we could not reach at all, 400 for a
            # reachable server that failed the protocol — carrying the machine code AND the
            # transport/server reason instead of flattening everything to one bare 400 code.
            status = 502 if exc.code == "BYTE_MCP_UNREACHABLE" else 400
            raise HTTPException(status_code=status, detail={"code": exc.code, "detail": str(exc.detail)[:300]})
        except Exception as exc:
            raise HTTPException(status_code=400, detail={"code": "BYTE_MCP_TEST_FAILED", "detail": str(exc)[:300]})
        return {"status": "ok", "tools": len(tools), "tool_names": [t["function"]["name"] for t in tools][:50]}

    @app.get("/api/v1/model-gateway/models")
    async def provider_gateway_models(request: Request, _current: CurrentUser | None = Depends(require_user_or_dev)) -> dict[str, Any]:
        return await _byte_gateway_json("GET", "models", request)

    @app.post("/api/v1/model-gateway/chat/completions")
    async def provider_gateway_chat(payload: dict[str, Any], request: Request, _current: CurrentUser | None = Depends(require_user_or_dev)) -> dict[str, Any]:
        return await _byte_gateway_json("POST", "chat/completions", request, payload)

    async def _model_connection_response(
        session: AsyncSession, org_id: int, connection_id: int, fetch_result: dict[str, Any] | None
    ) -> dict[str, Any]:
        """Build the full create-connection response (connection summary + fetch_result + models) for
        a connection id. Shared by the fresh-create, upsert-reuse, and no-fetch paths so each returns
        an identical shape."""
        connections = await list_model_connections(session, org_id)
        connection = next(row for row in connections if row.id == connection_id)
        models = await list_provider_models(session, org_id)
        connection_models = [model for model in models if model.connection_id == connection_id]
        roles = await auto_pair_roles(session, org_id)
        pair_status = await auto_pair_status(session, org_id)
        connection_out = _connection_out(connection, len(connection_models))
        body: dict[str, Any] = {
            **connection_out,
            "connection": connection_out,
            "models": [_provider_model_out(model, roles.get(model.id, ""), bool(pair_status.get("ready"))) for model in connection_models],
        }
        if fetch_result is not None:
            body["fetch_result"] = fetch_result
        return body

    @app.post("/api/v1/model-connections", response_model=None)
    async def add_model_connection(
        payload: ModelConnectionCreate,
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> dict[str, Any]:
        settings = get_settings()
        idem_key = (idempotency_key or "").strip()
        # Fingerprint the body WITHOUT the raw api_key (the secret never enters the idempotency map);
        # secret identity is covered by the connection fingerprint below.
        fingerprint = idempotency_fingerprint(payload.model_dump(exclude={"api_key"})) if idem_key else ""
        if idem_key:
            outcome = idempotency_lookup("model_connections", current.org_id, idem_key, fingerprint)
            if outcome is not None:
                if outcome["status"] == "conflict":
                    raise HTTPException(status_code=409, detail="BYTE_IDEMPOTENCY_KEY_CONFLICT")
                return {**outcome["response"], "replayed": True}
        try:
            gateway = _resolve_gateway_profile(payload)
            secret_key = normalize_provider_secret(payload.api_key)
            secret_last4 = secret_key[-4:] if len(secret_key) >= 4 else "****"
            label = payload.label or f"{gateway.label} ****{secret_last4}"
            # Dedup-by-fingerprint on EVERY create: a re-post of the same (base_url, secret_last4,
            # adapter) reuses the existing connection instead of minting a second one with a random
            # "-<hex>" label suffix. Default (upsert=false) returns the existing connection tagged
            # replayed; upsert=true keeps the key-rotation/update reuse path. Only a genuinely new
            # fingerprint creates a row.
            existing = await find_connection_by_fingerprint(
                session,
                current.org_id,
                base_url=gateway.base_url,
                secret_last4=secret_last4,
                adapter_profile=gateway.adapter_profile,
            )
            if existing is not None:
                reuse_fetch = {"imported": 0, "updated": 0, "verified": 0, "pending": 0, "status": "ok", "last_error": None} if payload.auto_fetch else None
                response = await _model_connection_response(session, current.org_id, existing.id, reuse_fetch)
                if payload.upsert:
                    response["reused"] = True
                else:
                    response["replayed"] = True
                if idem_key:
                    idempotency_store("model_connections", current.org_id, idem_key, fingerprint, response, settings.idempotency_ttl_seconds)
                return response
            item = await create_model_connection(
                session,
                org_id=current.org_id,
                created_by=current.id,
                label=label,
                base_url=gateway.base_url,
                secret_key=secret_key,
                adapter_profile=gateway.adapter_profile,
                default_model_prefix=payload.default_model_prefix or "",
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if not payload.auto_fetch:
            response = _connection_out(item)
            if idem_key:
                idempotency_store("model_connections", current.org_id, idem_key, fingerprint, response, settings.idempotency_ttl_seconds)
            return response
        fetch_error = ""
        try:
            result = await fetch_connection_models(session, current.org_id, item.id)
        except ValueError as exc:
            fetch_error = str(exc)
            result = {"imported": 0, "updated": 0, "verified": 0, "pending": 0}
        except Exception:
            # Auto-fetch is best-effort: the connection is already saved, so a model
            # import failure must never 500 the request. Roll back the failed import
            # and warn; the user can retry with `byte providers test <id>`.
            await session.rollback()
            fetch_error = "BYTE_MODEL_FETCH_FAILED"
            result = {"imported": 0, "updated": 0, "verified": 0, "pending": 0}
        fetch_result = {
            **result,
            "status": "error" if fetch_error else "ok",
            "last_error": fetch_error or None,
        }
        response = await _model_connection_response(session, current.org_id, item.id, fetch_result)
        if idem_key:
            idempotency_store("model_connections", current.org_id, idem_key, fingerprint, response, settings.idempotency_ttl_seconds)
        return response

    @app.post("/api/v1/model-connections/{connection_id}/fetch-models")
    async def fetch_models(connection_id: int, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        try:
            result = await fetch_connection_models(session, current.org_id, connection_id)
        except LookupError:
            raise HTTPException(status_code=404, detail="BYTE_MODEL_CONNECTION_NOT_FOUND")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            await session.rollback()
            raise HTTPException(status_code=502, detail="BYTE_MODEL_FETCH_FAILED") from exc
        connections = await list_model_connections(session, current.org_id)
        connection = next(item for item in connections if item.id == connection_id)
        models = await list_provider_models(session, current.org_id)
        roles = await auto_pair_roles(session, current.org_id)
        pair_status = await auto_pair_status(session, current.org_id)
        return {
            **result,
            "connection": _connection_out(connection, sum(1 for item in models if item.connection_id == connection_id)),
            "models": [_provider_model_out(item, roles.get(item.id, ""), bool(pair_status.get("ready"))) for item in models if item.connection_id == connection_id],
        }

    @app.delete("/api/v1/model-connections/{connection_id}")
    async def remove_model_connection(connection_id: int, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        try:
            deleted = await delete_model_connection(session, current.org_id, connection_id)
        except LookupError:
            raise HTTPException(status_code=404, detail="BYTE_MODEL_CONNECTION_NOT_FOUND")
        return {"status": "ok", "id": connection_id, "deleted": deleted}

    @app.patch("/api/v1/model-connections/{connection_id}")
    async def rotate_model_connection(
        connection_id: int,
        payload: ProviderRotateIn,
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, Any]:
        try:
            item = await rotate_model_connection_secret(session, current.org_id, connection_id, payload.api_key)
        except LookupError:
            raise HTTPException(status_code=404, detail="BYTE_MODEL_CONNECTION_NOT_FOUND")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        models = await list_provider_models(session, current.org_id)
        return _connection_out(item, sum(1 for model in models if model.connection_id == connection_id))

    @app.get("/api/v1/models")
    async def get_models(
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
        enabled: bool | None = Query(default=None),
    ) -> dict[str, Any]:
        models = await list_provider_models(session, current.org_id, enabled=enabled)
        roles = await auto_pair_roles(session, current.org_id)
        pair_status = await auto_pair_status(session, current.org_id)
        return {"models": [_provider_model_out(item, roles.get(item.id, ""), bool(pair_status.get("ready"))) for item in models], "auto_pair": {"ready": bool(pair_status.get("ready")), "error_code": pair_status.get("error_code") or "", "model_count": pair_status.get("model_count") or 0}}

    @app.patch("/api/v1/models/{model_id}")
    async def patch_model(model_id: int, payload: ProviderModelPatch, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        try:
            item = await update_provider_model(
                session,
                current.org_id,
                model_id,
                enabled=payload.enabled,
                display_label=payload.display_label,
                compare_enabled=payload.compare_enabled,
                input_price_per_million=payload.input_price_per_million,
                output_price_per_million=payload.output_price_per_million,
            )
        except LookupError:
            raise HTTPException(status_code=404, detail="BYTE_MODEL_NOT_FOUND")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        roles = await auto_pair_roles(session, current.org_id)
        pair_status = await auto_pair_status(session, current.org_id)
        return _provider_model_out(item, roles.get(item.id, ""), bool(pair_status.get("ready")))

    @app.post("/api/v1/pricing/refresh")
    async def pricing_refresh(current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        if current.role not in {"owner", "admin"}:
            raise HTTPException(status_code=403, detail="BYTE_ADMIN_REQUIRED")
        return await refresh_pricing_status(session, current.org_id)

    @app.get("/api/v1/optimizations")
    async def get_optimizations(current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        return await _optimization_overview(session, current.org_id)

    @app.patch("/api/v1/optimizations")
    async def patch_optimizations(payload: dict[str, Any] = Body(default_factory=dict), current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        # The raw body goes straight to update_optimization_settings, which validates every key
        # and value against the canonical byte_utils maps (unknown key / wrong type -> 400). A
        # Pydantic field whitelist here would silently drop newer settings keys and turn their
        # admin/CLI toggles into no-ops, which is exactly the drift this replaces.
        try:
            await update_optimization_settings(session, current.org_id, payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return await _optimization_overview(session, current.org_id)

    @app.post("/api/v1/optimizations/setup")
    async def setup_optimization(payload: OptimizationSetupCreate, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        try:
            result = await _setup_optimization(session, current, payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        overview = await _optimization_overview(session, current.org_id)
        return {**result, "overview": overview}

    @app.post("/api/v1/optimizations/benchmark")
    async def run_optimization_benchmark(payload: OptimizationBenchmarkCreate, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        try:
            return await _run_optimization_benchmark(session, current.org_id, payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/v1/optimizations/benchmarks")
    async def get_optimization_benchmarks(current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        result = await session.execute(select(ByteOptimizationBenchmarkRun).where(ByteOptimizationBenchmarkRun.org_id == current.org_id).order_by(ByteOptimizationBenchmarkRun.id.desc()).limit(25))
        return {"benchmarks": [_benchmark_out(item) for item in result.scalars()]}

    @app.get("/api/v1/optimizations/profile")
    async def get_optimization_profile(current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session), limit: int = Query(default=200, ge=1, le=1000)) -> dict[str, Any]:
        return await _optimization_profile(session, current.org_id, limit=limit)

    @app.get("/api/v1/batch/jobs")
    async def list_batch_jobs(current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session), limit: int = Query(default=50, ge=1, le=200)) -> dict[str, Any]:
        result = await session.execute(
            select(ByteBatchJob)
            .where(ByteBatchJob.org_id == current.org_id)
            .order_by(ByteBatchJob.created_at.desc(), ByteBatchJob.id.desc())
            .limit(limit)
        )
        return {"jobs": [_batch_job_out(job) for job in result.scalars()]}

    @app.post("/api/v1/batch/jobs")
    async def create_batch_job(payload: BatchJobCreate, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        settings = await ensure_optimization_settings(session, current.org_id)
        if not bool(getattr(settings, "batch_offline_enabled", True)):
            raise HTTPException(status_code=400, detail="BYTE_BATCH_DISABLED")
        metadata = dict(payload.metadata or {})
        if payload.optimization_overrides is not None:
            metadata["_optimization_overrides"] = payload.optimization_overrides.model_dump(exclude_unset=True)
        job = ByteBatchJob(
            id=str(uuid4()),
            org_id=current.org_id,
            created_by=current.id,
            status="queued",
            model=payload.model,
            messages_json=json.dumps(_messages_from_dicts(payload.messages), sort_keys=True),
            metadata_json=json.dumps(metadata, sort_keys=True, default=str),
        )
        session.add(job)
        await session.commit()
        await session.refresh(job)
        if payload.auto_start:
            job = await _run_batch_job(session, job, current.org_id)
        return {"job": _batch_job_out(job)}

    @app.get("/api/v1/batch/jobs/{job_id}")
    async def get_batch_job(job_id: str, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        job = await session.get(ByteBatchJob, job_id)
        if job is None or job.org_id != current.org_id:
            raise HTTPException(status_code=404, detail="BYTE_BATCH_JOB_NOT_FOUND")
        return {"job": _batch_job_out(job)}

    @app.post("/api/v1/batch/jobs/{job_id}/run")
    async def run_batch_job(job_id: str, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        job = await session.get(ByteBatchJob, job_id)
        if job is None or job.org_id != current.org_id:
            raise HTTPException(status_code=404, detail="BYTE_BATCH_JOB_NOT_FOUND")
        try:
            job = await _run_batch_job(session, job, current.org_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {"job": _batch_job_out(job)}

    @app.post("/api/v1/batch/jobs/{job_id}/cancel")
    async def cancel_batch_job(job_id: str, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        job = await session.get(ByteBatchJob, job_id)
        if job is None or job.org_id != current.org_id:
            raise HTTPException(status_code=404, detail="BYTE_BATCH_JOB_NOT_FOUND")
        if job.status not in {"queued", "failed"}:
            raise HTTPException(status_code=400, detail="BYTE_BATCH_JOB_NOT_CANCELABLE")
        job.status = "cancelled"
        job.updated_at = datetime.now(UTC)
        await session.commit()
        await session.refresh(job)
        return {"job": _batch_job_out(job)}

    @app.post("/api/v1/batch/submit")
    async def submit_batch(current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        jobs = list((await session.execute(select(ByteBatchJob).where(ByteBatchJob.org_id == current.org_id, ByteBatchJob.status == "queued").order_by(ByteBatchJob.created_at.asc()).limit(50))).scalars())
        if not jobs:
            return {"submitted": 0, "batch_id": "", "provider": ""}
        alias, endpoint = await resolve_alias(session, jobs[0].model or "auto", org_id=current.org_id)
        ep_url, secret, profile, model_ref = decrypt_text(endpoint.endpoint_cipher), decrypt_text(endpoint.secret_cipher), endpoint.adapter_profile, decrypt_text(alias.model_cipher)
        payloads = [{"custom_id": j.id, "model_ref": model_ref, "adapter_profile": profile, "messages": json.loads(j.messages_json or "[]")} for j in jobs]
        submission = await submit_provider_batch(ep_url, secret, profile, payloads)
        if submission.status == "failed":
            raise HTTPException(status_code=502, detail=submission.error or "BYTE_BATCH_SUBMIT_FAILED")
        now = datetime.now(UTC)
        for job in jobs:
            job.status, job.updated_at = "running", now
            meta = _json_dict(job.metadata_json)
            meta.update({"provider_batch_id": submission.provider_batch_id, "batch_provider": submission.provider})
            job.metadata_json = json.dumps(meta, sort_keys=True, default=str)
        await session.commit()
        return {"submitted": len(jobs), "batch_id": submission.provider_batch_id, "provider": submission.provider}

    @app.post("/api/v1/batch/poll/{batch_id}")
    async def poll_batch(batch_id: str, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        sample = (await session.execute(select(ByteBatchJob).where(ByteBatchJob.org_id == current.org_id, ByteBatchJob.status == "running").limit(1))).scalar_one_or_none()
        if sample is None:
            raise HTTPException(status_code=404, detail="BYTE_BATCH_NOT_FOUND")
        alias, endpoint = await resolve_alias(session, sample.model or "auto", org_id=current.org_id)
        status, results = await poll_provider_batch(decrypt_text(endpoint.endpoint_cipher), decrypt_text(endpoint.secret_cipher), endpoint.adapter_profile, batch_id)
        if status in ("in_progress", "validating"):
            return {"status": status, "completed": 0}
        completed, now, provider = 0, datetime.now(UTC), _json_dict(sample.metadata_json).get("batch_provider", "")
        for r in results:
            job = await session.get(ByteBatchJob, r.custom_id)
            if job is None or job.org_id != current.org_id:
                continue
            job.result_content, job.error_code = r.content, r.error
            job.metrics_json = json.dumps({"usage": r.usage, "finish_reason": r.finish_reason, "batch_provider": provider, "provider_batch_id": batch_id}, sort_keys=True, default=str)
            job.status, job.completed_at, job.updated_at = "completed" if not r.error else "failed", now, now
            completed += 1
        await session.commit()
        return {"status": status, "completed": completed}

    @app.get("/api/v1/optimization/status")
    async def optimization_status(current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        overview = await _optimization_overview(session, current.org_id)
        return {
            "auto_pair": overview["auto_pair"],
            "settings": overview["settings"],
            "groups": overview.get("groups", []),
            "layers": [
                {
                    "name": card["title"],
                    "key": card["key"],
                    "enabled": card["enabled"],
                    "configured": card["status"] != "needs_setup",
                    "in_request_path": card["status"] in {"active", "ready", "measured", "no-opportunity"},
                    "savings_eligible": bool(card["measured"].get("cost_saved_usd") or card["measured"].get("tokens_saved") or card["measured"].get("latency_saved_ms")),
                    "last_used_at": card["last_used_at"],
                    "activation_condition": card.get("activation_condition"),
                    "last_evidence": card.get("last_evidence"),
                    "reason": card["reason"],
                    "status": card["status"],
                    "measured": card["measured"],
                }
                for card in overview["cards"]
            ],
        }

    @app.post("/api/v1/compare/chat")
    async def compare_chat(payload: CompareRequest, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> StreamingResponse:
        pair_id = str(uuid4())
        try:
            await _compare_alias(session, payload, current.org_id)
            compare_mode = await _compare_mode(session, payload, current.org_id)
            # Validate BOTH lanes' transcripts up front (a per-lane history without a
            # user turn is a 400, not a mid-stream surprise).
            _chat_request_for_compare(payload, byte_side=True)
            _chat_request_for_compare(payload, byte_side=False)
        except LookupError as exc:
            detail = str(exc) or "BYTE_ALIAS_NOT_CONFIGURED"
            status_code = 400 if detail == "BYTE_AUTO_PAIR_INCOMPLETE" else 404
            raise HTTPException(status_code=status_code, detail=detail)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        async def generate() -> AsyncIterator[bytes]:
            # C1 pair readiness gate: resolve the documents ONCE before either lane
            # launches. The lanes previously expanded independently at different
            # times (the byte lane could dispatch before extraction committed while
            # the direct lane ran after -- maximal divergence); a non-ready pair now
            # fails BOTH panels loudly instead of answering from different documents.
            if payload.attachment_ids:
                try:
                    async with SessionLocal() as ready_session:
                        await await_attachments_ready(ready_session, payload.attachment_ids, current.org_id)
                except AttachmentNotReady as exc:
                    error_code = exc.code
                    error_metrics = {
                        "latency_ms": 0,
                        "tokens_in": 0,
                        "tokens_out": 0,
                        "cost_usd": 0.0,
                        "status": "error",
                        "error_code": error_code,
                        "compare_pair_id": pair_id,
                    }
                    for panel in ("direct", "byte"):
                        yield f"data: {json.dumps({'panel': panel, 'error': error_code, 'done': False})}\n\n".encode()
                    for panel in ("direct", "byte"):
                        yield f"data: {json.dumps({'panel': panel, 'done': True, 'metrics': error_metrics})}\n\n".encode()
                    return
            queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
            completed: dict[str, dict[str, Any]] = {}

            async def run_lane(panel: str, coro: Awaitable[None]) -> None:
                await queue.put({"panel": panel, "started": True})
                try:
                    await coro
                except Exception:
                    error_code = "BYTE_COMPARE_STREAM_FAILED"
                    await queue.put({"panel": panel, "error": error_code})
                    await queue.put({
                        "panel": panel,
                        "complete": True,
                        "content": "",
                        "metrics": {
                            "latency_ms": 0,
                            "tokens_in": 0,
                            "tokens_out": 0,
                            "cost_usd": 0.0,
                            "status": "error",
                            "error_code": error_code,
                        },
                    })

            async with SessionLocal() as direct_session, SessionLocal() as byte_session:
                tasks = [asyncio.create_task(run_lane("byte", _byte_chat_stream_to_queue(byte_session, payload, pair_id, current.org_id, queue)))]
                direct_pending = compare_mode == "routed_auto"
                if not direct_pending:
                    tasks.append(asyncio.create_task(run_lane("direct", _direct_chat_stream_to_queue(direct_session, payload, pair_id, current.org_id, queue))))
                try:
                    while len(completed) < 2:
                        item = await queue.get()
                        panel = str(item.get("panel") or "")
                        if item.get("started"):
                            yield f"data: {json.dumps({'panel': panel, 'started': True, 'done': False})}\n\n".encode()
                            continue
                        if item.get("complete"):
                            completed[panel] = item
                            if direct_pending and panel == "byte":
                                direct_pending = False
                                routed_alias = str((completed["byte"].get("metrics") or {}).get("selected_alias") or "")
                                tasks.append(asyncio.create_task(run_lane("direct", _direct_chat_stream_to_queue(direct_session, payload, pair_id, current.org_id, queue, alias_override=routed_alias))))
                            continue
                        if item.get("error"):
                            yield f"data: {json.dumps({'panel': panel, 'error': item['error'], 'done': False})}\n\n".encode()
                            continue
                        if "delta" in item:
                            yield f"data: {json.dumps({'panel': panel, 'delta': item.get('delta') or '', 'done': False})}\n\n".encode()
                    direct_metrics = dict((completed.get("direct") or {}).get("metrics") or {})
                    byte_metrics = dict((completed.get("byte") or {}).get("metrics") or {})
                    # Transient per-lane EXECUTED transcripts: captured for the finalizer's
                    # per-lane evaluation below, then popped so the full message lists never
                    # ride the SSE payload to the client.
                    direct_executed = direct_metrics.pop("_executed_messages", None)
                    byte_executed = byte_metrics.pop("_executed_messages", None)
                    direct_metrics["compare_pair_id"] = pair_id
                    byte_metrics["compare_pair_id"] = pair_id
                    byte_savings = float(direct_metrics.get("cost_usd") or 0.0) - float(byte_metrics.get("cost_usd") or 0.0)
                    latency_saved = int(direct_metrics.get("latency_ms") or 0) - int(byte_metrics.get("latency_ms") or 0)
                    measured_token_delta = int(direct_metrics.get("tokens_in") or 0) + int(direct_metrics.get("tokens_out") or 0) - int(byte_metrics.get("tokens_in") or 0) - int(byte_metrics.get("tokens_out") or 0)
                    token_delta = max(measured_token_delta, int(byte_metrics.get("token_delta") or 0), int(byte_metrics.get("deep_context_tokens_saved") or 0))
                    direct_tokens_total = int(direct_metrics.get("tokens_in") or 0) + int(direct_metrics.get("tokens_out") or 0)
                    byte_tokens_total = int(byte_metrics.get("tokens_in") or 0) + int(byte_metrics.get("tokens_out") or 0)
                    compare_tokens_avoided = direct_tokens_total - byte_tokens_total
                    routing_active = compare_mode == "routed_auto" and str((byte_metrics.get("optimization_layers") or {}).get("routing") or "") == "active"
                    direct_alias = str(direct_metrics.get("selected_alias") or direct_metrics.get("direct_model_alias") or "")
                    byte_alias = str(byte_metrics.get("selected_alias") or byte_metrics.get("byte_model_alias") or "")
                    signed_latency_delta = int(byte_metrics.get("latency_ms") or 0) - int(direct_metrics.get("latency_ms") or 0)
                    signed_cost_delta = float(byte_metrics.get("cost_usd") or 0.0) - float(direct_metrics.get("cost_usd") or 0.0)
                    # Per native-provider attribution: the win is proven against THIS
                    # provider's native lane, derived from each lane's resolved adapter.
                    direct_provider = await _compare_lane_provider(byte_session, direct_alias, current.org_id)
                    byte_provider = await _compare_lane_provider(byte_session, byte_alias, current.org_id)
                    # Counterfactual accuracy: run Byte's REAL verifier+gate over BOTH
                    # lanes' answers, each judged against the messages its provider call
                    # ACTUALLY EXECUTED (attachment-expanded, per-lane history) — the old
                    # un-expanded shared request hid wrong-document answers from the
                    # verifier entirely. accuracy_lift is a measured comparison: it exists
                    # only when BOTH lanes produced verifiable claims; unverifiable prose
                    # must never outscore verified work by default.
                    direct_content = str((completed.get("direct") or {}).get("content") or "")
                    byte_content = str((completed.get("byte") or {}).get("content") or "")
                    direct_quality = _evaluate_answer_quality(
                        request=_evaluation_request(payload, byte_side=False, executed_messages=direct_executed),
                        content=direct_content,
                    )
                    byte_quality = _evaluate_answer_quality(
                        request=_evaluation_request(payload, byte_side=True, executed_messages=byte_executed),
                        content=byte_content,
                    )
                    direct_gate_state = normalize_quality_gate_state(str(direct_quality["state"]))
                    byte_gate_state = normalize_quality_gate_state(str(byte_quality["state"]))
                    direct_measured = bool(direct_quality.get("measured")) and bool(direct_content.strip())
                    byte_measured = bool(byte_quality.get("measured")) and bool(byte_content.strip())
                    # Comparison-axis states: an errored/empty or zero-claims lane is
                    # NOT MEASURED for the accuracy comparison (its own gate state stays
                    # visible as *_gate_state below).
                    direct_quality_state = direct_gate_state if direct_measured else "not_measured"
                    byte_quality_state = byte_gate_state if byte_measured else "not_measured"
                    accuracy_lift = (
                        float(bool(byte_quality["passed"])) - float(bool(direct_quality["passed"]))
                        if (direct_measured and byte_measured)
                        else None
                    )
                    content_equivalence = cross_lane_equivalence(byte_content, direct_content)
                    dominance_status = byte_dominance_status(
                        signed_cost_delta,
                        signed_latency_delta,
                        byte_gate_state,
                        token_delta,
                        direct_quality_state=direct_gate_state if direct_measured else None,
                    )
                    compare_failed = (
                        str(direct_metrics.get("status") or "") == "error"
                        or bool(direct_metrics.get("error_code"))
                        or str(byte_metrics.get("status") or "") == "error"
                        or bool(byte_metrics.get("error_code"))
                    )
                    if compare_failed:
                        # A failed lane never produced a real result -- never count it as
                        # savings, and a missing lane means no accuracy comparison happened
                        # (states read not_measured, never a verdict computed over "").
                        byte_savings = 0.0
                        signed_cost_delta = 0.0
                        signed_latency_delta = 0
                        latency_saved = 0
                        token_delta = 0
                        compare_tokens_avoided = 0
                        accuracy_lift = None
                        direct_quality_state = "not_measured"
                        byte_quality_state = "not_measured"
                        direct_gate_state = "not_measured"
                        byte_gate_state = "not_measured"
                        dominance_status = "failed"
                    divergence = _compare_divergence(
                        byte_attachments=list(byte_metrics.get("attachments_used") or []),
                        direct_attachments=list(direct_metrics.get("attachments_used") or []),
                        content_equivalence=content_equivalence,
                    )
                    tokens_in_gap = compare_tokens_avoided
                    divergence_blocked = bool(divergence["content_divergence_risk"]) and not compare_failed
                    if divergence_blocked:
                        # Content the byte lane never saw is LOSS, not savings: withhold every
                        # credit (the incident booked 9478ms "saved" by skipping the term sheet),
                        # cap the verdict, and keep the raw gap visible as information (the
                        # signed movement fields stay untouched for forensics). An accuracy
                        # lift measured across NON-EQUIVALENT content is not a lift — the
                        # incident's wrong-document answer "beating" the correct one stays out.
                        byte_savings = 0.0
                        compare_tokens_avoided = 0
                        token_delta = 0
                        latency_saved = 0
                        accuracy_lift = None
                        if dominance_status in {"dominant", "partial"}:
                            dominance_status = "neutral"
                    byte_metrics["raw_cost_usd"] = float(direct_metrics.get("cost_usd") or 0.0)
                    byte_metrics["byte_cost_usd"] = float(byte_metrics.get("cost_usd") or 0.0)
                    byte_metrics["savings_usd"] = byte_savings
                    _compression = float(byte_metrics.get("compression_savings_usd") or 0.0)
                    _cache = float(byte_metrics.get("cache_savings_usd") or 0.0)
                    _honest_single = _compression + _cache
                    if direct_alias == byte_alias:
                        byte_metrics["single_model_savings_usd"] = byte_savings
                        byte_metrics["multi_model_savings_usd"] = 0.0
                        byte_metrics["routing_savings_usd"] = 0.0
                    else:
                        byte_metrics["single_model_savings_usd"] = _honest_single
                        # SIGNED (Wave 1, Invariant #4): no max(0,...) clamp - single/multi is a DERIVED
                        # view of the signed total, so a negative multi residual is preserved honestly.
                        byte_metrics["multi_model_savings_usd"] = byte_savings - _honest_single
                    byte_metrics["same_model_savings_usd"] = byte_metrics["single_model_savings_usd"]
                    byte_metrics["savings_pct"] = (byte_savings / float(direct_metrics.get("cost_usd") or 0.0) * 100.0) if float(direct_metrics.get("cost_usd") or 0.0) else 0.0
                    byte_metrics["latency_saved_ms"] = latency_saved
                    byte_metrics["compare_mode"] = compare_mode
                    byte_metrics["routing_active"] = routing_active
                    byte_metrics["direct_model_alias"] = direct_alias
                    byte_metrics["byte_model_alias"] = byte_alias
                    byte_metrics["signed_cost_delta_usd"] = signed_cost_delta
                    byte_metrics["signed_latency_delta_ms"] = signed_latency_delta
                    byte_metrics["cost_movement_usd"] = signed_cost_delta
                    byte_metrics["latency_movement_ms"] = signed_latency_delta
                    byte_metrics["compare_tokens_avoided"] = compare_tokens_avoided
                    byte_metrics["budget_reduced_tokens"] = compare_tokens_avoided
                    byte_metrics["token_delta"] = token_delta
                    # The byte lane's OWN card keeps its real gate verdict; the comparison
                    # axes carry not_measured when a lane had nothing verifiable to judge.
                    byte_metrics["quality_guard_state"] = byte_gate_state
                    byte_metrics["quality_gate_state"] = byte_gate_state
                    byte_metrics["dominance_status"] = dominance_status
                    byte_metrics["accuracy_lift"] = accuracy_lift
                    byte_metrics["direct_quality_state"] = direct_quality_state
                    byte_metrics["byte_quality_state"] = byte_quality_state
                    byte_metrics["direct_gate_state"] = direct_gate_state
                    byte_metrics["byte_gate_state"] = byte_gate_state
                    byte_metrics["content_equivalence"] = content_equivalence
                    byte_metrics["content_divergence_risk"] = divergence_blocked
                    byte_metrics["content_reduced_tokens"] = int(divergence["content_reduced_tokens"])
                    byte_metrics["tokens_in_gap"] = tokens_in_gap
                    byte_metrics["direct_provider"] = direct_provider
                    byte_metrics["byte_provider"] = byte_provider
                    byte_metrics["triad_win"] = not compare_failed and (bool(byte_metrics.get("triad_win")) or dominance_status == "dominant")
                    byte_metrics["triad_state"] = "failed" if compare_failed else ("won" if byte_metrics["triad_win"] else str(byte_metrics.get("triad_state") or "no_opportunity"))
                    byte_metrics["actual_cost_delta_usd"] = signed_cost_delta
                    byte_metrics["actual_latency_delta_ms"] = signed_latency_delta
                    byte_metrics["actual_tokens_saved"] = token_delta
                    byte_metrics["cost_delta_usd"] = signed_cost_delta
                    byte_metrics["latency_delta_ms"] = signed_latency_delta
                    byte_metrics["dominant_savings_usd"] = (-signed_cost_delta) if dominance_status == "dominant" else 0.0
                    compare_summary = {
                        "compare_pair_id": pair_id,
                        "compare_mode": compare_mode,
                        "routing_active": routing_active,
                        "direct_model_alias": direct_alias,
                        "byte_model_alias": byte_alias,
                        "direct_request_id": direct_metrics.get("request_id"),
                        "byte_request_id": byte_metrics.get("request_id"),
                        "direct_latency_ms": int(direct_metrics.get("latency_ms") or 0),
                        "byte_latency_ms": int(byte_metrics.get("latency_ms") or 0),
                        "latency_saved_ms": latency_saved,
                        "latency_movement_ms": signed_latency_delta,
                        "direct_cost_usd": float(direct_metrics.get("cost_usd") or 0.0),
                        "byte_cost_usd": float(byte_metrics.get("cost_usd") or 0.0),
                        "savings_usd": byte_savings,
                        "cost_movement_usd": signed_cost_delta,
                        "signed_cost_delta_usd": signed_cost_delta,
                        "direct_tokens_total": direct_tokens_total,
                        "byte_tokens_total": byte_tokens_total,
                        "budget_reduced_tokens": compare_tokens_avoided,
                        "compare_tokens_avoided": compare_tokens_avoided,
                        "verifier_state": byte_gate_state,
                        "dominance_status": dominance_status,
                        "accuracy_lift": accuracy_lift,
                        # Unit-named twin (C4): the fraction in [-1, 1] or null when either
                        # lane had nothing verifiable to measure.
                        "accuracy_lift_fraction": accuracy_lift,
                        "direct_quality_state": direct_quality_state,
                        "byte_quality_state": byte_quality_state,
                        "direct_gate_state": direct_gate_state,
                        "byte_gate_state": byte_gate_state,
                        "content_equivalence": content_equivalence,
                        "content_divergence_risk": divergence_blocked,
                        "content_reduced_tokens": int(divergence["content_reduced_tokens"]),
                        "tokens_in_gap": tokens_in_gap,
                        "direct_provider": direct_provider,
                        "byte_provider": byte_provider,
                        "triad_state": byte_metrics.get("triad_state"),
                        "triad_mode": byte_metrics.get("triad_mode"),
                        "triad_win": bool(byte_metrics.get("triad_win")),
                        "triad_reason": byte_metrics.get("triad_reason") or "",
                        "accuracy_state": byte_metrics.get("accuracy_state") or byte_quality_state,
                        "cost_state": "lower" if signed_cost_delta < 0 else "same" if signed_cost_delta == 0 else "higher",
                        "latency_state": "lower" if signed_latency_delta < 0 else "same" if signed_latency_delta == 0 else "higher",
                        "reused_work": int(byte_metrics.get("claims_reused") or 0),
                        "regenerated_work": int(byte_metrics.get("claims_generated") or 0),
                        "reused_output_tokens": int(byte_metrics.get("reused_output_tokens") or 0),
                        "generated_output_tokens": int(byte_metrics.get("generated_output_tokens") or 0),
                        "single_model_savings_usd": float(byte_metrics.get("single_model_savings_usd") or 0.0),
                        "multi_model_savings_usd": float(byte_metrics.get("multi_model_savings_usd") or 0.0),
                        "compression_savings_usd": float(byte_metrics.get("compression_savings_usd") or 0.0),
                        "cache_savings_usd": float(byte_metrics.get("cache_savings_usd") or 0.0),
                        "routing_savings_usd": float(byte_metrics.get("routing_savings_usd") or 0.0),
                        "method_family": str(byte_metrics.get("method_family") or ""),
                        "opportunity_state": str(byte_metrics.get("opportunity_state") or ""),
                        "reasoning_budget_state": str(byte_metrics.get("reasoning_budget_state") or "standard"),
                        # Per-lane attachment proof (C1): which documents each lane actually
                        # delivered to its provider call -- id + content sha + token counts.
                        "direct_attachments_used": list(direct_metrics.get("attachments_used") or []),
                        "byte_attachments_used": list(byte_metrics.get("attachments_used") or []),
                    }
                    byte_metrics["compare_summary"] = compare_summary
                    pair_row_updates = _reconcile_compare_pair(
                        byte_metrics=byte_metrics,
                        compare_summary=compare_summary,
                        direct_cost_usd=float(direct_metrics.get("cost_usd") or 0.0),
                        direct_latency_ms=int(direct_metrics.get("latency_ms") or 0),
                        byte_savings=byte_savings,
                        latency_saved=latency_saved,
                        dominance_status=dominance_status,
                        byte_gate_state=byte_gate_state,
                        compare_failed=compare_failed,
                        divergence_blocked=divergence_blocked,
                    )
                    direct_metrics["compare_mode"] = compare_mode
                    direct_metrics["direct_model_alias"] = direct_alias
                    direct_metrics["byte_model_alias"] = byte_alias
                    direct_metrics["signed_cost_delta_usd"] = 0.0
                    direct_metrics["signed_latency_delta_ms"] = 0
                    direct_metrics["token_delta"] = 0
                    direct_metrics["dominance_status"] = "baseline"
                    direct_metrics["accuracy_lift"] = accuracy_lift
                    direct_metrics["direct_quality_state"] = direct_quality_state
                    direct_metrics["byte_quality_state"] = byte_quality_state
                    direct_metrics["direct_provider"] = direct_provider
                    direct_metrics["byte_provider"] = byte_provider
                    direct_metrics["compare_summary"] = compare_summary
                    byte_request_id = byte_metrics.get("request_id")
                    if byte_request_id:
                        record = await byte_session.get(ByteRequest, int(byte_request_id))
                        if record:
                            record.raw_cost_usd = byte_metrics["raw_cost_usd"]
                            record.byte_cost_usd = byte_metrics["byte_cost_usd"]
                            record.savings_usd = byte_savings
                            record.baseline_alias = direct_alias
                            if record.baseline_alias == record.byte_alias:
                                record.single_model_savings_usd = byte_savings
                                record.multi_model_savings_usd = 0.0
                                record.routing_savings_usd = 0.0
                            else:
                                _rc = float(record.compression_savings_usd or 0.0)
                                _rk = float(record.cache_savings_usd or 0.0)
                                record.single_model_savings_usd = _rc + _rk
                                # SIGNED (Wave 1, Invariant #4): no max(0,...) clamp. single/multi is a
                                # DERIVED view of the signed total, so a comparison where Byte's route
                                # cost more reports a negative multi residual honestly (never floored).
                                record.multi_model_savings_usd = byte_savings - record.single_model_savings_usd
                            record.latency_saved_ms = latency_saved
                            record.quality_guard_state = byte_quality_state
                            record.dominance_status = dominance_status
                            record.cost_delta_usd = signed_cost_delta
                            record.latency_delta_ms = signed_latency_delta
                            record.token_delta = token_delta
                            record.dominant_savings_usd = byte_metrics["dominant_savings_usd"]
                            record.triad_state = str(byte_metrics.get("triad_state") or record.triad_state)
                            record.triad_mode = str(byte_metrics.get("triad_mode") or record.triad_mode)
                            record.triad_win = bool(byte_metrics.get("triad_win"))
                            record.accuracy_state = str(byte_metrics.get("accuracy_state") or record.accuracy_state)
                            record.cost_state = str(compare_summary["cost_state"])
                            record.latency_state = str(compare_summary["latency_state"])
                            record.actual_cost_delta_usd = signed_cost_delta
                            record.actual_latency_delta_ms = signed_latency_delta
                            record.actual_tokens_saved = token_delta
                            record.cost_reduction_pct = float(pair_row_updates["cost_reduction_pct"])
                            record.latency_reduction_pct = float(pair_row_updates["latency_reduction_pct"])
                            record.opportunity_state = str(pair_row_updates["opportunity_state"])
                            record.savings_ledger_state = str(pair_row_updates["savings_ledger_state"])
                            record.triad_reason = str(pair_row_updates["triad_reason"] or record.triad_reason)
                            if pair_row_updates.get("triad_evidence") is not None:
                                record.triad_evidence_json = json.dumps(pair_row_updates["triad_evidence"], default=str)
                            # Phase 3 dueling update: a compare pair observes both lanes, so it is
                            # the cleanest preference label for the online router policy. Gated off
                            # by default. Scope mirrors the decision-time keys (intent from the
                            # byte-side request, risk from the persisted row, preset balanced for
                            # compare). The reward sign decides which arm is reinforced.
                            if get_settings().router_bandit_mode != "off" and not compare_failed:
                                from byte_router import bandit

                                from .services import _intent_class, _update_router_policy
                                _duel_intent = _intent_class(_chat_request_for_compare(payload, byte_side=True))
                                _duel_reward = bandit.reward(
                                    quality_state=byte_quality_state,
                                    quality_score=float(byte_metrics.get("quality_guard_score") or record.quality_guard_score or 0.5),
                                    cost_delta_usd=signed_cost_delta,
                                    latency_delta_ms=signed_latency_delta,
                                    ttft_ms=int(byte_metrics.get("ttft_ms") or 0),
                                    preset="balanced",
                                )
                                _duel_action = "route_strong" if bandit.to_action(_duel_reward) == 0 else "route_efficiency"
                                await _update_router_policy(
                                    byte_session,
                                    org_id=current.org_id,
                                    intent_class=_duel_intent,
                                    risk_state=record.semantic_risk_state or "eligible",
                                    preset="balanced",
                                    kind=record.router_kind or "byte_matrix",
                                    action=_duel_action,
                                    reward_value=_duel_reward,
                                    # A compare pair ran BOTH lanes, so this is the true dueling label.
                                    observed="paired",
                                )
                            await byte_session.commit()
                    yield f"data: {json.dumps({'panel': 'direct', 'done': True, 'metrics': direct_metrics})}\n\n".encode()
                    yield f"data: {json.dumps({'panel': 'byte', 'done': True, 'metrics': byte_metrics})}\n\n".encode()
                finally:
                    await asyncio.gather(*tasks, return_exceptions=True)

        return StreamingResponse(generate(), media_type="text/event-stream")

    @app.get("/api/v1/chat/sessions")
    async def list_chat_sessions(current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        result = await session.execute(select(ByteChatSession).where(ByteChatSession.user_id == current.id).order_by(ByteChatSession.updated_at.desc()))
        return {"sessions": [_chat_session_out(item) for item in result.scalars()]}

    @app.post("/api/v1/chat/sessions")
    async def create_chat_session(payload: ChatSessionCreate, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        item = ByteChatSession(id=str(uuid4()), org_id=current.org_id, user_id=current.id, title=payload.title, mode=payload.mode)
        session.add(item)
        await session.commit()
        await session.refresh(item)
        return _chat_session_out(item)

    @app.patch("/api/v1/chat/sessions/{session_id}")
    async def rename_chat_session(session_id: str, payload: ChatSessionRename, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        item = await session.get(ByteChatSession, session_id)
        if item is None or item.user_id != current.id:
            raise HTTPException(status_code=404, detail="BYTE_CHAT_SESSION_NOT_FOUND")
        item.title = payload.title
        item.updated_at = datetime.now(UTC)
        await session.commit()
        await session.refresh(item)
        return _chat_session_out(item)

    @app.delete("/api/v1/chat/sessions/{session_id}")
    async def delete_chat_session(session_id: str, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, str]:
        item = await session.get(ByteChatSession, session_id)
        if item is None or item.user_id != current.id:
            raise HTTPException(status_code=404, detail="BYTE_CHAT_SESSION_NOT_FOUND")
        await session.execute(delete(ByteChatMessage).where(ByteChatMessage.session_id == session_id))
        await session.delete(item)
        await session.commit()
        return {"status": "ok"}

    @app.delete("/api/v1/chat/sessions")
    async def clear_chat_sessions(current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        deleted = await _clear_chat_history_rows(session, current)
        await session.commit()
        return {"status": "ok", "deleted_sessions": deleted["chat_sessions"], "deleted_messages": deleted["chat_messages"]}

    @app.get("/api/v1/chat/sessions/{session_id}/messages")
    async def list_chat_messages(session_id: str, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        chat_session = await session.get(ByteChatSession, session_id)
        if chat_session is None or chat_session.user_id != current.id:
            raise HTTPException(status_code=404, detail="BYTE_CHAT_SESSION_NOT_FOUND")
        result = await session.execute(select(ByteChatMessage).where(ByteChatMessage.session_id == session_id).order_by(ByteChatMessage.created_at))
        return {"messages": [_chat_message_out(item) for item in result.scalars()]}

    @app.post("/api/v1/chat/sessions/{session_id}/send")
    async def send_chat_message(session_id: str, payload: ChatSend, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        chat_session = await session.get(ByteChatSession, session_id)
        if chat_session is None or chat_session.user_id != current.id:
            raise HTTPException(status_code=404, detail="BYTE_CHAT_SESSION_NOT_FOUND")
        user_msg = ByteChatMessage(
            id=str(uuid4()),
            session_id=session_id,
            role="user",
            content=payload.content,
            panel="byte",
            attachment_ids_json=json.dumps([str(item) for item in payload.attachment_ids if str(item)]),
        )
        session.add(user_msg)
        await session.commit()
        result = await session.execute(select(ByteChatMessage).where(ByteChatMessage.session_id == session_id).order_by(ByteChatMessage.created_at))
        rows = [item for item in result.scalars() if item.role in {"user", "assistant"}]
        history = [{"role": item.role, "content": item.content} for item in rows]
        request_attachment_ids = await _session_attachment_ids(session, rows, payload.attachment_ids)
        try:
            chat_request = _chat_request_for_send(payload, history, attachment_ids=request_attachment_ids)
            chat_request.metadata.update({"session_id": session_id, "user_id": current.id, "workspace_id": str(current.org_id)})
            content, metrics = await execute_chat(session, chat_request, "byte_chat", org_id=current.org_id)
        except LookupError as exc:
            detail = str(exc) or "BYTE_ALIAS_NOT_CONFIGURED"
            raise HTTPException(status_code=400 if detail == "BYTE_AUTO_PAIR_INCOMPLETE" else 404, detail=detail)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        assistant = ByteChatMessage(
            id=str(uuid4()),
            session_id=session_id,
            role="assistant",
            content=content,
            panel="byte",
            latency_ms=int(metrics.get("latency_ms") or 0),
            tokens_in=int(metrics.get("tokens_in") or 0),
            tokens_out=int(metrics.get("tokens_out") or 0),
            cost_usd=float(metrics.get("cost_usd") or 0),
            cache_hit=str(metrics.get("cache_layer") or "") == "hit",
            model_used=_assistant_model_used(metrics, payload.model),
            request_id=int(metrics.get("request_id") or 0),
            byte_metrics_json=_metrics_json(metrics),
        )
        chat_session.updated_at = datetime.now(UTC)
        session.add(assistant)
        await session.commit()
        await session.refresh(assistant)
        return {"message": _chat_message_out(assistant), "metrics": metrics}

    @app.post("/api/v1/chat/sessions/{session_id}/stream")
    async def stream_chat_message(session_id: str, payload: ChatSend, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> StreamingResponse:
        chat_session = await session.get(ByteChatSession, session_id)
        if chat_session is None or chat_session.user_id != current.id:
            raise HTTPException(status_code=404, detail="BYTE_CHAT_SESSION_NOT_FOUND")
        user_msg = ByteChatMessage(
            id=str(uuid4()),
            session_id=session_id,
            role="user",
            content=payload.content,
            panel="byte",
            attachment_ids_json=json.dumps([str(item) for item in payload.attachment_ids if str(item)]),
        )
        session.add(user_msg)
        await session.commit()
        result = await session.execute(select(ByteChatMessage).where(ByteChatMessage.session_id == session_id).order_by(ByteChatMessage.created_at))
        rows = [item for item in result.scalars() if item.role in {"user", "assistant"}]
        history = [{"role": item.role, "content": item.content} for item in rows]
        request_attachment_ids = await _session_attachment_ids(session, rows, payload.attachment_ids)
        try:
            chat_request = _chat_request_for_send(payload, history, attachment_ids=request_attachment_ids)
            chat_request.metadata.update({"session_id": session_id, "user_id": current.id, "workspace_id": str(current.org_id)})
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        async def generate() -> AsyncIterator[bytes]:
            content = ""
            final_metrics: dict[str, Any] = {}
            async for event in execute_chat_stream_events(session, chat_request, "byte_chat", org_id=current.org_id):
                if event.get("delta"):
                    content += str(event["delta"])
                    yield f"data: {json.dumps({'delta': event['delta'], 'done': False})}\n\n".encode()
                elif event.get("error"):
                    yield f"data: {json.dumps({'error': event['error'], 'done': False})}\n\n".encode()
                elif event.get("done"):
                    final_metrics = dict(event.get("metrics") or {})
                    assistant = ByteChatMessage(
                        id=str(uuid4()),
                        session_id=session_id,
                        role="assistant",
                        content=content or str(event.get("content") or ""),
                        panel="byte",
                        latency_ms=int(final_metrics.get("latency_ms") or 0),
                        tokens_in=int(final_metrics.get("tokens_in") or 0),
                        tokens_out=int(final_metrics.get("tokens_out") or 0),
                        cost_usd=float(final_metrics.get("cost_usd") or 0),
                        cache_hit=str(final_metrics.get("cache_layer") or "") == "hit",
                        model_used=_assistant_model_used(final_metrics, payload.model),
                        request_id=int(final_metrics.get("request_id") or 0),
                        byte_metrics_json=_metrics_json(final_metrics),
                    )
                    chat_session.updated_at = datetime.now(UTC)
                    session.add(assistant)
                    await session.commit()
                    yield f"data: {json.dumps({'done': True, 'metrics': final_metrics, 'message': _chat_message_out(assistant)})}\n\n".encode()

        return StreamingResponse(generate(), media_type="text/event-stream")

    @app.post("/api/v1/code/execute")
    async def code_execute(payload: CodeExecuteRequest, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        opt_settings = await ensure_optimization_settings(session, current.org_id)
        if not opt_settings.managed_sandbox_enabled:
            raise HTTPException(status_code=403, detail="BYTE_SANDBOX_DISABLED")
        sandbox_payload = SandboxExecuteCreate(profile_slug=get_settings().sandbox_default_profile, **payload.model_dump())
        try:
            result = await execute_sandbox(session, sandbox_payload, org_id=current.org_id)
        except ByteSandboxTimeout:
            raise HTTPException(status_code=504, detail="BYTE_SANDBOX_TIMEOUT")
        except ByteSandboxRemoteError:
            raise HTTPException(status_code=502, detail="BYTE_SANDBOX_REMOTE_REJECTED")
        except ByteSandboxUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc).split(":", 1)[0] or "BYTE_SANDBOX_UNAVAILABLE")
        run = result.get("run") or {}
        compile_stage = result.get("compile") or {}
        return {
            "stdout": run.get("stdout") or "",
            "stderr": (compile_stage.get("stderr") or "") + (run.get("stderr") or ""),
            "exit_code": run.get("code") or 0,
            "execution_time_ms": result.get("byte", {}).get("latency_ms", 0),
            "byte": result.get("byte", {}),
        }

    @app.post("/api/v1/code/assist/stream")
    async def code_assist_stream(payload: CodeAssistRequest, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> StreamingResponse:
        session_id = payload.session_id
        if session_id:
            chat_session = await session.get(ByteChatSession, session_id)
            if chat_session is None or chat_session.user_id != current.id:
                raise HTTPException(status_code=404, detail="BYTE_CHAT_SESSION_NOT_FOUND")
        else:
            chat_session = ByteChatSession(id=str(uuid4()), org_id=current.org_id, user_id=current.id, title="Code assist", mode="code")
            session.add(chat_session)
            await session.commit()
            session_id = chat_session.id
        try:
            active_path = _validate_code_path(payload.active_path)
            clean_files = _validate_code_files(payload.files or ({active_path: payload.content} if payload.content else {}))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        try:
            selected_paths = [_validate_code_path(path) for path in (payload.selected_paths or []) if path in clean_files]
            if active_path not in clean_files:
                clean_files[active_path] = payload.content
            if not selected_paths:
                selected_paths = [active_path]
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        selected_blob = "\n\n".join(
            f"File: {path}\n```{path.rsplit('.', 1)[-1] if '.' in path else 'text'}\n{clean_files[path]}\n```"
            for path in selected_paths[:8]
        )
        run_context = ""
        if payload.stdin or payload.args:
            run_context = f"\nRun input:\nstdin:\n{payload.stdin}\nargs: {json.dumps(payload.args)}\n"
        prompt = (
            f"{_assist_action_instruction(payload.action)}\n\n"
            f"Active file: {active_path}\nSelected files: {', '.join(selected_paths)}\n\n"
            f"{selected_blob}{run_context}\n\nTask: {payload.task}"
        )
        user_msg = ByteChatMessage(id=str(uuid4()), session_id=session_id, role="user", content=prompt, panel="byte")
        session.add(user_msg)
        await session.commit()
        result = await session.execute(select(ByteChatMessage).where(ByteChatMessage.session_id == session_id).order_by(ByteChatMessage.created_at))
        history = [{"role": item.role, "content": item.content} for item in result.scalars() if item.role in {"user", "assistant"}]

        async def generate() -> AsyncIterator[bytes]:
            content = ""
            final_metrics: dict[str, Any] = {}
            async for event in execute_chat_stream_events(
                session,
                ChatRequest(
                    model=payload.model,
                    messages=history,
                    metadata={
                        "context_kind": "code",
                        "task": payload.task,
                        "active_path": active_path,
                        "active_content": clean_files.get(active_path, ""),
                        "files": clean_files,
                        "selected_paths": selected_paths,
                        "stdin": payload.stdin,
                        "args": payload.args,
                        "assist_action": payload.action or "ask",
                        "session_id": session_id,
                        "user_id": current.id,
                        "workspace_id": str(current.org_id),
                    },
                    optimization_overrides=payload.optimization_overrides,
                ),
                "byte_code",
                org_id=current.org_id,
            ):
                if event.get("delta"):
                    content += str(event["delta"])
                    yield f"data: {json.dumps({'delta': event['delta'], 'done': False, 'session_id': session_id})}\n\n".encode()
                elif event.get("error"):
                    yield f"data: {json.dumps({'error': event['error'], 'done': False, 'session_id': session_id})}\n\n".encode()
                elif event.get("done"):
                    final_metrics = dict(event.get("metrics") or {})
                    patch_meta = _assist_patch_metadata(content or str(event.get("content") or ""), active_path)
                    final_metrics = {**final_metrics, **patch_meta, "selected_paths": selected_paths, "assist_action": payload.action or "ask"}
                    assistant = ByteChatMessage(
                        id=str(uuid4()),
                        session_id=session_id or chat_session.id,
                        role="assistant",
                        content=content or str(event.get("content") or ""),
                        panel="byte",
                        latency_ms=int(final_metrics.get("latency_ms") or 0),
                        tokens_in=int(final_metrics.get("tokens_in") or 0),
                        tokens_out=int(final_metrics.get("tokens_out") or 0),
                        cost_usd=float(final_metrics.get("cost_usd") or 0),
                        cache_hit=str(final_metrics.get("cache_layer") or "") == "hit",
                        model_used=_assistant_model_used(final_metrics, payload.model),
                        request_id=int(final_metrics.get("request_id") or 0),
                        byte_metrics_json=_metrics_json(final_metrics),
                    )
                    chat_session.updated_at = datetime.now(UTC)
                    session.add(assistant)
                    await session.commit()
                    yield f"data: {json.dumps({'done': True, 'metrics': final_metrics, 'session_id': session_id, 'message': _chat_message_out(assistant), 'patch': patch_meta})}\n\n".encode()

        return StreamingResponse(generate(), media_type="text/event-stream")

    @app.get("/api/v1/code/projects")
    async def list_code_projects(current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        result = await session.execute(select(ByteCodeProject).where(ByteCodeProject.user_id == current.id).order_by(ByteCodeProject.updated_at.desc()))
        return {"projects": [_code_project_out(item) for item in result.scalars()]}

    @app.post("/api/v1/code/projects")
    async def create_code_project(payload: CodeProjectCreate, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        try:
            files = _validate_code_files(payload.files or {"main.ts": ""})
            active_path = _validate_code_path(payload.active_path or next(iter(files)))
            if active_path not in files:
                active_path = next(iter(files))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        item = ByteCodeProject(id=str(uuid4()), org_id=current.org_id, user_id=current.id, name=payload.name, language=payload.language, active_path=active_path, files_json=json.dumps(files, sort_keys=True))
        session.add(item)
        await session.commit()
        await session.refresh(item)
        return _code_project_out(item)

    @app.get("/api/v1/code/projects/{project_id}")
    async def get_code_project(project_id: str, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        item = await session.get(ByteCodeProject, project_id)
        if item is None or item.user_id != current.id:
            raise HTTPException(status_code=404, detail="BYTE_CODE_PROJECT_NOT_FOUND")
        return _code_project_out(item)

    @app.patch("/api/v1/code/projects/{project_id}")
    async def update_code_project(project_id: str, payload: CodeProjectUpdate, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        item = await session.get(ByteCodeProject, project_id)
        if item is None or item.user_id != current.id:
            raise HTTPException(status_code=404, detail="BYTE_CODE_PROJECT_NOT_FOUND")
        if payload.name is not None:
            item.name = payload.name
        if payload.language is not None:
            item.language = payload.language
        try:
            files = _validate_code_files(json.loads(item.files_json or "{}"))
            if payload.files is not None:
                files = _validate_code_files(payload.files)
            files, action_active_path = _apply_code_file_action(files, payload.file_action)
            active_path = _validate_code_path(action_active_path or payload.active_path or item.active_path or next(iter(files), "main.ts"))
            if active_path not in files:
                raise ValueError("BYTE_CODE_FILE_NOT_FOUND")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        item.active_path = active_path
        item.files_json = json.dumps(files, sort_keys=True)
        item.updated_at = datetime.now(UTC)
        await session.commit()
        await session.refresh(item)
        return _code_project_out(item)

    @app.delete("/api/v1/code/projects/{project_id}")
    async def delete_code_project(project_id: str, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, str]:
        item = await session.get(ByteCodeProject, project_id)
        if item is None or item.user_id != current.id:
            raise HTTPException(status_code=404, detail="BYTE_CODE_PROJECT_NOT_FOUND")
        await session.delete(item)
        await session.commit()
        return {"status": "ok"}

    @app.websocket("/api/v1/ws/live")
    async def websocket_live(socket: WebSocket) -> None:
        subprotocols = list(socket.scope.get("subprotocols") or [])
        token: str | None = None
        accept_subprotocol: str | None = None
        if len(subprotocols) >= 2 and subprotocols[0] == "byte-bearer":
            token = subprotocols[1]
            accept_subprotocol = "byte-bearer"
        await socket.accept(subprotocol=accept_subprotocol)
        alive = True

        async def read_loop() -> None:
            nonlocal alive
            try:
                while alive:
                    message = await socket.receive_text()
                    try:
                        payload = json.loads(message)
                    except json.JSONDecodeError:
                        continue
                    if payload.get("event") == "pong":
                        continue
            except WebSocketDisconnect:
                alive = False

        async def write_loop() -> None:
            nonlocal alive
            while alive:
                async with SessionLocal() as session:
                    current = await current_user_from_authorization(f"Bearer {token}" if token else None, session)
                    if current:
                        rows = await _org_rows(session, current.org_id)
                    else:
                        rows = []
                    total = len(rows)
                    active = sum(1 for row in rows if row.status == "pending")
                    await socket.send_json({
                        "event": "live_stats",
                        "data": {
                            "rps": 0,
                            "cache_hit_rate": round((sum(1 for row in rows if row.cache_layer == "hit") / total) * 100, 2) if total else 0,
                            "avg_latency_ms": int(sum(row.latency_ms for row in rows) / total) if total else 0,
                            "tokens_per_second": 0,
                            "active_requests": active,
                        },
                    })
                await socket.send_json({"event": "ping"})
                await asyncio.sleep(5)

        reader = asyncio.create_task(read_loop())
        writer = asyncio.create_task(write_loop())
        done, pending = await asyncio.wait({reader, writer}, return_when=asyncio.FIRST_COMPLETED)
        alive = False
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        for task in done:
            _ = task.exception() if not task.cancelled() else None

    @app.get("/api/v1/internal/summary")
    async def internal_summary(current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        # Signed-in callers only, scoped to their own org: this aggregates request counts,
        # revenue, and module figures, so it must never serve anonymous or cross-org reads.
        return await metrics_summary(session, org_id=current.org_id)
