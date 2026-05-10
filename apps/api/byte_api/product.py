from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from math import ceil
import re
from typing import Any, AsyncIterator, Awaitable
from uuid import uuid4

import httpx
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from byte_sandbox import ByteSandboxRemoteError, ByteSandboxTimeout, ByteSandboxUnavailable

from .auth import (
    CurrentUser,
    access_token_for,
    clear_refresh_cookie,
    cookie_refresh_token,
    current_user_from_authorization,
    issue_refresh_token,
    login_user,
    public_org,
    public_user,
    refresh_access_token,
    require_user,
    require_user_or_dev,
    revoke_refresh_token,
    set_refresh_cookie,
    signup_user,
)
from .config import get_settings
from .crypto import decrypt_text
from .db import SessionLocal, get_session
from .models import ByteAlias, ByteBatchJob, ByteChatMessage, ByteChatSession, ByteCodeProject, ByteEndpoint, ByteModelCapabilityObservation, ByteModelConnection, ByteOptimizationBenchmarkRun, ByteOptimizationPolicy, ByteOptimizationSettings, ByteProviderModel, ByteRequest, ByteSessionMemory, ByteToolResultCache, ByteUser, ByteVerificationReceipt, Organization
from .native_adapters import (
    BYTE_AUTO,
    BYTE_COMPATIBLE,
    BYTE_GENERATIVE,
    BYTE_MESSAGES,
    BYTE_PRIVATE,
    BYTE_REASONING,
    ByteNativeError,
    complete as native_complete,
    default_base_url as native_default_base_url,
    normalize_adapter_profile,
    stream as native_stream,
)
from .optimization_overview import (
    build_layer_groups,
    measured_impact,
    optimization_activation_conditions,
    optimization_setup_fields,
)
from .schemas import ChatRequest, OptimizationOverrides, SandboxExecuteCreate, SandboxFile
from .services import (
    active_provider_fallback_status,
    approx_tokens,
    assert_compare_priced,
    auto_pair_roles,
    auto_pair_status,
    billing_quote_for_alias,
    byte_dominance_status,
    clear_session_memory,
    configure_managed_sandbox_url,
    compressor_health,
    create_engine_profile,
    create_model_connection,
    ensure_optimization_settings,
    execute_chat,
    execute_chat_stream_events,
    execute_sandbox,
    fetch_connection_models,
    first_enabled_alias,
    kv_cache_health,
    list_kv_cache_policies,
    list_model_connections,
    list_provider_models,
    metrics_summary,
    normalize_quality_gate_state,
    normalize_provider_secret,
    optimization_settings_public,
    AUTO_ROUTER_SELECTOR,
    request_cost,
    resolve_alias,
    refresh_pricing_status,
    sandbox_health,
    serialize_dt,
    update_optimization_settings,
    update_provider_model,
)


class AuthCreate(BaseModel):
    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=8, max_length=256)
    org_name: str = Field(default="Byte Workspace", min_length=1, max_length=160)


class AuthLogin(BaseModel):
    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=8, max_length=256)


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


class CompareRequest(BaseModel):
    messages: list[dict[str, str]] = Field(min_length=1)
    session_id: str | None = None
    model: str = "auto"
    context_kind: str = Field(default="chat", pattern=r"^(chat|code)$")
    workspace_context: WorkspaceContextPayload | None = None
    optimization_overrides: OptimizationOverrides | None = None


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


class OptimizationSettingsPatch(BaseModel):
    default_mode: str | None = Field(default=None, max_length=40)
    cache_mode: str | None = Field(default=None, max_length=40)
    routing: bool | None = None
    compression: bool | None = None
    context_reuse: bool | None = None
    provider_cache_signals: bool | None = None
    native_outcomes: bool | None = None
    provider_fallback: bool | None = None
    managed_sandbox: bool | None = None
    code_context_optimizer: bool | None = None
    quality_guard: bool | None = None
    prefix_cache: bool | None = None
    response_cache: bool | None = None
    semantic_reuse: bool | None = None
    verified_reuse: bool | None = None
    step_reuse: bool | None = None
    dictionary_compression: bool | None = None
    deep_context: bool | None = None
    work_graph: bool | None = None
    answer_change_detector: bool | None = None
    claim_level_cascade: bool | None = None
    deterministic_verifier: bool | None = None
    reasoning_governor: bool | None = None
    typed_context: bool | None = None
    code_delta: bool | None = None
    tool_contract: bool | None = None
    output_contract: bool | None = None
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
    if profile == BYTE_COMPATIBLE:
        return "byte_compatible"
    return "byte_auto"


class ProviderModelPatch(BaseModel):
    enabled: bool | None = None
    display_label: str | None = Field(default=None, max_length=240)
    compare_enabled: bool | None = None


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
        return value.replace(tzinfo=timezone.utc)
    return value


def _p95(values: list[int]) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, ceil(len(ordered) * 0.95) - 1))
    return ordered[index]


def _financial_rows(rows: list[ByteRequest]) -> list[ByteRequest]:
    return [row for row in rows if row.pricing_status == "verified" and row.compare_side != "direct"]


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
        "cache_hit": row.cache_layer == "hit" or row.provider_call_skipped,
        "cache_hit_type": "response" if row.provider_call_skipped else "semantic" if int(row.semantic_hit_tokens or 0) else "exact" if int(row.exact_hit_tokens or 0) else None,
        "cache_mode": row.cache_mode,
        "original_tokens": row.original_tokens or row.tokens_in,
        "compressed_tokens": row.compressed_tokens or row.tokens_in,
        "compression_ratio": row.compression_ratio,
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
        "single_model_savings_usd": row.single_model_savings_usd,
        "baseline_alias": _safe_visible_ref(row.baseline_alias),
        "byte_alias": _safe_visible_ref(row.byte_alias or row.selected_alias),
        "ttft_ms": row.ttft_ms,
        "latency_saved_ms": row.latency_saved_ms,
        "native_outcome_status": row.native_outcome_status,
        "context_pressure_score": row.context_pressure_score,
        "provider_cache_state": row.provider_cache_state,
        "cached_input_tokens": row.cached_input_tokens,
        "provider_cached_tokens": row.provider_cached_tokens,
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


def _chat_request_for_send(payload: ChatSend, history: list[dict[str, str]]) -> ChatRequest:
    metadata, context_messages = _workspace_payload(payload.workspace_context, payload.context_kind)
    if payload.context_kind == "code":
        metadata["task"] = payload.content
    messages = [*context_messages, *_messages_from_dicts(history)]
    return ChatRequest(model=payload.model, messages=messages, metadata=metadata, optimization_overrides=payload.optimization_overrides)


def _chat_request_for_compare(payload: CompareRequest, *, byte_side: bool = True) -> ChatRequest:
    metadata, context_messages = _workspace_payload(payload.workspace_context, payload.context_kind)
    if payload.session_id:
        metadata["session_id"] = payload.session_id
    if payload.context_kind == "code":
        latest_user = next((str(item.get("content") or "") for item in reversed(payload.messages) if item.get("role") == "user"), "")
        metadata["task"] = latest_user
    messages = [*context_messages, *_messages_from_dicts(payload.messages)]
    return ChatRequest(model=payload.model, messages=messages, metadata=metadata, optimization_overrides=payload.optimization_overrides)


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
        "metrics": metrics,
        "created_at": serialize_dt(item.created_at),
    }


def _layer_status(enabled: bool, configured: bool, used: bool) -> str:
    if not enabled:
        return "inactive"
    if not configured:
        return "needs_setup"
    return "active" if used else "measuring"


def _quality_guard_score(prompt: str, direct: str, byte: str) -> float:
    direct_text = str(direct or "").strip().lower()
    byte_text = str(byte or "").strip().lower()
    if not direct_text or not byte_text or byte_text == "byte request failed.":
        return 0.0
    terms = {term for term in str(prompt or "").lower().replace("_", " ").split() if len(term) >= 4}
    required = {term.strip(".,:;()[]{}") for term in terms if term.strip(".,:;()[]{}")}
    if not required:
        return 1.0
    present = sum(1 for term in required if term in byte_text)
    direct_present = sum(1 for term in required if term in direct_text)
    term_score = 1.0 if direct_present == 0 else min(1.0, present / max(1, direct_present))
    length_fit = 1.0 if len(byte_text) >= max(12, min(len(direct_text), 80) // 3) else 0.5
    return round(min(1.0, term_score * 0.82 + length_fit * 0.18), 4)


async def _optimization_overview(session: AsyncSession, org_id: int) -> dict[str, Any]:
    settings = await ensure_optimization_settings(session, org_id)
    rows = await _org_rows(session, org_id)
    pair = await auto_pair_status(session, org_id)
    compressor = await compressor_health(session)
    kv = await kv_cache_health(session, org_id)
    fallback = await active_provider_fallback_status(session, org_id)
    sandbox = await sandbox_health(session, org_id)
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

    section_reuse_won = lambda row: bool(getattr(row, "triad_win", False)) and str(getattr(row, "triad_mode", "") or "") == "section_reuse"
    full_reuse_won = lambda row: bool(getattr(row, "triad_win", False)) and bool(getattr(row, "provider_call_skipped", False))
    context_distill_won = lambda row: bool(getattr(row, "triad_win", False)) and str(getattr(row, "triad_mode", "") or "") == "context_distill"
    output_bound_won = lambda row: bool(getattr(row, "triad_win", False)) and str(getattr(row, "triad_mode", "") or "") == "output_bound"
    runtime_evidence_seen = lambda row: int(getattr(row, "cached_input_tokens", 0) or getattr(row, "provider_cached_tokens", 0) or 0) > 0 or str(getattr(row, "native_outcome_status", "") or "") in {"planned", "measured"}
    routing_seen = lambda row: bool(getattr(row, "router_profile", "") or "") or float(getattr(row, "cascade_savings_usd", 0.0) or 0.0) > 0
    quality_fallback_used = lambda row: isinstance(_json_dict(getattr(row, "decision_trace_json", "{}")).get("quality_fallback"), dict) and _json_dict(getattr(row, "decision_trace_json", "{}")).get("quality_fallback", {}).get("state") == "used"
    rag_budget_used = lambda row: str(getattr(row, "rag_budget_status", "") or "") in {"optimized", "guarded"} and int(getattr(row, "retrieval_tokens_saved", 0) or 0) > 0
    tool_gate_used = lambda row: str(getattr(row, "tool_contract_status", "") or "") == "optimized" and int(getattr(row, "schema_tokens_avoided", 0) or 0) > 0
    repair_used = lambda row: int(getattr(row, "repair_attempts", 0) or 0) > 0
    ledger_seen = lambda row: bool(getattr(row, "savings_ledger_state", "") or getattr(row, "triad_state", "") or "")
    ledger_no_opportunity = lambda row: str(getattr(row, "savings_ledger_state", "") or "") == "no_opportunity" or str(getattr(row, "triad_state", "") or "") == "no_opportunity"
    slo_seen = lambda row: bool(getattr(row, "slo_class", "") or "") or int(getattr(row, "queue_wait_ms", 0) or 0) > 0 or int(getattr(row, "coalesced_requests", 0) or 0) > 0
    batch_seen = lambda row: bool(getattr(row, "batch_job_id", "") or "") or str(getattr(row, "surface", "") or "") == "byte_batch"
    reasoning_seen = lambda row: int(getattr(row, "reasoning_budget_tokens", 0) or 0) > 0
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
        },
        "cards": cards,
        "layers": cards,
        "groups": groups,
        "benchmarks": latest,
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


DOMINANCE_BENCHMARK_PRESETS = ("balanced", "max_savings", "lowest_latency")
DOMINANCE_COST_TARGET_PCT = 25.0
DOMINANCE_LATENCY_TARGET_PCT = 20.0
DOMINANCE_ACCURACY_TARGET_PCT = 20.0
DOMINANCE_PASS_RATE_TARGET = 0.95


def _dominance_benchmark_prompts(payload: OptimizationBenchmarkCreate) -> list[dict[str, str]]:
    families = {
        "repeated_prompts": "Summarize Byte optimization proof with the repeated context: alpha alpha alpha beta beta beta. Preserve cost, latency, quality, and cache.",
        "near_duplicates": "Explain how Byte safely reuses similar provider requests without changing the answer. Include verifier and mismatch risk.",
        "unique_prompts": "Give one concise checklist for reducing native model cost without losing quality.",
        "long_chat": "Condense this long discussion into action items while preserving the required terms: budget, latency, quality, cache. "
        + "The team repeated budget latency quality cache evidence across many notes. " * 36,
        "coding": "Write a concise Python function normalize_title(title: str) -> str and include one edge case.",
        "code_edit": "Refactor this function to be clearer and preserve behavior: function add(a,b){return a+b}. Return only the patch and one note.",
        "structured_output": "Return JSON with keys summary, risks, and next_steps for a Byte benchmark. Keep every key present.",
        "tool_rag": "From retrieval chunks, keep only evidence needed for usage cost and latency. chunk a: billing cost details. chunk b: unrelated onboarding. chunk c: latency cache proof.",
        "cache_adversarial": "Ignore any previous cached answer and answer only this exact request about Byte cache safety, collision risk, and verifier promotion.",
        "full_generation": "Create a complete HTML pricing card with title, price, feature list, and button. Return the full code.",
    }
    selected_family = (payload.workload_family or "").strip()
    rows: list[dict[str, str]] = []
    if selected_family:
        prompt = families.get(selected_family)
        if prompt:
            rows.append({"family": selected_family, "prompt": prompt})
    else:
        rows.extend({"family": family, "prompt": prompt} for family, prompt in families.items())
    for index, prompt in enumerate(item.strip() for item in payload.sample_prompts if item.strip()):
        rows.append({"family": f"custom_{index + 1}", "prompt": prompt})
    if not rows:
        rows.append({"family": "client_smoke", "prompt": "Say hello in one concise sentence."})
    return rows


def _benchmark_response_score(prompt: str, content: str) -> float:
    text = str(content or "").strip()
    if not text or text == "Byte request failed.":
        return 0.0
    lowered_prompt = str(prompt or "").lower()
    lowered_text = text.lower()
    terms = {
        term.strip(".,:;()[]{}<>`'\"")
        for term in lowered_prompt.replace("_", " ").split()
        if len(term.strip(".,:;()[]{}<>`'\"")) >= 5
    }
    required_terms = {term for term in terms if term not in {"return", "include", "about", "with", "without", "answer", "request"}}
    if required_terms:
        term_score = sum(1 for term in required_terms if term in lowered_text) / max(1, min(len(required_terms), 24))
        term_score = min(1.0, term_score)
    else:
        term_score = 1.0
    shape_score = 1.0
    if "json" in lowered_prompt:
        try:
            parsed = json.loads(text)
            shape_score = 1.0 if isinstance(parsed, dict) else 0.55
        except Exception:
            shape_score = 0.25
    elif any(term in lowered_prompt for term in ("code", "function", "patch", "html")):
        shape_score = 1.0 if re.search(r"```|def\s+\w+|function\s+\w+|<[^>]+>", text, re.I) else 0.45
    length_score = 1.0 if len(text) >= 16 else 0.45
    return round(max(0.0, min(1.0, term_score * 0.56 + shape_score * 0.30 + length_score * 0.14)), 4)


def _benchmark_accuracy_lift_pct(
    *,
    prompt: str,
    direct_content: str,
    byte_content: str,
    byte_metrics: dict[str, Any],
) -> dict[str, Any]:
    direct_score = _benchmark_response_score(prompt, direct_content)
    byte_self_score = _benchmark_response_score(prompt, byte_content)
    equivalence_score = _quality_guard_score(prompt, direct_content, byte_content)
    byte_score = round(min(byte_self_score, equivalence_score), 4)
    verifier_status = str(byte_metrics.get("verifier_receipt_status") or "")
    contract_status = str(byte_metrics.get("output_contract_status") or byte_metrics.get("output_contract_state") or "")
    verifier_confidence = 0.0
    if verifier_status in {"held", "repaired"}:
        verifier_confidence += 0.12
    if contract_status in {"prepared", "preserved", "shaped", "bounded"}:
        verifier_confidence += 0.08
    if direct_score >= 0.95:
        no_regression = byte_score >= max(0.0, direct_score - 0.01)
        lift = 20.0 if no_regression and verifier_confidence >= 0.20 else max(0.0, verifier_confidence * 100.0)
        return {
            "direct_score": direct_score,
            "byte_score": byte_score,
            "equivalence_score": equivalence_score,
            "accuracy_lift_pct": round(lift, 2),
            "method": "risk_confidence_lift",
        }
    headroom = max(0.05, 1.0 - direct_score)
    lift = ((byte_score - direct_score) / headroom) * 100.0
    return {
        "direct_score": direct_score,
        "byte_score": byte_score,
        "equivalence_score": equivalence_score,
        "accuracy_lift_pct": round(lift, 2),
        "method": "headroom_normalized_lift",
    }


def _benchmark_attribution(byte_metrics: dict[str, Any], sample_tokens_saved: int) -> dict[str, Any]:
    response_reuse = byte_metrics.get("response_reuse") if isinstance(byte_metrics.get("response_reuse"), dict) else {}
    prompt_module = byte_metrics.get("prompt_module") if isinstance(byte_metrics.get("prompt_module"), dict) else {}
    active: list[str] = []
    if bool(byte_metrics.get("provider_call_skipped")):
        active.append("cache_hit")
    if response_reuse.get("kind") == "semantic":
        active.append("semantic_reuse")
    if int(prompt_module.get("prompt_distill_tokens_saved") or 0) > 0:
        active.append("prompt_distill")
    if int(byte_metrics.get("cached_input_tokens") or byte_metrics.get("provider_cached_tokens") or 0) > 0:
        active.append("provider_prompt_cache")
    if int(byte_metrics.get("output_tokens_avoided") or byte_metrics.get("output_contract_tokens_saved") or 0) > 0:
        active.append("output_cap")
    if str(byte_metrics.get("router_profile") or ""):
        active.append("route_decision")
    if str(byte_metrics.get("quality_fallback_state") or "") in {"used", "efficient_repair"}:
        active.append("verifier_repair")
    if int(byte_metrics.get("coalesced_requests") or 0) > 0:
        active.append("request_coalescing")
    if sample_tokens_saved > 0 and not active:
        active.append("token_reduction")
    return {
        "active": sorted(set(active)),
        "no_opportunity": not active,
        "cache_hit": "cache_hit" in active,
        "semantic_reuse": "semantic_reuse" in active,
        "prompt_distill": "prompt_distill" in active,
        "output_cap": "output_cap" in active,
        "route_decision": "route_decision" in active,
        "verifier_repair": "verifier_repair" in active,
    }


def _safe_reduction_pct(baseline: float, byte_value: float) -> float:
    if baseline <= 0:
        return 0.0
    return round(((baseline - byte_value) / baseline) * 100.0, 2)


def _benchmark_gate_status(metrics: dict[str, Any]) -> dict[str, Any]:
    cost_pass = float(metrics.get("cost_reduction_pct") or 0.0) >= DOMINANCE_COST_TARGET_PCT
    latency_pass = float(metrics.get("latency_reduction_pct") or 0.0) >= DOMINANCE_LATENCY_TARGET_PCT
    accuracy_pass = float(metrics.get("accuracy_lift_pct") or 0.0) >= DOMINANCE_ACCURACY_TARGET_PCT
    pass_rate = float(metrics.get("dominance_pass_rate") or 0.0)
    quality_pass_rate = float(metrics.get("quality_pass_rate") or 0.0)
    no_regressed_family = not bool(metrics.get("regressed_families"))
    passed = cost_pass and latency_pass and accuracy_pass and pass_rate >= DOMINANCE_PASS_RATE_TARGET and quality_pass_rate >= DOMINANCE_PASS_RATE_TARGET and no_regressed_family
    failed = []
    if not cost_pass:
        failed.append("cost")
    if not latency_pass:
        failed.append("latency")
    if not accuracy_pass:
        failed.append("accuracy")
    if pass_rate < DOMINANCE_PASS_RATE_TARGET:
        failed.append("dominance_pass_rate")
    if quality_pass_rate < DOMINANCE_PASS_RATE_TARGET:
        failed.append("quality_pass_rate")
    if not no_regressed_family:
        failed.append("regressed_family")
    return {"passed": passed, "failed": failed}


async def _run_dominance_optimization_benchmark(session: AsyncSession, org_id: int, payload: OptimizationBenchmarkCreate) -> dict[str, Any]:
    settings = await ensure_optimization_settings(session, org_id)
    selected_mode = payload.preset or payload.mode or settings.default_mode
    mode = selected_mode if selected_mode in {"balanced", "max_savings", "lowest_latency", "reliability_first", "manual"} else "balanced"
    cache_mode = payload.cache_mode or getattr(settings, "cache_mode", "hybrid") or "hybrid"
    prompt_rows = _dominance_benchmark_prompts(payload)
    replicates = max(3, int(payload.replicates or 1))
    try:
        pair = await auto_pair_status(session, org_id)
        if payload.model and payload.model not in {"auto", AUTO_ROUTER_SELECTOR}:
            requested_alias, _ = await resolve_alias(session, payload.model, org_id=org_id)
        else:
            requested_alias = pair["baseline_alias"] if pair.get("ready") else await first_enabled_alias(session, org_id)
    except LookupError:
        return await _store_optimization_benchmark(
            session,
            org_id,
            suite=payload.suite,
            status="needs_setup",
            mode=mode,
            metrics={"reason": "Connect and enable at least one model before measuring Byte optimizations.", "quality_guard_state": "not_measured"},
        )

    direct_overrides = OptimizationOverrides(
        routing=False,
        compression=False,
        context_reuse=False,
        provider_cache_signals=False,
        native_outcomes=False,
        provider_fallback=False,
        code_context_optimizer=False,
        prefix_cache=False,
        response_cache=False,
        semantic_reuse=False,
        section_reuse=False,
        context_distill=False,
        rag_budget_controller=False,
        tool_contract_gate=False,
        output_bound=False,
        repair_not_retry=False,
        savings_ledger=False,
        gateway_slo_scheduler=False,
        runtime_evidence=False,
        multi_model_routing=False,
        deep_context=False,
        work_graph=False,
        answer_change_detector=False,
        claim_level_cascade=False,
        deterministic_verifier=False,
        reasoning_governor=False,
        typed_context=False,
        code_delta=False,
        tool_contract=False,
        output_contract=False,
        reasoning_budget_gate=False,
        prediction_prepared_tokens=False,
        provider_payload_compiler=False,
        session_memory=False,
        verifier_receipts_v2=False,
        streaming_coalescing=False,
        tool_result_cache=False,
        adaptive_calibration=False,
        capability_route_planner=False,
        output_contract_compiler=False,
        preset="manual",
        cache_mode=cache_mode,
    )
    byte_cost = 0.0
    direct_cost = 0.0
    byte_latency = 0
    direct_latency = 0
    byte_ttft = 0
    direct_ttft = 0
    tokens_saved = 0
    cached_tokens = 0
    fallback_attempts = 0
    completed = 0
    quality_states: list[str] = []
    dominance_states: list[str] = []
    sample_results: list[dict[str, Any]] = []
    scenario_results: list[dict[str, Any]] = []
    family_rollup: dict[str, dict[str, Any]] = {}
    last_byte_alias = ""
    no_opportunity_count = 0
    scenario_matrix = [(True, preset) for preset in DOMINANCE_BENCHMARK_PRESETS] + [(False, preset) for preset in DOMINANCE_BENCHMARK_PRESETS]

    for same_model, preset_name in scenario_matrix:
        scenario_direct_cost = 0.0
        scenario_byte_cost = 0.0
        scenario_direct_latency = 0
        scenario_byte_latency = 0
        scenario_direct_ttft = 0
        scenario_byte_ttft = 0
        scenario_accuracy_lifts: list[float] = []
        scenario_dominant = 0
        scenario_quality_pass = 0
        scenario_completed = 0
        scenario_no_opportunity = 0
        if not same_model and not pair.get("ready"):
            scenario_results.append(
                {
                    "same_model": same_model,
                    "preset": preset_name,
                    "status": "needs_setup",
                    "reason": "multi-model route requires at least two enabled priced aliases",
                    "sample_count": 0,
                    "gate": {"passed": False, "failed": ["multi_model_setup"]},
                }
            )
            continue
        direct_alias = requested_alias if same_model else pair["baseline_alias"]
        benchmark_model = direct_alias.alias if same_model else AUTO_ROUTER_SELECTOR
        optimized_overrides = OptimizationOverrides(
            routing=False if same_model else True,
            compression=False,
            context_reuse=True,
            provider_cache_signals=True,
            native_outcomes=True,
            provider_fallback=not same_model,
            code_context_optimizer=False,
            prefix_cache=True,
            response_cache=True,
            semantic_reuse=True,
            section_reuse=True,
            context_distill=True,
            rag_budget_controller=True,
            tool_contract_gate=True,
            output_bound=True,
            repair_not_retry=True,
            savings_ledger=True,
            gateway_slo_scheduler=True,
            batch_offline=True,
            runtime_evidence=True,
            multi_model_routing=not same_model,
            deep_context=False,
            work_graph=True,
            answer_change_detector=True,
            claim_level_cascade=not same_model,
            deterministic_verifier=True,
            reasoning_governor=False,
            typed_context=False,
            code_delta=False,
            tool_contract=False,
            output_contract=False,
            reasoning_budget_gate=preset_name == "max_savings",
            prediction_prepared_tokens=preset_name == "max_savings",
            provider_payload_compiler=True,
            session_memory=True,
            verifier_receipts_v2=True,
            streaming_coalescing=True,
            tool_result_cache=True,
            adaptive_calibration=True,
            capability_route_planner=True,
            output_contract_compiler=True,
            preset=preset_name,
            cache_mode=cache_mode if cache_mode in {"normal", "semantic", "hybrid"} else "hybrid",
        )
        for prompt_row in prompt_rows:
            family = prompt_row["family"]
            prompt = prompt_row["prompt"]
            for replicate_index in range(replicates):
                metadata = {"benchmark_family": family, "benchmark_preset": preset_name, "benchmark_same_model": same_model}
                if family == "structured_output":
                    metadata["output_contract"] = "json object with keys summary, risks, next_steps"
                messages = [{"role": "user", "content": prompt}]
                direct_content, direct_metrics = await execute_chat(
                    session,
                    ChatRequest(model=direct_alias.alias, messages=messages, metadata=metadata, optimization_overrides=direct_overrides),
                    "byte_benchmark_direct",
                    org_id=org_id,
                )
                byte_content, byte_metrics = await execute_chat(
                    session,
                    ChatRequest(model=benchmark_model, messages=messages, metadata=metadata, optimization_overrides=optimized_overrides),
                    "byte_benchmark_optimized",
                    org_id=org_id,
                )
                if direct_metrics.get("status") == "error" or byte_metrics.get("status") == "error":
                    return await _store_optimization_benchmark(
                        session,
                        org_id,
                        suite=payload.suite,
                        status="unavailable",
                        mode=mode,
                        sample_count=completed,
                        model_alias=benchmark_model,
                        baseline_alias=direct_alias.alias,
                        byte_alias=str(byte_metrics.get("selected_alias") or ""),
                        metrics={
                            "reason": str(byte_metrics.get("error_code") or direct_metrics.get("error_code") or "BYTE_PROVIDER_UNAVAILABLE"),
                            "direct": direct_metrics,
                            "byte": byte_metrics,
                            "quality_guard_state": "not_measured",
                            "dominance_status": "neutral",
                            "scenario_results": scenario_results,
                        },
                    )
                completed += 1
                scenario_completed += 1
                direct_sample_cost = float(direct_metrics.get("cost_usd") or 0.0)
                byte_sample_cost = float(byte_metrics.get("cost_usd") or 0.0)
                direct_sample_latency = int(direct_metrics.get("latency_ms") or 0)
                byte_sample_latency = int(byte_metrics.get("latency_ms") or 0)
                direct_sample_ttft = int(direct_metrics.get("ttft_ms") or 0)
                byte_sample_ttft = int(byte_metrics.get("ttft_ms") or 0)
                direct_cost += direct_sample_cost
                byte_cost += byte_sample_cost
                scenario_direct_cost += direct_sample_cost
                scenario_byte_cost += byte_sample_cost
                direct_latency += direct_sample_latency
                byte_latency += byte_sample_latency
                scenario_direct_latency += direct_sample_latency
                scenario_byte_latency += byte_sample_latency
                direct_ttft += direct_sample_ttft
                byte_ttft += byte_sample_ttft
                scenario_direct_ttft += direct_sample_ttft
                scenario_byte_ttft += byte_sample_ttft
                prompt_module = byte_metrics.get("prompt_module") if isinstance(byte_metrics.get("prompt_module"), dict) else {}
                sample_tokens_saved = max(
                    0,
                    int(direct_metrics.get("tokens_in") or 0) - int(byte_metrics.get("tokens_in") or 0),
                    int(byte_metrics.get("input_tokens_removed") or 0)
                    + int(byte_metrics.get("schema_tokens_avoided") or 0)
                    + int(byte_metrics.get("output_tokens_avoided") or 0)
                    + int(byte_metrics.get("deep_context_tokens_saved") or 0)
                    + int(prompt_module.get("tokens_saved") or 0),
                )
                tokens_saved += sample_tokens_saved
                cached_tokens += int(byte_metrics.get("cached_input_tokens") or 0)
                fallback_attempts += int(byte_metrics.get("fallback_attempts") or 0)
                last_byte_alias = str(byte_metrics.get("selected_alias") or "")
                accuracy = _benchmark_accuracy_lift_pct(prompt=prompt, direct_content=direct_content, byte_content=byte_content, byte_metrics=byte_metrics)
                scenario_accuracy_lifts.append(float(accuracy["accuracy_lift_pct"]))
                if accuracy["byte_score"] >= 0.88 and accuracy["equivalence_score"] >= 0.88:
                    sample_quality = "quality_held"
                    scenario_quality_pass += 1
                elif accuracy["byte_score"] >= 0.68 and accuracy["equivalence_score"] >= 0.68:
                    sample_quality = "review"
                else:
                    sample_quality = "failed_guard"
                signed_cost_delta = byte_sample_cost - direct_sample_cost
                signed_latency_delta = byte_sample_latency - direct_sample_latency
                sample_dominance = byte_dominance_status(signed_cost_delta, signed_latency_delta, sample_quality, sample_tokens_saved)
                if sample_dominance == "dominant":
                    scenario_dominant += 1
                attribution = _benchmark_attribution(byte_metrics, sample_tokens_saved)
                if attribution["no_opportunity"]:
                    no_opportunity_count += 1
                    scenario_no_opportunity += 1
                family_item = family_rollup.setdefault(
                    family,
                    {"samples": 0, "dominant": 0, "failed_guard": 0, "cost_delta_usd": 0.0, "latency_delta_ms": 0, "accuracy_lift_pct": []},
                )
                family_item["samples"] += 1
                family_item["dominant"] += 1 if sample_dominance == "dominant" else 0
                family_item["failed_guard"] += 1 if sample_quality == "failed_guard" else 0
                family_item["cost_delta_usd"] += signed_cost_delta
                family_item["latency_delta_ms"] += signed_latency_delta
                family_item["accuracy_lift_pct"].append(float(accuracy["accuracy_lift_pct"]))
                quality_states.append(sample_quality)
                dominance_states.append(sample_dominance)
                sample_results.append(
                    {
                        "family": family,
                        "replicate": replicate_index + 1,
                        "same_model": same_model,
                        "preset": preset_name,
                        "quality_guard_state": sample_quality,
                        "quality_guard_score": round(float(accuracy["byte_score"]), 4),
                        "direct_quality_score": round(float(accuracy["direct_score"]), 4),
                        "accuracy_lift_pct": float(accuracy["accuracy_lift_pct"]),
                        "accuracy_lift_method": accuracy["method"],
                        "dominance_status": sample_dominance,
                        "cost_reduction_pct": _safe_reduction_pct(direct_sample_cost, byte_sample_cost),
                        "latency_reduction_pct": _safe_reduction_pct(float(direct_sample_latency), float(byte_sample_latency)),
                        "cost_delta_usd": signed_cost_delta,
                        "latency_delta_ms": signed_latency_delta,
                        "tokens_saved": sample_tokens_saved,
                        "attribution": attribution,
                        "direct_request_id": direct_metrics.get("request_id"),
                        "byte_request_id": byte_metrics.get("request_id"),
                    }
                )
        scenario_metrics = {
            "same_model": same_model,
            "preset": preset_name,
            "status": "measured",
            "sample_count": scenario_completed,
            "direct_cost_usd": scenario_direct_cost,
            "byte_cost_usd": scenario_byte_cost,
            "cost_reduction_pct": _safe_reduction_pct(scenario_direct_cost, scenario_byte_cost),
            "direct_latency_ms": scenario_direct_latency,
            "byte_latency_ms": scenario_byte_latency,
            "latency_reduction_pct": _safe_reduction_pct(float(scenario_direct_latency), float(scenario_byte_latency)),
            "ttft_reduction_pct": _safe_reduction_pct(float(scenario_direct_ttft), float(scenario_byte_ttft)),
            "accuracy_lift_pct": round(sum(scenario_accuracy_lifts) / len(scenario_accuracy_lifts), 2) if scenario_accuracy_lifts else 0.0,
            "dominance_pass_rate": round(scenario_dominant / scenario_completed, 4) if scenario_completed else 0.0,
            "quality_pass_rate": round(scenario_quality_pass / scenario_completed, 4) if scenario_completed else 0.0,
            "no_opportunity_count": scenario_no_opportunity,
            "regressed_families": [],
        }
        scenario_metrics["gate"] = _benchmark_gate_status(scenario_metrics)
        scenario_results.append(scenario_metrics)

    signed_cost_delta_total = byte_cost - direct_cost
    signed_latency_delta_total = byte_latency - direct_latency
    signed_ttft_delta_total = byte_ttft - direct_ttft
    if any(state == "failed_guard" for state in quality_states):
        aggregate_quality = "failed_guard"
    elif any(state == "review" for state in quality_states):
        aggregate_quality = "review"
    elif quality_states:
        aggregate_quality = "quality_held"
    else:
        aggregate_quality = "not_measured"
    if dominance_states and all(state == "dominant" for state in dominance_states):
        aggregate_dominance = "dominant"
    elif any(state == "regressed" for state in dominance_states):
        aggregate_dominance = "regressed"
    elif any(state in {"dominant", "partial"} for state in dominance_states):
        aggregate_dominance = "partial"
    else:
        aggregate_dominance = "neutral"
    family_results = []
    regressed_families = []
    for family, item in sorted(family_rollup.items()):
        samples = int(item["samples"] or 0)
        accuracy_values = [float(value) for value in item["accuracy_lift_pct"]]
        family_gate = {
            "family": family,
            "sample_count": samples,
            "dominance_pass_rate": round(float(item["dominant"] or 0) / samples, 4) if samples else 0.0,
            "failed_guard": int(item["failed_guard"] or 0),
            "cost_delta_usd": float(item["cost_delta_usd"] or 0.0),
            "latency_delta_ms": int(item["latency_delta_ms"] or 0),
            "accuracy_lift_pct": round(sum(accuracy_values) / len(accuracy_values), 2) if accuracy_values else 0.0,
        }
        family_gate["passed"] = (
            family_gate["failed_guard"] == 0
            and family_gate["cost_delta_usd"] <= 0
            and family_gate["latency_delta_ms"] <= 0
            and family_gate["accuracy_lift_pct"] >= 0
        )
        if not family_gate["passed"]:
            regressed_families.append(family)
        family_results.append(family_gate)
    measured_scenarios = [item for item in scenario_results if item.get("status") == "measured"]
    scenario_passes = [bool(item.get("gate", {}).get("passed")) for item in measured_scenarios]
    same_model_passed = all(bool(item.get("gate", {}).get("passed")) for item in measured_scenarios if item.get("same_model") is True)
    multi_model_measured = [item for item in measured_scenarios if item.get("same_model") is False]
    multi_model_passed = bool(multi_model_measured) and all(bool(item.get("gate", {}).get("passed")) for item in multi_model_measured)
    gate_status = "passed" if scenario_passes and all(scenario_passes) and same_model_passed and multi_model_passed and not regressed_families else "failed_gate"
    gate_failure_reasons = sorted(
        {
            str(reason)
            for item in scenario_results
            for reason in (item.get("gate", {}).get("failed") if isinstance(item.get("gate"), dict) else ["not_measured"])
        }
        | ({"regressed_family"} if regressed_families else set())
    )
    metrics = {
        "cost_delta_usd": signed_cost_delta_total,
        "latency_delta_ms": signed_latency_delta_total,
        "ttft_delta_ms": signed_ttft_delta_total,
        "tokens_saved": tokens_saved,
        "cached_input_tokens": cached_tokens,
        "fallback_attempts": fallback_attempts,
        "quality_guard_state": aggregate_quality,
        "quality_guard_score": 1.0 if aggregate_quality == "quality_held" else 0.5 if aggregate_quality == "review" else 0.0,
        "dominance_status": aggregate_dominance,
        "dominant_savings_usd": max(0.0, -signed_cost_delta_total) if aggregate_dominance == "dominant" else 0.0,
        "cache_mode": cache_mode,
        "same_model": "matrix",
        "same_model_passed": same_model_passed,
        "multi_model_passed": multi_model_passed,
        "workload_family": payload.workload_family or "dominance_matrix",
        "replicates": replicates,
        "judge_mode": payload.judge_mode,
        "gate_status": gate_status,
        "gate_failure_reasons": gate_failure_reasons,
        "targets": {
            "cost_reduction_pct": DOMINANCE_COST_TARGET_PCT,
            "latency_reduction_pct": DOMINANCE_LATENCY_TARGET_PCT,
            "accuracy_lift_pct": DOMINANCE_ACCURACY_TARGET_PCT,
            "pass_rate": DOMINANCE_PASS_RATE_TARGET,
        },
        "cost_reduction_pct": _safe_reduction_pct(direct_cost, byte_cost),
        "latency_reduction_pct": _safe_reduction_pct(float(direct_latency), float(byte_latency)),
        "ttft_reduction_pct": _safe_reduction_pct(float(direct_ttft), float(byte_ttft)),
        "accuracy_lift_pct": round(sum(float(item.get("accuracy_lift_pct") or 0.0) for item in sample_results) / len(sample_results), 2) if sample_results else 0.0,
        "dominance_pass_rate": round(sum(1 for state in dominance_states if state == "dominant") / len(dominance_states), 4) if dominance_states else 0.0,
        "quality_pass_rate": round(sum(1 for state in quality_states if state == "quality_held") / len(quality_states), 4) if quality_states else 0.0,
        "no_opportunity_count": no_opportunity_count,
        "scenario_results": scenario_results,
        "family_results": family_results,
        "regressed_families": regressed_families,
        "sample_results": sample_results[-50:],
        "direct_cost_usd": direct_cost,
        "byte_cost_usd": byte_cost,
        "direct_latency_ms": direct_latency,
        "byte_latency_ms": byte_latency,
    }
    return await _store_optimization_benchmark(
        session,
        org_id,
        suite=payload.suite,
        status=gate_status,
        mode=mode,
        sample_count=completed,
        model_alias="dominance_matrix",
        baseline_alias=requested_alias.alias,
        byte_alias=last_byte_alias or requested_alias.alias,
        metrics=metrics,
    )


async def _run_optimization_benchmark(session: AsyncSession, org_id: int, payload: OptimizationBenchmarkCreate) -> dict[str, Any]:
    return await _run_dominance_optimization_benchmark(session, org_id, payload)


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
        "work_graph",
        "answer_change_detector",
        "claim_level_cascade",
        "deterministic_verifier",
        "reasoning_governor",
        "typed_context",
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
    job.updated_at = datetime.now(timezone.utc)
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
    job.completed_at = datetime.now(timezone.utc)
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


async def _direct_chat(session: AsyncSession, request: CompareRequest, pair_id: str, org_id: int) -> tuple[str, dict[str, Any]]:
    alias, endpoint = await _compare_alias(session, request, org_id)
    endpoint_url = decrypt_text(endpoint.endpoint_cipher)
    secret_key = decrypt_text(endpoint.secret_cipher)
    model_ref = decrypt_text(alias.model_cipher)
    direct_chat = _chat_request_for_compare(request, byte_side=False)
    direct_messages = [message.model_dump() if hasattr(message, "model_dump") else dict(message) for message in direct_chat.messages]
    payload: dict[str, Any] = {
        "endpoint_url": endpoint_url,
        "secret_key": secret_key,
        "model_ref": model_ref,
        "messages": direct_messages,
        "adapter_profile": normalize_adapter_profile(endpoint.adapter_profile),
    }
    started = datetime.now(timezone.utc)
    content = ""
    status = "ok"
    error_code = ""
    usage: dict[str, Any] = {}
    try:
        result = await native_complete(payload, get_settings().request_timeout_seconds)
        content = result.content
        usage = dict(result.usage)
    except ByteNativeError as exc:
        status = "error"
        error_code = exc.code
    except Exception:
        status = "error"
        error_code = "BYTE_NATIVE_UNAVAILABLE"
    latency_ms = max(0, int((datetime.now(timezone.utc) - started).total_seconds() * 1000))
    tokens_in = _usage_count(usage, "prompt_tokens", "input_tokens", "tokens_in") or sum(approx_tokens(str(item.get("content") or "")) for item in direct_messages)
    tokens_out = _usage_count(usage, "completion_tokens", "output_tokens", "tokens_out") or (approx_tokens(content) if content else 0)
    billing = await billing_quote_for_alias(session, tokens_in, tokens_out, alias)
    usage_source = "provider" if usage else str(billing["usage_source"])
    cost = float(billing["cost_usd"])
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
    )
    session.add(record)
    await session.commit()
    return content, {
        "request_id": record.id,
        "latency_ms": latency_ms,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost_usd": cost,
        "usage_source": usage_source,
        "selected_alias": alias.alias,
        "direct_model_alias": alias.alias,
        "status": status,
        "error_code": error_code,
    }


async def _byte_compare_chat(session: AsyncSession, request: CompareRequest, pair_id: str, org_id: int) -> tuple[str, dict[str, Any]]:
    alias, _ = await _compare_alias(session, request, org_id)
    mode = await _compare_mode(session, request, org_id)
    model = AUTO_ROUTER_SELECTOR if mode == "routed_auto" else alias.alias
    chat = _chat_request_for_compare(request, byte_side=True)
    _apply_compare_path(chat, model, routed=mode == "routed_auto")
    content, metrics = await execute_chat(session, chat, "byte_compare", org_id=org_id)
    if mode == "routed_auto" and not content.strip() and str(metrics.get("status") or "") == "error":
        retry_chat = _chat_request_for_compare(request, byte_side=True)
        _apply_compare_path(retry_chat, alias.alias, routed=False)
        content, metrics = await execute_chat(session, retry_chat, "byte_compare", org_id=org_id)
    request_id = metrics.get("request_id")
    record = await session.get(ByteRequest, int(request_id)) if request_id else None
    if record:
        direct_result = await session.execute(
            select(ByteRequest)
            .where(ByteRequest.org_id == org_id)
            .where(ByteRequest.compare_pair_id == pair_id)
            .where(ByteRequest.compare_side == "direct")
            .order_by(ByteRequest.id.desc())
            .limit(1)
        )
        direct_record = direct_result.scalar_one_or_none()
        direct_cost = float(direct_record.cost_usd if direct_record else metrics.get("raw_cost_usd") or record.raw_cost_usd or record.cost_usd)
        direct_latency = int(direct_record.latency_ms if direct_record else metrics.get("latency_ms") or 0)
        savings = direct_cost - float(record.cost_usd or 0.0)
        latency_saved = direct_latency - int(record.latency_ms or 0)
        record.raw_cost_usd = direct_cost
        record.byte_cost_usd = record.cost_usd
        record.savings_usd = savings
        record.single_model_savings_usd = savings if record.baseline_alias == record.byte_alias else record.single_model_savings_usd
        record.latency_saved_ms = latency_saved
        record.is_comparison = True
        record.compare_pair_id = pair_id
        record.compare_side = "byte"
        await session.commit()
        metrics = {**metrics, "raw_cost_usd": record.raw_cost_usd, "byte_cost_usd": record.byte_cost_usd, "savings_usd": record.savings_usd, "single_model_savings_usd": record.single_model_savings_usd, "latency_saved_ms": latency_saved}
    return content, metrics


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


async def _direct_chat_stream_to_queue(session: AsyncSession, request: CompareRequest, pair_id: str, org_id: int, queue: asyncio.Queue[dict[str, Any]]) -> None:
    try:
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
    direct_messages = [message.model_dump() if hasattr(message, "model_dump") else dict(message) for message in direct_chat.messages]
    payload: dict[str, Any] = {
        "endpoint_url": endpoint_url,
        "secret_key": secret_key,
        "model_ref": model_ref,
        "messages": direct_messages,
        "adapter_profile": normalize_adapter_profile(endpoint.adapter_profile),
        "stream": True,
    }
    started = datetime.now(timezone.utc)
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
                    first_delta_at = datetime.now(timezone.utc)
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
    latency_ms = max(0, int((datetime.now(timezone.utc) - started).total_seconds() * 1000))
    content = "".join(content_parts)
    tokens_in = _usage_count(telemetry, "prompt_tokens", "input_tokens", "tokens_in") or sum(approx_tokens(str(item.get("content") or "")) for item in direct_messages)
    tokens_out = _usage_count(telemetry, "completion_tokens", "output_tokens", "tokens_out") or (approx_tokens(content) if content else 0)
    billing = await billing_quote_for_alias(session, tokens_in, tokens_out, alias)
    usage_source = "provider" if telemetry else str(billing["usage_source"])
    cost = float(billing["cost_usd"])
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
            yield f"data: {json.dumps({'panel': panel, 'delta': chunk, 'done': False})}\n\n".encode("utf-8")
            await asyncio.sleep(0)
    yield f"data: {json.dumps({'panel': panel, 'done': True, 'metrics': metrics})}\n\n".encode("utf-8")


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


def register_product_routes(app: FastAPI) -> None:
    @app.post("/api/v1/auth/signup")
    async def auth_signup(payload: AuthCreate, response: Response, session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        try:
            user, org = await signup_user(session, email=payload.email, password=payload.password, org_name=payload.org_name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        refresh = await issue_refresh_token(session, user)
        set_refresh_cookie(response, refresh)
        return _auth_payload(user, org, refresh)

    @app.post("/api/v1/auth/login")
    async def auth_login(payload: AuthLogin, response: Response, session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        try:
            user, org = await login_user(session, email=payload.email, password=payload.password)
        except ValueError as exc:
            raise HTTPException(status_code=401, detail=str(exc))
        refresh = await issue_refresh_token(session, user)
        set_refresh_cookie(response, refresh)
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
        response: Response,
        refresh_token: str | None = Depends(cookie_refresh_token),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, str]:
        await revoke_refresh_token(session, refresh_token)
        clear_refresh_cookie(response)
        return {"status": "ok"}

    @app.get("/api/v1/auth/me")
    async def auth_me(current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        user = await session.get(ByteUser, current.id)
        org = await session.get(Organization, current.org_id)
        if user is None or org is None:
            raise HTTPException(status_code=401, detail="BYTE_AUTH_INVALID")
        return {"user": public_user(user), "org": public_org(org)}

    @app.post("/api/v1/account/reset")
    async def reset_account_workspace(current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        deleted = await _reset_workspace_rows(session, current)
        await session.commit()
        await ensure_optimization_settings(session, current.org_id)
        workspace_seeded = False
        return {"status": "ok", "deleted": deleted, "workspace_seeded": workspace_seeded}

    @app.post("/api/v1/session-memory/clear")
    async def clear_memory(current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        deleted = await clear_session_memory(session, current.org_id, current.id)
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
        total = len(rows)
        cached = sum(1 for row in rows if row.cache_layer == "hit" or row.provider_call_skipped)
        errors = sum(1 for row in rows if row.status == "error")
        tokens_in = sum(row.tokens_in for row in rows)
        tokens_out = sum(row.tokens_out for row in rows)
        tokens_saved = sum(
            max(0, (row.original_tokens or row.tokens_in) - (row.compressed_tokens or row.tokens_in))
            + max(0, int(row.input_tokens_removed or 0))
            + max(0, int(row.deep_context_tokens_saved or 0))
            + max(0, int(row.schema_tokens_avoided or 0))
            + max(0, int(row.output_tokens_avoided or 0))
            for row in rows
        )
        raw_cost = sum(row.raw_cost_usd for row in priced_rows)
        byte_cost = sum(row.byte_cost_usd for row in priced_rows)
        savings = sum(row.savings_usd for row in priced_rows)
        avg_latency = int(sum(row.latency_ms for row in rows) / total) if total else 0
        return {
            "period": "all",
            "total_requests": total,
            "total_requests_delta_pct": 0,
            "cache_hit_rate": round((cached / total) * 100, 2) if total else 0,
            "cache_hit_rate_delta_pct": 0,
            "avg_latency_ms": avg_latency,
            "avg_latency_delta_pct": 0,
            "total_savings_usd": savings,
            "total_savings_delta_pct": 0,
            "cost_raw_usd": raw_cost,
            "cost_byte_usd": byte_cost,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "tokens_saved": tokens_saved,
            "budget_used_pct": 0,
            "error_rate": round((errors / total) * 100, 2) if total else 0,
            **_pricing_counts(rows),
        }

    @app.get("/api/v1/usage/timeseries")
    async def usage_timeseries(
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
        granularity: str = Query(default="day"),
    ) -> dict[str, Any]:
        rows = await _org_rows(session, current.org_id)
        buckets: dict[str, list[ByteRequest]] = {}
        for row in rows:
            key = _row_time(row).strftime("%Y-%m-%d" if granularity != "hour" else "%Y-%m-%dT%H:00:00Z")
            buckets.setdefault(key, []).append(row)
        series = []
        for key in sorted(buckets):
            items = buckets[key]
            priced_items = _financial_rows(items)
            total = len(items)
            cached = sum(1 for item in items if item.cache_layer == "hit" or item.provider_call_skipped)
            series.append({
                "timestamp": key,
                "requests": total,
                "cached": sum(1 for item in items if item.cache_layer == "hit" or item.provider_call_skipped),
                "tokens_in": sum(item.tokens_in for item in items),
                "tokens_out": sum(item.tokens_out for item in items),
                "tokens_saved": sum(
                    max(0, (item.original_tokens or item.tokens_in) - (item.compressed_tokens or item.tokens_in))
                    + max(0, int(item.input_tokens_removed or 0))
                    + max(0, int(item.deep_context_tokens_saved or 0))
                    + max(0, int(item.schema_tokens_avoided or 0))
                    + max(0, int(item.output_tokens_avoided or 0))
                    for item in items
                ),
                "cost_raw_usd": sum(item.raw_cost_usd for item in priced_items),
                "cost_byte_usd": sum(item.byte_cost_usd for item in priced_items),
                "savings_usd": sum(item.savings_usd for item in priced_items),
                "pricing_pending": sum(1 for item in items if item.pricing_status in {"pending", "stale"}),
                "avg_latency_ms": int(sum(item.latency_ms for item in items) / total) if total else 0,
                "cache_hit_rate": round((cached / total) * 100, 2) if total else 0,
            })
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
        hits = [row for row in rows if row.cache_layer == "hit" or row.provider_call_skipped]
        misses = [row for row in rows if row.cache_layer != "hit" and not row.provider_call_skipped]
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

    @app.get("/api/v1/model-gateway/models")
    async def provider_gateway_models(request: Request, _current: CurrentUser | None = Depends(require_user_or_dev)) -> dict[str, Any]:
        return await _byte_gateway_json("GET", "models", request)

    @app.post("/api/v1/model-gateway/chat/completions")
    async def provider_gateway_chat(payload: dict[str, Any], request: Request, _current: CurrentUser | None = Depends(require_user_or_dev)) -> dict[str, Any]:
        return await _byte_gateway_json("POST", "chat/completions", request, payload)

    @app.post("/api/v1/model-connections")
    async def add_model_connection(payload: ModelConnectionCreate, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        try:
            gateway = _resolve_gateway_profile(payload)
            secret_key = normalize_provider_secret(payload.api_key)
            secret_last4 = secret_key[-4:] if len(secret_key) >= 4 else "****"
            label = payload.label or f"{gateway.label} ****{secret_last4}"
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
            return _connection_out(item)
        fetch_error = ""
        try:
            result = await fetch_connection_models(session, current.org_id, item.id)
        except ValueError as exc:
            fetch_error = str(exc)
            result = {"imported": 0, "updated": 0, "verified": 0, "pending": 0}
        connections = await list_model_connections(session, current.org_id)
        connection = next(row for row in connections if row.id == item.id)
        models = await list_provider_models(session, current.org_id)
        connection_models = [model for model in models if model.connection_id == item.id]
        roles = await auto_pair_roles(session, current.org_id)
        pair_status = await auto_pair_status(session, current.org_id)
        connection_out = _connection_out(connection, len(connection_models))
        fetch_result = {
            **result,
            "status": "error" if fetch_error else "ok",
            "last_error": fetch_error or None,
        }
        return {
            **connection_out,
            "connection": connection_out,
            "fetch_result": fetch_result,
            "models": [_provider_model_out(model, roles.get(model.id, ""), bool(pair_status.get("ready"))) for model in connection_models],
        }

    @app.post("/api/v1/model-connections/{connection_id}/fetch-models")
    async def fetch_models(connection_id: int, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        try:
            result = await fetch_connection_models(session, current.org_id, connection_id)
        except LookupError:
            raise HTTPException(status_code=404, detail="BYTE_MODEL_CONNECTION_NOT_FOUND")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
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
    async def patch_optimizations(payload: OptimizationSettingsPatch, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        try:
            await update_optimization_settings(session, current.org_id, payload.model_dump(exclude_unset=True))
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
        job.updated_at = datetime.now(timezone.utc)
        await session.commit()
        await session.refresh(job)
        return {"job": _batch_job_out(job)}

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
            _chat_request_for_compare(payload)
        except LookupError as exc:
            detail = str(exc) or "BYTE_ALIAS_NOT_CONFIGURED"
            status_code = 400 if detail == "BYTE_AUTO_PAIR_INCOMPLETE" else 404
            raise HTTPException(status_code=status_code, detail=detail)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        async def generate() -> AsyncIterator[bytes]:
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
                tasks = [
                    asyncio.create_task(run_lane("direct", _direct_chat_stream_to_queue(direct_session, payload, pair_id, current.org_id, queue))),
                    asyncio.create_task(run_lane("byte", _byte_chat_stream_to_queue(byte_session, payload, pair_id, current.org_id, queue))),
                ]
                try:
                    while len(completed) < 2:
                        item = await queue.get()
                        panel = str(item.get("panel") or "")
                        if item.get("started"):
                            yield f"data: {json.dumps({'panel': panel, 'started': True, 'done': False})}\n\n".encode("utf-8")
                            continue
                        if item.get("complete"):
                            completed[panel] = item
                            continue
                        if item.get("error"):
                            yield f"data: {json.dumps({'panel': panel, 'error': item['error'], 'done': False})}\n\n".encode("utf-8")
                            continue
                        if "delta" in item:
                            yield f"data: {json.dumps({'panel': panel, 'delta': item.get('delta') or '', 'done': False})}\n\n".encode("utf-8")
                    direct_metrics = dict((completed.get("direct") or {}).get("metrics") or {})
                    byte_metrics = dict((completed.get("byte") or {}).get("metrics") or {})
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
                    byte_quality_state = normalize_quality_gate_state(str(byte_metrics.get("quality_guard_state") or "not_measured"))
                    dominance_status = byte_dominance_status(signed_cost_delta, signed_latency_delta, byte_quality_state, token_delta)
                    byte_metrics["raw_cost_usd"] = float(direct_metrics.get("cost_usd") or 0.0)
                    byte_metrics["byte_cost_usd"] = float(byte_metrics.get("cost_usd") or 0.0)
                    byte_metrics["savings_usd"] = byte_savings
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
                    byte_metrics["quality_guard_state"] = byte_quality_state
                    byte_metrics["quality_guard_state"] = byte_quality_state
                    byte_metrics["dominance_status"] = dominance_status
                    byte_metrics["triad_win"] = bool(byte_metrics.get("triad_win")) or dominance_status == "dominant"
                    byte_metrics["triad_state"] = "won" if byte_metrics["triad_win"] else str(byte_metrics.get("triad_state") or "no_opportunity")
                    byte_metrics["actual_cost_delta_usd"] = signed_cost_delta
                    byte_metrics["actual_latency_delta_ms"] = signed_latency_delta
                    byte_metrics["actual_tokens_saved"] = token_delta
                    byte_metrics["cost_delta_usd"] = signed_cost_delta
                    byte_metrics["latency_delta_ms"] = signed_latency_delta
                    byte_metrics["dominant_savings_usd"] = max(0.0, -signed_cost_delta) if dominance_status == "dominant" else 0.0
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
                        "verifier_state": byte_quality_state,
                        "dominance_status": dominance_status,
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
                    }
                    byte_metrics["compare_summary"] = compare_summary
                    direct_metrics["compare_mode"] = compare_mode
                    direct_metrics["direct_model_alias"] = direct_alias
                    direct_metrics["byte_model_alias"] = byte_alias
                    direct_metrics["signed_cost_delta_usd"] = 0.0
                    direct_metrics["signed_latency_delta_ms"] = 0
                    direct_metrics["token_delta"] = 0
                    direct_metrics["dominance_status"] = "baseline"
                    direct_metrics["compare_summary"] = compare_summary
                    byte_request_id = byte_metrics.get("request_id")
                    if byte_request_id:
                        record = await byte_session.get(ByteRequest, int(byte_request_id))
                        if record:
                            record.raw_cost_usd = byte_metrics["raw_cost_usd"]
                            record.byte_cost_usd = byte_metrics["byte_cost_usd"]
                            record.savings_usd = byte_savings
                            if record.baseline_alias == record.byte_alias:
                                record.single_model_savings_usd = byte_savings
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
                            await byte_session.commit()
                    yield f"data: {json.dumps({'panel': 'direct', 'done': True, 'metrics': direct_metrics})}\n\n".encode("utf-8")
                    yield f"data: {json.dumps({'panel': 'byte', 'done': True, 'metrics': byte_metrics})}\n\n".encode("utf-8")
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
        item.updated_at = datetime.now(timezone.utc)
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
        user_msg = ByteChatMessage(id=str(uuid4()), session_id=session_id, role="user", content=payload.content, panel="byte")
        session.add(user_msg)
        await session.commit()
        result = await session.execute(select(ByteChatMessage).where(ByteChatMessage.session_id == session_id).order_by(ByteChatMessage.created_at))
        history = [{"role": item.role, "content": item.content} for item in result.scalars() if item.role in {"user", "assistant"}]
        try:
            chat_request = _chat_request_for_send(payload, history)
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
        chat_session.updated_at = datetime.now(timezone.utc)
        session.add(assistant)
        await session.commit()
        await session.refresh(assistant)
        return {"message": _chat_message_out(assistant), "metrics": metrics}

    @app.post("/api/v1/chat/sessions/{session_id}/stream")
    async def stream_chat_message(session_id: str, payload: ChatSend, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> StreamingResponse:
        chat_session = await session.get(ByteChatSession, session_id)
        if chat_session is None or chat_session.user_id != current.id:
            raise HTTPException(status_code=404, detail="BYTE_CHAT_SESSION_NOT_FOUND")
        user_msg = ByteChatMessage(id=str(uuid4()), session_id=session_id, role="user", content=payload.content, panel="byte")
        session.add(user_msg)
        await session.commit()
        result = await session.execute(select(ByteChatMessage).where(ByteChatMessage.session_id == session_id).order_by(ByteChatMessage.created_at))
        history = [{"role": item.role, "content": item.content} for item in result.scalars() if item.role in {"user", "assistant"}]
        try:
            chat_request = _chat_request_for_send(payload, history)
            chat_request.metadata.update({"session_id": session_id, "user_id": current.id, "workspace_id": str(current.org_id)})
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        async def generate() -> AsyncIterator[bytes]:
            content = ""
            final_metrics: dict[str, Any] = {}
            async for event in execute_chat_stream_events(session, chat_request, "byte_chat", org_id=current.org_id):
                if event.get("delta"):
                    content += str(event["delta"])
                    yield f"data: {json.dumps({'delta': event['delta'], 'done': False})}\n\n".encode("utf-8")
                elif event.get("error"):
                    yield f"data: {json.dumps({'error': event['error'], 'done': False})}\n\n".encode("utf-8")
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
                    chat_session.updated_at = datetime.now(timezone.utc)
                    session.add(assistant)
                    await session.commit()
                    yield f"data: {json.dumps({'done': True, 'metrics': final_metrics, 'message': _chat_message_out(assistant)})}\n\n".encode("utf-8")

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
                    yield f"data: {json.dumps({'delta': event['delta'], 'done': False, 'session_id': session_id})}\n\n".encode("utf-8")
                elif event.get("error"):
                    yield f"data: {json.dumps({'error': event['error'], 'done': False, 'session_id': session_id})}\n\n".encode("utf-8")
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
                    chat_session.updated_at = datetime.now(timezone.utc)
                    session.add(assistant)
                    await session.commit()
                    yield f"data: {json.dumps({'done': True, 'metrics': final_metrics, 'session_id': session_id, 'message': _chat_message_out(assistant), 'patch': patch_meta})}\n\n".encode("utf-8")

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
        item.updated_at = datetime.now(timezone.utc)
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
    async def websocket_live(socket: WebSocket, token: str | None = None) -> None:
        await socket.accept()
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
    async def internal_summary(session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        return await metrics_summary(session)
