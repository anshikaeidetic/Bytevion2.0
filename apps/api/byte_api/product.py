from __future__ import annotations

import hashlib
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from math import ceil
from typing import Any
from uuid import uuid4

import httpx
from fastapi import (
    Depends,
    FastAPI,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
)
from fastapi.responses import RedirectResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import and_, case, delete, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from . import byte_prove, byte_receipts
from .attachments import (
    MAX_REQUEST_ATTACHMENTS,
)
from .auth import (
    ASSIGNABLE_ROLES,
    CurrentUser,
    access_token_for,
    clear_refresh_cookie,
    cookie_refresh_token,
    find_or_create_google_user,
    google_authorize_url,
    google_email_verified,
    google_exchange_code,
    google_fetch_userinfo,
    google_oauth_enabled,
    google_state_token,
    issue_refresh_token,
    login_user,
    public_org,
    public_user,
    refresh_access_token,
    require_admin,
    require_user,
    require_user_or_dev,
    revoke_refresh_token,
    set_refresh_cookie,
    signup_user,
    verify_google_state,
)
from .byte_mcp import McpClient, McpError, McpServer
from .config import get_settings
from .crypto import (
    decrypt_text,
    encrypt_text,
    new_totp_secret,
    totp_provisioning_uri,
    totp_verify,
)
from .db import get_session
from .models import (
    ByteAlias,
    ByteAttachment,
    ByteBatchJob,
    ByteChatMessage,
    ByteChatSession,
    ByteCodeProject,
    ByteContextNode,
    ByteEndpoint,
    ByteMcpServer,
    ByteModelCapabilityObservation,
    ByteModelConnection,
    ByteProviderModel,
    ByteRefreshToken,
    ByteRequest,
    ByteRunBundle,
    ByteRunTurn,
    ByteUser,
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
    normalize_adapter_profile,
    secret_profile_hint,
)
from .native_adapters import (
    default_base_url as native_default_base_url,
)
from .schemas import (
    ChatRequest,
)
from .services import (
    assert_compare_priced,
    audit,
    create_model_connection,
    delete_model_connection,
    execute_chat,
    execute_chat_stream_events,
    fetch_connection_models,
    find_connection_by_fingerprint,
    idempotency_fingerprint,
    idempotency_lookup,
    idempotency_store,
    list_model_connections,
    list_provider_models,
    metrics_summary,
    normalize_provider_secret,
    refresh_pricing_status,
    resolve_alias,
    revenue_rollup,
    rotate_model_connection_secret,
    serialize_dt,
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

class RoleUpdateIn(BaseModel):
    role: str = Field(min_length=1, max_length=40)

class MfaVerifyIn(BaseModel):
    code: str = Field(min_length=6, max_length=10)

class RetentionUpdateIn(BaseModel):
    retention_days: int = Field(ge=0, le=3650)

class RawContentRetentionUpdateIn(BaseModel):
    enabled: bool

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
    attachment_ids: list[str] = Field(default_factory=list)

class CompareRequest(BaseModel):
    messages: list[dict[str, str]] = Field(min_length=1)
    # D1 per-lane transcripts: compare turns are never persisted server-side, and the
    # two panels accumulate DIFFERENT answers -- replaying one shared history poisons
    # whichever lane didn't author it (the incident's wrong-document leg). A client
    # that tracks both panels sends each lane its own history; absent, both lanes use
    # ``messages``.
    direct_messages: list[dict[str, str]] | None = None
    byte_messages: list[dict[str, str]] | None = None
    session_id: str | None = None
    model: str = "auto"
    context_kind: str = Field(default="chat", pattern=r"^(chat|code)$")
    workspace_context: WorkspaceContextPayload | None = None
    attachment_ids: list[str] = Field(default_factory=list)

class ProveCreate(BaseModel):
    # An explicit suite of prompts to prove on, OR from_history_n to sample the org's
    # most recent user prompts. suite wins when both are given. samples_per_task is the
    # number of paired real-call replicates per task (capped at MAX_SAMPLES_PER_TASK).
    suite: list[str] = Field(default_factory=list, max_length=byte_prove.MAX_SYNC_TASKS)
    from_history_n: int | None = Field(default=None, ge=1, le=byte_prove.MAX_SYNC_TASKS)
    samples_per_task: int = Field(default=1, ge=1, le=byte_prove.MAX_SAMPLES_PER_TASK)
    model: str | None = Field(default=None, min_length=1, max_length=120)
    harness: str = Field(default="admin", min_length=1, max_length=80)
    method_ids: list[str] = Field(default_factory=lambda: ["byte_exact_work"], min_length=1, max_length=6)
    stream: bool = False

    @field_validator("suite")
    @classmethod
    def _strip_blank_prompts(cls, value: list[str]) -> list[str]:
        cleaned = [str(item).strip() for item in value if str(item).strip()]
        if len(cleaned) > byte_prove.MAX_SYNC_TASKS:
            raise ValueError(f"prove runs at most {byte_prove.MAX_SYNC_TASKS} tasks synchronously")
        return cleaned


class BatchJobCreate(BaseModel):
    model: str = Field(min_length=1, max_length=120)
    messages: list[dict[str, Any]] = Field(min_length=1, max_length=128)
    parameters: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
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
    # Default false preserves create-only behavior; admin retries can opt into an update.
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
    if mode == "byte_auto" and not payload.base_url and not configured_url and not secret_profile_hint(payload.api_key):
        raise ValueError("BYTE_GATEWAY_PROVIDER_REQUIRED")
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
    model_config = ConfigDict(extra="forbid")

    enabled: bool | None = None
    display_label: str | None = Field(default=None, max_length=240)
    input_price_per_million: float | None = Field(default=None, ge=0)
    output_price_per_million: float | None = Field(default=None, ge=0)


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
    # Exclude EVERY comparison probe (both sides); a probe (is_comparison) is a measurement, not billable
    # traffic. pricing_status is a PROOF grade, NOT a value gate: pending/stale-priced rows still carry a
    # real dollar basis (the org's real provider list prices), so they are kept — verified/pending
    # provenance is surfaced separately by _pricing_counts.
    return [row for row in rows if not bool(row.is_comparison)]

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
    raw_cost = float(row.raw_cost_usd or row.cost_usd or 0.0)
    byte_cost = float(row.byte_cost_usd or row.cost_usd or 0.0)
    forensics = _json_dict(row.forensics_json)
    client = forensics.get("client") if isinstance(forensics.get("client"), dict) else {}
    return {
        "id": row.id,
        "received_at": serialize_dt(row.created_at),
        "surface": row.surface,
        "client_integration": str(client.get("integration") or ""),
        "client_key_id": int(client.get("key_id") or 0),
        "client_key_name": str(client.get("key_name") or ""),
        "client_key_prefix": str(client.get("key_prefix") or ""),
        "client_harness": str(client.get("harness") or row.harness or ""),
        "client_model_alias": str(client.get("model_alias") or row.selected_alias or ""),
        "client_scope": client.get("scope") if isinstance(client.get("scope"), dict) else {},
        "alias": _safe_visible_ref(row.alias),
        "model": _safe_visible_ref(row.selected_alias or row.alias),
        "status": "success" if row.status == "ok" else row.status,
        "error_code": row.error_code,
        "latency_ms": row.latency_ms,
        "total_latency_ms": row.latency_ms,
        "ttft_ms": row.ttft_ms,
        "provider_latency_ms": row.provider_latency_ms,
        "byte_overhead_ms": row.byte_overhead_ms,
        "tokens_in": row.tokens_in,
        "tokens_out": row.tokens_out,
        "raw_cost_usd": raw_cost,
        "byte_cost_usd": byte_cost,
        "cost_usd": row.cost_usd,
        "savings_usd": row.savings_usd,
        "savings_pct": (row.savings_usd / raw_cost * 100.0) if raw_cost else 0.0,
        "cost_reduction_pct": row.cost_reduction_pct,
        "measurement_basis": row.measurement_basis,
        "usage_source": row.usage_source,
        "pricing_status": row.pricing_status,
        "quality_gate_state": row.quality_gate_state,
        "quality_result": row.quality_result,
        "method_family": row.method_family,
        "method_ids": [str(value) for value in _json_list(row.method_ids_json) if str(value)],
        "opportunity_state": row.opportunity_state,
        "no_opportunity_reason": row.no_opportunity_reason,
        "attribution": _json_dict(row.attribution_json),
        "baseline_alias": _safe_visible_ref(row.baseline_alias),
        "byte_alias": _safe_visible_ref(row.byte_alias or row.selected_alias),
        "endpoint_identity": row.endpoint_identity,
        "endpoint_identity_match": row.endpoint_identity_match,
        "harness": row.harness,
        "provider_call_skipped": row.provider_call_skipped,
        "cache_hit": row.provider_call_skipped,
        "cache_hit_type": "exact" if row.provider_call_skipped else None,
        "cache_layer": row.cache_layer,
        "physical_input_tokens_removed": row.physical_input_tokens_removed,
        "cache_skipped_input_tokens": row.cache_skipped_input_tokens,
        "cache_skipped_output_tokens": row.cache_skipped_output_tokens,
        "provider_cached_input_tokens": row.provider_cached_input_tokens,
        "provider_cache_write_input_tokens": row.provider_cache_write_input_tokens,
        "provider_cached_discount_usd": row.provider_cached_discount_usd,
        "coalesced_requests": row.coalesced_requests,
        "price_snapshot_id": row.price_snapshot_id,
        "input_price_per_million": row.input_price_per_million,
        "output_price_per_million": row.output_price_per_million,
        "billing_currency": row.billing_currency,
        "batch_job_id": row.batch_job_id,
        "stage_timings_ms": _json_dict(row.stage_timings_json),
        "optimization_layers": _json_list(row.optimization_layers_json),
        "forensics": forensics,
        "bcu_total": int(row.bcu_total_micro or 0) / 1_000_000.0,
        "customer_bill_usd": int(row.customer_bill_micro_usd or 0) / 1_000_000.0,
        "invoice_currency": row.invoice_currency,
    }


def _connection_out(item: ByteModelConnection, model_count: int = 0) -> dict[str, Any]:
    return {
        "id": item.id,
        "label": item.label,
        "gateway_mode": _gateway_mode_for_adapter(item.adapter_profile),
        "gateway_label": _gateway_label_for_adapter(item.adapter_profile),
        "base_url": decrypt_text(item.base_url_cipher) if item.base_url_cipher else "",
        "adapter_profile": item.adapter_profile,
        "status": item.status,
        "models_fetched": model_count,
        "last_fetch_at": serialize_dt(item.last_fetch_at) if item.last_fetch_at else None,
        "secret_last4": item.secret_last4,
        "last_error": item.last_error,
        "created_at": serialize_dt(item.created_at),
    }


def _provider_model_out(item: ByteProviderModel) -> dict[str, Any]:
    capabilities = _json_list(item.capabilities_json)
    return {
        "id": item.id,
        "connection_id": item.connection_id,
        "model_id": item.model_id,
        "byte_alias": item.byte_alias,
        "display_label": item.display_label or item.model_id,
        "enabled": item.enabled,
        "pricing_status": item.pricing_status,
        "price_snapshot_id": item.price_snapshot_id or None,
        "input_price_per_million": item.input_price_per_million,
        "output_price_per_million": item.output_price_per_million,
        "currency": item.currency,
        "context_window": item.context_window,
        "capabilities": [str(value) for value in capabilities if str(value)],
        "fetched_at": serialize_dt(item.fetched_at) if item.fetched_at else None,
        "last_verified_at": serialize_dt(item.last_verified_at) if item.last_verified_at else None,
        "created_at": serialize_dt(item.created_at),
        "updated_at": serialize_dt(item.updated_at),
    }


_ORG_ROWS_CAP = 20_000


async def _org_rows(session: AsyncSession, org_id: int, *, limit: int = _ORG_ROWS_CAP) -> list[ByteRequest]:
    result = await session.execute(
        select(ByteRequest).where(ByteRequest.org_id == org_id).order_by(ByteRequest.id.desc()).limit(max(1, int(limit)))
    )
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
    return ChatRequest(model=payload.model, messages=messages, metadata=metadata, attachment_ids=payload.attachment_ids)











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


def _batch_prefix_key(job: ByteBatchJob) -> str:
    try:
        messages = json.loads(job.messages_json or "[]")
    except (TypeError, ValueError, json.JSONDecodeError):
        messages = []
    stable_prefix = messages[:-1] if isinstance(messages, list) and messages else []
    encoded = json.dumps(
        {"model": job.model, "stable_prefix": stable_prefix},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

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
    generation = metadata.pop("_byte_generation_parameters", {})
    if not isinstance(generation, dict):
        generation = {}
    metadata.update({"batch_job_id": job.id, "slo_class": "batch", "context_kind": metadata.get("context_kind") or "chat"})
    try:
        messages = json.loads(job.messages_json or "[]")
        if not isinstance(messages, list):
            raise ValueError("BYTE_BATCH_MESSAGES_INVALID")
        content, metrics = await execute_chat(
            session,
            ChatRequest(model=job.model, messages=messages, metadata=metadata, **generation),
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
    "byte_request_method_effects",
    "byte_optimization_paired_samples",
    "byte_optimization_gate_cells",
    "byte_receipt_entries",
    "byte_receipt_checkpoints",
    "byte_run_bundles",
    "byte_workload_plans",
    "byte_verification_receipts",
    "byte_model_capability_observations",
    "byte_voice_transcripts",
    "byte_frame_fingerprints",
    "byte_image_fingerprints",
    "byte_attachments",
    "byte_batch_jobs",
    "byte_requests",
    "byte_cache_entries",
    "byte_workflow_runs",
    "byte_mcp_servers",
    "byte_client_keys",
    "byte_provider_models",
    "byte_pricing_snapshots",
    "byte_model_connections",
    "byte_aliases",
    "byte_endpoints",
]

RESET_CHILD_DELETES = {
    "byte_run_turns": "DELETE FROM byte_run_turns WHERE bundle_id IN (SELECT id FROM byte_run_bundles WHERE org_id = :org_id)",
    "byte_plan_nodes": "DELETE FROM byte_plan_nodes WHERE plan_id IN (SELECT id FROM byte_workload_plans WHERE org_id = :org_id)",
    "byte_voice_segments": "DELETE FROM byte_voice_segments WHERE transcript_id IN (SELECT id FROM byte_voice_transcripts WHERE org_id = :org_id)",
    "byte_video_segment_embeddings": "DELETE FROM byte_video_segment_embeddings WHERE attachment_id IN (SELECT id FROM byte_attachments WHERE org_id = :org_id)",
    "byte_video_keyframes": "DELETE FROM byte_video_keyframes WHERE attachment_id IN (SELECT id FROM byte_attachments WHERE org_id = :org_id)",
    "byte_video_chapters": "DELETE FROM byte_video_chapters WHERE attachment_id IN (SELECT id FROM byte_attachments WHERE org_id = :org_id)",
    "byte_video_scenes": "DELETE FROM byte_video_scenes WHERE attachment_id IN (SELECT id FROM byte_attachments WHERE org_id = :org_id)",
    "byte_image_artifacts": "DELETE FROM byte_image_artifacts WHERE attachment_id IN (SELECT id FROM byte_attachments WHERE org_id = :org_id)",
}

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
    for table, statement in RESET_CHILD_DELETES.items():
        result = await session.execute(text(statement), {"org_id": current.org_id})
        deleted[table] = int(result.rowcount or 0)
    for table in RESET_ORG_TABLES:
        result = await session.execute(text(f"DELETE FROM {table} WHERE org_id = :org_id"), {"org_id": current.org_id})
        deleted[table] = int(result.rowcount or 0)
    return deleted

def register_product_routes(app: FastAPI) -> None:
    @app.post("/api/v1/auth/signup")
    async def auth_signup(payload: AuthCreate, request: Request, response: Response, session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        if get_settings().signup_disabled:
            await audit(session, "byte.auth.signup", payload.email, request=request, status="failure", error_code="BYTE_SIGNUP_DISABLED")
            raise HTTPException(status_code=403, detail="BYTE_SIGNUP_DISABLED")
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
                email_verified=google_email_verified(profile),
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

    @app.patch("/api/v1/org/content-retention")
    async def set_org_content_retention(
        payload: RawContentRetentionUpdateIn,
        request: Request,
        current: CurrentUser = Depends(require_admin),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, Any]:
        org = await session.get(Organization, current.org_id)
        if org is None:
            raise HTTPException(status_code=404, detail="BYTE_ORG_MISSING")
        org.raw_content_retention = payload.enabled
        purged_bundles = 0
        purged_context_nodes = 0
        if not payload.enabled:
            bundle_ids = select(ByteRunBundle.id).where(
                ByteRunBundle.org_id == current.org_id
            )
            await session.execute(
                delete(ByteRunTurn).where(ByteRunTurn.bundle_id.in_(bundle_ids))
            )
            bundle_result = await session.execute(
                delete(ByteRunBundle).where(ByteRunBundle.org_id == current.org_id)
            )
            purged_bundles = int(bundle_result.rowcount or 0)
            context_nodes = list(
                (
                    await session.execute(
                        select(ByteContextNode).where(
                            ByteContextNode.org_id == current.org_id,
                            ByteContextNode.payload_cipher != "",
                        )
                    )
                ).scalars()
            )
            for node in context_nodes:
                node.payload_cipher = ""
                try:
                    metadata = json.loads(node.metadata_json or "{}")
                except (TypeError, ValueError):
                    metadata = {}
                metadata["raw_retained"] = False
                node.metadata_json = json.dumps(metadata, sort_keys=True)
            purged_context_nodes = len(context_nodes)
        await session.commit()
        await audit(
            session,
            "byte.org.raw_content_retention_changed",
            "enabled" if payload.enabled else "disabled",
            actor=current,
            request=request,
            detail={
                "enabled": payload.enabled,
                "purged_bundles": purged_bundles,
                "purged_context_nodes": purged_context_nodes,
            },
        )
        return {
            "raw_content_retention": org.raw_content_retention,
            "recording_available": get_settings().run_recorder_enabled,
            "purged_bundles": purged_bundles,
            "purged_context_nodes": purged_context_nodes,
        }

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
        workspace_seeded = False
        return {"status": "ok", "deleted": deleted, "workspace_seeded": workspace_seeded}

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
    async def dashboard_summary(
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, Any]:
        included = ByteRequest.is_comparison.is_(False)

        def count_when(condition: Any) -> Any:
            return func.coalesce(func.sum(case((and_(included, condition), 1), else_=0)), 0)

        def sum_when(column: Any, fallback: float | int = 0) -> Any:
            return func.coalesce(func.sum(case((included, column), else_=0)), fallback)

        aggregate = (
            await session.execute(
                select(
                    func.count(ByteRequest.id),
                    count_when(ByteRequest.id > 0),
                    count_when(ByteRequest.provider_call_skipped.is_(True)),
                    count_when(ByteRequest.provider_cached_input_tokens > 0),
                    count_when(ByteRequest.status == "error"),
                    sum_when(ByteRequest.tokens_in),
                    sum_when(ByteRequest.tokens_out),
                    sum_when(ByteRequest.physical_input_tokens_removed),
                    sum_when(ByteRequest.cache_skipped_input_tokens),
                    sum_when(ByteRequest.cache_skipped_output_tokens),
                    sum_when(ByteRequest.raw_cost_usd, 0.0),
                    sum_when(ByteRequest.byte_cost_usd, 0.0),
                    sum_when(ByteRequest.savings_usd, 0.0),
                    sum_when(ByteRequest.provider_cached_discount_usd, 0.0),
                    sum_when(ByteRequest.latency_ms),
                    count_when(ByteRequest.pricing_status == "verified"),
                    count_when(ByteRequest.pricing_status.in_(["pending", "stale"])),
                    count_when(ByteRequest.usage_source == "usage_untrusted"),
                    count_when(ByteRequest.harness != ""),
                    count_when(ByteRequest.method_ids_json != "[]"),
                    count_when(ByteRequest.opportunity_state == "no_safe_opportunity"),
                    count_when(
                        ByteRequest.measurement_basis.in_(
                            [
                                "provider_counted_counterfactual",
                                "provider_usage_delta",
                                "cache_skipped",
                                "paired_certified",
                                "external_billing_reconciled",
                            ]
                        )
                    ),
                    sum_when(ByteRequest.bcu_total_micro),
                ).where(ByteRequest.org_id == current.org_id)
            )
        ).one()
        (
            all_rows,
            total,
            cached,
            provider_discounted,
            errors,
            tokens_in,
            tokens_out,
            physical_removed,
            cache_skipped_in,
            cache_skipped_out,
            raw_cost,
            byte_cost,
            savings,
            provider_discount_usd,
            latency_sum,
            verified_priced,
            pricing_pending,
            usage_untrusted,
            harness_requests,
            optimized_requests,
            no_opportunity_requests,
            measured_requests,
            bcu_micro,
        ) = aggregate
        total = int(total)
        raw_cost = float(raw_cost)
        byte_cost = float(byte_cost)
        savings = float(savings)
        connections = await list_model_connections(session, current.org_id)
        enabled_models = await list_provider_models(session, current.org_id, enabled=True)
        try:
            revenue = await revenue_rollup(session, org_id=current.org_id)
        except Exception:
            revenue = {}
        total_tokens = int(tokens_in) + int(tokens_out)
        return {
            "period": "all",
            "total_requests": total,
            "comparison_requests": int(all_rows) - total,
            "providers": len(connections),
            "models": len(enabled_models),
            "served_from_cache": int(cached),
            "cache_hit_rate": round(int(cached) / total * 100.0, 2) if total else 0.0,
            "provider_discounted": int(provider_discounted),
            "provider_cached_discount_usd": float(provider_discount_usd),
            "would_have_paid_usd": raw_cost,
            "cost_raw_usd": raw_cost,
            "cost_byte_usd": byte_cost,
            "total_savings_usd": savings,
            "savings_usd": savings,
            "cost_reduction_pct": round(savings / raw_cost * 100.0, 4) if raw_cost else 0.0,
            "avg_latency_ms": int(int(latency_sum) / total) if total else 0,
            "tokens_in": int(tokens_in),
            "tokens_out": int(tokens_out),
            "physical_input_tokens_removed": int(physical_removed),
            "cache_skipped_input_tokens": int(cache_skipped_in),
            "cache_skipped_output_tokens": int(cache_skipped_out),
            "tokens_saved": int(physical_removed) + int(cache_skipped_in) + int(cache_skipped_out),
            "error_rate": round(int(errors) / total * 100.0, 2) if total else 0.0,
            "verified_priced_requests": int(verified_priced),
            "pricing_pending_requests": int(pricing_pending),
            "usage_untrusted_requests": int(usage_untrusted),
            "harness_requests": int(harness_requests),
            "harness_optimized_requests": int(optimized_requests),
            "harness_optimization_rate_pct": round(int(optimized_requests) / int(harness_requests) * 100.0, 2)
            if int(harness_requests)
            else 0.0,
            "no_safe_opportunity_requests": int(no_opportunity_requests),
            "measured_savings_requests": int(measured_requests),
            "effective_price_per_mtok": round(byte_cost / (total_tokens / 1_000_000.0), 4) if total_tokens else 0.0,
            "bcu_total": round(int(bcu_micro) / 1_000_000.0, 6),
            "revenue": revenue,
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
        # Bounds are since-inclusive and until-exclusive; limit retains the newest buckets.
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
                    max(0, int(item.physical_input_tokens_removed or 0))
                    + max(0, int(item.cache_skipped_input_tokens or 0))
                    + max(0, int(item.cache_skipped_output_tokens or 0))
                    for item in items
                ),
                "physical_input_tokens_removed": sum(max(0, int(item.physical_input_tokens_removed or 0)) for item in items),
                "cache_skipped_input_tokens": sum(max(0, int(item.cache_skipped_input_tokens or 0)) for item in items),
                "cache_skipped_output_tokens": sum(max(0, int(item.cache_skipped_output_tokens or 0)) for item in items),
                "cost_raw_usd": sum(item.raw_cost_usd for item in priced_items),
                "cost_byte_usd": sum(item.byte_cost_usd for item in priced_items),
                "savings_usd": sum(item.savings_usd for item in priced_items),
                "would_have_paid_usd": sum(item.raw_cost_usd for item in priced_items),
                "provider_discounted": sum(1 for item in items if int(item.provider_cached_input_tokens or 0) > 0),
                "provider_cached_discount_usd": sum(float(item.provider_cached_discount_usd or 0.0) for item in priced_items),
                "pricing_pending": sum(1 for item in items if item.pricing_status in {"pending", "stale"}),
                "avg_latency_ms": int(sum(item.latency_ms for item in items) / total) if total else 0,
                "cache_hit_rate": round((cached / total) * 100, 2) if total else 0,
                # The admin usage table renders BCU and bill columns per bucket. Money columns are integer micro-units on
                # the row (billable rows only — free/dev/compare-probe rows are 0-BCU by contract).
                "bcu_total": sum(int(getattr(item, "bcu_total_micro", 0) or 0) for item in items if getattr(item, "billable", True)) / 1_000_000.0,
                "customer_bill_usd": sum(int(getattr(item, "customer_bill_micro_usd", 0) or 0) for item in items if getattr(item, "billable", True)) / 1_000_000.0,
            })
        if limit is not None and len(series) > limit:
            series = series[-limit:]
        return {"granularity": granularity, "series": series}

    @app.get("/api/v1/requests/{request_id}")
    async def request_detail(
        request_id: int,
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, Any]:
        row = await session.get(ByteRequest, request_id)
        if row is None or row.org_id != current.org_id:
            raise HTTPException(status_code=404, detail="BYTE_REQUEST_NOT_FOUND")
        detail = _request_summary(row)
        raw_cost = float(row.raw_cost_usd or row.cost_usd or 0.0)
        byte_cost = float(row.byte_cost_usd or row.cost_usd or 0.0)
        savings = float(row.savings_usd or 0.0)
        stages = _json_dict(row.stage_timings_json)
        detail["pipeline_breakdown_ms"] = stages or {
            "provider": max(0, int(row.provider_latency_ms or row.latency_ms)),
            "byte_overhead": max(0, int(row.byte_overhead_ms)),
        }
        detail["cost"] = {
            "raw_usd": round(raw_cost, 8),
            "byte_usd": round(byte_cost, 8),
            "savings_usd": round(savings, 8),
            "savings_pct": round(savings / raw_cost * 100.0, 4) if raw_cost else 0.0,
            "measurement_basis": row.measurement_basis,
        }
        detail["tokens"] = {
            "in": int(row.tokens_in or 0),
            "out": int(row.tokens_out or 0),
            "total": int(row.tokens_in or 0) + int(row.tokens_out or 0),
            "physical_input_removed": int(row.physical_input_tokens_removed or 0),
            "cache_skipped_input": int(row.cache_skipped_input_tokens or 0),
            "cache_skipped_output": int(row.cache_skipped_output_tokens or 0),
            "provider_cached_input": int(row.provider_cached_input_tokens or 0),
            "provider_cache_write_input": int(row.provider_cache_write_input_tokens or 0),
        }
        detail["latency"] = {
            "total_ms": int(row.latency_ms or 0),
            "ttft_ms": int(row.ttft_ms or 0),
            "provider_ms": int(row.provider_latency_ms or 0),
            "byte_overhead_ms": int(row.byte_overhead_ms or 0),
        }
        detail["cache"] = {
            "layer": row.cache_layer or "miss",
            "served_from_cache": bool(row.provider_call_skipped),
            "provider_cached_input_tokens": int(row.provider_cached_input_tokens or 0),
            "provider_cache_write_input_tokens": int(row.provider_cache_write_input_tokens or 0),
            "provider_cached_discount_usd": float(row.provider_cached_discount_usd or 0.0),
        }
        detail["layers"] = _json_list(row.optimization_layers_json)
        detail["forensics"] = _json_dict(row.forensics_json)
        return detail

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
        # sign the payload with the per-org key for offline verification.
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
                model_alias=payload.model,
                harness=payload.harness,
                method_ids=payload.method_ids,
                stream=payload.stream,
            )
        except LookupError:
            raise HTTPException(status_code=400, detail="BYTE_PROVE_NEEDS_MODEL: connect and enable at least one priced model before proving")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        await session.commit()
        return envelope

    @app.get("/api/v1/cache/stats")
    async def cache_stats(current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        rows = await _org_rows(session, current.org_id)
        exact_hits = [row for row in rows if bool(row.provider_call_skipped)]
        provider_hits = [row for row in rows if int(row.provider_cached_input_tokens or 0) > 0]
        trusted = [
            row
            for row in rows
            if row.measurement_basis
            in {
                "provider_counted_counterfactual",
                "provider_usage_delta",
                "cache_skipped",
                "paired_certified",
                "external_billing_reconciled",
            }
            and row.usage_source != "usage_untrusted"
            and row.endpoint_identity_match
        ]
        return {
            "requests": len(rows),
            "trusted_requests": len(trusted),
            "exact_reuse_requests": len(exact_hits),
            "provider_prefix_cache_requests": len(provider_hits),
            "exact_reuse_rate_pct": round((len(exact_hits) / len(rows)) * 100.0, 2) if rows else 0.0,
            "provider_prefix_cache_rate_pct": round((len(provider_hits) / len(rows)) * 100.0, 2) if rows else 0.0,
            "cache_skipped_input_tokens": sum(max(0, int(row.cache_skipped_input_tokens or 0)) for row in exact_hits),
            "cache_skipped_output_tokens": sum(max(0, int(row.cache_skipped_output_tokens or 0)) for row in exact_hits),
            "provider_cached_input_tokens": sum(max(0, int(row.provider_cached_input_tokens or 0)) for row in provider_hits),
            "measured_savings_usd": round(
                sum(float(row.savings_usd or 0.0) for row in trusted),
                8,
            ),
        }

    @app.get("/api/v1/costs/breakdown")
    async def costs_breakdown(current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        rows = await _org_rows(session, current.org_id)
        priced_rows = _financial_rows(rows)
        raw = sum(row.raw_cost_usd for row in priced_rows)
        byte = sum(row.byte_cost_usd for row in priced_rows)
        saved = sum(row.savings_usd for row in priced_rows)
        by_model: dict[str, dict[str, Any]] = {}
        by_measurement_basis: dict[str, float] = {}
        by_method: dict[str, float] = {}
        for row in priced_rows:
            model = _safe_visible_ref(row.selected_alias or row.alias or "byte")
            item = by_model.setdefault(model, {"model": model, "raw_usd": 0.0, "byte_usd": 0.0, "saved_usd": 0.0})
            item["raw_usd"] += row.raw_cost_usd
            item["byte_usd"] += row.byte_cost_usd
            item["saved_usd"] += row.savings_usd
            basis = row.measurement_basis or "none"
            by_measurement_basis[basis] = by_measurement_basis.get(basis, 0.0) + float(row.savings_usd or 0.0)
            attribution = _json_dict(row.attribution_json)
            methods = attribution.get("methods") if isinstance(attribution.get("methods"), dict) else {}
            for method_id, effect in methods.items():
                if not isinstance(effect, dict):
                    continue
                measured = float(effect.get("measured_savings_usd") or 0.0)
                by_method[str(method_id)] = by_method.get(str(method_id), 0.0) + measured
        return {
            "total_raw_usd": raw,
            "total_byte_usd": byte,
            "total_savings_usd": saved,
            "savings_pct": round((saved / raw) * 100, 2) if raw else 0,
            "by_measurement_basis": by_measurement_basis,
            "by_method": by_method,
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
            # re-register, so return the existing server 200
            # instead of the hard 400. With upsert requested, a name collision with DIFFERENT
            # url/headers updates the server in place;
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
        connection_out = _connection_out(connection, len(connection_models))
        body: dict[str, Any] = {
            **connection_out,
            "connection": connection_out,
            "models": [_provider_model_out(model) for model in connection_models],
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
            # and warn; the user can retry from the provider diagnostics action in admin.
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
        return {
            **result,
            "connection": _connection_out(connection, sum(1 for item in models if item.connection_id == connection_id)),
            "models": [_provider_model_out(item) for item in models if item.connection_id == connection_id],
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
        return {"models": [_provider_model_out(item) for item in models]}

    @app.patch("/api/v1/models/{model_id}")
    async def patch_model(model_id: int, payload: ProviderModelPatch, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        try:
            item = await update_provider_model(
                session,
                current.org_id,
                model_id,
                enabled=payload.enabled,
                display_label=payload.display_label,
                input_price_per_million=payload.input_price_per_million,
                output_price_per_million=payload.output_price_per_million,
            )
        except LookupError:
            raise HTTPException(status_code=404, detail="BYTE_MODEL_NOT_FOUND")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        # Enabling an unpriced/pending model self-heals its pricing now (off the hot path) so it
        # shows priced in the portal and bills/saves correctly on the first request -- an unpriced
        # model makes byte_cost and would-have-paid both 0 (zero savings). Best-effort.
        if bool(getattr(item, "enabled", False)) and float(getattr(item, "input_price_per_million", 0.0) or 0.0) <= 0.0 and str(getattr(item, "pricing_status", "") or "") != "verified":
            try:
                await refresh_pricing_status(session, current.org_id)
                item = await session.get(type(item), item.id) or item
            except Exception:
                pass
        return _provider_model_out(item)

    @app.post("/api/v1/pricing/refresh")
    async def pricing_refresh(current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        if current.role not in {"owner", "admin"}:
            raise HTTPException(status_code=403, detail="BYTE_ADMIN_REQUIRED")
        return await refresh_pricing_status(session, current.org_id)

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
        metadata = dict(payload.metadata or {})
        metadata["_byte_generation_parameters"] = dict(payload.parameters or {})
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
    async def submit_batch(
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, Any]:
        jobs = list(
            (
                await session.execute(
                    select(ByteBatchJob)
                    .where(
                        ByteBatchJob.org_id == current.org_id,
                        ByteBatchJob.status == "queued",
                    )
                    .order_by(ByteBatchJob.created_at.asc())
                    .limit(50)
                )
            ).scalars()
        )
        indexed_jobs = list(enumerate(jobs))
        grouped_jobs = sorted(
            indexed_jobs,
            key=lambda item: (_batch_prefix_key(item[1]), item[0]),
        )
        completed: list[dict[str, Any] | None] = [None] * len(jobs)
        for original_index, job in grouped_jobs:
            completed_job = await _run_batch_job(session, job, current.org_id)
            completed[original_index] = (
                {
                    "id": completed_job.id,
                    "status": completed_job.status,
                    "request_id": completed_job.request_id or None,
                }
            )
        return {
            "submitted": len(jobs),
            "completed": sum(1 for item in completed if item and item["status"] == "completed"),
            "failed": sum(1 for item in completed if item and item["status"] == "failed"),
            "prefix_groups": len({_batch_prefix_key(job) for job in jobs}),
            "jobs": [item for item in completed if item is not None],
        }

    @app.post("/api/v1/compare/chat")
    async def compare_chat(
        payload: CompareRequest,
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
    ) -> StreamingResponse:
        from .exact_benchmark import run_exact_pair
        from .models import ByteOptimizationPairedSample

        requested_model = str(payload.model or "auto")
        if requested_model in {"", "auto"}:
            aliases = list(
                (
                    await session.execute(
                        select(ByteAlias)
                        .where(ByteAlias.org_id == current.org_id, ByteAlias.enabled.is_(True))
                        .order_by(ByteAlias.id.asc())
                        .limit(2)
                    )
                ).scalars()
            )
            if not aliases:
                raise HTTPException(status_code=404, detail="BYTE_ALIAS_NOT_CONFIGURED")
            if len(aliases) != 1:
                raise HTTPException(status_code=400, detail="BYTE_MODEL_SCOPE_REQUIRED")
            model_alias = aliases[0].alias
        else:
            alias, _endpoint = await resolve_alias(session, requested_model, org_id=current.org_id)
            model_alias = alias.alias

        exact_payload = payload.model_copy(
            update={
                "model": model_alias,
                "direct_messages": None,
                "byte_messages": None,
            }
        )
        chat = _chat_request_for_compare(exact_payload, byte_side=True).model_copy(
            update={
                "temperature": 0.0,
                "stream": False,
                "metadata": {
                    **dict(_chat_request_for_compare(exact_payload, byte_side=True).metadata or {}),
                    "_byte_client": {
                        "harness": "admin",
                        "integration": "admin-compare",
                        "model_alias": model_alias,
                    },
                },
            }
        )

        async def event_stream() -> AsyncIterator[bytes]:
            yield f"data: {json.dumps({'panel': 'direct', 'started': True})}\n\n".encode()
            yield f"data: {json.dumps({'panel': 'byte', 'started': True})}\n\n".encode()
            try:
                result = await run_exact_pair(
                    session,
                    current.org_id,
                    request=chat,
                    method_id="byte_exact_work",
                    harness="admin",
                    api_surface="chat",
                )
                sample = (
                    await session.execute(
                        select(ByteOptimizationPairedSample).where(
                            ByteOptimizationPairedSample.pair_id == str(result["pair_id"])
                        )
                    )
                ).scalar_one()
                direct_output = str(result.get("direct_output") or "")
                byte_output = str(result.get("byte_output") or "")
                for index in range(0, max(len(direct_output), len(byte_output)), 96):
                    if index < len(direct_output):
                        yield f"data: {json.dumps({'panel': 'direct', 'delta': direct_output[index:index + 96]})}\n\n".encode()
                    if index < len(byte_output):
                        yield f"data: {json.dumps({'panel': 'byte', 'delta': byte_output[index:index + 96]})}\n\n".encode()

                direct_cost = float(sample.direct_cost_usd or 0.0)
                byte_cost = float(sample.byte_cost_usd or 0.0)
                direct_latency = float(sample.direct_latency_ms or 0.0)
                byte_latency = float(sample.byte_latency_ms or 0.0)
                quality = dict(result.get("accuracy") or {})
                quality_state = str(quality.get("quality_state") or "not_measured")
                summary = {
                    "compare_pair_id": sample.pair_id,
                    "compare_mode": "exact_endpoint",
                    "direct_model_alias": model_alias,
                    "byte_model_alias": model_alias,
                    "direct_cost_usd": direct_cost,
                    "byte_cost_usd": byte_cost,
                    "savings_usd": direct_cost - byte_cost if sample.eligible else 0.0,
                    "cost_movement_usd": byte_cost - direct_cost,
                    "signed_cost_delta_usd": byte_cost - direct_cost,
                    "direct_latency_ms": direct_latency,
                    "byte_latency_ms": byte_latency,
                    "latency_movement_ms": byte_latency - direct_latency,
                    "latency_saved_ms": direct_latency - byte_latency,
                    "direct_ttft_ms": float(sample.direct_ttft_ms or 0.0),
                    "byte_ttft_ms": float(sample.byte_ttft_ms or 0.0),
                    "verifier_state": quality_state,
                    "dominance_status": str(result.get("dominance") or "neutral"),
                    "method_family": "exact_endpoint",
                    "method_id": "byte_exact_work",
                    "measurement_basis": sample.measurement_basis,
                    "opportunity_state": "eligible" if sample.eligible else "no_safe_opportunity",
                    "no_opportunity_reason": sample.no_opportunity_reason,
                    "endpoint_identity_match": bool(sample.endpoint_identity_match),
                    "usage_trusted": bool(result.get("usage_trusted")),
                    "quality_result": quality,
                }
                direct_metrics = {
                    "compare_pair_id": sample.pair_id,
                    "model_alias": model_alias,
                    "cost_usd": direct_cost,
                    "latency_ms": direct_latency,
                    "ttft_ms": float(sample.direct_ttft_ms or 0.0),
                    "tokens_in": int(sample.direct_input_tokens or 0),
                    "tokens_out": int(sample.direct_output_tokens or 0),
                    "status": "error" if result.get("error") else "ok",
                    "compare_summary": summary,
                }
                byte_metrics = {
                    "compare_pair_id": sample.pair_id,
                    "model_alias": model_alias,
                    "cost_usd": byte_cost,
                    "byte_cost_usd": byte_cost,
                    "raw_cost_usd": direct_cost,
                    "savings_usd": summary["savings_usd"],
                    "latency_ms": byte_latency,
                    "ttft_ms": float(sample.byte_ttft_ms or 0.0),
                    "tokens_in": int(sample.byte_input_tokens or 0),
                    "tokens_out": int(sample.byte_output_tokens or 0),
                    "status": "error" if result.get("error") else "ok",
                    "quality_guard_state": quality_state,
                    "method_family": "exact_endpoint",
                    "opportunity_state": summary["opportunity_state"],
                    "compare_summary": summary,
                }
                yield f"data: {json.dumps({'panel': 'direct', 'done': True, 'metrics': direct_metrics}, default=str)}\n\n".encode()
                yield f"data: {json.dumps({'panel': 'byte', 'done': True, 'metrics': byte_metrics}, default=str)}\n\n".encode()
            except (LookupError, ValueError) as exc:
                code = str(exc) or "BYTE_COMPARE_FAILED"
                yield f"data: {json.dumps({'panel': 'direct', 'done': True, 'error': code})}\n\n".encode()
                yield f"data: {json.dumps({'panel': 'byte', 'done': True, 'error': code})}\n\n".encode()

        return StreamingResponse(event_stream(), media_type="text/event-stream")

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
            raise HTTPException(status_code=404, detail=detail)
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

    @app.get("/api/v1/internal/summary")
    async def internal_summary(current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        # Signed-in callers only, scoped to their own org: this aggregates request counts,
        # revenue, and module figures, so it must never serve anonymous or cross-org reads.
        return await metrics_summary(session, org_id=current.org_id)
