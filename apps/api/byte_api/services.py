from __future__ import annotations

import asyncio
import contextlib
import copy
import dataclasses
import hashlib
import json
import logging
import re
import subprocess
import threading
import time
import unicodedata
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
from sqlalchemy import delete, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from . import byte_bcu, byte_recorder, money
from .attachments import AttachmentNotReady
from .brand import scan_brand
from .byte_attest import sign_for_org as byte_attest_sign
from .byte_utils import (
    CACHE_COLLISION_TERMS,
    VOLATILE_CACHE_TERMS,
    approx_tokens,
    billing_period_end,
    normalize_tool_message_pairing,
    usage_count,
)
from .config import get_settings
from .context_persistence import (
    derive_context_session_id,
    register_context_lineage,
    schedule_context_persistence,
)
from .context_policy import apply_payload_methods, automatic_policy_flags
from .crypto import (
    decrypt_text,
    encrypt_text,
    hash_client_key,
    new_client_key,
)
from .exact_optimization import (
    METHOD_REGISTRY,
    METHOD_VERSION,
    GateDimensions,
    MethodActivation,
    active_methods_for_cell,
    capture_direct_payload,
    current_exact_measurement,
    demote_method_activations,
    endpoint_capability_fingerprint,
    endpoint_identity,
    gate_dimensions,
    initial_method_effects,
    method_supports_request,
    payload_hash,
    preflight_budget_ms,
    validate_provider_usage,
    validate_task_output,
)
from .gemini_cache import cached_content_for_payload, schedule_cached_content
from .models import (
    ByteAlias,
    ByteAuditEvent,
    ByteBcuRateCard,
    ByteBillingInvoice,
    ByteCacheEntry,
    ByteClientKey,
    ByteEndpoint,
    ByteIdempotency,
    ByteModelConnection,
    BytePlan,
    BytePlanNode,
    BytePricingSnapshot,
    ByteProviderModel,
    ByteRequest,
    ByteRequestMethodEffect,
    ByteSeat,
    ByteSubscription,
    ByteToolEvent,
    ByteUsageLedger,
    ByteUsageMeter,
    ByteWebhookEvent,
    ByteWorkflowRun,
    ByteWorkloadPlan,
    Organization,
)
from .native_adapters import (
    BYTE_AUTO,
    BYTE_AZURE,
    BYTE_COMPATIBLE,
    BYTE_PRIVATE,
    BYTE_REASONING,
    ByteNativeError,
    normalize_adapter_profile,
    secret_profile_hint,
    url_profile_hint,
)
from .native_adapters import (
    complete as native_complete,
)
from .native_adapters import (
    default_base_url as native_default_base_url,
)
from .native_adapters import (
    list_models as native_list_models,
)
from .native_adapters import (
    stream as native_stream,
)
from .native_envelope import (
    NativeRequestEnvelope,
    capability_signature,
    endpoint_contract_hash,
    semantic_proof_hash,
)
from .optimization_runtime import (
    accrue_usage_meter_atomic as _accrue_usage_meter_atomic,
)
from .provider_capabilities import (
    cached_input_price_ratio,
    capabilities_for,
    is_non_chat_model,
    prompt_cache_control,
)
from .schemas import ChatRequest

logger = logging.getLogger("byte_api.services")

_sidecar_process: subprocess.Popen[bytes] | None = None

_SLO_LOCK = asyncio.Lock()

_SLO_INFLIGHT: dict[str, dict[str, Any]] = {}

_STREAM_INFLIGHT: dict[str, dict[str, Any]] = {}

async def ensure_org(session: AsyncSession) -> Organization:
    result = await session.execute(select(Organization).order_by(Organization.id).limit(1))
    org = result.scalar_one_or_none()
    if org:
        return org
    org = Organization(name="Byte Workspace")
    session.add(org)
    await session.commit()
    await session.refresh(org)
    return org

async def audit(
    session: AsyncSession,
    action: str,
    target: str = "",
    *,
    actor: Any = None,
    org_id: int | None = None,
    request: Any = None,
    status: str = "ok",
    error_code: str = "",
    detail: dict[str, Any] | None = None,
) -> None:
    """Append an immutable audit row. Captures actor + request context when provided;
    keyword args are optional so the many internal positional callers are unchanged."""
    if org_id is not None:
        resolved_org = org_id
    elif actor is not None and getattr(actor, "org_id", None) is not None:
        resolved_org = actor.org_id
    else:
        resolved_org = (await ensure_org(session)).id
    ip = ""
    user_agent = ""
    method = ""
    path = ""
    if request is not None:
        client = getattr(request, "client", None)
        ip = getattr(client, "host", "") or ""
        try:
            user_agent = (request.headers.get("user-agent") or "")[:320]
            method = request.method
            path = request.url.path
        except AttributeError:
            pass
    session.add(
        ByteAuditEvent(
            org_id=resolved_org,
            action=action,
            target=(target or "")[:160],
            user_id=(getattr(actor, "id", "") or "") if actor is not None else "",
            actor_email=(getattr(actor, "email", "") or "") if actor is not None else "",
            ip_address=ip[:64],
            user_agent=user_agent,
            method=method[:10],
            path=path[:240],
            status=status[:20],
            error_code=error_code[:80],
            detail_json=(json.dumps(detail, default=str)[:4000] if detail else ""),
        )
    )
    await session.commit()

SAME_ENDPOINT_RETRYABLE_ERRORS = {"BYTE_NATIVE_UNAVAILABLE", "BYTE_NATIVE_REQUEST_FAILED", "BYTE_NATIVE_RATE_LIMITED", "BYTE_NATIVE_EMPTY_RESPONSE"}

def _decrypt_or_empty(value: str) -> str:
    if not value:
        return ""
    try:
        return decrypt_text(value)
    except Exception:
        return ""

def serialize_dt(value: Any) -> str:
    return value.isoformat() if hasattr(value, "isoformat") else str(value)

def request_cost(tokens_in: int, tokens_out: int, alias: ByteAlias) -> float:
    return ((tokens_in / 1_000_000) * alias.input_price_per_million) + ((tokens_out / 1_000_000) * alias.output_price_per_million)

def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()

def _alias_slug(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", value.strip().lower()).strip("-")
    return slug[:72] or "model"

def _provider_alias_slug(model_id: str, display_label: str) -> str:
    lowered = model_id.lower()
    if lowered in _model_pricing_catalog():
        return _alias_slug(display_label)
    return f"model-{_sha256_text(model_id)[:10]}"

def _coerce_price(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if numeric >= 0 else None

def _first_price(sources: list[dict[str, Any]], keys: tuple[str, ...], multiplier: float = 1.0) -> float | None:
    for source in sources:
        for key in keys:
            price = _coerce_price(source.get(key))
            if price is not None:
                return price * multiplier
    return None

def _first_available_price(attempts: tuple[float | None, ...]) -> float | None:
    for price in attempts:
        if price is not None:
            return price
    return None

def _from_codes(codes: list[int]) -> str:
    return "".join(chr(code) for code in codes)

def _model_pricing_catalog() -> dict[str, dict[str, Any]]:
    # Keep public context-window values aligned with runtime token accounting.
    from .byte_tokenizer import model_window as _catalog_window

    deepseek_v4_flash = _from_codes([100, 101, 101, 112, 115, 101, 101, 107, 45, 118, 52, 45, 102, 108, 97, 115, 104])
    deepseek_v4_pro = _from_codes([100, 101, 101, 112, 115, 101, 101, 107, 45, 118, 52, 45, 112, 114, 111])
    deepseek_chat = _from_codes([100, 101, 101, 112, 115, 101, 101, 107, 45, 99, 104, 97, 116])
    deepseek_reasoner = _from_codes([100, 101, 101, 112, 115, 101, 101, 107, 45, 114, 101, 97, 115, 111, 110, 101, 114])
    return {
        deepseek_v4_flash: {
            "display_label": deepseek_v4_flash,
            "input_price_per_million": 0.14,
            "output_price_per_million": 0.28,
            "context_window": _catalog_window(deepseek_v4_flash),
        },
        deepseek_v4_pro: {
            "display_label": deepseek_v4_pro,
            "input_price_per_million": 0.435,
            "output_price_per_million": 0.87,
            "context_window": _catalog_window(deepseek_v4_pro),
        },
        deepseek_chat: {
            "display_label": deepseek_chat,
            "input_price_per_million": 0.14,
            "output_price_per_million": 0.28,
            "context_window": _catalog_window(deepseek_chat),
        },
        deepseek_reasoner: {
            "display_label": deepseek_reasoner,
            "input_price_per_million": 0.14,
            "output_price_per_million": 0.28,
            "context_window": _catalog_window(deepseek_reasoner),
        },
    }

def _pricing_from_model_payload(item: dict[str, Any]) -> tuple[float | None, float | None, str]:
    pricing = item.get("pricing") if isinstance(item.get("pricing"), dict) else {}
    sources: list[dict[str, Any]] = [item, pricing]
    input_million_keys = (
        "input_per_1m",
        "input_price_per_1m",
        "input_price_per_million",
        "input_cost_per_million",
        "prompt_per_1m",
        "prompt_price_per_1m",
        "prompt_price_per_million",
        "prompt_cost_per_million",
    )
    output_million_keys = (
        "output_per_1m",
        "output_price_per_1m",
        "output_price_per_million",
        "output_cost_per_million",
        "completion_per_1m",
        "completion_price_per_1m",
        "completion_price_per_million",
        "completion_cost_per_million",
    )
    input_thousand_keys = (
        "input_per_1k",
        "input_price_per_1k",
        "input_cost_per_1k",
        "input_cost_per_1k_tokens",
        "prompt_per_1k",
        "prompt_price_per_1k",
        "prompt_cost_per_1k",
        "prompt_cost_per_1k_tokens",
    )
    output_thousand_keys = (
        "output_per_1k",
        "output_price_per_1k",
        "output_cost_per_1k",
        "output_cost_per_1k_tokens",
        "completion_per_1k",
        "completion_price_per_1k",
        "completion_cost_per_1k",
        "completion_cost_per_1k_tokens",
    )
    input_token_keys = (
        "input_cost_per_token",
        "input_price_per_token",
        "prompt_cost_per_token",
        "prompt_price_per_token",
    )
    output_token_keys = (
        "output_cost_per_token",
        "output_price_per_token",
        "completion_cost_per_token",
        "completion_price_per_token",
    )
    pricing_input_token_keys = (*input_token_keys, "prompt", "input", "prompt_price", "input_price")
    pricing_output_token_keys = (*output_token_keys, "completion", "output", "completion_price", "output_price")
    input_price = _first_available_price(
        (
            _first_price(sources, input_million_keys),
            _first_price(sources, input_thousand_keys, 1_000.0),
            _first_price([item], input_token_keys, 1_000_000.0),
            _first_price([pricing], pricing_input_token_keys, 1_000_000.0),
        )
    )
    output_price = _first_available_price(
        (
            _first_price(sources, output_million_keys),
            _first_price(sources, output_thousand_keys, 1_000.0),
            _first_price([item], output_token_keys, 1_000_000.0),
            _first_price([pricing], pricing_output_token_keys, 1_000_000.0),
        )
    )
    currency = str(pricing.get("currency") or item.get("currency") or "USD").upper()[:8]
    return input_price, output_price, currency or "USD"

def _cached_pricing_from_model_payload(item: dict[str, Any]) -> float | None:
    """Read cached-input price per million from common registry fields."""
    pricing = item.get("pricing") if isinstance(item.get("pricing"), dict) else {}
    sources: list[dict[str, Any]] = [item, pricing]
    return _first_available_price(
        (
            _first_price(sources, ("cached_input_per_1m", "cached_input_price_per_million", "cache_read_price_per_million")),
            _first_price(sources, ("cache_read_input_token_cost", "cached_input_cost_per_token", "cache_read_cost_per_token"), 1_000_000.0),
            _first_price([pricing], ("input_cache_read", "cache_read"), 1_000_000.0),
        )
    )

def _normalize_model_payload(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, dict):
        raw_items = payload.get("data") or payload.get("models") or payload.get("items") or []
    elif isinstance(payload, list):
        raw_items = payload
    else:
        raw_items = []
    normalized: list[dict[str, Any]] = []
    for raw in raw_items:
        if isinstance(raw, str):
            item: dict[str, Any] = {"id": raw}
        elif isinstance(raw, dict):
            item = dict(raw)
        else:
            continue
        model_id = str(item.get("id") or item.get("model") or item.get("name") or "").strip()
        if not model_id:
            continue
        input_price, output_price, currency = _pricing_from_model_payload(item)
        catalog = _model_pricing_catalog().get(model_id.lower())
        if catalog and (input_price is None or output_price is None):
            input_price = float(catalog["input_price_per_million"])
            output_price = float(catalog["output_price_per_million"])
            currency = "USD"
        capabilities = item.get("capabilities") or item.get("supportedGenerationMethods")
        if not isinstance(capabilities, list):
            capabilities = []
        context_window = item.get("context_window") or item.get("context_length") or item.get("max_context") or item.get("max_tokens") or item.get("inputTokenLimit") or 0
        try:
            context_value = int(context_window)
        except (TypeError, ValueError):
            context_value = 0
        if catalog and context_value <= 0:
            context_value = int(catalog["context_window"])
        normalized.append(
            {
                "model_id": model_id,
                "display_label": str(item.get("label") or item.get("display_name") or item.get("displayName") or (catalog or {}).get("display_label") or model_id),
                "input_price_per_million": input_price,
                "output_price_per_million": output_price,
                "currency": currency,
                "context_window": max(0, context_value),
                "capabilities": [str(value) for value in capabilities[:20]],
                "raw": item,
            }
        )
    return normalized

def _model_pricing_source_urls() -> list[str]:
    settings = get_settings()
    if not getattr(settings, "model_pricing_public_lookup_enabled", True):
        return []
    configured = [value for value in getattr(settings, "model_pricing_source_urls", []) if value]
    defaults = [
        _from_codes([104, 116, 116, 112, 115, 58, 47, 47, 111, 112, 101, 110, 114, 111, 117, 116, 101, 114, 46, 97, 105, 47, 97, 112, 105, 47, 118, 49, 47, 109, 111, 100, 101, 108, 115]),
        _from_codes(
            [
                104,
                116,
                116,
                112,
                115,
                58,
                47,
                47,
                114,
                97,
                119,
                46,
                103,
                105,
                116,
                104,
                117,
                98,
                117,
                115,
                101,
                114,
                99,
                111,
                110,
                116,
                101,
                110,
                116,
                46,
                99,
                111,
                109,
                47,
                66,
                101,
                114,
                114,
                105,
                65,
                73,
                47,
                108,
                105,
                116,
                101,
                108,
                108,
                109,
                47,
                109,
                97,
                105,
                110,
                47,
                109,
                111,
                100,
                101,
                108,
                95,
                112,
                114,
                105,
                99,
                101,
                115,
                95,
                97,
                110,
                100,
                95,
                99,
                111,
                110,
                116,
                101,
                120,
                116,
                95,
                119,
                105,
                110,
                100,
                111,
                119,
                46,
                106,
                115,
                111,
                110,
            ]
        ),
    ]
    return _unique_urls([*configured, *defaults])

def _lookup_key_variants(value: Any, *, transformed: bool = False) -> set[str]:
    text = str(value or "").strip().lower()
    if not text:
        return set()
    raw = re.sub(r"\s+", "", text)
    slug = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    variants = {raw, slug}
    if raw.startswith("models/"):
        variants.update(_lookup_key_variants(raw.removeprefix("models/"), transformed=True))
    if raw.endswith(":free"):
        variants.update(_lookup_key_variants(raw[:-5], transformed=True))
    for delimiter in ("/", ":"):
        if delimiter in raw:
            suffix = raw.rsplit(delimiter, 1)[-1]
            if suffix not in {"free", "latest"}:
                variants.update(_lookup_key_variants(suffix, transformed=True))
    return {item for item in variants if item and (not transformed or len(item) >= 4)}

def _model_lookup_keys(*values: Any) -> set[str]:
    keys: set[str] = set()
    for value in values:
        keys.update(_lookup_key_variants(value))
    return keys

def _public_pricing_entries(source_url: str, payload: Any) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    if isinstance(payload, dict) and isinstance(payload.get("data"), list):
        raw_items: list[tuple[str, Any]] = [("", item) for item in payload.get("data", [])]
    elif isinstance(payload, dict) and isinstance(payload.get("models"), list):
        raw_items = [("", item) for item in payload.get("models", [])]
    elif isinstance(payload, dict):
        raw_items = [(str(key), value) for key, value in payload.items()]
    elif isinstance(payload, list):
        raw_items = [("", item) for item in payload]
    else:
        raw_items = []
    for fallback_id, raw in raw_items:
        if isinstance(raw, str):
            item: dict[str, Any] = {"id": raw}
        elif isinstance(raw, dict):
            item = dict(raw)
        else:
            continue
        model_id = str(item.get("id") or item.get("model") or fallback_id).strip()
        if not model_id:
            continue
        item["id"] = model_id
        input_price, output_price, currency = _pricing_from_model_payload(item)
        if input_price is None or output_price is None:
            continue
        keys = _model_lookup_keys(
            model_id,
            item.get("name"),
            item.get("label"),
            item.get("display_name"),
            item.get("canonical_slug"),
        )
        if not keys:
            continue
        context_window = item.get("context_window") or item.get("context_length") or item.get("max_input_tokens") or item.get("max_tokens") or 0
        try:
            context_value = int(context_window)
        except (TypeError, ValueError):
            context_value = 0
        cached_input_price = _cached_pricing_from_model_payload(item)
        entries.append(
            {
                "model_id": model_id,
                "display_label": str(item.get("name") or item.get("label") or item.get("display_name") or model_id),
                "input_price_per_million": float(input_price),
                "output_price_per_million": float(output_price),
                "cached_input_price_per_million": float(cached_input_price) if cached_input_price is not None else None,
                "currency": currency,
                "context_window": max(0, context_value),
                "source_url": source_url,
                "source_type": "public_registry",
                "source_label": "Byte Model Registry",
                "confidence": 0.82,
                "expires_days": 1,
                "raw": item,
                "keys": keys,
            }
        )
    return entries

async def resolve_public_model_pricing(model_id: str, display_label: str = "", cache: dict[str, Any] | None = None) -> dict[str, Any] | None:
    source_urls = _model_pricing_source_urls()
    if not source_urls:
        return None
    query_keys = _model_lookup_keys(model_id, display_label)
    if not query_keys:
        return None
    if cache is None:
        cache = {}
    entries = cache.get("public_pricing_entries")
    if entries is None:
        entries = []
        timeout_seconds = min(10.0, max(2.0, float(get_settings().request_timeout_seconds)))
        async with httpx.AsyncClient(timeout=timeout_seconds) as client:
            for source_url in source_urls:
                try:
                    response = await client.get(source_url)
                    response.raise_for_status()
                    payload = response.json()
                except Exception:
                    continue
                entries.extend(_public_pricing_entries(source_url, payload))
        cache["public_pricing_entries"] = entries
    exact_matches = [entry for entry in entries if str(model_id).strip().lower() in entry["keys"]]
    for entry in [*exact_matches, *entries]:
        if query_keys.intersection(entry["keys"]):
            return entry
    return None

def _normalize_native_adapter(adapter_profile: str | None) -> str:
    return normalize_adapter_profile(adapter_profile)

def _native_adapter_from_secret(secret_key: str) -> str:
    return secret_profile_hint(secret_key)

def _native_adapter_from_url(base_url: str, fallback: str = BYTE_COMPATIBLE) -> str:
    return url_profile_hint(base_url, fallback)

def _unique_urls(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        candidate = value.strip().rstrip("/")
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        result.append(candidate)
    return result

def _model_fetch_candidate(base_url: str, adapter_profile: str) -> dict[str, str]:
    return {"base_url": base_url.strip().rstrip("/"), "adapter_profile": _normalize_native_adapter(adapter_profile)}

def normalize_provider_secret(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value or "").strip()
    removable = {"\ufeff", "\u200b", "\u200c", "\u200d", "\u00b7", "\u2022", "\u2027", "\u2219", "\u25cf"}
    cleaned = "".join(ch for ch in normalized if ch not in removable and not ch.isspace())
    if not cleaned:
        raise ValueError("BYTE_MODEL_KEY_INVALID")
    if any(ord(ch) < 33 or ord(ch) > 126 for ch in cleaned):
        raise ValueError("BYTE_MODEL_KEY_INVALID")
    return cleaned

def _model_fetch_candidates(connection: ByteModelConnection, base_url: str, _settings: Any, secret_key: str) -> list[dict[str, str]]:
    adapter_profile = _normalize_native_adapter(connection.adapter_profile)
    if adapter_profile == BYTE_AUTO:
        inferred = _native_adapter_from_secret(secret_key) or BYTE_COMPATIBLE
        adapter_profile = _native_adapter_from_url(base_url, inferred)
    selected_base = base_url or native_default_base_url(adapter_profile)
    return [_model_fetch_candidate(selected_base, adapter_profile)]

async def _fetch_model_payload(candidate: dict[str, str] | str, secret_key: str, timeout_seconds: float) -> tuple[str, list[dict[str, Any]], str, str]:
    if isinstance(candidate, dict):
        base_url = str(candidate.get("base_url") or "").strip().rstrip("/")
        adapter_profile = _normalize_native_adapter(candidate.get("adapter_profile"))
    else:
        base_url = str(candidate or "").strip().rstrip("/")
        adapter_profile = BYTE_COMPATIBLE
    try:
        listing = await native_list_models(base_url, secret_key, adapter_profile, timeout_seconds)
    except UnicodeEncodeError:
        raise ValueError("BYTE_MODEL_KEY_INVALID")
    except ByteNativeError as exc:
        if exc.code == "BYTE_MODEL_KEY_REJECTED":
            raise ValueError("BYTE_MODEL_KEY_REJECTED")
        if exc.code == "BYTE_NATIVE_ENDPOINT_NOT_FOUND":
            raise ValueError("BYTE_MODEL_LIST_UNAVAILABLE")
        if exc.code == "BYTE_NATIVE_UNAVAILABLE":
            raise ValueError("BYTE_MODEL_GATEWAY_UNREACHABLE")
        raise ValueError("BYTE_MODEL_GATEWAY_ERROR")
    try:
        discovered = _normalize_model_payload(listing.payload)
    except Exception:
        raise ValueError("BYTE_MODEL_LIST_INVALID")
    if not discovered:
        raise ValueError("BYTE_MODEL_LIST_EMPTY")
    return listing.url, discovered, listing.base_url, listing.adapter_profile

async def resolve_connection_model_pricing(session: AsyncSession, item: ByteProviderModel, cache: dict[str, Any] | None = None) -> dict[str, Any] | None:
    if not item.connection_id:
        return None
    if cache is None:
        cache = {}
    cache_key = f"connection_models:{item.connection_id}"
    connection_payload = cache.get(cache_key)
    if connection_payload is None:
        connection_payload = {"models_url": "", "rows": []}
        connection = await session.get(ByteModelConnection, int(item.connection_id))
        if connection is not None:
            settings = get_settings()
            try:
                base_url = decrypt_text(connection.base_url_cipher).rstrip("/")
                raw_secret_key = decrypt_text(connection.secret_cipher)
                secret_key = normalize_provider_secret(raw_secret_key)
                if secret_key != raw_secret_key:
                    connection.secret_cipher = encrypt_text(secret_key)
                    connection.secret_last4 = secret_key[-4:] if len(secret_key) >= 4 else "****"
                timeout_seconds = min(8.0, max(2.0, float(settings.request_timeout_seconds)))
                for candidate in _model_fetch_candidates(connection, base_url, settings, secret_key):
                    try:
                        models_url, discovered, _, _ = await _fetch_model_payload(candidate, secret_key, timeout_seconds)
                        connection_payload = {"models_url": models_url, "rows": discovered}
                        break
                    except (ValueError, httpx.RequestError):
                        continue
            except Exception:
                connection_payload = {"models_url": "", "rows": []}
        cache[cache_key] = connection_payload
    query_keys = _model_lookup_keys(item.model_id, item.display_label)
    for row in connection_payload.get("rows", []):
        input_price = row.get("input_price_per_million")
        output_price = row.get("output_price_per_million")
        if input_price is None or output_price is None:
            continue
        row_keys = _model_lookup_keys(row.get("model_id"), row.get("display_label"))
        if query_keys.intersection(row_keys):
            return {
                "model_id": row["model_id"],
                "display_label": row["display_label"],
                "input_price_per_million": float(input_price),
                "output_price_per_million": float(output_price),
                "currency": row["currency"],
                "context_window": row["context_window"],
                "source_url": connection_payload.get("models_url") or "",
                "source_type": "model_endpoint",
                "source_label": "Byte Model Endpoint",
                "confidence": 0.95,
                "expires_days": 30,
                "raw": row.get("raw") or {},
            }
    return None

async def create_model_connection(
    session: AsyncSession,
    *,
    org_id: int,
    created_by: str,
    label: str,
    base_url: str,
    secret_key: str,
    adapter_profile: str,
    default_model_prefix: str = "",
) -> ByteModelConnection:
    secret_key = normalize_provider_secret(secret_key)
    normalized_label = label.strip()[:160] or f"Byte Model API ****{secret_key[-4:] if len(secret_key) >= 4 else '****'}"
    candidate = normalized_label
    existing = await session.execute(select(ByteModelConnection).where(ByteModelConnection.org_id == org_id, ByteModelConnection.label == candidate))
    if existing.scalar_one_or_none():
        suffix = uuid4().hex[:6]
        candidate = f"{normalized_label[:153]}-{suffix}"
    endpoint = ByteEndpoint(
        org_id=org_id,
        label=f"byte-org-{org_id}-connection-{uuid4().hex[:12]}",
        endpoint_cipher=encrypt_text(base_url.rstrip("/")),
        secret_cipher=encrypt_text(secret_key),
        adapter_profile=adapter_profile or "byte_adapter",
        status="ready",
        secret_last4=secret_key[-4:] if len(secret_key) >= 4 else "****",
    )
    session.add(endpoint)
    await session.flush()
    connection = ByteModelConnection(
        org_id=org_id,
        created_by=created_by,
        endpoint_id=endpoint.id,
        label=candidate,
        base_url_cipher=encrypt_text(base_url.rstrip("/")),
        secret_cipher=encrypt_text(secret_key),
        adapter_profile=adapter_profile or "byte_adapter",
        default_model_prefix=default_model_prefix or "",
        status="configured",
        secret_last4=secret_key[-4:] if len(secret_key) >= 4 else "****",
    )
    session.add(connection)
    await session.commit()
    await session.refresh(connection)
    return connection

async def list_model_connections(session: AsyncSession, org_id: int) -> list[ByteModelConnection]:
    result = await session.execute(select(ByteModelConnection).where(ByteModelConnection.org_id == org_id).order_by(ByteModelConnection.id.desc()))
    return list(result.scalars())

async def get_model_connection(session: AsyncSession, org_id: int, connection_id: int) -> ByteModelConnection:
    item = await session.get(ByteModelConnection, connection_id)
    if item is None or item.org_id != org_id:
        raise LookupError("BYTE_MODEL_CONNECTION_NOT_FOUND")
    return item

async def delete_model_connection(session: AsyncSession, org_id: int, connection_id: int) -> dict[str, int]:
    """Remove a saved native LLM key and every artifact derived from it.

    Removes provider model rows, pricing snapshots,
    the aliases bound to this connection's exclusive endpoint, the endpoint
    itself, and finally the connection record. The endpoint is created per
    connection in `create_model_connection`, so removing it alongside the
    connection is safe; we additionally guard with `org_id` on every delete to
    keep tenants isolated.
    """
    connection = await get_model_connection(session, org_id, connection_id)
    endpoint_id = int(connection.endpoint_id) if connection.endpoint_id else 0

    model_rows = await session.execute(
        select(ByteProviderModel).where(
            ByteProviderModel.org_id == org_id,
            ByteProviderModel.connection_id == connection.id,
        )
    )
    provider_models = list(model_rows.scalars())
    alias_ids = {int(item.alias_id) for item in provider_models if item.alias_id}

    models_deleted = 0
    if provider_models:
        delete_models = await session.execute(
            delete(ByteProviderModel).where(
                ByteProviderModel.org_id == org_id,
                ByteProviderModel.connection_id == connection.id,
            )
        )
        models_deleted = int(delete_models.rowcount or 0)

    snapshots_deleted_result = await session.execute(
        delete(BytePricingSnapshot).where(
            BytePricingSnapshot.org_id == org_id,
            BytePricingSnapshot.connection_id == connection.id,
        )
    )
    snapshots_deleted = int(snapshots_deleted_result.rowcount or 0)

    aliases_deleted = 0
    if endpoint_id:
        endpoint_alias_rows = await session.execute(
            select(ByteAlias.id).where(
                ByteAlias.org_id == org_id,
                ByteAlias.endpoint_id == endpoint_id,
            )
        )
        alias_ids.update(int(value) for value in endpoint_alias_rows.scalars())
    if alias_ids:
        delete_aliases = await session.execute(
            delete(ByteAlias).where(
                ByteAlias.org_id == org_id,
                ByteAlias.id.in_(alias_ids),
            )
        )
        aliases_deleted = int(delete_aliases.rowcount or 0)

    # Delete the connection FIRST — its `endpoint_id` FK still points at the
    # endpoint, so deleting the endpoint before flushing the connection delete
    # raises ForeignKeyViolationError on Postgres. SQLite tolerates it; CI on
    # SQLite hid this until the prod (Postgres) deploy.
    await session.delete(connection)
    await session.flush()

    endpoint_deleted = 0
    if endpoint_id:
        endpoint = await session.get(ByteEndpoint, endpoint_id)
        if endpoint is not None and endpoint.org_id == org_id:
            await session.delete(endpoint)
            endpoint_deleted = 1

    await session.commit()

    return {
        "models": models_deleted,
        "aliases": aliases_deleted,
        "snapshots": snapshots_deleted,
        "endpoints": endpoint_deleted,
    }

async def _provider_model_for_alias(session: AsyncSession, alias: ByteAlias) -> ByteProviderModel | None:
    result = await session.execute(select(ByteProviderModel).where(ByteProviderModel.alias_id == alias.id, ByteProviderModel.org_id == alias.org_id))
    return result.scalar_one_or_none()

async def billing_quote_for_alias(session: AsyncSession, tokens_in: int, tokens_out: int, alias: ByteAlias) -> dict[str, Any]:
    provider_model = await _provider_model_for_alias(session, alias)
    if provider_model:
        verified = provider_model.pricing_status == "verified" and bool(provider_model.price_snapshot_id)
        # pricing_status is a PROOF GRADE, not a gate on whether the dollar value exists.
        # Quote on the model's real list prices even when pending/stale so the would-have-paid
        # basis is honest; pricing_status (carried through) governs only the proof grade.
        input_price = provider_model.input_price_per_million or 0.0
        output_price = provider_model.output_price_per_million or 0.0
        cost = ((tokens_in / 1_000_000) * input_price) + ((tokens_out / 1_000_000) * output_price)
        return {
            "cost_usd": cost,
            "pricing_status": provider_model.pricing_status,
            "price_snapshot_id": provider_model.price_snapshot_id if verified else "",
            "input_price_per_million": input_price,
            "output_price_per_million": output_price,
            "billing_currency": provider_model.currency or "USD",
            "usage_source": "estimated",
        }
    legacy_verified = alias.input_price_per_million > 0 or alias.output_price_per_million > 0
    cost = request_cost(tokens_in, tokens_out, alias) if legacy_verified else 0.0
    return {
        "cost_usd": cost,
        "pricing_status": "verified" if legacy_verified else "pending",
        "price_snapshot_id": "",
        "input_price_per_million": alias.input_price_per_million if legacy_verified else 0.0,
        "output_price_per_million": alias.output_price_per_million if legacy_verified else 0.0,
        "billing_currency": "USD",
        "usage_source": "estimated",
    }

def _is_internal_dev_model(item: ByteProviderModel) -> bool:
    return item.model_id == "byte-dev" or item.display_label == "Byte Dev"

_BYTE_DEFAULT_MODEL_SENTINELS = frozenset({"", "byte", "byte-default", "byte-auto", "default"})

def _normalize_default_model(model: str | None) -> str:
    name = str(model or "").strip()
    return "auto" if name.lower() in _BYTE_DEFAULT_MODEL_SENTINELS else name

async def _org_plan_slug(session: AsyncSession, org_id: int, org: Organization | None = None) -> str:
    """The org's plan slug (drives the per-BCU rate tier). Uses the already-loaded org when available, else
    a lightweight scalar lookup; defaults to ``free`` (the list tier) and never raises into finalize."""
    if org is not None:
        return str(getattr(org, "plan", "") or "free")
    try:
        plan = (await session.execute(select(Organization.plan).where(Organization.id == org_id))).scalar_one_or_none()
        return str(plan or "free")
    except Exception:
        return "free"

async def _org_provider_mode(session: AsyncSession, org_id: int, org: Organization | None = None) -> str:
    """The org's provider supply mode (Wave 3): ``byok`` (default) or ``managed``.

    BYOK never bills the provider cost (customer_bill = BCU fee only); managed bills pass_through + premium +
    BCU fee. Uses the already-loaded org when available, else a lightweight scalar lookup; defaults to
    ``byok`` (the never-bill-more default) and never raises into finalize."""
    if org is not None:
        return byte_bcu.normalize_provider_mode(getattr(org, "provider_mode", None))
    try:
        mode = (await session.execute(select(Organization.provider_mode).where(Organization.id == org_id))).scalar_one_or_none()
        return byte_bcu.normalize_provider_mode(mode)
    except Exception:
        return byte_bcu.PROVIDER_MODE_BYOK

async def _resolve_bcu_rate_card(session: AsyncSession, org_id: int, plan: str) -> dict[str, Any]:
    """Resolve the active per-BCU rate for an org: a pinned rate-card snapshot if one exists, else the
    plan's contracted tier (list/growth/enterprise). Returns ``{rate_usd: Decimal, snapshot_id, tier}``.

    The TIER comes from the org's active ``BytePlan.bcu_tier`` when that plan row exists - the contracted
    tier a custom-slug plan was created with - and only falls back to the slug map for a cold or no-plan
    org, so a growth/enterprise contract is never billed at the list rate because of its slug spelling.

    Read-only and never raises into the finalize hot path - any lookup failure degrades to the plan default
    so metering always produces a defensible rate. The org-scoped active card wins over the global default
    card, and a request pins ``snapshot_id`` so re-carding stays forward-only (Wave 3 mints new cards)."""
    tier = byte_bcu.tier_for_plan(plan)
    try:
        plan_tier = (await session.execute(select(BytePlan.bcu_tier).where(BytePlan.slug == str(plan or ""), BytePlan.status == "active").order_by(BytePlan.id.desc()).limit(1))).scalar_one_or_none()
        tier = byte_bcu.normalize_tier(plan_tier) or tier
    except Exception:
        pass
    try:
        row = (
            await session.execute(
                select(ByteBcuRateCard)
                .where(
                    ByteBcuRateCard.status == "active",
                    ByteBcuRateCard.tier == tier,
                    ((ByteBcuRateCard.org_id == org_id) | (ByteBcuRateCard.org_id.is_(None))),
                )
                .order_by(ByteBcuRateCard.org_id.is_(None), ByteBcuRateCard.effective_at.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
    except Exception:
        row = None
    if row is not None and int(row.per_bcu_micro_usd or 0) > 0:
        return {
            "rate_usd": money.from_micro_usd(int(row.per_bcu_micro_usd)),
            "snapshot_id": str(row.id),
            "tier": str(row.tier or tier),
        }
    return {"rate_usd": byte_bcu.per_bcu_rate_usd_for_tier(tier), "snapshot_id": "", "tier": tier}

async def record_usage_ledger(
    session: AsyncSession,
    *,
    org_id: int,
    request_id: int,
    surface: str,
    record_fields: dict[str, Any],
) -> None:
    """Append the per-request itemized usage-ledger row for a BILLABLE request (the revenue source of truth).

    Non-billable rows (free/dev/internal/compare-probe) are NOT written, so the ledger is exactly the
    billable population the monthly invoice reconciles to. Never raises into the finalize path."""
    meter = record_fields.get("_meter")
    if meter is None or not bool(getattr(meter, "billable", False)):
        return
    with contextlib.suppress(Exception):
        session.add(
            ByteUsageLedger(
                org_id=org_id,
                request_id=int(request_id or 0),
                surface=surface,
                request_type=str(getattr(meter, "request_type", "normal")),
                service_class=str(getattr(meter, "service_class", "exact_endpoint")),
                bcu_total_micro=int(record_fields.get("bcu_total_micro") or 0),
                bcu_breakdown_json=str(record_fields.get("bcu_breakdown_json") or "{}"),
                bcu_fee_micro_usd=int(record_fields.get("bcu_fee_micro_usd") or 0),
                pass_through_micro_usd=int(record_fields.get("pass_through_micro_usd") or 0),
                premium_micro_usd=int(record_fields.get("premium_micro_usd") or 0),
                value_share_micro_usd=int(record_fields.get("value_share_micro_usd") or 0),
                customer_bill_micro_usd=int(record_fields.get("customer_bill_micro_usd") or 0),
                byte_supplier_cost_micro_usd=int(record_fields.get("byte_supplier_cost_micro_usd") or 0),
                bcu_rate_snapshot_id=str(record_fields.get("bcu_rate_snapshot_id") or ""),
                invoice_currency=str(record_fields.get("invoice_currency") or "INR"),
            )
        )
        await session.flush()
    # Wave 3: accrue the per-period meter inside a SAVEPOINT so a first-of-period UNIQUE race on the
    # meter rolls back only the accrue, never the ledger row flushed above (the billing source of
    # truth) in this same transaction. Best-effort; never raises into finalize.
    with contextlib.suppress(Exception):
        async with session.begin_nested():
            await accrue_usage_meter(
                session,
                org_id=int(org_id),
                bcu_micro=int(record_fields.get("bcu_total_micro") or 0),
                customer_bill_micro=int(record_fields.get("customer_bill_micro_usd") or 0),
            )

def _record_fields_for_columns(record_fields: dict[str, Any]) -> dict[str, Any]:
    """Strip the private ``_meter`` so the dict can be splatted into the ByteRequest constructor."""
    return {key: value for key, value in record_fields.items() if not key.startswith("_")}

async def assert_compare_priced(session: AsyncSession, alias: ByteAlias) -> None:
    provider_model = await _provider_model_for_alias(session, alias)
    if provider_model and provider_model.pricing_status != "verified":
        raise ValueError("BYTE_MODEL_PRICE_PENDING")
    quote = await billing_quote_for_alias(session, 1, 1, alias)
    if quote["pricing_status"] != "verified":
        raise ValueError("BYTE_MODEL_PRICE_PENDING")

async def fetch_connection_models(session: AsyncSession, org_id: int, connection_id: int) -> dict[str, Any]:
    connection = await get_model_connection(session, org_id, connection_id)
    base_url = decrypt_text(connection.base_url_cipher).rstrip("/")
    settings = get_settings()
    raw_secret_key = decrypt_text(connection.secret_cipher)
    secret_key = normalize_provider_secret(raw_secret_key)
    if secret_key != raw_secret_key:
        connection.secret_cipher = encrypt_text(secret_key)
        connection.secret_last4 = secret_key[-4:] if len(secret_key) >= 4 else "****"
        if connection.endpoint_id:
            endpoint = await session.get(ByteEndpoint, int(connection.endpoint_id))
            if endpoint is not None:
                endpoint.secret_cipher = encrypt_text(secret_key)
                endpoint.secret_last4 = connection.secret_last4
    candidates = _model_fetch_candidates(connection, base_url, settings, secret_key)
    now = datetime.now(UTC)
    models_url = ""
    discovered: list[dict[str, Any]] = []
    selected_adapter = _normalize_native_adapter(connection.adapter_profile)
    last_error = "BYTE_MODEL_GATEWAY_UNREACHABLE"
    try:
        for candidate in candidates:
            try:
                models_url, discovered, base_url, selected_adapter = await _fetch_model_payload(candidate, secret_key, settings.request_timeout_seconds)
                break
            except ValueError as exc:
                last_error = str(exc)
                continue
            except httpx.RequestError:
                last_error = "BYTE_MODEL_GATEWAY_UNREACHABLE"
                continue
        if not discovered:
            connection.status = "error"
            connection.last_error = last_error
            connection.last_fetch_at = now
            await session.commit()
            raise ValueError(last_error)
    except ValueError:
        raise
    except Exception:
        connection.status = "error"
        connection.last_error = "BYTE_MODEL_DISCOVERY_FAILED"
        connection.last_fetch_at = now
        await session.commit()
        raise ValueError("BYTE_MODEL_DISCOVERY_FAILED")
    connection.base_url_cipher = encrypt_text(base_url)
    connection.adapter_profile = selected_adapter
    if connection.endpoint_id:
        endpoint = await session.get(ByteEndpoint, int(connection.endpoint_id))
        if endpoint is not None:
            endpoint.endpoint_cipher = encrypt_text(base_url)
            endpoint.adapter_profile = selected_adapter

    imported = 0
    updated = 0
    verified = 0
    pending = 0
    pricing_cache: dict[str, Any] = {}
    used_aliases: set[str] = set()
    for item in discovered:
        model_id = item["model_id"]
        alias_slug = _provider_alias_slug(model_id, item["display_label"])
        if connection.default_model_prefix:
            alias_slug = _alias_slug(f"{connection.default_model_prefix}-{alias_slug}")
        byte_alias = f"byte-{org_id}-{alias_slug}"
        if len(byte_alias) > 120:
            byte_alias = f"byte-{org_id}-{alias_slug[:48]}-{_sha256_text(model_id)[:10]}"
        model_result = await session.execute(
            select(ByteProviderModel).where(
                ByteProviderModel.org_id == org_id,
                ByteProviderModel.connection_id == connection.id,
                ByteProviderModel.model_id == model_id,
            )
        )
        provider_model = model_result.scalar_one_or_none()
        # byte_alias is unique per (org_id, byte_alias). Reuse this connection-model's
        # stable alias; for a new model, suffix until free so a second connection or a
        # slug clash can never abort the whole import with a 500.
        if provider_model is not None and provider_model.byte_alias:
            byte_alias = provider_model.byte_alias
        else:
            base_alias = byte_alias
            attempt = 1
            while (
                byte_alias in used_aliases
                or (
                    await session.execute(
                        select(ByteProviderModel.id).where(
                            ByteProviderModel.org_id == org_id,
                            ByteProviderModel.byte_alias == byte_alias,
                        )
                    )
                ).scalar_one_or_none()
                is not None
            ):
                attempt += 1
                byte_alias = f"{base_alias[:112]}-{attempt}"
        used_aliases.add(byte_alias)
        alias_result = await session.execute(select(ByteAlias).where(ByteAlias.alias == byte_alias, ByteAlias.org_id == org_id))
        alias = alias_result.scalar_one_or_none()
        input_price = item["input_price_per_million"]
        output_price = item["output_price_per_million"]
        price_verified = input_price is not None and output_price is not None
        snapshot_id = provider_model.price_snapshot_id if provider_model else ""
        pricing_source: dict[str, Any] | None = None
        if price_verified:
            pricing_source = {
                "source_url": models_url,
                "source_type": "model_endpoint",
                "source_label": "Byte Model Endpoint",
                "confidence": 0.95,
                "expires_days": 30,
                "raw": item["raw"],
            }
        else:
            resolved_pricing = await resolve_public_model_pricing(model_id, item["display_label"], pricing_cache)
            if resolved_pricing is not None:
                input_price = resolved_pricing["input_price_per_million"]
                output_price = resolved_pricing["output_price_per_million"]
                item["currency"] = resolved_pricing["currency"]
                if not item["context_window"] and resolved_pricing.get("context_window"):
                    item["context_window"] = int(resolved_pricing["context_window"])
                pricing_source = resolved_pricing
                price_verified = True
        if price_verified and pricing_source is not None:
            raw_for_hash = pricing_source.get("raw") or item["raw"]
            raw_hash = _sha256_text(json.dumps(raw_for_hash, sort_keys=True, default=str))
            snapshot = BytePricingSnapshot(
                id=str(uuid4()),
                org_id=org_id,
                connection_id=connection.id,
                model_id=model_id,
                input_price_per_million=float(input_price),
                output_price_per_million=float(output_price),
                currency=item["currency"],
                source_type=str(pricing_source.get("source_type") or "model_endpoint")[:40],
                source_label=str(pricing_source.get("source_label") or "Byte Model Endpoint")[:160],
                source_url_hash=_sha256_text(str(pricing_source.get("source_url") or models_url)),
                raw_hash=raw_hash,
                status="verified",
                confidence=float(pricing_source.get("confidence") or 0.9),
                fetched_at=now,
                expires_at=now + timedelta(days=int(pricing_source.get("expires_days") or 30)),
            )
            session.add(snapshot)
            snapshot_id = snapshot.id
            verified += 1
        else:
            pending += 1
        alias_prices = {
            "input_price_per_million": float(input_price) if price_verified else 0.0,
            "output_price_per_million": float(output_price) if price_verified else 0.0,
        }
        if alias:
            alias.endpoint_id = int(connection.endpoint_id or alias.endpoint_id)
            alias.alias = byte_alias
            alias.model_cipher = encrypt_text(model_id)
            alias.input_price_per_million = alias_prices["input_price_per_million"]
            alias.output_price_per_million = alias_prices["output_price_per_million"]
            if provider_model:
                alias.enabled = provider_model.enabled
        else:
            alias = ByteAlias(
                org_id=org_id,
                endpoint_id=int(connection.endpoint_id or 0),
                alias=byte_alias,
                model_cipher=encrypt_text(model_id),
                enabled=bool(provider_model.enabled) if provider_model else False,
                **alias_prices,
            )
            session.add(alias)
            await session.flush()
        if provider_model:
            updated += 1
            provider_model.alias_id = alias.id
            provider_model.byte_alias = byte_alias
            provider_model.display_label = item["display_label"]
            provider_model.pricing_status = "verified" if price_verified else "pending"
            provider_model.price_snapshot_id = snapshot_id if price_verified else ""
            provider_model.input_price_per_million = alias_prices["input_price_per_million"]
            provider_model.output_price_per_million = alias_prices["output_price_per_million"]
            provider_model.currency = item["currency"]
            provider_model.context_window = item["context_window"]
            provider_model.capabilities_json = json.dumps(item["capabilities"], sort_keys=True)
            provider_model.fetched_at = now
            provider_model.last_verified_at = now if price_verified else provider_model.last_verified_at
            provider_model.updated_at = now
        else:
            imported += 1
            provider_model = ByteProviderModel(
                org_id=org_id,
                connection_id=connection.id,
                alias_id=alias.id,
                model_id=model_id,
                byte_alias=byte_alias,
                display_label=item["display_label"],
                enabled=False,
                pricing_status="verified" if price_verified else "pending",
                price_snapshot_id=snapshot_id if price_verified else "",
                input_price_per_million=alias_prices["input_price_per_million"],
                output_price_per_million=alias_prices["output_price_per_million"],
                currency=item["currency"],
                context_window=item["context_window"],
                capabilities_json=json.dumps(item["capabilities"], sort_keys=True),
                fetched_at=now,
                last_verified_at=now if price_verified else None,
                updated_at=now,
            )
            session.add(provider_model)
    connection.status = "ready"
    connection.last_error = ""
    connection.last_fetch_at = now
    await session.commit()
    return {"imported": imported, "updated": updated, "verified": verified, "pending": pending}

async def list_provider_models(session: AsyncSession, org_id: int, enabled: bool | None = None, include_internal: bool = False) -> list[ByteProviderModel]:
    query = select(ByteProviderModel).where(ByteProviderModel.org_id == org_id)
    if enabled is not None:
        query = query.where(ByteProviderModel.enabled.is_(enabled))
    result = await session.execute(query.order_by(ByteProviderModel.id.desc()))
    rows = list(result.scalars())
    if include_internal:
        return rows
    return [item for item in rows if not _is_internal_dev_model(item)]

async def update_provider_model(
    session: AsyncSession,
    org_id: int,
    model_id: int,
    *,
    enabled: bool | None = None,
    display_label: str | None = None,
    input_price_per_million: float | None = None,
    output_price_per_million: float | None = None,
) -> ByteProviderModel:
    item = await session.get(ByteProviderModel, model_id)
    if item is None or item.org_id != org_id:
        raise LookupError("BYTE_MODEL_NOT_FOUND")
    if enabled is not None:
        item.enabled = enabled
        if item.alias_id:
            alias = await session.get(ByteAlias, item.alias_id)
            if alias:
                alias.enabled = enabled
    if display_label is not None:
        item.display_label = display_label
    # Manual price override: BOTH sides must be present and positive. Writes a verified manual pricing
    # snapshot (no expiry), pins the model's price columns + status, and mirrors the prices onto the
    # linked alias so runtime accounting and comparisons see the same numbers. A zero/one-sided price is
    # ignored (the public-registry/refresh path still applies).
    manual_priced = input_price_per_million is not None and output_price_per_million is not None and input_price_per_million > 0 and output_price_per_million > 0
    if manual_priced:
        now = datetime.now(UTC)
        snapshot = BytePricingSnapshot(
            id=str(uuid4()),
            org_id=org_id,
            connection_id=item.connection_id,
            model_id=item.model_id,
            input_price_per_million=float(input_price_per_million),
            output_price_per_million=float(output_price_per_million),
            currency=item.currency or "USD",
            source_type="manual",
            source_label="Byte Manual Pricing",
            status="verified",
            confidence=1.0,
            fetched_at=now,
            expires_at=None,
        )
        session.add(snapshot)
        await session.flush()
        item.input_price_per_million = float(input_price_per_million)
        item.output_price_per_million = float(output_price_per_million)
        item.pricing_status = "verified"
        item.price_snapshot_id = snapshot.id
        item.last_verified_at = now
        if item.alias_id:
            alias = await session.get(ByteAlias, int(item.alias_id))
            if alias is not None:
                alias.input_price_per_million = item.input_price_per_million
                alias.output_price_per_million = item.output_price_per_million
    item.updated_at = datetime.now(UTC)
    await session.commit()
    await session.refresh(item)
    return item

async def refresh_pricing_status(session: AsyncSession, org_id: int) -> dict[str, Any]:
    now = datetime.now(UTC)
    result = await session.execute(select(ByteProviderModel).where(ByteProviderModel.org_id == org_id))
    rows = list(result.scalars())
    stale = 0
    verified = 0
    pending = 0
    refreshed = 0
    pricing_cache: dict[str, Any] = {}
    connection_pricing_cache: dict[str, Any] = {}
    for item in rows:
        needs_resolution = item.pricing_status in {"pending", "stale"} or not item.price_snapshot_id
        if item.pricing_status == "verified" and item.price_snapshot_id:
            snapshot = await session.get(BytePricingSnapshot, item.price_snapshot_id)
            expires_at = snapshot.expires_at if snapshot else None
            if expires_at and expires_at.tzinfo is None:
                expires_at = expires_at.replace(tzinfo=UTC)
            if expires_at and expires_at < now:
                item.pricing_status = "stale"
                needs_resolution = True
            else:
                verified += 1
                continue
        if needs_resolution:
            resolved_pricing = await resolve_connection_model_pricing(session, item, connection_pricing_cache)
            if resolved_pricing is None:
                resolved_pricing = await resolve_public_model_pricing(item.model_id, item.display_label, pricing_cache)
            if resolved_pricing is not None:
                snapshot = BytePricingSnapshot(
                    id=str(uuid4()),
                    org_id=org_id,
                    connection_id=item.connection_id,
                    model_id=item.model_id,
                    input_price_per_million=float(resolved_pricing["input_price_per_million"]),
                    output_price_per_million=float(resolved_pricing["output_price_per_million"]),
                    currency=str(resolved_pricing["currency"]),
                    source_type=str(resolved_pricing.get("source_type") or "public_registry")[:40],
                    source_label=str(resolved_pricing.get("source_label") or "Byte Model Registry")[:160],
                    source_url_hash=_sha256_text(str(resolved_pricing.get("source_url") or "")),
                    raw_hash=_sha256_text(json.dumps(resolved_pricing.get("raw") or {}, sort_keys=True, default=str)),
                    status="verified",
                    confidence=float(resolved_pricing.get("confidence") or 0.82),
                    fetched_at=now,
                    expires_at=now + timedelta(days=int(resolved_pricing.get("expires_days") or 1)),
                )
                session.add(snapshot)
                item.pricing_status = "verified"
                item.price_snapshot_id = snapshot.id
                item.input_price_per_million = float(resolved_pricing["input_price_per_million"])
                item.output_price_per_million = float(resolved_pricing["output_price_per_million"])
                item.currency = str(resolved_pricing["currency"])
                if not item.context_window and resolved_pricing.get("context_window"):
                    item.context_window = int(resolved_pricing["context_window"])
                item.last_verified_at = now
                item.updated_at = now
                if item.alias_id:
                    alias = await session.get(ByteAlias, int(item.alias_id))
                    if alias is not None:
                        alias.input_price_per_million = item.input_price_per_million
                        alias.output_price_per_million = item.output_price_per_million
                verified += 1
                refreshed += 1
                continue
            if item.pricing_status == "stale":
                stale += 1
            else:
                pending += 1
        elif item.pricing_status == "stale":
            stale += 1
        else:
            pending += 1
    await session.commit()
    return {"verified": verified, "stale": stale, "pending": pending, "refreshed": refreshed}

async def create_endpoint(session: AsyncSession, label: str, endpoint_url: str, secret_key: str, adapter_profile: str, org_id: int | None = None) -> ByteEndpoint:
    org = await ensure_org(session) if org_id is None else None
    selected_org_id = org.id if org is not None else int(org_id)
    existing = await session.execute(select(ByteEndpoint).where(ByteEndpoint.org_id == selected_org_id, ByteEndpoint.label == label))
    if existing.scalar_one_or_none() is not None:
        raise ValueError("BYTE_ENDPOINT_LABEL_EXISTS")
    endpoint = ByteEndpoint(
        org_id=selected_org_id,
        label=label,
        endpoint_cipher=encrypt_text(endpoint_url),
        secret_cipher=encrypt_text(secret_key),
        adapter_profile=adapter_profile,
        secret_last4=secret_key[-4:] if len(secret_key) >= 4 else "****",
    )
    session.add(endpoint)
    await session.commit()
    await session.refresh(endpoint)
    await audit(session, "byte.endpoint.created", label)
    return endpoint

async def create_alias(session: AsyncSession, endpoint_id: int, alias: str, model_ref: str, input_price: float, output_price: float, org_id: int | None = None) -> ByteAlias:
    org = await ensure_org(session) if org_id is None else None
    selected_org_id = org.id if org is not None else int(org_id)
    endpoint_query = select(ByteEndpoint).where(ByteEndpoint.id == endpoint_id)
    if org_id is not None:
        endpoint_query = endpoint_query.where(ByteEndpoint.org_id == selected_org_id)
    endpoint = (await session.execute(endpoint_query)).scalar_one_or_none()
    if endpoint is None:
        raise ValueError("BYTE_ENDPOINT_NOT_FOUND")
    existing_alias = await session.execute(select(ByteAlias).where(ByteAlias.org_id == selected_org_id, ByteAlias.alias == alias))
    if existing_alias.scalar_one_or_none() is not None:
        raise ValueError("BYTE_ALIAS_EXISTS")
    item = ByteAlias(
        org_id=selected_org_id,
        endpoint_id=endpoint_id,
        alias=alias,
        model_cipher=encrypt_text(model_ref),
        input_price_per_million=input_price,
        output_price_per_million=output_price,
    )
    session.add(item)
    await session.commit()
    await session.refresh(item)
    await audit(session, "byte.alias.created", alias)
    return item

async def create_client_key(
    session: AsyncSession,
    name: str,
    created_by: str = "",
    org_id: int | None = None,
    *,
    harness: str,
    model_alias: str,
    principal_id: str = "",
    team_id: str = "",
    cost_center_id: str = "",
    key_type: str = "person",
) -> tuple[str, ByteClientKey]:
    org = await ensure_org(session) if org_id is None else None
    selected_org_id = org.id if org is not None else org_id
    raw = new_client_key()
    record = ByteClientKey(
        org_id=selected_org_id,
        created_by=created_by,
        name=name,
        key_hash=hash_client_key(raw),
        key_prefix=raw[:24],
        harness=harness,
        model_alias=model_alias,
        principal_id=principal_id,
        team_id=team_id,
        cost_center_id=cost_center_id,
        key_type=key_type,
    )
    session.add(record)
    await session.commit()
    await session.refresh(record)
    await audit(session, "byte.key.created", name)
    return raw, record

async def rotate_client_key(session: AsyncSession, key_id: int, org_id: int) -> tuple[str, ByteClientKey]:
    record = await session.get(ByteClientKey, key_id)
    if record is None or record.org_id != org_id:
        raise LookupError("BYTE_KEY_NOT_FOUND")
    raw = new_client_key()
    record.key_hash = hash_client_key(raw)
    record.key_prefix = raw[:24]
    record.active = True
    record.last_used_at = None
    await session.commit()
    await session.refresh(record)
    await audit(session, "byte.key.rotated", record.name)
    return raw, record

async def rotate_model_connection_secret(session: AsyncSession, org_id: int, connection_id: int, api_key: str) -> ByteModelConnection:
    connection = await get_model_connection(session, org_id, connection_id)
    cleaned = normalize_provider_secret(api_key)
    last4 = cleaned[-4:] if len(cleaned) >= 4 else "****"
    connection.secret_cipher = encrypt_text(cleaned)
    connection.secret_last4 = last4
    connection.status = "configured"
    connection.last_error = ""
    if connection.endpoint_id:
        endpoint = await session.get(ByteEndpoint, connection.endpoint_id)
        if endpoint is not None and endpoint.org_id == org_id:
            endpoint.secret_cipher = encrypt_text(cleaned)
            endpoint.secret_last4 = last4
            endpoint.status = "ready"
    await session.commit()
    await session.refresh(connection)
    await audit(session, "byte.connection.rotated", connection.label)
    return connection

async def resolve_client_key(session: AsyncSession, raw: str | None) -> ByteClientKey | None:
    if not raw:
        return None
    digest = hash_client_key(raw.removeprefix("Bearer ").strip())
    result = await session.execute(
        select(ByteClientKey).where(
            ByteClientKey.key_hash == digest,
            ByteClientKey.active.is_(True),
        )
    )
    item = result.scalar_one_or_none()
    if item is None:
        return None
    now = datetime.now(UTC)
    expires_at = item.expires_at.replace(tzinfo=UTC) if item.expires_at and item.expires_at.tzinfo is None else item.expires_at
    if expires_at and expires_at < now:
        return None
    item.last_used_at = now
    await session.commit()
    return item

async def resolve_alias(session: AsyncSession, alias_name: str, org_id: int) -> tuple[ByteAlias, ByteEndpoint]:
    query = (
        select(ByteAlias, ByteEndpoint)
        .join(ByteEndpoint, ByteAlias.endpoint_id == ByteEndpoint.id)
        .where(
            ByteAlias.org_id == org_id,
            ByteAlias.alias == alias_name,
            ByteAlias.enabled.is_(True),
        )
    )
    result = await session.execute(query)
    row = result.first()
    if not row:
        raise LookupError("BYTE_ALIAS_NOT_FOUND")
    return row[0], row[1]

def request_prompt(request: ChatRequest) -> str:
    # Latest GENUINE user instruction: skip tool-result turns (role 'tool' or a turn
    # carrying tool_call_id) so a tool-continuation turn does not poison
    # workload and cache keys with stale tool-result text.
    for message in reversed(request.messages):
        if message.role == "user" and not getattr(message, "tool_call_id", None):
            content = message.content
            if isinstance(content, str):
                return content
    if request.messages:
        last = request.messages[-1].content
        return last if isinstance(last, str) else ""
    return ""

async def kv_cache_health(session: AsyncSession, org_id: int | None = None) -> dict[str, Any]:
    selected_org_id = int(org_id or (await ensure_org(session)).id)
    entries = int(
        (
            await session.execute(
                select(func.count(ByteCacheEntry.id)).where(ByteCacheEntry.org_id == selected_org_id)
            )
        ).scalar_one()
        or 0
    )
    reuse_count = int(
        (
            await session.execute(
                select(func.coalesce(func.sum(ByteCacheEntry.reuse_count), 0)).where(
                    ByteCacheEntry.org_id == selected_org_id
                )
            )
        ).scalar_one()
        or 0
    )
    cached_tokens = int(
        (
            await session.execute(
                select(
                    func.coalesce(
                        func.sum(ByteCacheEntry.prompt_tokens + ByteCacheEntry.completion_tokens),
                        0,
                    )
                ).where(ByteCacheEntry.org_id == selected_org_id)
            )
        ).scalar_one()
        or 0
    )
    return {
        "status": "ready",
        "exact_entries": entries,
        "reuse_count": reuse_count,
        "cached_tokens": cached_tokens,
        "context_reuse_state": "warm" if reuse_count else "cold",
        "measurement_basis": "cache_skipped",
    }

def _plan_ir(plan: ByteWorkloadPlan, node_irs: list[dict[str, Any]]) -> dict[str, Any]:
    signature: Any = {}
    if plan.plan_signature:
        try:
            signature = json.loads(plan.plan_signature)
        except (TypeError, json.JSONDecodeError):
            signature = {}
    return {
        "plan_id": int(plan.id or 0),
        "plan_hash": plan.plan_hash,
        "status": plan.status,
        "plan_signature": signature,
        "nodes": list(node_irs),
    }

async def build_workload_plan(
    session: AsyncSession,
    org_id: int,
    *,
    task: str,
    model: str | None = None,
    from_session: str | None = None,
) -> dict[str, Any]:
    task_text = str(task or "").strip()
    if from_session:
        turns = await _plan_session_turns(session, org_id, from_session)
        user_turns = [turn["content"] for turn in turns if turn.get("role") == "user" and turn.get("content")]
        if user_turns:
            task_text = "\n".join(user_turns)
    if not task_text:
        raise ValueError("BYTE_WORKLOAD_PLAN_TASK_REQUIRED")
    if model:
        alias, _endpoint = await resolve_alias(session, model, org_id=org_id)
    else:
        alias = await _single_enabled_alias(session, org_id)
    plan_hash = hashlib.sha256(
        json.dumps(
            {
                "task": task_text,
                "model_alias": alias.alias,
                "policy": "exact_endpoint",
                "method_version": METHOD_VERSION,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    node_ir = {
        "node_id": "request",
        "depends_on": [],
        "kind": "exact_endpoint",
        "work_class_hash": hashlib.sha256(task_text.encode("utf-8")).hexdigest(),
        "selected_alias": alias.alias,
        "policy": "automatic_exact_endpoint",
        "status": "planned",
    }
    existing = (
        await session.execute(
            select(ByteWorkloadPlan).where(
                ByteWorkloadPlan.org_id == org_id,
                ByteWorkloadPlan.plan_hash == plan_hash,
            )
        )
    ).scalar_one_or_none()
    plan = existing or ByteWorkloadPlan(org_id=org_id, plan_hash=plan_hash)
    if existing is None:
        session.add(plan)
    plan.task_text_cipher = task_text
    plan.status = "planned"
    await session.flush()
    await session.execute(delete(BytePlanNode).where(BytePlanNode.plan_id == plan.id))
    session.add(
        BytePlanNode(
            plan_id=plan.id,
            node_id="request",
            work_class_hash=node_ir["work_class_hash"],
            selected_alias=alias.alias,
            status="planned",
        )
    )
    signature_payload = {
        "plan_hash": plan_hash,
        "model_alias": alias.alias,
        "policy": "exact_endpoint",
        "nodes": [node_ir],
    }
    plan.plan_signature = json.dumps(
        byte_attest_sign(
            org_id,
            signature_payload,
            "byte.workload_plan.v2",
            datetime.now(UTC).isoformat(),
        ),
        sort_keys=True,
    )
    plan.plan_ir_json = json.dumps(_plan_ir(plan, [node_ir]), sort_keys=True)
    await session.commit()
    await session.refresh(plan)
    return _plan_ir(plan, [node_ir])

async def get_workload_plan(session: AsyncSession, org_id: int, plan_id: int) -> ByteWorkloadPlan | None:
    return (await session.execute(select(ByteWorkloadPlan).where(ByteWorkloadPlan.id == plan_id, ByteWorkloadPlan.org_id == org_id))).scalar_one_or_none()

_PLAN_HASH_RE = re.compile(r"^[0-9a-f]{64}$")

async def resolve_workload_plan_ref(session: AsyncSession, org_id: int, plan_ref: str) -> ByteWorkloadPlan | None:
    """Resolve a plan by numeric id or its signed plan hash."""
    ref = str(plan_ref or "").strip()
    if ref.isdigit():
        return await get_workload_plan(session, org_id, int(ref))
    if _PLAN_HASH_RE.fullmatch(ref.lower()):
        return (await session.execute(select(ByteWorkloadPlan).where(ByteWorkloadPlan.plan_hash == ref.lower(), ByteWorkloadPlan.org_id == org_id))).scalar_one_or_none()
    return None

async def execute_workload_plan(session: AsyncSession, org_id: int, plan_ref: int | str) -> dict[str, Any]:
    plan = await resolve_workload_plan_ref(session, org_id, str(plan_ref))
    if plan is None:
        raise LookupError("BYTE_WORKLOAD_PLAN_NOT_FOUND")
    nodes = list(
        (
            await session.execute(
                select(BytePlanNode)
                .where(BytePlanNode.plan_id == plan.id)
                .order_by(BytePlanNode.id.asc())
            )
        ).scalars()
    )
    node_irs: list[dict[str, Any]] = []
    for node in nodes:
        request = ChatRequest(
            model=node.selected_alias,
            messages=[{"role": "user", "content": str(plan.task_text_cipher or "")}],
            metadata={
                "_byte_client": {
                    "harness": "admin-plan",
                    "integration": "admin-plan",
                    "model_alias": node.selected_alias,
                }
            },
        )
        content, metrics = await execute_chat(
            session,
            request,
            "byte_plan_execute",
            org_id=org_id,
        )
        node.status = "executed" if metrics.get("status") == "ok" else "error"
        node.actual_request_id = int(metrics.get("request_id") or 0)
        node.actual_cost_usd = float(metrics.get("cost_usd") or 0.0)
        node.actual_latency_ms = int(metrics.get("latency_ms") or 0)
        node_irs.append(
            {
                "node_id": node.node_id,
                "depends_on": [],
                "kind": "exact_endpoint",
                "work_class_hash": node.work_class_hash,
                "selected_alias": node.selected_alias,
                "policy": "automatic_exact_endpoint",
                "actual_request_id": node.actual_request_id,
                "actual_cost_usd": node.actual_cost_usd,
                "actual_latency_ms": node.actual_latency_ms,
                "actual_tokens_in": int(metrics.get("tokens_in") or 0),
                "actual_tokens_out": int(metrics.get("tokens_out") or 0),
                "measurement_basis": str(metrics.get("measurement_basis") or "none"),
                "status": node.status,
                "output": content,
            }
        )
    plan.status = "executed" if all(node.status == "executed" for node in nodes) else "error"
    await session.commit()
    await session.refresh(plan)
    result = _plan_ir(plan, node_irs)
    result["status"] = plan.status
    return result

async def verify_workload_plan(
    session: AsyncSession,
    org_id: int,
    *,
    task: str,
    model_alias: str | None = None,
) -> dict[str, Any]:
    from .exact_benchmark import run_exact_pair

    if model_alias:
        alias, _endpoint = await resolve_alias(session, model_alias, org_id=org_id)
    else:
        alias = await _single_enabled_alias(session, org_id)
    sample = await run_exact_pair(
        session,
        org_id,
        request=ChatRequest(
            model=alias.alias,
            messages=[{"role": "user", "content": task}],
            temperature=0,
            metadata={
                "_byte_client": {
                    "harness": "admin-plan",
                    "integration": "admin-plan",
                    "model_alias": alias.alias,
                }
            },
        ),
        method_id="byte_exact_work",
        harness="admin-plan",
        api_surface="chat",
    )
    return {
        "dominance_status": str(sample.get("dominance") or "neutral"),
        "model_alias": alias.alias,
        "pair": sample,
        "note": "same-model exact-endpoint observation; gate activation still requires two passing windows",
    }

async def _plan_session_turns(session: AsyncSession, org_id: int, session_id: str) -> list[dict[str, Any]]:
    """HIGH-5: real ordered-turn read for --from-session. Joins ByteChatMessage to its ByteChatSession
    (scoped to the org) and returns turns in true chronological order (created_at, id). NOT
    session_replay.py - this is the raw recorded transcript."""
    from .models import ByteChatMessage, ByteChatSession

    rows = (
        (
            await session.execute(
                select(ByteChatMessage)
                .join(ByteChatSession, ByteChatMessage.session_id == ByteChatSession.id)
                .where(ByteChatSession.id == session_id, ByteChatSession.org_id == org_id)
                .order_by(ByteChatMessage.created_at.asc(), ByteChatMessage.id.asc())
            )
        )
        .scalars()
        .all()
    )
    return [{"role": str(r.role or ""), "content": str(r.content or "")} for r in rows]

def _load_json_obj(value: str | None) -> dict[str, Any]:
    try:
        out = json.loads(value or "{}")
        return out if isinstance(out, dict) else {}
    except (TypeError, json.JSONDecodeError):
        return {}

async def list_workflow_runs(session: AsyncSession) -> list[ByteWorkflowRun]:
    result = await session.execute(select(ByteWorkflowRun).order_by(ByteWorkflowRun.id.desc()).limit(50))
    return list(result.scalars())

def brand_scan_summary(root: str | Path = Path(__file__).resolve().parents[3]) -> dict[str, Any]:
    return scan_brand(root)

async def start_sidecar_if_needed() -> None:
    global _sidecar_process
    settings = get_settings()
    if not settings.enable_sidecar_supervision:
        return
    if _sidecar_process and _sidecar_process.poll() is None:
        return
    path = Path(settings.gateway_bin)
    if not path.exists():
        return
    _sidecar_process = subprocess.Popen(
        [str(path), "-host", settings.gateway_host, "-port", str(settings.gateway_port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    await asyncio.sleep(0.2)

async def stop_sidecar() -> None:
    global _sidecar_process
    if _sidecar_process and _sidecar_process.poll() is None:
        _sidecar_process.terminate()
        try:
            _sidecar_process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            _sidecar_process.kill()
    _sidecar_process = None

async def sidecar_health() -> str:
    settings = get_settings()
    if not Path(settings.gateway_bin).exists():
        return "not_installed"
    try:
        async with httpx.AsyncClient(timeout=2) as client:
            response = await client.get(f"{settings.gateway_url}/health")
        if response.status_code != 200:
            return "unavailable"
        try:
            payload = response.json()
        except Exception:
            return "ready"
        status = str(payload.get("status") or "ready")
        runtime = str(payload.get("runtime") or "ready")
        return "ready" if status == "ready" and runtime == "ready" else status
    except Exception:
        return "unconfigured" if not settings.enable_sidecar_supervision else "unavailable"

def _provider_metadata(request: ChatRequest) -> dict[str, Any]:
    request_metadata = dict(request.metadata or {})
    stored_provider_metadata = request_metadata.get("_byte_provider_metadata")
    return (
        dict(stored_provider_metadata)
        if isinstance(stored_provider_metadata, dict)
        else {key: value for key, value in request_metadata.items() if not key.startswith("_byte_")}
    )

def _append_generation_fields(payload: dict[str, Any], request: ChatRequest) -> None:
    provider_metadata = _provider_metadata(request)
    compatible_token_field = str(payload.get("adapter_profile") or "") in {
        BYTE_AUTO,
        BYTE_AZURE,
        BYTE_COMPATIBLE,
        BYTE_PRIVATE,
        BYTE_REASONING,
    }
    fields = {
        "temperature": request.temperature,
        "max_tokens": (
            None
            if compatible_token_field
            and request.max_completion_tokens is not None
            and "max_tokens" not in request.model_fields_set
            else request.max_tokens
        ),
        "max_completion_tokens": (
            request.max_completion_tokens if compatible_token_field else None
        ),
        "stream": request.stream,
        "top_p": request.top_p,
        "top_k": request.top_k,
        "stop": request.stop,
        "response_format": request.response_format,
        "tools": request.tools,
        "tool_choice": request.tool_choice,
        "metadata": provider_metadata,
        "store": getattr(request, "store", None),
        "parallel_tool_calls": request.parallel_tool_calls,
        "seed": request.seed,
        "n": request.n,
        "frequency_penalty": request.frequency_penalty,
        "presence_penalty": request.presence_penalty,
        "logprobs": request.logprobs,
        "top_logprobs": request.top_logprobs,
        "reasoning_effort": request.reasoning_effort,
        "verbosity": request.verbosity,
        "thinking": request.thinking,
        "modalities": request.modalities,
        "audio": request.audio,
        "prediction": request.prediction,
        "service_tier": request.service_tier,
        "stream_options": request.stream_options,
        "user": request.user,
    }
    for key, value in fields.items():
        if value is not None and value != {} and value != []:
            payload[key] = value
    extras = {
        key: value
        for key, value in (request.model_extra or {}).items()
        if not key.startswith("_byte_")
        and key
        not in {
            "byte_native_api_surface",
            "byte_native_prompt",
            "byte_native_payload",
        }
        and value is not None
    }
    if extras:
        payload["provider_parameters"] = extras
    native_api_surface = str(
        (request.model_extra or {}).get("byte_native_api_surface") or ""
    )
    if native_api_surface:
        payload["native_api_surface"] = native_api_surface
    native_payload = (request.model_extra or {}).get("byte_native_payload")
    if isinstance(native_payload, dict):
        payload["native_request_body"] = copy.deepcopy(native_payload)
    if native_api_surface == "completions":
        payload["prompt"] = copy.deepcopy(
            (request.model_extra or {}).get("byte_native_prompt", "")
        )

def _intent_class(request: ChatRequest) -> str:
    prompt = request_prompt(request).lower()
    metadata = request.metadata or {}
    if str(metadata.get("context_kind") or "").lower() == "code":
        edit_terms = ("edit", "patch", "replace", "refactor", "fix", "update", "modify", "change")
        return "code_edit" if any(term in prompt for term in edit_terms) else "code_example"
    full_generation_terms = (
        "all details",
        "app",
        "backend",
        "build",
        "clone",
        "complete code",
        "complete html",
        "component",
        "comprehensive",
        "css",
        "dashboard",
        "detailed",
        "deep dive",
        "entire",
        "frontend",
        "full code",
        "full explanation",
        "full html",
        "full page",
        "html",
        "implement",
        "javascript",
        "landing page",
        "long form",
        "react",
        "shopify",
        "single file",
        "source code",
        "step by step",
        "typescript",
        "website",
        "write code",
    )
    if any(term in prompt for term in full_generation_terms):
        return "full_generation"
    code_terms = ("java code", "python code", "javascript code", "typescript code", "html", "css", "function", "class", "program")
    if any(term in prompt for term in code_terms):
        return "code_example"
    # P2-5 (D7): token-level LANGUAGE + VERB detection. "Write a Java app that prints
    # two lines" carried none of the exact bigrams above and fell to "unknown" (the
    # incident), where the old generic style contract degraded the answer.
    prompt_words = set(re.findall(r"[a-z+#]+", prompt))
    language_tokens = {"java", "python", "javascript", "typescript", "golang", "rust", "ruby", "php", "kotlin", "swift", "sql", "c++", "c#", "bash", "perl", "scala", "haskell"}
    code_verbs = {"write", "create", "make", "show", "give", "build", "code", "implement", "generate", "print", "fix", "debug"}
    if (prompt_words & language_tokens) and (prompt_words & code_verbs):
        edit_terms = ("edit", "patch", "replace", "refactor", "fix", "update", "modify", "change")
        return "code_edit" if any(term in prompt for term in edit_terms) else "code_example"
    structured_terms = ("json", "csv", "table", "schema", "yaml", "xml")
    if any(term in prompt for term in structured_terms):
        return "structured_output"
    if _short_form_intent(request):
        return "short_answer"
    explanation_terms = ("explain", "how", "why", "walk me through", "describe")
    if any(term in prompt for term in explanation_terms):
        return "explanation"
    creative_terms = ("story", "poem", "copywrite", "ad copy", "creative")
    if any(term in prompt for term in creative_terms):
        return "creative"
    # P2-5 (D7): a LONG pasted input with no keyword match is a digest/analysis ask in
    # practice — classifying it gives the verifier and effort floors a real signal
    # (and an honest contract) instead of "unknown".
    if approx_tokens(prompt) > 1200:
        return "analysis"
    return "unknown"

def _short_form_intent(request: ChatRequest) -> bool:
    prompt = request_prompt(request).lower()
    short_terms = (
        "brief",
        "bullet",
        "classify",
        "concise",
        "extract",
        "headline",
        "in one paragraph",
        "key points",
        "list",
        "short",
        "summarize",
        "summary",
        "tl;dr",
        "title",
    )
    return any(term in prompt for term in short_terms)

def _message_text_for_core(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or ""))
        return "\n".join(part for part in parts if part)
    return str(content or "")

def _canonical_text(value: str) -> str:
    text_value = unicodedata.normalize("NFKC", value or "").lower()
    text_value = re.sub(r"https?://\S+", "<url>", text_value)
    text_value = re.sub(r"\b[0-9a-f]{16,}\b", "<hash>", text_value)
    text_value = re.sub(r"\s+", " ", text_value)
    return text_value.strip()

def _attachment_identity_seed(request: ChatRequest) -> str:
    """A9: the attachment-set identity for cache/replay/coalesce keys.

    Non-empty whenever the request references attachments -- the expansion stamp
    (sha256 of the sorted content hashes) when present, else a deterministic hash
    of the sorted ids -- so the same words over a DIFFERENT document can never
    share a cache identity, even when expansion injected no text at all."""
    ids = [str(item) for item in (getattr(request, "attachment_ids", None) or []) if str(item)]
    if not ids:
        return ""
    stamped = str((request.metadata or {}).get("byte_attachment_identity") or "")
    if stamped:
        return stamped
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()

def _request_identity_hash(alias: str, model_ref: str, adapter_profile: str, messages: list[dict[str, Any]], request: ChatRequest) -> str:
    generation = {
        "alias": alias,
        "model_ref": model_ref,
        "adapter_profile": adapter_profile,
        "messages": messages,
        "temperature": request.temperature,
        "top_p": request.top_p,
        "top_k": request.top_k,
        "max_tokens": request.max_tokens,
        "max_completion_tokens": request.max_completion_tokens,
        "stop": request.stop,
        "response_format": request.response_format,
        "tools": request.tools,
        "tool_choice": request.tool_choice,
        "parallel_tool_calls": request.parallel_tool_calls,
        "seed": request.seed,
        "n": request.n,
        "frequency_penalty": request.frequency_penalty,
        "presence_penalty": request.presence_penalty,
        "logprobs": request.logprobs,
        "top_logprobs": request.top_logprobs,
        "reasoning_effort": request.reasoning_effort,
        "verbosity": request.verbosity,
        "thinking": request.thinking,
        "modalities": request.modalities,
        "audio": request.audio,
        "prediction": request.prediction,
        "service_tier": request.service_tier,
        "user": request.user,
        "provider_parameters": dict(request.model_extra or {}),
        "provider_metadata": _provider_metadata(request),
        "store": request.store,
    }
    # A9: the documents are part of the request identity. Without this, a request whose
    # attachment expanded to NO text (or to an identical dense prefix) collides with the
    # same words over a different -- or no -- document.
    attachment_identity = _attachment_identity_seed(request)
    if attachment_identity:
        generation["attachment_identity"] = attachment_identity
    return hashlib.sha256(json.dumps(generation, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")).hexdigest()

def _response_reuse_allowed(request: ChatRequest, optimizations: dict[str, Any], surface: str) -> tuple[bool, str]:
    if not bool(optimizations.get("exact_reuse", False)):
        return False, "exact reuse gate inactive"
    if "direct" in surface:
        return False, "direct baseline"
    idempotency_key = str(
        (request.metadata or {}).get("_byte_idempotency_key")
        or (request.metadata or {}).get("byte_idempotency_key")
        or (request.model_extra or {}).get("idempotency_key")
        or ""
    ).strip()
    if not idempotency_key:
        return False, "explicit idempotency key required"
    if request.tools:
        return False, "tool-bearing requests require an exact live tool turn"
    if _tool_result_items(request):
        return False, "tool results require the tool-result cache path"
    try:
        deterministic = request.temperature is not None and float(request.temperature) == 0.0
        if not deterministic and request.seed is None:
            return False, "deterministic generation required"
    except (TypeError, ValueError):
        return False, "temperature invalid"
    if request.n not in {None, 1}:
        return False, "multiple completions require a live provider call"
    if request.logprobs or request.top_logprobs is not None:
        return False, "log probabilities require a live provider call"
    if request.modalities or request.audio:
        return False, "generated media requires a live provider call"
    if request.store:
        return False, "provider storage side effects require a live provider call"
    prompt = _canonical_text(request_prompt(request))
    if not prompt or len(prompt) < 24:
        return False, "prompt too short"
    if any(term in prompt for term in CACHE_COLLISION_TERMS):
        return False, "cache collision risk"
    if any(term in prompt for term in VOLATILE_CACHE_TERMS):
        return False, "fresh answer required"
    if str((request.metadata or {}).get("cache") or "").lower() in {"off", "false", "0"}:
        return False, "request disabled cache"
    return True, "eligible"

async def _add_cache_row(session: AsyncSession, row: Any) -> bool:
    """Insert a uniquely-constrained cache row under a savepoint. Returns False on
    a unique conflict — a concurrent identical request won the race — instead of
    raising, so a best-effort cache write can never turn a finished response into a
    500. Callers decide whether to re-fetch the winner or simply skip."""
    try:
        async with session.begin_nested():
            session.add(row)
            await session.flush()
        return True
    except IntegrityError:
        return False

def _tool_result_items(request: ChatRequest) -> list[dict[str, Any]]:
    # Legacy metadata path (Byte-proprietary) is kept, but real harnesses never send
    # it -- harvest tool results from the TRANSCRIPT too: pair each role 'tool' message
    # with the preceding assistant tool_calls entry of the same id.
    items: list[dict[str, Any]] = []
    value = (request.metadata or {}).get("tool_results")
    if isinstance(value, list):
        items.extend(item for item in value if isinstance(item, dict))
    call_index: dict[str, dict[str, Any]] = {}
    for msg in request.messages or []:
        role = getattr(msg, "role", None)
        if role == "assistant":
            for call in getattr(msg, "tool_calls", None) or []:
                if isinstance(call, dict) and call.get("id"):
                    fn = call.get("function") if isinstance(call.get("function"), dict) else {}
                    call_index[str(call["id"])] = {"name": str(fn.get("name") or ""), "arguments": fn.get("arguments")}
        elif role == "tool":
            call_id = str(getattr(msg, "tool_call_id", None) or "")
            if not call_id:
                continue
            content = getattr(msg, "content", None)
            result_text = content if isinstance(content, str) else _message_text_for_core({"content": content})
            paired = call_index.get(call_id, {})
            args = paired.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except (TypeError, ValueError):
                    args = {}
            items.append(
                {
                    "tool_name": paired.get("name") or getattr(msg, "name", None) or "",
                    "args": args if isinstance(args, dict) else {},
                    "result": result_text,
                    "tool_call_id": call_id,
                }
            )
    return items

def _request_has_code_block(request: ChatRequest) -> bool:
    """Detect a fenced code block in the request so a coding harness hitting the
    plain /v1 gateway (surface byte_compatible, no context_kind metadata) still
    engages the code-context optimizations. A triple-backtick fence is an
    unambiguous signal — it never appears in conversational chat prompts."""
    for message in request.messages:
        text = _message_text_for_core(message.model_dump())
        if "```" in text:
            return True
    return False

async def _single_enabled_alias(session: AsyncSession, org_id: int) -> ByteAlias:
    aliases = list((await session.execute(select(ByteAlias).where(ByteAlias.org_id == org_id, ByteAlias.enabled.is_(True)).order_by(ByteAlias.id.asc()).limit(2))).scalars())
    if not aliases:
        raise LookupError("BYTE_ALIAS_NOT_CONFIGURED")
    if len(aliases) != 1:
        raise LookupError("BYTE_MODEL_SCOPE_REQUIRED")
    return aliases[0]

async def _demote_effect_gates(
    session: AsyncSession,
    org_id: int,
    effects: dict[str, Any],
    reason: str,
    dimensions: dict[str, Any] | GateDimensions | None = None,
) -> None:
    def value(effect: Any, key: str) -> Any:
        return effect.get(key) if isinstance(effect, dict) else getattr(effect, key, None)

    if isinstance(dimensions, GateDimensions):
        cell = dimensions
    elif isinstance(dimensions, dict):
        allowed = {field.name for field in dataclasses.fields(GateDimensions)}
        values = {key: value for key, value in dimensions.items() if key in allowed}
        if not all(
            key in values
            for key in (
                "adapter_profile",
                "endpoint_fingerprint",
                "model_alias",
                "api_surface",
                "workload_family",
                "stream_mode",
                "tool_mode",
                "modality",
                "harness",
            )
        ):
            return
        cell = GateDimensions(**values)
    else:
        return
    activations: dict[str, MethodActivation] = {}
    for method_id, effect in effects.items():
        if (
            method_id not in METHOD_REGISTRY
            or not bool(value(effect, "eligible"))
            or not bool(value(effect, "applied"))
        ):
            continue
        activations[method_id] = MethodActivation(
            state=str(value(effect, "activation_state") or "active"),
            budget_ms=25.0,
            certification_id=str(value(effect, "certification_id") or ""),
            compatibility_id=str(value(effect, "compatibility_id") or ""),
        )
    if activations:
        await demote_method_activations(
            session,
            org_id=org_id,
            dimensions=cell,
            activations=activations,
            reason=reason,
        )


async def _prepare_exact_endpoint_payload(
    session: AsyncSession,
    request: ChatRequest,
    surface: str,
    org_id: int | None = None,
) -> tuple[str, ByteAlias, dict[str, Any], dict[str, Any]]:
    selected_org_id = int(org_id or (await ensure_org(session)).id)

    from .attachments import expand_request_attachments_full

    request = await expand_request_attachments_full(session, request, selected_org_id)
    requested_model = _normalize_default_model(request.model)
    client = (request.metadata or {}).get("_byte_client") if isinstance((request.metadata or {}).get("_byte_client"), dict) else {}
    scoped_model = str(client.get("model_alias") or "").strip()
    selected_model = (
        scoped_model or (await _single_enabled_alias(session, selected_org_id)).alias
        if requested_model == "auto"
        else requested_model
    )
    alias, endpoint = await resolve_alias(session, selected_model, org_id=selected_org_id)
    endpoint_url = decrypt_text(endpoint.endpoint_cipher)
    model_ref = decrypt_text(alias.model_cipher)
    if is_non_chat_model(model_ref):
        raise ValueError("BYTE_NON_CHAT_MODEL_NOT_ALLOWED")

    adapter_profile = _normalize_native_adapter(endpoint.adapter_profile)
    compatible_profiles = {BYTE_AUTO, BYTE_COMPATIBLE, BYTE_REASONING, BYTE_PRIVATE, BYTE_AZURE}
    direct_messages: list[dict[str, Any]] = []
    raw_images: list[dict[str, Any]] = []
    for message in request.messages:
        item = message.model_dump(exclude_none=True)
        original_content = getattr(message, "_byte_original_content", None)
        if original_content is not None and adapter_profile in compatible_profiles:
            item["content"] = copy.deepcopy(original_content)
        direct_messages.append(item)
        raw_images.extend(copy.deepcopy(getattr(message, "_byte_images", None) or []))
    direct_messages = normalize_tool_message_pairing(direct_messages)
    direct_payload: dict[str, Any] = {
        "endpoint_url": endpoint_url,
        "secret_key": decrypt_text(endpoint.secret_cipher),
        "model_ref": model_ref,
        "messages": direct_messages,
        "adapter_profile": adapter_profile,
        "byte_org_id": selected_org_id,
        "byte_provider_account_id": endpoint.id,
        "input_price_per_million": float(alias.input_price_per_million or 0.0),
        "byte_cache_read_ratio": cached_input_price_ratio(
            model_ref,
            adapter_profile,
            fallback=get_settings().provider_cached_input_price_ratio,
        ),
    }
    if raw_images and adapter_profile not in compatible_profiles:
        direct_payload["byte_vision_images"] = raw_images
    _append_generation_fields(direct_payload, request)
    requested_native_surface = str(
        direct_payload.get("native_api_surface")
        or (
            "responses"
            if "responses" in surface
            else "messages"
            if "messages" in surface
            else "completions"
            if "completion" in surface and "chat" not in surface
            else "chat"
        )
    )
    direct_payload["native_inbound_surface"] = requested_native_surface
    if adapter_profile in compatible_profiles:
        outbound_surface = (
            requested_native_surface
            if requested_native_surface in {"chat", "completions", "responses"}
            else "chat"
        )
    elif adapter_profile == "byte_messages":
        outbound_surface = "messages"
    elif adapter_profile in {"byte_generative", "byte_vertex"}:
        outbound_surface = (
            "interactions"
            if requested_native_surface == "interactions"
            else "generate"
        )
    elif adapter_profile == "byte_cohere":
        outbound_surface = "cohere_chat"
    elif adapter_profile == "byte_bedrock":
        outbound_surface = "bedrock_converse"
    else:
        outbound_surface = "chat"
    direct_payload["native_api_surface"] = outbound_surface
    explicit_session = str(
        (request.metadata or {}).get("_byte_session_id")
        or (request.metadata or {}).get("byte_session_id")
        or (request.metadata or {}).get("session_id")
        or client.get("session_id")
        or ""
    )
    session_endpoint_fingerprint = endpoint_capability_fingerprint(direct_payload)
    explicit_session = derive_context_session_id(
        explicit_session_id=explicit_session,
        org_id=selected_org_id,
        endpoint_fingerprint=session_endpoint_fingerprint,
        model_revision=model_ref,
        messages=direct_messages,
    )
    direct_payload["byte_session_id"] = explicit_session[:128]
    register_context_lineage(
        session_id=explicit_session,
        org_id=selected_org_id,
        endpoint_fingerprint=session_endpoint_fingerprint,
        model_revision=model_ref,
        messages=direct_messages,
    )
    direct_snapshot = capture_direct_payload(
        direct_payload,
        api_surface=outbound_surface,
    )
    payload = dict(direct_payload)
    payload["messages"] = [dict(message) for message in direct_messages]
    if isinstance(direct_payload.get("tools"), list):
        payload["tools"] = list(direct_payload["tools"])

    optimization_started = time.perf_counter()
    measurement = current_exact_measurement()
    harness = str((measurement.harness if measurement else "") or client.get("harness") or client.get("integration") or "unknown")
    api_surface = requested_native_surface
    provider_capabilities = dataclasses.asdict(capabilities_for(adapter_profile, model_ref))
    provider_capabilities["prompt_cache_control"] = prompt_cache_control(
        adapter_profile,
        model_ref,
        endpoint_url,
    )
    provider_capabilities["native_tool_search"] = (
        api_surface in {"responses", "messages"}
        and adapter_profile
        in {"byte_auto", "byte_compatible", "byte_reasoning", "byte_messages"}
    )
    dimensions = gate_dimensions(
        payload=direct_payload,
        model_alias=alias.alias,
        api_surface=api_surface,
        request=request,
        harness=harness,
        capabilities=provider_capabilities,
    )
    if measurement is None:
        active_methods = await active_methods_for_cell(session, selected_org_id, dimensions)
    elif measurement.lane == "direct":
        active_methods = {}
    else:
        certification_ids = measurement.certifications()
        active_methods = {
            method_id: MethodActivation(
                state="candidate",
                budget_ms=25.0,
                certification_id=certification_ids[method_id],
            )
            for method_id in measurement.forced_method_ids
            if method_id in certification_ids
        }
    gated_methods = dict(active_methods)
    active_methods = {
        method_id: gate
        for method_id, gate in active_methods.items()
        if method_supports_request(
            method_id,
            api_surface=api_surface,
            request=request,
            capabilities=provider_capabilities,
        )
    }
    if (
        "byte_cache_lattice" in active_methods
        and provider_capabilities.get("prompt_cache_control") == "gemini"
        and outbound_surface == "generate"
    ):
        cached_content = cached_content_for_payload(payload)
        if cached_content is not None:
            payload["cached_content_name"] = cached_content.name
            payload["gemini_cached_system_and_tools"] = True
            payload["byte_explicit_cache_storage_cost_known"] = False
    effects = initial_method_effects(active_methods)
    for method_id, effect in effects.items():
        if not method_supports_request(
            method_id,
            api_surface=api_surface,
            request=request,
            capabilities=provider_capabilities,
        ):
            effect.reason = "surface_or_capability_unsupported"
    flags = automatic_policy_flags(active_methods)
    active_budgets = [
        float(gate.budget_ms)
        for gate in active_methods.values()
        if float(gate.budget_ms) > 0
    ]
    deadline_ms = (
        min(active_budgets)
        if active_budgets
        else preflight_budget_ms((request.metadata or {}).get("direct_p50_ms"))
    )
    transform_proofs = apply_payload_methods(
        payload,
        effects,
        request,
        provider_capabilities,
    )
    cache_effect = effects.get("byte_cache_lattice")
    if (
        cache_effect is not None
        and cache_effect.eligible
        and provider_capabilities.get("prompt_cache_control") == "gemini"
        and outbound_surface == "generate"
        and not payload.get("cached_content_name")
        and str(cache_effect.telemetry.get("status") or "") == "planned"
    ):
        schedule_cached_content(payload)
    transformed_regions = {
        str(proof.get("region") or "")
        for proof in transform_proofs
        if isinstance(proof, dict)
    }
    payload["byte_messages_transformed"] = bool(
        transformed_regions & {"messages", "media", "rag_context", "tool_results"}
    )
    payload["byte_tools_transformed"] = "tools" in transformed_regions
    payload["byte_payload_transformed"] = bool(
        payload["byte_messages_transformed"] or payload["byte_tools_transformed"]
    )

    preflight_ms = (time.perf_counter() - optimization_started) * 1000.0
    identity_match = endpoint_identity(
        payload,
        api_surface=outbound_surface,
    ) == direct_snapshot["endpoint_identity"]
    preflight_failure_reason = ""
    if preflight_ms > deadline_ms or not identity_match:
        failure_reason = (
            "planning_latency_failure"
            if preflight_ms > deadline_ms
            else "endpoint_identity_violation"
        )
        preflight_failure_reason = failure_reason
        await _demote_effect_gates(
            session,
            selected_org_id,
            effects,
            failure_reason,
            dimensions,
        )
        payload = dict(direct_payload)
        payload["messages"] = [dict(message) for message in direct_messages]
        for effect in effects.values():
            effect.applied = False
            effect.measurement_basis = "none"
            effect.reason = "preflight_timeout" if preflight_ms > deadline_ms else "endpoint_identity_violation"
            effect.physical_input_tokens_removed = 0
        identity_match = True

    moved_tokens = sum(effect.physical_input_tokens_removed for effect in effects.values() if effect.applied)
    generation_contract = {
        key: direct_payload.get(key)
        for key in (
            "temperature",
            "max_tokens",
            "max_completion_tokens",
            "top_p",
            "top_k",
            "stop",
            "tool_choice",
            "seed",
            "n",
            "reasoning_effort",
            "thinking",
            "parallel_tool_calls",
            "service_tier",
            "frequency_penalty",
            "presence_penalty",
            "logprobs",
            "top_logprobs",
            "verbosity",
            "modalities",
            "audio",
            "prediction",
            "stream_options",
            "user",
            "response_format",
            "store",
        )
        if key in direct_payload
    }
    if isinstance(direct_payload.get("provider_parameters"), dict):
        generation_contract["provider_parameters"] = copy.deepcopy(
            direct_payload["provider_parameters"]
        )
    envelope = NativeRequestEnvelope(
        inbound_surface=requested_native_surface,
        outbound_surface=outbound_surface,
        raw_payload=copy.deepcopy(
            direct_payload.get("native_request_body")
            if isinstance(direct_payload.get("native_request_body"), dict)
            else {}
        ),
        normalized_ir={
            "messages": copy.deepcopy(payload.get("messages") or []),
            "tools": copy.deepcopy(payload.get("tools") or []),
        },
        endpoint_contract_hash=endpoint_contract_hash(
            endpoint_identity=str(direct_snapshot["endpoint_identity"]),
            inbound_surface=requested_native_surface,
            outbound_surface=outbound_surface,
            model_ref=model_ref,
            generation=generation_contract,
        ),
        semantic_proof_hash=semantic_proof_hash(
            direct_payload,
            payload,
            transform_proofs,
        ),
        capability_signature=capability_signature(
            adapter_profile=adapter_profile,
            model_ref=model_ref,
            outbound_surface=outbound_surface,
            capabilities=provider_capabilities,
        ),
    )
    direct_input_tokens = max(
        1,
        approx_tokens(
            json.dumps(
                {
                    "messages": direct_messages,
                    "tools": direct_payload.get("tools") or [],
                },
                sort_keys=True,
                default=str,
            )
        ),
    )
    opportunity_ceiling_pct = min(
        100.0,
        max(0.0, moved_tokens / direct_input_tokens * 100.0),
    )
    flags.update(
        {
            "automatic_policy": True,
            "method_registry_version": METHOD_VERSION,
            "gate_cell_fingerprint": dimensions.fingerprint,
            "gate_dimensions": dataclasses.asdict(dimensions),
            "active_method_ids": sorted(active_methods),
            "certification_ids": sorted(
                {
                    str(gate.certification_id)
                    for gate in active_methods.values()
                    if str(gate.certification_id)
                }
            ),
            "method_effects": {key: dataclasses.asdict(value) for key, value in effects.items()},
            "endpoint_identity": direct_snapshot["endpoint_identity"],
            "endpoint_identity_match": identity_match,
            "byte_payload_hash": payload_hash(payload),
            "native_request_envelope": envelope.public_payload(),
            "transform_proofs": transform_proofs,
            "_provider_payload_for_usage": copy.deepcopy(payload),
            "direct_payload_snapshot": direct_snapshot,
            "response_reuse_lookup_messages": direct_messages,
            "byte_vision_images": list(payload.get("byte_vision_images") or []),
            "intent_class": _intent_class(request),
            "context_kind": str((request.metadata or {}).get("context_kind") or ("code" if surface in {"byte_code", "byte_code_compare"} or _request_has_code_block(request) else "chat")),
            "provider_call_skipped": False,
            "physical_input_tokens_removed": moved_tokens,
            "opportunity_ceiling_pct": opportunity_ceiling_pct,
            "opportunity_state": "eligible" if active_methods else "no_safe_opportunity",
            "no_opportunity_reason": ""
            if active_methods
            else "surface_or_capability_unsupported"
            if gated_methods
            else "certification_not_active",
            "stage_timings_ms": {"planning_ms": int(preflight_ms)},
            "preflight_budget_ms": deadline_ms,
            "preflight_ms": preflight_ms,
            "preflight_failure_reason": preflight_failure_reason,
            "tool_turn_pairing_preserved": bool(
                validate_task_output(
                    "tool_turn_pairing",
                    payload.get("messages") or [],
                    payload.get("messages") or [],
                ).get("passed")
            )
            if request.tools
            else True,
            "measurement_lane": measurement.lane if measurement else "production",
        }
    )
    return requested_model, alias, payload, flags

async def prepare_chat_payload(
    session: AsyncSession, request: ChatRequest, surface: str, org_id: int | None = None
) -> tuple[str, ByteAlias, dict[str, Any], dict[str, Any]]:
    return await _prepare_exact_endpoint_payload(session, request, surface, org_id=org_id)

def _provider_retryable(code: str) -> bool:
    return code in SAME_ENDPOINT_RETRYABLE_ERRORS

_BUDGET_FINISH_REASONS = {"length", "max_tokens", "max_output_tokens"}

def _finish_reason_hit_budget(finish_reason: Any) -> bool:
    """True when the provider stopped because it hit the output-token budget. An empty
    completion with this reason is a LEGITIMATE truncated-at-budget result (small
    max_tokens, or all the budget consumed by reasoning) -- not a provider failure -- so
    it must surface as 200 + empty content + finish_reason length, never a 502."""
    return str(finish_reason or "").lower() in _BUDGET_FINISH_REASONS

async def _complete_same_endpoint(
    session: AsyncSession,
    *,
    payload: dict[str, Any],
    original_alias: ByteAlias,
    org_id: int,
    request: ChatRequest | None = None,
    optimizations: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any], str, dict[str, Any], ByteAlias]:
    _ = (session, org_id, request)
    retry = {"attempts": 0, "alias": original_alias.alias, "reason": "", "status": "not_used", "same_endpoint": True}
    for attempt in range(2):
        try:
            result = await native_complete(payload, get_settings().request_timeout_seconds)
            tool_calls = list(result.tool_calls or [])
            native_surface = str(payload.get("native_api_surface") or "")
            native_terminal = bool(
                native_surface == "generate"
                and isinstance(result.raw, dict)
                and (
                    isinstance(result.raw.get("candidates"), list)
                    or isinstance(result.raw.get("promptFeedback"), dict)
                )
            )
            allow_empty = bool(tool_calls) or native_terminal
            if not str(result.content or "").strip() and not allow_empty and not _finish_reason_hit_budget(result.finish_reason):
                raise ByteNativeError("BYTE_NATIVE_EMPTY_RESPONSE")
            telemetry = dict(result.usage or {})
            if (
                str(payload.get("native_api_surface") or "") == "responses"
                and isinstance(result.raw, dict)
                and str(result.raw.get("object") or "") == "response"
                and isinstance(result.raw.get("output"), list)
            ):
                telemetry["_native_response"] = dict(result.raw)
            if (
                str(payload.get("native_api_surface") or "") == "interactions"
                and isinstance(result.raw, dict)
                and str(result.raw.get("object") or "") == "interaction"
                and isinstance(result.raw.get("steps"), list)
            ):
                telemetry["_native_response"] = dict(result.raw)
            if (
                native_surface == "generate"
                and isinstance(result.raw, dict)
                and (
                    isinstance(result.raw.get("candidates"), list)
                    or isinstance(result.raw.get("promptFeedback"), dict)
                )
            ):
                telemetry["_native_response"] = dict(result.raw)
            if (
                native_surface == "messages"
                and isinstance(result.raw, dict)
                and str(result.raw.get("type") or "") == "message"
                and isinstance(result.raw.get("content"), list)
            ):
                telemetry["_native_response"] = dict(result.raw)
            choices = result.raw.get("choices") if isinstance(result.raw, dict) else None
            if isinstance(choices, list):
                telemetry["_provider_choices"] = [dict(choice) for choice in choices if isinstance(choice, dict)]
            if result.finish_reason:
                telemetry["finish_reason"] = result.finish_reason
            if tool_calls:
                telemetry["tool_calls"] = tool_calls
            if attempt:
                retry["status"] = "same_endpoint_retry_succeeded"
            return result.content, telemetry, "", retry, original_alias
        except ByteNativeError as exc:
            if attempt or not _provider_retryable(exc.code):
                raise
            retry.update({"attempts": 1, "reason": exc.code, "status": "same_endpoint_retry"})
            if optimizations is not None:
                optimizations["same_endpoint_retries"] = 1
    raise ByteNativeError("BYTE_NATIVE_UNAVAILABLE")

def _slo_class_for_request(surface: str, request: ChatRequest) -> str:
    metadata = request.metadata or {}
    explicit = str(metadata.get("slo_class") or "").strip().lower()
    if explicit in {"interactive", "streaming", "repair", "batch", "background", "code"}:
        return explicit
    if metadata.get("batch_job_id") or surface == "byte_batch":
        return "batch"
    if "repair" in surface:
        return "repair"
    # Harness surfaces lack stream/code substrings: read the request directly so
    # streaming-default coding traffic does not misclassify as interactive.
    if getattr(request, "stream", False) or "stream" in surface:
        return "streaming"
    client = metadata.get("_byte_client") if isinstance(metadata.get("_byte_client"), dict) else {}
    scope = client.get("scope") if isinstance(client.get("scope"), dict) else metadata.get("scope") if isinstance(metadata.get("scope"), dict) else {}
    integration = str(client.get("integration") or metadata.get("integration") or "").lower()
    if "code" in surface or bool(scope.get("tool")) or "code" in integration:
        return "code"
    if "repair" in surface:
        return "repair"
    if str(metadata.get("priority") or "").lower() in {"low", "background"}:
        return "background"
    return "interactive"

def _slo_coalesce_key(*, org_id: int, alias: ByteAlias, payload: dict[str, Any], request: ChatRequest, surface: str) -> str:
    payload_messages = payload.get("messages") if isinstance(payload.get("messages"), list) else []
    identity = {
        "org_id": org_id,
        "alias": alias.alias,
        "model_ref": str(payload.get("model_ref") or ""),
        "adapter_profile": str(payload.get("adapter_profile") or ""),
        "endpoint_identity": endpoint_identity(payload, api_surface=surface),
        "surface": surface,
        "messages": payload_messages,
        "max_tokens": payload.get("max_tokens"),
        "temperature": request.temperature,
        "top_p": request.top_p,
        "top_k": request.top_k,
        "stop": request.stop,
        "response_format": request.response_format,
        "tools": request.tools,
        "tool_choice": request.tool_choice,
        "parallel_tool_calls": request.parallel_tool_calls,
        "seed": request.seed,
        "n": request.n,
        "frequency_penalty": request.frequency_penalty,
        "presence_penalty": request.presence_penalty,
        "logprobs": request.logprobs,
        "top_logprobs": request.top_logprobs,
        "reasoning_effort": request.reasoning_effort,
        "verbosity": request.verbosity,
        "thinking": request.thinking,
        "modalities": request.modalities,
        "audio": request.audio,
        "prediction": request.prediction,
        "service_tier": request.service_tier,
        "provider_parameters": dict(request.model_extra or {}),
        "store": request.store,
    }
    # A9: the documents are part of the coalesce identity UNCONDITIONALLY whenever the
    # request references attachments -- two near-simultaneous "Tell me about this" sends
    # over different documents must never share a leader stream.
    _aid_seed = _attachment_identity_seed(request)
    if _aid_seed:
        identity["attachment_identity"] = _aid_seed
    return hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode("utf-8")).hexdigest()

async def _complete_with_coalescing(
    session: AsyncSession,
    *,
    payload: dict[str, Any],
    original_alias: ByteAlias,
    org_id: int,
    request: ChatRequest,
    surface: str,
    optimizations: dict[str, Any],
) -> tuple[str, dict[str, Any], str, dict[str, Any], ByteAlias]:
    enabled = bool(optimizations.get("request_coalescing"))
    optimizations["coalescing"] = {
        "status": "active" if enabled else "disabled",
        "class": _slo_class_for_request(surface, request),
        "queue_wait_ms": 0,
        "coalesced_requests": 0,
    }
    if not enabled:
        return await _complete_same_endpoint(
            session,
            payload=payload,
            original_alias=original_alias,
            org_id=org_id,
            request=request,
            optimizations=optimizations,
        )

    key = _slo_coalesce_key(org_id=org_id, alias=original_alias, payload=payload, request=request, surface=surface)
    started = time.perf_counter()
    async with _SLO_LOCK:
        entry = _SLO_INFLIGHT.get(key)
        if entry is None:
            future: asyncio.Future[tuple[str, dict[str, Any], str, dict[str, Any], str]] = asyncio.get_running_loop().create_future()
            _SLO_INFLIGHT[key] = {"future": future, "waiters": 0}
            leader = True
        else:
            entry["waiters"] = int(entry.get("waiters") or 0) + 1
            future = entry["future"]
            leader = False

    if not leader:
        content, leader_usage, error_code, retry, _alias_name = await future
        prompt_tokens = usage_count(leader_usage, "prompt_tokens", "input_tokens", "tokens_in")
        completion_tokens = usage_count(leader_usage, "completion_tokens", "output_tokens", "tokens_out")
        optimizations["provider_call_skipped"] = True
        optimizations["response_reuse"] = {
            **dict(optimizations.get("response_reuse") or {}),
            "status": "hit",
            "kind": "coalesced",
            "reason": "exact duplicate request coalesced",
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }
        optimizations["coalescing"] = {
            "status": "coalesced",
            "class": _slo_class_for_request(surface, request),
            "queue_wait_ms": int((time.perf_counter() - started) * 1000),
            "coalesced_requests": 1,
        }
        telemetry = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "provider_call_skipped": True,
            "byte_cached_prompt_tokens": prompt_tokens,
            "byte_cached_output_tokens": completion_tokens,
            "finish_reason": str(leader_usage.get("finish_reason") or ""),
        }
        if isinstance(leader_usage.get("tool_calls"), list):
            telemetry["tool_calls"] = list(leader_usage["tool_calls"])
        return content, telemetry, error_code, retry, original_alias

    try:
        result = await _complete_same_endpoint(
            session,
            payload=payload,
            original_alias=original_alias,
            org_id=org_id,
            request=request,
            optimizations=optimizations,
        )
        async with _SLO_LOCK:
            entry = _SLO_INFLIGHT.pop(key, {})
            waiters = int(entry.get("waiters") or 0)
            pending = entry.get("future")
            if pending is not None and not pending.done():
                content, telemetry, error_code, retry, selected_alias = result
                pending.set_result((content, telemetry, error_code, retry, selected_alias.alias))
        optimizations["coalescing"] = {
            "status": "active",
            "class": _slo_class_for_request(surface, request),
            "queue_wait_ms": 0,
            "coalesced_requests": waiters,
        }
        if waiters == 0:
            _mark_exact_method_effect(
                optimizations,
                "byte_exact_work",
                applied=False,
                reason="no_concurrent_exact_duplicate",
            )
        return result
    except Exception as exc:
        async with _SLO_LOCK:
            entry = _SLO_INFLIGHT.pop(key, {})
            pending = entry.get("future")
            if int(entry.get("waiters") or 0) and pending is not None and not pending.done():
                pending.set_exception(exc)
        raise

def _mark_exact_method_effect(
    optimizations: dict[str, Any],
    method_id: str,
    *,
    applied: bool,
    reason: str,
    measurement_basis: str = "none",
    cache_skipped_input_tokens: int = 0,
    provider_cached_input_tokens: int = 0,
    provider_cache_write_input_tokens: int = 0,
    measured_savings_usd: float = 0.0,
    telemetry: dict[str, Any] | None = None,
) -> None:
    effects = optimizations.get("method_effects")
    if not isinstance(effects, dict) or not isinstance(effects.get(method_id), dict):
        return
    effect = effects[method_id]
    effect.update(
        {
            "applied": bool(applied),
            "reason": reason,
            "measurement_basis": measurement_basis,
            "cache_skipped_input_tokens": max(0, int(cache_skipped_input_tokens)),
            "provider_cached_input_tokens": max(0, int(provider_cached_input_tokens)),
            "provider_cache_write_input_tokens": max(
                0,
                int(provider_cache_write_input_tokens),
            ),
            "measured_savings_usd": float(measured_savings_usd),
        }
    )
    if telemetry:
        effect["telemetry"] = {**dict(effect.get("telemetry") or {}), **telemetry}


def _tool_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
    ).hexdigest()


def _record_tool_events(
    session: AsyncSession,
    *,
    request: ChatRequest,
    record: ByteRequest,
    usage: dict[str, Any],
) -> None:
    calls: dict[str, dict[str, Any]] = {}
    for message in request.messages:
        message_dict = message.model_dump(exclude_none=True)
        if message.role == "assistant":
            for call in message_dict.get("tool_calls") or []:
                if not isinstance(call, dict):
                    continue
                function = (
                    call.get("function")
                    if isinstance(call.get("function"), dict)
                    else {}
                )
                call_id = str(call.get("id") or "")
                if call_id:
                    calls[call_id] = {
                        "name": str(function.get("name") or call.get("name") or ""),
                        "arguments": function.get("arguments") or {},
                    }
        elif message.role == "tool":
            call_id = str(message_dict.get("tool_call_id") or "")
            call = calls.get(call_id, {})
            content = message_dict.get("content") or ""
            failed = bool(
                message_dict.get("is_error")
                or str(message_dict.get("status") or "").lower()
                in {"error", "failed", "failure"}
                or re.search(
                    r"(?im)^\s*(?:error|failed)\s*:|command exited with code\s+(?!0\b)-?\d+",
                    str(content),
                )
            )
            session.add(
                ByteToolEvent(
                    org_id=record.org_id,
                    request_id=record.id,
                    principal_id=record.principal_id,
                    session_id=record.session_id,
                    harness=record.harness,
                    tool_name=str(call.get("name") or message_dict.get("name") or "unknown")[:160],
                    call_id_hash=_tool_hash(call_id),
                    arguments_hash=_tool_hash(call.get("arguments") or {}),
                    result_hash=_tool_hash(content),
                    status="failed" if failed else "completed",
                    duration_ms=max(
                        0,
                        int(
                            (request.metadata or {}).get("tool_duration_ms")
                            or 0
                        ),
                    ),
                )
            )
    for call in usage.get("tool_calls") or []:
        if not isinstance(call, dict):
            continue
        function = (
            call.get("function")
            if isinstance(call.get("function"), dict)
            else {}
        )
        call_id = str(call.get("id") or "")
        session.add(
            ByteToolEvent(
                org_id=record.org_id,
                request_id=record.id,
                principal_id=record.principal_id,
                session_id=record.session_id,
                harness=record.harness,
                tool_name=str(function.get("name") or call.get("name") or "unknown")[:160],
                call_id_hash=_tool_hash(call_id),
                arguments_hash=_tool_hash(function.get("arguments") or {}),
                result_hash="",
                status="requested",
                duration_ms=0,
            )
        )

async def _record_exact_endpoint_metrics(
    session: AsyncSession,
    *,
    request: ChatRequest,
    requested_model: str,
    alias: ByteAlias,
    surface: str,
    latency_ms: int,
    tokens_out: int,
    status: str,
    error_code: str,
    usage: dict[str, Any] | None,
    org_id: int | None,
    ttft_ms: int,
    optimizations: dict[str, Any],
    output_content: str,
    error_detail: str,
    error_status: int,
) -> dict[str, Any]:
    persistence_started = time.perf_counter()
    selected_org_id = int(org_id or alias.org_id)
    usage = dict(usage or {})
    provider_call_skipped = bool(optimizations.get("provider_call_skipped") or usage.get("provider_call_skipped"))
    reported_in = usage_count(usage, "prompt_tokens", "input_tokens", "tokens_in")
    reported_out = usage_count(usage, "completion_tokens", "output_tokens", "tokens_out")
    cached_input_tokens = usage_count(
        usage,
        "cached_tokens",
        "cached_input_tokens",
        "cache_read_input_tokens",
        "prompt_cache_hit_tokens",
    )
    cache_write_tokens = usage_count(
        usage,
        "cache_creation_input_tokens",
        "cache_write_input_tokens",
        "cache_creation_tokens",
    )
    input_excludes_cache_tokens = bool(usage.get("input_excludes_cache_tokens"))
    accounted_in = (
        reported_in + cached_input_tokens + cache_write_tokens
        if input_excludes_cache_tokens
        else reported_in
    )
    snapshot = optimizations.get("direct_payload_snapshot") if isinstance(optimizations.get("direct_payload_snapshot"), dict) else {}
    direct_payload = snapshot.get("payload") if isinstance(snapshot.get("payload"), dict) else {}
    provider_payload = (
        optimizations.get("_provider_payload_for_usage")
        if isinstance(optimizations.get("_provider_payload_for_usage"), dict)
        else direct_payload
    )
    trust = validate_provider_usage(
        accounted_in if any(key in usage for key in ("prompt_tokens", "input_tokens", "tokens_in")) else None,
        reported_out if any(key in usage for key in ("completion_tokens", "output_tokens", "tokens_out")) else None,
        provider_payload,
        provider_call_skipped=provider_call_skipped,
    )
    optimizations["usage_state"] = trust.state
    optimizations["usage_validation"] = dataclasses.asdict(trust)

    response_reuse = optimizations.get("response_reuse") if isinstance(optimizations.get("response_reuse"), dict) else {}
    skipped_input_tokens = max(0, int(response_reuse.get("prompt_tokens") or usage.get("byte_cached_prompt_tokens") or 0))
    skipped_output_tokens = max(0, int(response_reuse.get("completion_tokens") or usage.get("byte_cached_output_tokens") or 0))
    if provider_call_skipped:
        reported_in = 0
        accounted_in = 0
        reported_out = 0
        kind = str(response_reuse.get("kind") or "")
        method_id = "byte_exact_work"
        _mark_exact_method_effect(
            optimizations,
            method_id,
            applied=True,
            reason="provider_call_skipped",
            measurement_basis="cache_skipped",
            cache_skipped_input_tokens=skipped_input_tokens,
            telemetry={"cache_skipped_output_tokens": skipped_output_tokens, "reuse_kind": kind},
        )

    effects = optimizations.get("method_effects") if isinstance(optimizations.get("method_effects"), dict) else {}
    full_quote = await billing_quote_for_alias(session, accounted_in, reported_out, alias)
    regular_cost_usd = float(full_quote["cost_usd"])
    direct_cost_usd = regular_cost_usd
    byte_cost_usd = regular_cost_usd
    savings_usd = 0.0
    provider_cache_net_savings_usd = 0.0
    measurement_basis = "none"
    if provider_call_skipped and trust.state == "trusted":
        skipped_quote = await billing_quote_for_alias(session, skipped_input_tokens, skipped_output_tokens, alias)
        direct_cost_usd = float(skipped_quote["cost_usd"])
        byte_cost_usd = 0.0
        savings_usd = direct_cost_usd
        measurement_basis = "cache_skipped"
        kind = str(response_reuse.get("kind") or "")
        method_id = "byte_exact_work"
        _mark_exact_method_effect(
            optimizations,
            method_id,
            applied=True,
            reason="provider_call_skipped",
            measurement_basis=measurement_basis,
            cache_skipped_input_tokens=skipped_input_tokens,
            measured_savings_usd=savings_usd,
        )
    elif (cached_input_tokens > 0 or cache_write_tokens > 0) and trust.state == "trusted":
        ratio = cached_input_price_ratio(_decrypt_or_empty(alias.model_cipher), fallback=get_settings().provider_cached_input_price_ratio)
        input_price = float(full_quote["input_price_per_million"]) / 1_000_000.0
        read_discount = cached_input_tokens * input_price * (1.0 - ratio)
        write_premium = cache_write_tokens * input_price * 0.25
        provider_cache_net_savings_usd = read_discount - write_premium
        byte_cost_usd = max(0.0, regular_cost_usd - provider_cache_net_savings_usd)
        prefix_effect = effects.get("byte_cache_lattice")
        prefix_attributable = (
            isinstance(prefix_effect, dict)
            and bool(prefix_effect.get("eligible"))
            and bool(prefix_effect.get("applied"))
            and not (
                provider_payload.get("cached_content_name")
                and not provider_payload.get(
                    "byte_explicit_cache_storage_cost_known"
                )
            )
        )
        observation = {
            "provider_cached_input_tokens": cached_input_tokens,
            "provider_cache_write_input_tokens": cache_write_tokens,
            "net_discount_usd": provider_cache_net_savings_usd,
            "cache_read_price_ratio": ratio,
            "cache_write_price_ratio": 1.25,
        }
        optimizations["provider_cache_observation"] = observation
        if prefix_attributable:
            direct_cost_usd = regular_cost_usd
            savings_usd = provider_cache_net_savings_usd
            measurement_basis = "provider_usage_delta"
            _mark_exact_method_effect(
                optimizations,
                "byte_cache_lattice",
                applied=True,
                reason="provider_reported_cache_usage",
                measurement_basis=measurement_basis,
                provider_cached_input_tokens=cached_input_tokens,
                provider_cache_write_input_tokens=cache_write_tokens,
                measured_savings_usd=savings_usd,
                telemetry=observation,
            )
        else:
            direct_cost_usd = byte_cost_usd
            if (
                isinstance(prefix_effect, dict)
                and provider_payload.get("cached_content_name")
            ):
                _mark_exact_method_effect(
                    optimizations,
                    "byte_cache_lattice",
                    applied=True,
                    reason="explicit_cache_storage_cost_unreconciled",
                    measurement_basis="none",
                    provider_cached_input_tokens=cached_input_tokens,
                    provider_cache_write_input_tokens=cache_write_tokens,
                    measured_savings_usd=0.0,
                    telemetry=observation,
                )

    prefix_effect = effects.get("byte_cache_lattice")
    if (
        isinstance(prefix_effect, dict)
        and bool(prefix_effect.get("eligible"))
        and bool(prefix_effect.get("applied"))
        and cached_input_tokens == 0
        and cache_write_tokens == 0
    ):
        _mark_exact_method_effect(
            optimizations,
            "byte_cache_lattice",
            applied=False,
            reason="provider_reported_no_cache_usage",
        )
    if trust.state != "trusted":
        savings_usd = 0.0
        direct_cost_usd = byte_cost_usd
        measurement_basis = "none"
        await _demote_effect_gates(
            session,
            selected_org_id,
            effects,
            "accounting_inconsistency",
            optimizations.get("gate_dimensions"),
        )

    method_ids = sorted(method_id for method_id, effect in effects.items() if method_id in METHOD_REGISTRY and isinstance(effect, dict) and bool(effect.get("eligible")) and bool(effect.get("applied")))
    physical_tokens_removed = sum(max(0, int(effect.get("physical_input_tokens_removed") or 0)) for effect in effects.values() if isinstance(effect, dict) and bool(effect.get("eligible")) and bool(effect.get("applied")))
    endpoint_match = bool(optimizations.get("endpoint_identity_match", True))
    if not endpoint_match:
        savings_usd = 0.0
        direct_cost_usd = byte_cost_usd
        measurement_basis = "none"
        await _demote_effect_gates(
            session,
            selected_org_id,
            effects,
            "endpoint_identity_violation",
            optimizations.get("gate_dimensions"),
        )
    opportunity_state = "optimized" if method_ids else "no_safe_opportunity"
    effect_reasons = [
        str(effect.get("reason") or "")
        for effect in effects.values()
        if isinstance(effect, dict)
        and bool(effect.get("eligible"))
        and not bool(effect.get("applied"))
        and str(effect.get("reason") or "") not in {"", "certification_active"}
    ]
    no_opportunity_reason = (
        ""
        if method_ids
        else effect_reasons[0]
        if effect_reasons
        else str(optimizations.get("no_opportunity_reason") or "no_eligible_method_effect")
    )
    cost_reduction_pct = ((direct_cost_usd - byte_cost_usd) / direct_cost_usd * 100.0) if direct_cost_usd > 0 else 0.0
    attribution = {
        "measurement_basis": measurement_basis,
        "usage_state": trust.state,
        "endpoint_identity_match": endpoint_match,
        "physical_input_tokens_removed": physical_tokens_removed,
        "cache_skipped_input_tokens": skipped_input_tokens if provider_call_skipped else 0,
        "provider_cached_input_tokens": cached_input_tokens,
        "provider_cache_write_input_tokens": cache_write_tokens,
        "provider_cache_observation": dict(optimizations.get("provider_cache_observation") or {}),
        "paired_measurement": dict(optimizations.get("paired_measurement") or {}),
        "methods": effects,
    }
    forensics = {
        "exact_endpoint": {
            "endpoint_identity": str(snapshot.get("endpoint_identity") or ""),
            "direct_payload_hash": str(snapshot.get("payload_hash") or ""),
            "gate_cell_fingerprint": str(optimizations.get("gate_cell_fingerprint") or ""),
            "gate_dimensions": dict(optimizations.get("gate_dimensions") or {}),
            "identity_match": endpoint_match,
        },
        "measurement": attribution,
        "client": dict((request.metadata or {}).get("_byte_client") or {}),
        "error": {"detail": str(error_detail or "")[:500], "status": int(error_status or 0)},
    }
    client_context = dict((request.metadata or {}).get("_byte_client") or {})
    certification_ids = [
        str(value)
        for value in optimizations.get("certification_ids") or []
        if str(value)
    ]
    transform_regions = sorted(
        {
            str(proof.get("region") or "")
            for proof in optimizations.get("transform_proofs") or []
            if isinstance(proof, dict) and str(proof.get("region") or "")
        }
    )
    direct_input_count = (
        skipped_input_tokens if provider_call_skipped else max(0, int(accounted_in))
    )
    stage_timings = dict(optimizations.get("stage_timings_ms") or {})
    endpoint_identity_value = str(snapshot.get("endpoint_identity") or optimizations.get("endpoint_identity") or "")
    plan = await _org_plan_slug(session, selected_org_id)
    provider_mode = await _org_provider_mode(session, selected_org_id)
    rate_card = await _resolve_bcu_rate_card(session, selected_org_id, plan)
    meter = byte_bcu.meter_request(
        plan=plan,
        per_bcu_rate_usd=rate_card.get("rate_usd"),
        service_class="exact_endpoint",
        input_tokens=max(0, int(accounted_in)),
        output_tokens=max(0, int(reported_out)),
        cache_read_tokens=skipped_input_tokens + skipped_output_tokens if provider_call_skipped else 0,
        cache_write_tokens=0,
        provider_supplier_cost_micro_usd=money.to_micro_usd(byte_cost_usd),
        provider_mode=provider_mode,
        request_type="reuse" if provider_call_skipped else "normal",
        billable=(
            str(optimizations.get("measurement_lane") or "production") == "production"
            and trust.state == "trusted"
        ),
        has_provider_work=status == "ok" and (provider_call_skipped or accounted_in > 0 or reported_out > 0),
    )
    record_fields = {
        **meter.as_record_fields(),
        "byte_supplier_cost_micro_usd": money.to_micro_usd(byte_cost_usd),
        "bcu_rate_snapshot_id": str(rate_card.get("snapshot_id") or ""),
        "invoice_currency": get_settings().billing_currency_default.upper(),
        "_meter": meter,
    }
    record = ByteRequest(
        org_id=selected_org_id,
        surface=surface,
        alias=requested_model,
        selected_alias=alias.alias,
        status=status,
        error_code=error_code,
        latency_ms=max(0, int(latency_ms)),
        ttft_ms=max(0, int(ttft_ms)),
        provider_latency_ms=max(0, int(float(stage_timings.get("provider_call_ms") or 0.0))),
        tokens_in=max(0, int(accounted_in)),
        tokens_out=max(0, int(reported_out if reported_out else (tokens_out if status == "ok" and not provider_call_skipped else 0))),
        cost_usd=float(byte_cost_usd),
        raw_cost_usd=float(direct_cost_usd),
        byte_cost_usd=float(byte_cost_usd),
        savings_usd=float(savings_usd),
        cost_reduction_pct=float(cost_reduction_pct),
        measurement_basis=measurement_basis,
        quality_gate_state="passed" if status == "ok" and endpoint_match else "failed",
        quality_result="passed" if status == "ok" and endpoint_match else "failed",
        method_family="exact_endpoint",
        opportunity_state=opportunity_state,
        no_opportunity_reason=no_opportunity_reason,
        method_ids_json=json.dumps(method_ids),
        attribution_json=json.dumps(attribution, sort_keys=True, default=str),
        baseline_alias=alias.alias,
        byte_alias=alias.alias,
        endpoint_identity=endpoint_identity_value,
        endpoint_identity_match=endpoint_match,
        harness=str(client_context.get("harness") or ""),
        client_key_id=int(client_context.get("key_id") or 0) or None,
        principal_id=str(client_context.get("principal_id") or ""),
        team_id=str(client_context.get("team_id") or ""),
        cost_center_id=str(client_context.get("cost_center_id") or ""),
        session_id=str((request.metadata or {}).get("_byte_session_id") or "")[:128],
        tool_id=str(client_context.get("integration") or "")[:80],
        attribution_confidence="exact" if client_context.get("key_id") else "derived",
        direct_input_tokens=direct_input_count,
        actual_input_tokens=max(0, int(accounted_in)),
        theoretical_saving_ceiling_pct=float(
            optimizations.get("opportunity_ceiling_pct") or 0.0
        ),
        certification_ids_json=json.dumps(certification_ids),
        transform_regions_json=json.dumps(transform_regions),
        provider_call_skipped=provider_call_skipped,
        physical_input_tokens_removed=physical_tokens_removed,
        cache_skipped_input_tokens=skipped_input_tokens if provider_call_skipped else 0,
        cache_skipped_output_tokens=skipped_output_tokens if provider_call_skipped else 0,
        provider_cached_input_tokens=max(0, int(cached_input_tokens)),
        provider_cache_write_input_tokens=max(0, int(cache_write_tokens)),
        provider_cached_discount_usd=float(provider_cache_net_savings_usd),
        usage_source="cache_skipped" if provider_call_skipped else "usage_untrusted" if trust.state != "trusted" else "provider_reported",
        price_snapshot_id=str(full_quote.get("price_snapshot_id") or ""),
        pricing_status=str(full_quote.get("pricing_status") or "pending"),
        input_price_per_million=float(full_quote.get("input_price_per_million") or 0.0),
        output_price_per_million=float(full_quote.get("output_price_per_million") or 0.0),
        billing_currency=str(full_quote.get("billing_currency") or "USD"),
        cache_layer="hit" if provider_call_skipped else "provider_prefix" if cached_input_tokens else "miss",
        coalesced_requests=max(
            0,
            int(
                (
                    optimizations.get("coalescing")
                    if isinstance(optimizations.get("coalescing"), dict)
                    else {}
                ).get("coalesced_requests")
                or 0
            ),
        ),
        batch_job_id=str((request.metadata or {}).get("batch_job_id") or ""),
        stage_timings_json=json.dumps(stage_timings, sort_keys=True, default=str),
        forensics_json=json.dumps(forensics, sort_keys=True, default=str),
        optimization_layers_json=json.dumps(
            [
                {
                    "method_id": method_id,
                    "measurement_basis": str(effects[method_id].get("measurement_basis") or "none"),
                    "physical_input_tokens_removed": int(effects[method_id].get("physical_input_tokens_removed") or 0),
                    "measured_savings_usd": float(effects[method_id].get("measured_savings_usd") or 0.0),
                }
                for method_id in method_ids
            ],
            sort_keys=True,
        ),
        **_record_fields_for_columns(record_fields),
    )
    session.add(record)
    await session.flush()
    _record_tool_events(
        session,
        request=request,
        record=record,
        usage=usage,
    )
    for method_id, effect in effects.items():
        if method_id not in METHOD_REGISTRY or not isinstance(effect, dict):
            continue
        session.add(
            ByteRequestMethodEffect(
                org_id=selected_org_id,
                request_id=record.id,
                gate_cell_id=None,
                certification_id=str(effect.get("certification_id") or ""),
                method_id=method_id,
                method_version=METHOD_REGISTRY[method_id].version,
                eligibility_state="eligible" if effect.get("eligible") else "ineligible",
                activation_state=str(effect.get("activation_state") or "observing"),
                applied=bool(effect.get("applied")),
                no_opportunity_reason="" if effect.get("applied") else str(effect.get("reason") or "no_safe_opportunity")[:120],
                measurement_basis=str(effect.get("measurement_basis") or "none"),
                usage_state=trust.state,
                physical_input_tokens_removed=max(0, int(effect.get("physical_input_tokens_removed") or 0)),
                cache_skipped_input_tokens=max(0, int(effect.get("cache_skipped_input_tokens") or 0)),
                provider_cached_input_tokens=max(0, int(effect.get("provider_cached_input_tokens") or 0)),
                provider_cache_write_input_tokens=max(
                    0,
                    int(effect.get("provider_cache_write_input_tokens") or 0),
                ),
                measured_savings_usd=float(effect.get("measured_savings_usd") or 0.0),
                overhead_ms=max(0.0, float(effect.get("overhead_ms") or 0.0)),
                quality_result="passed" if status == "ok" and endpoint_match else "failed",
                endpoint_identity_match=endpoint_match,
                telemetry_json=json.dumps(effect.get("telemetry") or {}, sort_keys=True, default=str),
            )
        )
    persistence_ms = (time.perf_counter() - persistence_started) * 1000.0
    stage_timings["persistence_ms"] = round(persistence_ms, 3)
    optimizations["stage_timings_ms"] = stage_timings
    record.stage_timings_json = json.dumps(stage_timings, sort_keys=True, default=str)
    record.byte_overhead_ms = max(
        0,
        int(
            float(stage_timings.get("planning_ms") or 0.0)
            + float(stage_timings.get("cache_lookup_ms") or 0.0)
            + persistence_ms
        ),
    )
    await record_usage_ledger(
        session,
        org_id=selected_org_id,
        request_id=record.id,
        surface=surface,
        record_fields=record_fields,
    )
    await session.commit()
    schedule_context_persistence(
        session_id=str((request.metadata or {}).get("_byte_session_id") or "")
        or str(optimizations.get("direct_payload_snapshot", {}).get("payload", {}).get("byte_session_id") or ""),
        org_id=selected_org_id,
        endpoint_fingerprint=str(
            (optimizations.get("gate_dimensions") or {}).get("endpoint_fingerprint")
            or endpoint_identity_value
        ),
        model_revision=str(
            (optimizations.get("gate_dimensions") or {}).get("model_revision")
            or alias.alias
        ),
        native_surface=str(
            (optimizations.get("native_request_envelope") or {}).get("outbound_surface")
            or surface
        ),
        messages=[message.model_dump(exclude_none=True) for message in request.messages],
    )
    public_snapshot = {key: value for key, value in snapshot.items() if key != "payload"}
    public_optimizations = {
        **{
            key: value
            for key, value in optimizations.items()
            if not key.startswith("_")
        },
        "direct_payload_snapshot": public_snapshot,
        "measurement_basis": measurement_basis,
        "usage_state": trust.state,
        "physical_input_tokens_removed": physical_tokens_removed,
        "persistence_ms": persistence_ms,
    }
    return {
        "request_id": record.id,
        "latency_ms": max(0, int(latency_ms)),
        "ttft_ms": max(0, int(ttft_ms)),
        "tokens_in": max(0, int(accounted_in)),
        "tokens_out": max(0, int(reported_out if reported_out else (tokens_out if status == "ok" and not provider_call_skipped else 0))),
        "cost_usd": float(byte_cost_usd),
        "raw_cost_usd": float(direct_cost_usd),
        "byte_cost_usd": float(byte_cost_usd),
        "savings_usd": float(savings_usd),
        "cost_reduction_pct": float(cost_reduction_pct),
        "status": status,
        "error_code": error_code,
        "error_detail": str(error_detail or "")[:500],
        "error_status": int(error_status or 0),
        "selected_alias": alias.alias,
        "provider_call_skipped": provider_call_skipped,
        "finish_reason": str(usage.get("finish_reason") or ""),
        "optimizations": public_optimizations,
        "method_ids": method_ids,
        "opportunity_state": opportunity_state,
        "no_opportunity_reason": no_opportunity_reason,
        "measurement_basis": measurement_basis,
        "usage_state": trust.state,
    }

def _exact_response_cache_key(
    alias: ByteAlias,
    payload: dict[str, Any],
    request: ChatRequest,
    messages: list[dict[str, Any]],
    optimizations: dict[str, Any],
) -> str:
    request_key = _request_identity_hash(
        alias.alias,
        str(payload.get("model_ref") or ""),
        str(payload.get("adapter_profile") or ""),
        messages,
        request,
    )
    identity = {
        "request_key": request_key,
        "endpoint_identity": str(optimizations.get("endpoint_identity") or ""),
        "method_version": METHOD_VERSION,
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()

async def _lookup_exact_response(
    session: AsyncSession,
    *,
    org_id: int,
    alias: ByteAlias,
    payload: dict[str, Any],
    request: ChatRequest,
    messages: list[dict[str, Any]],
    optimizations: dict[str, Any],
    surface: str,
) -> dict[str, Any]:
    started = time.perf_counter()
    allowed, reason = _response_reuse_allowed(request, optimizations, surface)
    prompt_tokens = sum(approx_tokens(_message_text_for_core(message)) for message in messages)
    result = {
        "status": "miss" if allowed else "skipped",
        "kind": "",
        "reason": reason,
        "content": "",
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "lookup_ms": 0.0,
    }
    if not allowed:
        result["lookup_ms"] = (time.perf_counter() - started) * 1000.0
        return result
    cache_key = _exact_response_cache_key(alias, payload, request, messages, optimizations)
    row = (
        await session.execute(
            select(ByteCacheEntry)
            .where(
                ByteCacheEntry.org_id == org_id,
                ByteCacheEntry.alias == alias.alias,
                ByteCacheEntry.cache_key == cache_key,
                ByteCacheEntry.usage_state == "trusted",
            )
            .limit(1)
        )
    ).scalar_one_or_none()
    now = datetime.now(UTC)
    expires_at = row.expires_at if row is not None else None
    if expires_at is not None and expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=UTC)
    if row is None or (expires_at is not None and expires_at <= now):
        result.update({"cache_key": cache_key, "prompt_tokens": prompt_tokens})
        result["lookup_ms"] = (time.perf_counter() - started) * 1000.0
        return result
    await session.execute(
        update(ByteCacheEntry)
        .where(ByteCacheEntry.id == row.id)
        .values(reuse_count=ByteCacheEntry.reuse_count + 1, last_hit_at=now)
        .execution_options(synchronize_session=False)
    )
    result.update(
        {
            "status": "hit",
            "kind": "exact",
            "reason": "deterministic exact response reuse",
            "cache_key": cache_key,
            "content": decrypt_text(row.answer_cipher),
            "prompt_tokens": max(0, int(row.prompt_tokens or 0)),
            "completion_tokens": max(0, int(row.completion_tokens or 0)),
            "reuse_count": max(1, int(row.reuse_count or 0) + 1),
            "lookup_ms": (time.perf_counter() - started) * 1000.0,
        }
    )
    return result

async def _store_exact_response(
    session: AsyncSession,
    *,
    org_id: int,
    alias: ByteAlias,
    payload: dict[str, Any],
    request: ChatRequest,
    messages: list[dict[str, Any]],
    content: str,
    usage: dict[str, Any],
    optimizations: dict[str, Any],
    surface: str,
) -> None:
    allowed, reason = _response_reuse_allowed(request, optimizations, surface)
    if not allowed or not content.strip() or usage.get("tool_calls"):
        optimizations["response_reuse"] = {
            **dict(optimizations.get("response_reuse") or {}),
            "store_status": "skipped",
            "store_reason": reason if not allowed else "tool response",
        }
        return
    finish_reason = str(usage.get("finish_reason") or "").lower()
    if finish_reason in _BUDGET_FINISH_REASONS:
        optimizations["response_reuse"] = {
            **dict(optimizations.get("response_reuse") or {}),
            "store_status": "skipped",
            "store_reason": "incomplete output",
        }
        return
    has_input_usage = any(key in usage for key in ("prompt_tokens", "input_tokens", "tokens_in"))
    has_output_usage = any(key in usage for key in ("completion_tokens", "output_tokens", "tokens_out"))
    prompt_tokens = usage_count(usage, "prompt_tokens", "input_tokens", "tokens_in")
    completion_tokens = usage_count(usage, "completion_tokens", "output_tokens", "tokens_out")
    trust = validate_provider_usage(
        prompt_tokens if has_input_usage else None,
        completion_tokens if has_output_usage else None,
        payload,
    )
    if trust.state != "trusted":
        optimizations["response_reuse"] = {
            **dict(optimizations.get("response_reuse") or {}),
            "store_status": "skipped",
            "store_reason": "provider usage untrusted",
        }
        return
    cache_key = _exact_response_cache_key(alias, payload, request, messages, optimizations)
    now = datetime.now(UTC)
    row = (
        await session.execute(
            select(ByteCacheEntry).where(
                ByteCacheEntry.org_id == org_id,
                ByteCacheEntry.alias == alias.alias,
                ByteCacheEntry.cache_key == cache_key,
            )
        )
    ).scalar_one_or_none()
    if row is None:
        row = ByteCacheEntry(
            org_id=org_id,
            cache_key=cache_key,
            alias=alias.alias,
            answer_cipher=encrypt_text(content),
            prompt_tokens=max(0, int(prompt_tokens)),
            completion_tokens=max(0, int(completion_tokens)),
            usage_state="trusted",
            expires_at=now + timedelta(hours=1),
        )
        await _add_cache_row(session, row)
    else:
        row.answer_cipher = encrypt_text(content)
        row.prompt_tokens = max(0, int(prompt_tokens))
        row.completion_tokens = max(0, int(completion_tokens))
        row.usage_state = "trusted"
        row.expires_at = now + timedelta(hours=1)
    optimizations["response_reuse"] = {
        **dict(optimizations.get("response_reuse") or {}),
        "store_status": "stored",
        "cache_key": cache_key,
        "prompt_tokens": max(0, int(prompt_tokens)),
        "completion_tokens": max(0, int(completion_tokens)),
    }

async def execute_chat(session: AsyncSession, request: ChatRequest, surface: str = "byte", org_id: int | None = None) -> tuple[str, dict[str, Any]]:
    started = time.perf_counter()
    requested_model, alias, payload, optimizations = await prepare_chat_payload(
        session,
        request,
        surface,
        org_id=org_id,
    )
    selected_org_id = int(org_id or alias.org_id)
    direct_messages = optimizations.get("response_reuse_lookup_messages")
    if not isinstance(direct_messages, list):
        direct_messages = payload.get("messages") if isinstance(payload.get("messages"), list) else []
    status = "ok"
    error_code = ""
    error_detail = ""
    upstream_error_body = ""
    error_status = 0
    content = ""
    telemetry: dict[str, Any] = {}
    try:
        reuse = await _lookup_exact_response(
            session,
            org_id=selected_org_id,
            alias=alias,
            payload=payload,
            request=request,
            messages=direct_messages,
            optimizations=optimizations,
            surface=surface,
        )
        optimizations["response_reuse"] = reuse
        optimizations.setdefault("stage_timings_ms", {})["cache_lookup_ms"] = int(float(reuse.get("lookup_ms") or 0.0))
        if reuse.get("status") != "hit":
            _mark_exact_method_effect(
                optimizations,
                "byte_exact_work",
                applied=False,
                reason=str(reuse.get("reason") or "no_exact_reuse_hit"),
                telemetry={"lookup_ms": float(reuse.get("lookup_ms") or 0.0)},
            )
        if reuse.get("status") == "hit":
            content = str(reuse.get("content") or "")
            telemetry = {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "provider_call_skipped": True,
                "byte_cached_prompt_tokens": int(reuse.get("prompt_tokens") or 0),
                "byte_cached_output_tokens": int(reuse.get("completion_tokens") or 0),
            }
            optimizations["provider_call_skipped"] = True
        else:
            provider_started = time.perf_counter()
            content, telemetry, error_code, _retry, _selected_alias = await _complete_with_coalescing(
                session,
                payload=payload,
                original_alias=alias,
                org_id=selected_org_id,
                request=request,
                surface=surface,
                optimizations=optimizations,
            )
            optimizations.setdefault("stage_timings_ms", {})["provider_call_ms"] = int((time.perf_counter() - provider_started) * 1000)
            if not optimizations.get("provider_call_skipped"):
                await _store_exact_response(
                    session,
                    org_id=selected_org_id,
                    alias=alias,
                    payload=payload,
                    request=request,
                    messages=direct_messages,
                    content=content,
                    usage=telemetry,
                    optimizations=optimizations,
                    surface=surface,
                )
    except ByteNativeError as exc:
        status = "error"
        error_code = exc.code
        upstream_error_body = str(exc.detail or "")
        error_detail = getattr(exc, "provider_message", "") or exc.detail
        error_status = int(getattr(exc, "status", 0) or 0)
        content = "Byte request failed."
    except (ValueError, LookupError, asyncio.CancelledError, KeyboardInterrupt, SystemExit):
        raise
    except Exception as exc:
        logger.exception("BYTE_EXACT_EXECUTION_FAILED surface=%s org_id=%s", surface, selected_org_id)
        status = "error"
        error_code = "BYTE_INTERNAL_ERROR"
        error_detail = str(exc)[:300]
        error_status = 500
        content = "Byte request failed."
    latency_ms = int((time.perf_counter() - started) * 1000)
    tokens_out = usage_count(telemetry, "completion_tokens", "output_tokens", "tokens_out")
    metrics = await _record_exact_endpoint_metrics(
        session,
        request=request,
        requested_model=requested_model,
        alias=alias,
        surface=surface,
        latency_ms=latency_ms,
        tokens_out=tokens_out,
        status=status,
        error_code=error_code,
        usage=telemetry,
        org_id=selected_org_id,
        ttft_ms=latency_ms,
        optimizations=optimizations,
        output_content=content,
        error_detail=error_detail,
        error_status=error_status,
    )
    if isinstance(telemetry.get("tool_calls"), list):
        metrics["tool_calls"] = list(telemetry["tool_calls"])
    if isinstance(telemetry.get("_provider_choices"), list):
        metrics["provider_choices"] = list(telemetry["_provider_choices"])
    if isinstance(telemetry.get("_native_response"), dict):
        metrics["native_response"] = dict(telemetry["_native_response"])
    # This value is response-scoped only. It is intentionally added after persistence
    # so an upstream body can be returned exactly without entering request retention.
    if upstream_error_body and error_status:
        metrics["_upstream_error_body"] = upstream_error_body
    return content, metrics

async def _stream_coalescing_join(key: str, enabled: bool) -> tuple[bool, asyncio.Queue[dict[str, Any]] | None, int]:
    if not enabled:
        return True, None, 0
    async with _SLO_LOCK:
        entry = _STREAM_INFLIGHT.get(key)
        if entry is None or bool(entry.get("committed")):
            _STREAM_INFLIGHT[key] = {"queues": [], "committed": False, "subscribers": 0, "started_at": time.perf_counter()}
            return True, None, 0
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        queues = entry.setdefault("queues", [])
        queues.append(queue)
        entry["subscribers"] = int(entry.get("subscribers") or 0) + 1
        return False, queue, int(entry.get("subscribers") or 0)

async def _stream_coalescing_publish(key: str, payload: dict[str, Any], *, committed: bool = False, final: bool = False) -> int:
    async with _SLO_LOCK:
        entry = _STREAM_INFLIGHT.get(key)
        if entry is None:
            return 0
        if committed:
            entry["committed"] = True
        queues = list(entry.get("queues") or [])
        subscribers = int(entry.get("subscribers") or 0)
        if final:
            _STREAM_INFLIGHT.pop(key, None)
    for queue in queues:
        await queue.put(payload)
    return subscribers

def _merge_stream_usage(current: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    merged = dict(current)
    for key, value in incoming.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_stream_usage(dict(merged[key]), value)
        elif value is not None:
            merged[key] = value
    return merged

async def execute_chat_stream_events(
    session: AsyncSession,
    request: ChatRequest,
    surface: str = "byte_stream",
    org_id: int | None = None,
) -> AsyncIterator[dict[str, Any]]:
    started = time.perf_counter()
    first_delta_at: float | None = None
    requested_model = request.model
    alias: ByteAlias | None = None
    payload: dict[str, Any] = {}
    optimizations: dict[str, Any] = {}
    telemetry: dict[str, Any] = {}
    content_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    status = "ok"
    error_code = ""
    error_detail = ""
    upstream_error_body = ""
    error_status = 0
    selected_org_id = int(org_id or 0)
    stream_key = ""
    stream_leader = False
    completed = False
    direct_messages: list[dict[str, Any]] = []
    try:
        requested_model, alias, payload, optimizations = await prepare_chat_payload(
            session,
            request,
            surface,
            org_id=org_id,
        )
        selected_org_id = int(org_id or alias.org_id)
        payload["stream"] = True
        direct_messages = optimizations.get("response_reuse_lookup_messages")
        if not isinstance(direct_messages, list):
            direct_messages = payload.get("messages") if isinstance(payload.get("messages"), list) else []
        reuse = await _lookup_exact_response(
            session,
            org_id=selected_org_id,
            alias=alias,
            payload=payload,
            request=request,
            messages=direct_messages,
            optimizations=optimizations,
            surface=surface,
        )
        optimizations["response_reuse"] = reuse
        optimizations.setdefault("stage_timings_ms", {})["cache_lookup_ms"] = int(float(reuse.get("lookup_ms") or 0.0))
        if reuse.get("status") != "hit":
            _mark_exact_method_effect(
                optimizations,
                "byte_exact_work",
                applied=False,
                reason=str(reuse.get("reason") or "no_exact_reuse_hit"),
                telemetry={"lookup_ms": float(reuse.get("lookup_ms") or 0.0)},
            )
        if reuse.get("status") == "hit":
            cached_content = str(reuse.get("content") or "")
            telemetry = {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "provider_call_skipped": True,
                "byte_cached_prompt_tokens": int(reuse.get("prompt_tokens") or 0),
                "byte_cached_output_tokens": int(reuse.get("completion_tokens") or 0),
            }
            optimizations["provider_call_skipped"] = True
            first_delta_at = time.perf_counter()
            for index in range(0, len(cached_content), 96):
                delta = cached_content[index : index + 96]
                content_parts.append(delta)
                yield {"done": False, "delta": delta}
        else:
            stream_key = _slo_coalesce_key(
                org_id=selected_org_id,
                alias=alias,
                payload=payload,
                request=request,
                surface=surface,
            )
            stream_leader, queue, _subscriber_count = await _stream_coalescing_join(
                stream_key,
                bool(optimizations.get("streaming_coalescing")),
            )
            provider_started = time.perf_counter()
            if not stream_leader and queue is not None:
                optimizations["coalescing"] = {
                    "status": "coalesced",
                    "class": _slo_class_for_request(surface, request),
                    "queue_wait_ms": 0,
                    "coalesced_requests": 1,
                }
                while True:
                    item = await queue.get()
                    item_type = str(item.get("type") or "")
                    if item_type == "delta":
                        delta = str(item.get("delta") or "")
                        if delta:
                            first_delta_at = first_delta_at or time.perf_counter()
                            content_parts.append(delta)
                            yield {"done": False, "delta": delta}
                    elif item_type == "native_event":
                        raw_event = (
                            dict(item.get("raw_event") or {})
                            if isinstance(item.get("raw_event"), dict)
                            else {}
                        )
                        delta = str(item.get("delta") or "")
                        calls = [
                            call
                            for call in item.get("tool_calls") or []
                            if isinstance(call, dict)
                        ]
                        if delta:
                            first_delta_at = first_delta_at or time.perf_counter()
                            content_parts.append(delta)
                        if calls:
                            first_delta_at = first_delta_at or time.perf_counter()
                            tool_calls.extend(calls)
                        if raw_event:
                            yield {
                                "done": False,
                                "raw_event": raw_event,
                                "delta": delta,
                                "tool_calls": calls,
                            }
                    elif item_type == "tool_calls":
                        calls = [call for call in item.get("tool_calls") or [] if isinstance(call, dict)]
                        if calls:
                            first_delta_at = first_delta_at or time.perf_counter()
                            tool_calls.extend(calls)
                            yield {"done": False, "tool_calls": calls}
                    elif item_type == "choices":
                        choices = [choice for choice in item.get("choices") or [] if isinstance(choice, dict)]
                        if choices:
                            first_delta_at = first_delta_at or time.perf_counter()
                            for choice in choices:
                                if int(choice.get("index") or 0) != 0:
                                    continue
                                delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
                                content = delta.get("content")
                                if isinstance(content, str) and content:
                                    content_parts.append(content)
                                calls = delta.get("tool_calls") if isinstance(delta.get("tool_calls"), list) else []
                                tool_calls.extend(call for call in calls if isinstance(call, dict))
                            yield {"done": False, "choices": choices}
                    elif item_type == "error":
                        raise ByteNativeError(
                            str(item.get("error") or "BYTE_NATIVE_UNAVAILABLE"),
                            str(item.get("detail") or ""),
                            status=int(item.get("status") or 0),
                        )
                    elif item_type == "final":
                        leader_usage = dict(item.get("telemetry") or {})
                        prompt_tokens = usage_count(leader_usage, "prompt_tokens", "input_tokens", "tokens_in")
                        completion_tokens = usage_count(leader_usage, "completion_tokens", "output_tokens", "tokens_out")
                        telemetry = {
                            "prompt_tokens": 0,
                            "completion_tokens": 0,
                            "provider_call_skipped": True,
                            "byte_cached_prompt_tokens": prompt_tokens,
                            "byte_cached_output_tokens": completion_tokens,
                            "finish_reason": str(leader_usage.get("finish_reason") or ""),
                        }
                        optimizations["provider_call_skipped"] = True
                        optimizations["response_reuse"] = {
                            **dict(optimizations.get("response_reuse") or {}),
                            "status": "hit",
                            "kind": "coalesced",
                            "reason": "exact duplicate stream coalesced",
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                        }
                        break
            else:
                emitted = False
                for attempt in range(2):
                    try:
                        async for event in native_stream(payload, get_settings().request_timeout_seconds):
                            telemetry = _merge_stream_usage(telemetry, dict(event.usage or {}))
                            if event.finish_reason:
                                telemetry["finish_reason"] = event.finish_reason
                            raw_event = dict(getattr(event, "raw_event", None) or {})
                            if raw_event:
                                calls = [
                                    dict(call)
                                    for call in event.tool_calls
                                    if isinstance(call, dict)
                                ]
                                if event.delta:
                                    emitted = True
                                    first_delta_at = first_delta_at or time.perf_counter()
                                    content_parts.append(event.delta)
                                if calls:
                                    emitted = True
                                    first_delta_at = first_delta_at or time.perf_counter()
                                    tool_calls.extend(calls)
                                native_event = {
                                    "type": "native_event",
                                    "raw_event": raw_event,
                                    "delta": event.delta,
                                    "tool_calls": calls,
                                }
                                await _stream_coalescing_publish(
                                    stream_key,
                                    native_event,
                                    committed=bool(event.delta or calls),
                                )
                                yield {
                                    "done": False,
                                    "raw_event": raw_event,
                                    "delta": event.delta,
                                    "tool_calls": calls,
                                }
                                continue
                            event_choices = list(getattr(event, "choices", None) or [])
                            if event_choices:
                                emitted = True
                                first_delta_at = first_delta_at or time.perf_counter()
                                for choice in event_choices:
                                    if not isinstance(choice, dict) or int(choice.get("index") or 0) != 0:
                                        continue
                                    delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
                                    content = delta.get("content")
                                    if isinstance(content, str) and content:
                                        content_parts.append(content)
                                    calls = delta.get("tool_calls") if isinstance(delta.get("tool_calls"), list) else []
                                    tool_calls.extend(call for call in calls if isinstance(call, dict))
                                await _stream_coalescing_publish(stream_key, {"type": "choices", "choices": event_choices}, committed=True)
                                yield {"done": False, "choices": event_choices}
                            elif event.tool_calls:
                                calls = [dict(call) for call in event.tool_calls if isinstance(call, dict)]
                                if calls:
                                    emitted = True
                                    first_delta_at = first_delta_at or time.perf_counter()
                                    tool_calls.extend(calls)
                                    await _stream_coalescing_publish(stream_key, {"type": "tool_calls", "tool_calls": calls}, committed=True)
                                    yield {"done": False, "tool_calls": calls}
                            elif event.delta:
                                emitted = True
                                first_delta_at = first_delta_at or time.perf_counter()
                                content_parts.append(event.delta)
                                await _stream_coalescing_publish(stream_key, {"type": "delta", "delta": event.delta}, committed=True)
                                yield {"done": False, "delta": event.delta}
                        if not emitted and not _finish_reason_hit_budget(telemetry.get("finish_reason")):
                            raise ByteNativeError("BYTE_NATIVE_EMPTY_RESPONSE")
                        break
                    except ByteNativeError as exc:
                        if emitted or attempt or not _provider_retryable(exc.code):
                            raise
                        optimizations["same_endpoint_retries"] = 1
                if tool_calls:
                    telemetry["tool_calls"] = list(tool_calls)
                coalesced_requests = await _stream_coalescing_publish(
                    stream_key,
                    {"type": "final", "telemetry": telemetry},
                    final=True,
                )
                optimizations["coalescing"] = {
                    "status": "active",
                    "class": _slo_class_for_request(surface, request),
                    "queue_wait_ms": 0,
                    "coalesced_requests": coalesced_requests,
                }
                if coalesced_requests == 0:
                    _mark_exact_method_effect(
                        optimizations,
                        "byte_exact_work",
                        applied=False,
                        reason="no_concurrent_exact_duplicate",
                    )
                if not tool_calls:
                    await _store_exact_response(
                        session,
                        org_id=selected_org_id,
                        alias=alias,
                        payload=payload,
                        request=request,
                        messages=direct_messages,
                        content="".join(content_parts),
                        usage=telemetry,
                        optimizations=optimizations,
                        surface=surface,
                    )
            optimizations.setdefault("stage_timings_ms", {})["provider_call_ms"] = int((time.perf_counter() - provider_started) * 1000)
        completed = True
    except AttachmentNotReady as exc:
        status = "error"
        error_code = exc.code
        error_detail = str(exc)[:300]
        error_status = 409
        yield {"done": False, "error": error_code, "error_detail": error_detail, "error_status": error_status}
    except (ValueError, LookupError):
        raise
    except ByteNativeError as exc:
        status = "error"
        error_code = exc.code
        upstream_error_body = str(exc.detail or "")
        error_detail = getattr(exc, "provider_message", "") or exc.detail
        error_status = int(getattr(exc, "status", 0) or 0)
        if stream_key and stream_leader:
            await _stream_coalescing_publish(
                stream_key,
                {"type": "error", "error": error_code, "detail": upstream_error_body or error_detail, "status": error_status},
                final=True,
            )
        yield {
            "done": False,
            "error": error_code,
            "error_detail": error_detail,
            "error_status": error_status,
            "upstream_error_body": upstream_error_body,
        }
    except (asyncio.CancelledError, KeyboardInterrupt, SystemExit):
        if stream_key and stream_leader:
            await _stream_coalescing_publish(stream_key, {"type": "error", "error": "BYTE_REQUEST_CANCELLED"}, final=True)
        raise
    except Exception as exc:
        logger.exception("BYTE_EXACT_STREAM_FAILED surface=%s org_id=%s", surface, selected_org_id)
        status = "error"
        error_code = "BYTE_INTERNAL_ERROR"
        error_detail = str(exc)[:300]
        error_status = 500
        if stream_key and stream_leader:
            await _stream_coalescing_publish(
                stream_key,
                {"type": "error", "error": error_code, "detail": error_detail, "status": error_status},
                final=True,
            )
        yield {"done": False, "error": error_code, "error_detail": error_detail, "error_status": error_status}
    finally:
        metrics: dict[str, Any] = {
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "ttft_ms": int((first_delta_at - started) * 1000) if first_delta_at is not None else 0,
            "tokens_in": 0,
            "tokens_out": 0,
            "cost_usd": 0.0,
            "status": status,
            "error_code": error_code,
            "error_detail": error_detail,
            "error_status": error_status,
        }
        if alias is not None:
            if tool_calls:
                telemetry["tool_calls"] = list(tool_calls)
            if not completed and content_parts and not usage_count(telemetry, "completion_tokens", "output_tokens", "tokens_out"):
                optimizations["cancelled_output_tokens"] = approx_tokens("".join(content_parts))
            try:
                metrics = await asyncio.shield(
                    _record_exact_endpoint_metrics(
                        session,
                        request=request,
                        requested_model=requested_model,
                        alias=alias,
                        surface=surface,
                        latency_ms=int((time.perf_counter() - started) * 1000),
                        tokens_out=usage_count(telemetry, "completion_tokens", "output_tokens", "tokens_out"),
                        status=status,
                        error_code=error_code,
                        usage=telemetry,
                        org_id=selected_org_id,
                        ttft_ms=int((first_delta_at - started) * 1000) if first_delta_at is not None else 0,
                        optimizations=optimizations,
                        output_content="".join(content_parts),
                        error_detail=error_detail,
                        error_status=error_status,
                    )
                )
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.warning("BYTE_EXACT_STREAM_FINALIZE_FAILED surface=%s org_id=%s", surface, selected_org_id, exc_info=True)
        yield {"done": True, "content": "".join(content_parts), "metrics": metrics}

async def execute_chat_stream(session: AsyncSession, request: ChatRequest, surface: str = "byte_compatible", org_id: int | None = None) -> AsyncIterator[bytes]:
    # Turn-level run RECORDER tee (F-proof, the single SSE tee point). Opened here only when no
    # recorder is already active (a nested call opens no second bundle) and on by default per org.
    # CRITICAL non-perturbance invariant: each delta is buffered AFTER it is yielded to the client and
    # the bundle is flushed AFTER the stream closes -- the recorder never sits on the token path, never
    # awaits a DB write before forwarding a delta, and any failure is swallowed. Replay reconstructs the
    # original inter-token timing from the recorded arrival offsets, so TTFT is never moved.
    recorder = await byte_recorder.open_session_recorder(session, int(org_id or 0), session_id=str((request.metadata or {}).get("session_id") or ""), label="stream") if org_id is not None else None
    if recorder is not None:
        recorder.begin_turn(
            {
                "model": request.model,
                "messages": [m.model_dump(exclude_none=True) for m in request.messages],
                "tools": request.tools,
                "tool_choice": request.tool_choice,
                "metadata": request.metadata or {},
            }
        )
    saw_tool_calls = False
    streamed_tool_calls: list[dict[str, Any]] = []
    done_metrics: dict[str, Any] = {}
    final_finish_reason = ""
    native_choices_seen = False
    stream_failed = False
    # OpenAI SSE contract (BYTE-054): ONE stable id across every chunk of the stream (clients
    # like the Vercel AI SDK key on it), `created` on every chunk, and `role: assistant` in the
    # FIRST delta. The id is opaque (not the sequential request id) and fixed for the whole
    # stream; `created` is stamped once at stream open.
    stream_id = f"chatcmpl-{uuid4().hex}"
    created = int(time.time())
    role_emitted = False
    choice_roles_emitted: set[int] = set()

    def _chunk(delta: dict[str, Any], finish_reason: str | None, *, usage: dict[str, Any] | None = None) -> dict[str, Any]:
        nonlocal role_emitted
        # The first delta carries role:assistant so a client that expects a role-first delta
        # (OpenAI's contract) initializes the assistant message correctly.
        if not role_emitted and (delta or finish_reason is None):
            delta = {"role": "assistant", **delta}
            role_emitted = True
        chunk: dict[str, Any] = {
            "id": stream_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": request.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        if usage is not None:
            chunk["usage"] = usage
        return chunk

    def _native_choices_chunk(choices: list[dict[str, Any]], usage: dict[str, Any] | None = None) -> dict[str, Any]:
        normalized: list[dict[str, Any]] = []
        for position, choice in enumerate(choices):
            index = int(choice.get("index") if isinstance(choice.get("index"), int) else position)
            delta = dict(choice.get("delta") or {}) if isinstance(choice.get("delta"), dict) else {}
            if index not in choice_roles_emitted:
                delta = {"role": "assistant", **delta}
                choice_roles_emitted.add(index)
            item: dict[str, Any] = {
                "index": index,
                "delta": delta,
                "finish_reason": choice.get("finish_reason"),
            }
            if "logprobs" in choice:
                item["logprobs"] = choice.get("logprobs")
            normalized.append(item)
        body: dict[str, Any] = {
            "id": stream_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": request.model,
            "choices": normalized,
        }
        if usage is not None:
            body["usage"] = usage
        return body

    try:
        async for event in execute_chat_stream_events(session, request, surface, org_id=org_id):
            if event.get("choices"):
                native_choices_seen = True
                choices = [choice for choice in event.get("choices") or [] if isinstance(choice, dict)]
                body = _native_choices_chunk(choices)
                yield f"data: {json.dumps(body)}\n\n".encode()
                if recorder is not None:
                    for choice in choices:
                        if int(choice.get("index") or 0) != 0:
                            continue
                        delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
                        if isinstance(delta.get("content"), str):
                            recorder.record_delta(delta["content"])
                        streamed_tool_calls.extend(call for call in (delta.get("tool_calls") or []) if isinstance(call, dict))
            elif event.get("tool_calls"):
                saw_tool_calls = True
                body = _chunk({"tool_calls": event["tool_calls"]}, None)
                yield f"data: {json.dumps(body)}\n\n".encode()
                # Capture the streamed tool-call fragments AFTER forwarding (off the token path).
                if recorder is not None:
                    streamed_tool_calls.extend(tc for tc in (event.get("tool_calls") or []) if isinstance(tc, dict))
            elif event.get("delta"):
                body = _chunk({"content": event["delta"]}, None)
                yield f"data: {json.dumps(body)}\n\n".encode()
                # Buffer the delta + its wall-clock arrival offset AFTER it has reached the client, so the
                # tee can never delay token delivery; replay reconstructs the timing from these offsets.
                if recorder is not None:
                    recorder.record_delta(str(event["delta"]))
            elif event.get("error"):
                # OpenAI-compatible error frame: clients (Cline, Cursor, opencode, litellm)
                # parse a union of {choices:[...]} | {error:{message,type,code}}. A bare string
                # error breaks that union, so always emit the object shape and a terminal [DONE].
                # ``message`` carries the real upstream reason (e.g. the provider's "model not
                # found" / "context_length_exceeded") so users see why it failed, not just the
                # opaque code; ``code`` keeps the machine-readable Byte code for tooling.
                upstream_body = str(event.get("upstream_error_body") or "")
                upstream_status = int(event.get("error_status") or 0)
                if upstream_body and upstream_status:
                    yield f"data: {upstream_body}\n\n".encode()
                    yield b"data: [DONE]\n\n"
                    stream_failed = True
                    continue
                code = str(event["error"] or "BYTE_GATEWAY_ERROR")
                detail = str(event.get("error_detail") or "").strip()
                message = f"{code}: {detail}" if detail else code
                error_obj: dict[str, Any] = {"message": message, "type": "byte_gateway_error", "code": code}
                if upstream_status:
                    error_obj["param"] = f"upstream_status={upstream_status}"
                yield f"data: {json.dumps({'error': error_obj})}\n\n".encode()
                yield b"data: [DONE]\n\n"
                stream_failed = True
            elif event.get("done"):
                done_metrics = dict(event.get("metrics") or {})
                usage = {
                    "prompt_tokens": done_metrics.get("tokens_in", 0),
                    "completion_tokens": done_metrics.get("tokens_out", 0),
                    "total_tokens": int(done_metrics.get("tokens_in", 0) or 0) + int(done_metrics.get("tokens_out", 0) or 0),
                }
                # Truncation honesty: a stream cut off at the token budget reports finish_reason "length"
                # (not "stop") and flags the usage, so the client knows the answer was clipped. tool_calls win.
                truncated = str(done_metrics.get("finish_reason") or "").lower() in {"length", "max_tokens", "max_output_tokens"}
                finish_reason = "tool_calls" if saw_tool_calls else ("length" if truncated else "stop")
                final_finish_reason = finish_reason
                if finish_reason == "length":
                    usage["byte_truncated"] = True
                if not stream_failed:
                    if native_choices_seen:
                        body = {
                            "id": stream_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": request.model,
                            "choices": [],
                            "usage": usage,
                        }
                    else:
                        body = _chunk({}, finish_reason, usage=usage)
                    yield f"data: {json.dumps(body)}\n\n".encode()
                    yield b"data: [DONE]\n\n"
                # Stamp the recorded turn from the terminal metrics AFTER the client got [DONE].
                if recorder is not None:
                    with contextlib.suppress(Exception):
                        recorder.set_turn_output(
                            request_id=int(done_metrics.get("request_id") or 0),
                            response_text=str(event.get("content") or ""),
                            tool_calls=list(streamed_tool_calls),
                            finish_reason=final_finish_reason,
                            cost_usd=float(done_metrics.get("cost_usd") or 0.0),
                            latency_ms=int(done_metrics.get("latency_ms") or 0),
                        )
    finally:
        # Flush the recorded bundle AFTER the stream closes (off the token path) and always clear the
        # active recorder. Best-effort: a recorder failure never affects the already-delivered stream.
        if recorder is not None:
            with contextlib.suppress(Exception):
                recorder.finalize()
                await byte_recorder.persist_bundle(session, recorder, status="complete")
            byte_recorder.close_active_recorder()

def _anthropic_flatten_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if not isinstance(block, dict):
                parts.append(str(block))
                continue
            btype = block.get("type")
            if btype == "text":
                parts.append(str(block.get("text", "")))
            elif btype == "tool_result":
                inner = block.get("content")
                parts.append(_anthropic_flatten_content(inner) if inner is not None else "")
            elif btype == "tool_use":
                parts.append(json.dumps({"tool_use": block.get("name", ""), "input": block.get("input", {})}))
            else:
                parts.append(f"[{btype or 'block'}]")
        return "\n".join(part for part in parts if part)
    return str(content or "")

def _messages_tools_and_choice(body: dict[str, Any]) -> tuple[list[dict[str, Any]] | None, str | dict[str, Any] | None]:
    """Convert inbound Anthropic Messages tools + tool_choice into the OpenAI shape Byte uses internally."""
    converted: list[dict[str, Any]] | None = None
    raw_tools = body.get("tools")
    if isinstance(raw_tools, list) and raw_tools:
        converted = []
        for tool in raw_tools:
            if isinstance(tool, dict) and tool.get("name"):
                converted.append(
                    {
                        "type": "function",
                        "function": {
                            "name": str(tool.get("name")),
                            "description": str(tool.get("description") or ""),
                            "parameters": tool.get("input_schema") if isinstance(tool.get("input_schema"), dict) else {"type": "object", "properties": {}},
                        },
                    }
                )
    choice: str | dict[str, Any] | None = None
    raw_choice = body.get("tool_choice")
    if isinstance(raw_choice, dict):
        choice_type = str(raw_choice.get("type") or "")
        if choice_type == "any":
            choice = "required"
        elif choice_type == "tool" and raw_choice.get("name"):
            choice = {"type": "function", "function": {"name": str(raw_choice.get("name"))}}
        elif choice_type == "auto":
            choice = "auto"
        elif choice_type == "none":
            # Faithful passthrough: a tools-present, text-only turn. Preserved so the
            # destructive carve-out can tell it apart from auto/required.
            choice = "none"
    return converted, choice

_ANTHROPIC_ROLE_MAP = {
    "user": "user",
    "assistant": "assistant",
    "system": "system",
    "developer": "system",
    "tool": "tool",
    "function": "tool",
}

def _anthropic_message_blocks(role: str, content: Any) -> list[dict[str, Any]]:
    """Expand one Anthropic content-bearing turn into native ByteMessage dicts that
    preserve tool/image structure: tool_use -> assistant.tool_calls, tool_result ->
    role 'tool' with tool_call_id, image -> native content list (so _byte_images
    extracts). Text-only turns keep today's string flatten."""
    if not isinstance(content, list):
        return [{"role": role, "content": _anthropic_flatten_content(content)}]
    out: list[dict[str, Any]] = []
    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    image_blocks: list[dict[str, Any]] = []
    tool_results: list[dict[str, Any]] = []
    for block in content:
        if not isinstance(block, dict):
            text_parts.append(str(block))
            continue
        btype = block.get("type")
        if btype == "text":
            text_parts.append(str(block.get("text", "")))
        elif btype == "tool_use":
            tool_calls.append(
                {
                    "id": str(block.get("id") or ""),
                    "type": "function",
                    "function": {"name": str(block.get("name") or ""), "arguments": json.dumps(block.get("input") or {})},
                }
            )
        elif btype == "tool_result":
            tool_results.append(
                {
                    "role": "tool",
                    "content": _anthropic_flatten_content(block.get("content")),
                    "tool_call_id": str(block.get("tool_use_id") or ""),
                }
            )
        elif btype == "image":
            image_blocks.append(block)
        else:
            text_parts.append(f"[{btype or 'block'}]")
    text = "\n".join(part for part in text_parts if part)
    # Tool results ride their own role 'tool' turns regardless of the source role.
    out.extend(tool_results)
    if role == "assistant" and tool_calls:
        msg: dict[str, Any] = {"role": "assistant", "content": text}
        msg["tool_calls"] = tool_calls
        out.append(msg)
    elif image_blocks:
        parts: list[dict[str, Any]] = list(image_blocks)
        if text:
            parts.insert(0, {"type": "text", "text": text})
        out.append({"role": role, "content": parts})
    elif text or not (tool_results or tool_calls):
        out.append({"role": role, "content": text})
    return out

def _derive_session_id(body: dict[str, Any], messages: list[dict[str, Any]]) -> str:
    """Stable session id: caller header (folded into body as _byte_session) ->
    Anthropic body metadata.user_id -> transcript prefix hash."""
    explicit = body.get("_byte_session")
    if explicit:
        return str(explicit)
    meta = body.get("metadata")
    if isinstance(meta, dict) and meta.get("user_id"):
        return str(meta["user_id"])
    prefix = ""
    for msg in messages:
        if str(msg.get("role") or "") == "user":
            prefix = str(msg.get("content") or "")[:512]
            break
    if not prefix and messages:
        prefix = str(messages[0].get("content") or "")[:512]
    return hashlib.sha256(prefix.encode("utf-8", "ignore")).hexdigest()[:24]

def _ingress_metadata(body: dict[str, Any], messages: list[dict[str, Any]]) -> dict[str, Any]:
    """Thread a stable session id (+ user_id when present) and any caller-supplied
    metadata so session-scoped savings levers light up for harness traffic."""
    meta: dict[str, Any] = {}
    raw = body.get("metadata")
    if isinstance(raw, dict):
        meta["_byte_provider_metadata"] = dict(raw)
    meta["session_id"] = _derive_session_id(body, messages)
    if isinstance(raw, dict) and raw.get("user_id"):
        meta["user_id"] = str(raw["user_id"])
    return meta

def anthropic_to_chat_request(body: dict[str, Any]) -> ChatRequest:
    """Translate an Anthropic Messages API body into Byte's ChatRequest, preserving
    tool_use/tool_result/image structure and threading session metadata."""
    messages: list[dict[str, Any]] = []
    system = body.get("system")
    if system:
        messages.append({"role": "system", "content": _anthropic_flatten_content(system)})
    for msg in body.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        raw_role = msg.get("role")
        # A missing role on a content-bearing turn defaults to user. Known roles map
        # through the table; a non-empty role outside the union is malformed and
        # rejected 400 (BYTE-072 role:'banana' repro).
        if raw_role in (None, ""):
            role = "user"
        else:
            role = _ANTHROPIC_ROLE_MAP.get(str(raw_role).strip().lower())
            if role is None:
                raise ValueError("BYTE_MESSAGES_INVALID_ROLE")
        messages.extend(_anthropic_message_blocks(role, msg.get("content")))
    # A request needs a real user-or-tool turn for the model to answer. An empty list,
    # or a system-only / assistant-only list, is rejected 400 (mirrors the chat surface).
    if not any(message["role"] in ("user", "tool") for message in messages):
        raise ValueError("BYTE_MESSAGES_EMPTY")
    stop = body.get("stop_sequences")
    tools, tool_choice = _messages_tools_and_choice(body)
    extras = {
        key: value
        for key, value in body.items()
        if key
        not in {
            "model",
            "messages",
            "system",
            "temperature",
            "max_tokens",
            "top_p",
            "top_k",
            "stop_sequences",
            "stream",
            "tools",
            "tool_choice",
            "thinking",
            "service_tier",
            "metadata",
            "_byte_session",
        }
    }
    return ChatRequest(
        model=str(body.get("model") or "byte-default"),
        messages=messages,
        temperature=body.get("temperature"),
        max_tokens=body.get("max_tokens"),
        top_p=body.get("top_p"),
        top_k=body.get("top_k"),
        stop=stop if isinstance(stop, str | list) else None,
        stream=bool(body.get("stream")),
        tools=tools,
        tool_choice=tool_choice,
        thinking=body.get("thinking") if isinstance(body.get("thinking"), dict) else None,
        service_tier=str(body.get("service_tier")) if body.get("service_tier") is not None else None,
        metadata=_ingress_metadata(body, messages),
        **extras,
    )

async def execute_messages_stream(session: AsyncSession, request: ChatRequest, org_id: int | None = None) -> AsyncIterator[bytes]:
    message_id = f"msg_byte-{uuid4().hex[:24]}"
    model = request.model

    def sse(event: str, data: dict[str, Any]) -> bytes:
        return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()

    started = False
    errored = False
    text_open = False
    text_index = 0
    next_index = 0
    tool_blocks: dict[int, int] = {}
    stop_reason = "end_turn"
    native_passthrough = False
    async for event in execute_chat_stream_events(session, request, "byte_messages_compat", org_id=org_id):
        if errored:
            # drain the source generator to completion so it closes cleanly
            continue
        upstream_body = str(event.get("upstream_error_body") or "")
        if event.get("error") and upstream_body and int(event.get("error_status") or 0):
            yield f"event: error\ndata: {upstream_body}\n\n".encode()
            errored = True
            continue
        raw_event = event.get("raw_event")
        if isinstance(raw_event, dict):
            native_passthrough = True
            event_type = str(raw_event.get("type") or "message_event")
            yield f"event: {event_type}\ndata: {json.dumps(raw_event)}\n\n".encode()
            continue
        if native_passthrough and event.get("done"):
            continue
        if not started and (event.get("delta") or event.get("tool_calls") or event.get("error") or event.get("done")):
            started = True
            yield sse(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": message_id,
                        "type": "message",
                        "role": "assistant",
                        "model": model,
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 0, "output_tokens": 0},
                    },
                },
            )
        if event.get("delta"):
            if not text_open:
                text_index = next_index
                next_index += 1
                text_open = True
                yield sse("content_block_start", {"type": "content_block_start", "index": text_index, "content_block": {"type": "text", "text": ""}})
            yield sse("content_block_delta", {"type": "content_block_delta", "index": text_index, "delta": {"type": "text_delta", "text": event["delta"]}})
        elif event.get("tool_calls"):
            stop_reason = "tool_use"
            if text_open:
                yield sse("content_block_stop", {"type": "content_block_stop", "index": text_index})
                text_open = False
            for fragment in event.get("tool_calls") or []:
                if not isinstance(fragment, dict):
                    continue
                openai_index = int(fragment.get("index") or 0)
                fn = fragment.get("function") if isinstance(fragment.get("function"), dict) else {}
                if openai_index not in tool_blocks:
                    block_index = next_index
                    next_index += 1
                    tool_blocks[openai_index] = block_index
                    yield sse(
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": block_index,
                            "content_block": {"type": "tool_use", "id": str(fragment.get("id") or ""), "name": str(fn.get("name") or ""), "input": {}},
                        },
                    )
                arguments = fn.get("arguments")
                if arguments:
                    yield sse("content_block_delta", {"type": "content_block_delta", "index": tool_blocks[openai_index], "delta": {"type": "input_json_delta", "partial_json": str(arguments)}})
        elif event.get("error"):
            yield sse("error", {"type": "error", "error": {"type": "api_error", "message": str(event["error"])}})
            errored = True
        elif event.get("done"):
            metrics = dict(event.get("metrics") or {})
            if text_open:
                yield sse("content_block_stop", {"type": "content_block_stop", "index": text_index})
                text_open = False
            for block_index in tool_blocks.values():
                yield sse("content_block_stop", {"type": "content_block_stop", "index": block_index})
            # Truncation honesty: a non-tool stream cut off at the token budget reports stop_reason
            # "max_tokens" (not "end_turn") and flags the usage. A tool_use stop is never overridden.
            if stop_reason != "tool_use" and str(metrics.get("finish_reason") or "").lower() in {"length", "max_tokens", "max_output_tokens"}:
                stop_reason = "max_tokens"
            # Carry the real input_tokens on the terminal usage (message_start emitted 0 because the
            # gateway doesn't know the prompt count until the provider responds). The OpenAI stream twin
            # surfaces prompt_tokens too; without this every Anthropic-API streaming client sees 0 in.
            usage_block: dict[str, Any] = {
                "input_tokens": int(metrics.get("tokens_in", 0) or 0),
                "output_tokens": int(metrics.get("tokens_out", 0) or 0),
            }
            if stop_reason == "max_tokens":
                usage_block["byte_truncated"] = True
            yield sse("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None}, "usage": usage_block})
            yield sse("message_stop", {"type": "message_stop"})

async def metrics_summary(session: AsyncSession, org_id: int | None = None) -> dict[str, Any]:
    request_query = select(ByteRequest)
    if org_id is not None:
        request_query = request_query.where(ByteRequest.org_id == org_id)
    rows = list((await session.execute(request_query)).scalars())
    requests = len(rows)
    latencies = sorted(max(0, int(row.latency_ms or 0)) for row in rows)

    def percentile(fraction: float) -> int:
        if not latencies:
            return 0
        index = min(len(latencies) - 1, max(0, round(fraction * (len(latencies) - 1))))
        return latencies[index]

    trusted = [row for row in rows if str(row.usage_source or "") != "usage_untrusted"]
    measured_savings = sum(
        float(row.savings_usd or 0.0)
        for row in trusted
        if json.loads(row.attribution_json or "{}").get("measurement_basis")
        in {
            "provider_counted_counterfactual",
            "provider_usage_delta",
            "cache_skipped",
            "paired_certified",
            "external_billing_reconciled",
        }
    )
    aliases_query = select(func.count(ByteAlias.id))
    endpoints_query = select(func.count(ByteEndpoint.id))
    if org_id is not None:
        aliases_query = aliases_query.where(ByteAlias.org_id == org_id)
        endpoints_query = endpoints_query.where(ByteEndpoint.org_id == org_id)
    try:
        revenue = await revenue_rollup(session, org_id=org_id)
    except Exception:
        revenue = {}
    return {
        "requests": requests,
        "comparison_requests": 0,
        "avg_latency_ms": int(sum(latencies) / requests) if requests else 0,
        "p50_latency_ms": percentile(0.50),
        "p95_latency_ms": percentile(0.95),
        "p99_latency_ms": percentile(0.99),
        "total_tokens": sum(max(0, int(row.tokens_in or 0)) + max(0, int(row.tokens_out or 0)) for row in rows),
        "cost_usd": sum(max(0.0, float(row.cost_usd or 0.0)) for row in rows),
        "measured_savings_usd": measured_savings,
        "revenue": revenue,
        "error_rate": round(sum(1 for row in rows if row.status == "error") / requests * 100.0, 2) if requests else 0.0,
        "aliases": int((await session.execute(aliases_query)).scalar_one() or 0),
        "endpoints": int((await session.execute(endpoints_query)).scalar_one() or 0),
        "usage_untrusted_requests": sum(1 for row in rows if str(row.usage_source or "") == "usage_untrusted"),
        "endpoint_identity_violations": sum(
            1
            for row in rows
            if json.loads(row.attribution_json or "{}").get("endpoint_identity_match") is False
        ),
        "modules": [
            "Byte Cache Lattice",
            "Byte Causal Context",
            "Byte Tool Graph",
            "Byte Asset Ledger",
            "Byte Exact Work",
            "Byte Verbatim Rail",
        ],
    }

_IDEMPOTENCY_STORE: dict[tuple[str, int, str], tuple[float, str, dict[str, Any]]] = {}

_IDEMPOTENCY_LOCK = threading.Lock()

_IDEMPOTENCY_MAX_ENTRIES = 4096

def idempotency_fingerprint(body: Any) -> str:
    """Stable SHA-256 fingerprint of a request body so the same Idempotency-Key with a different body
    is detectable. Dicts/lists are serialized with sorted keys; anything else falls back to str()."""
    try:
        encoded = json.dumps(body, sort_keys=True, default=str, separators=(",", ":"))
    except Exception:
        encoded = str(body)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

def _idempotency_purge_locked(now: float) -> None:
    """Drop expired rows (and, if still over the cap, the oldest) under the held lock."""
    expired = [key for key, (expires_at, _fp, _resp) in _IDEMPOTENCY_STORE.items() if expires_at <= now]
    for key in expired:
        _IDEMPOTENCY_STORE.pop(key, None)
    if len(_IDEMPOTENCY_STORE) > _IDEMPOTENCY_MAX_ENTRIES:
        # Evict the soonest-to-expire entries first to bound memory.
        for key, _ in sorted(_IDEMPOTENCY_STORE.items(), key=lambda kv: kv[1][0])[: len(_IDEMPOTENCY_STORE) - _IDEMPOTENCY_MAX_ENTRIES]:
            _IDEMPOTENCY_STORE.pop(key, None)

def idempotency_lookup(scope: str, org_id: int, key: str, fingerprint: str) -> dict[str, Any] | None:
    """Return a tuple-shaped result for an Idempotency-Key replay.

    Returns one of:
      * ``{"status": "replay", "response": <prior dict>}`` (same key, same body within TTL).
      * ``{"status": "conflict"}`` (same key, DIFFERENT body within TTL).
      * ``None`` (no live entry; the caller should proceed and then call ``idempotency_store``).
    """
    if not key:
        return None
    now = time.time()
    store_key = (scope, int(org_id), key)
    with _IDEMPOTENCY_LOCK:
        _idempotency_purge_locked(now)
        entry = _IDEMPOTENCY_STORE.get(store_key)
        if entry is None:
            return None
        _expires_at, stored_fp, stored_resp = entry
        if stored_fp != fingerprint:
            return {"status": "conflict"}
        return {"status": "replay", "response": dict(stored_resp)}

def idempotency_store(scope: str, org_id: int, key: str, fingerprint: str, response: dict[str, Any], ttl_seconds: int) -> None:
    """Record a create response for later replay. No-op when ``key`` is empty (today's path)."""
    if not key:
        return
    expires_at = time.time() + max(1, int(ttl_seconds))
    store_key = (scope, int(org_id), key)
    with _IDEMPOTENCY_LOCK:
        _IDEMPOTENCY_STORE[store_key] = (expires_at, fingerprint, dict(response))
        _idempotency_purge_locked(time.time())

async def durable_idempotency_lookup(session: AsyncSession, *, scope: str, org_id: int, key: str, fingerprint: str) -> dict[str, Any] | None:
    """The DURABLE money-path idempotency lookup (replaces the in-memory store for money).

    Returns ``{"status": "replay", "response": <prior dict>}`` (same key + same fingerprint, completed),
    ``{"status": "conflict"}`` (same key, DIFFERENT fingerprint), ``{"status": "pending"}`` (an in-flight
    row), or ``None`` (no row -> the caller proceeds and then records). Unlike the in-memory store this
    survives a restart and never evicts under load, which is required for money."""
    if not key:
        return None
    row = (
        await session.execute(
            select(ByteIdempotency).where(
                ByteIdempotency.scope == str(scope),
                ByteIdempotency.org_id == int(org_id),
                ByteIdempotency.key == str(key),
            )
        )
    ).scalar_one_or_none()
    if row is None:
        return None
    if str(row.fingerprint) != str(fingerprint):
        return {"status": "conflict"}
    if str(row.status) != "completed":
        return {"status": "pending", "response": _json_loads_dict(row.response_json)}
    return {"status": "replay", "response": _json_loads_dict(row.response_json)}

async def durable_idempotency_record(
    session: AsyncSession,
    *,
    scope: str,
    org_id: int,
    key: str,
    fingerprint: str,
    response: dict[str, Any] | None = None,
    status: str = "completed",
) -> None:
    """Upsert a durable idempotency row (the money-path replacement for the in-memory store).

    A first write reserves the key (``status="pending"``); a completing write stamps the response +
    ``status="completed"``. Portable upsert (read-then-write) so it works on sqlite + postgres. No-op when
    ``key`` is empty (today's non-idempotent path)."""
    if not key:
        return
    payload = json.dumps(response or {}, sort_keys=True, default=str)
    existing = (
        await session.execute(
            select(ByteIdempotency).where(
                ByteIdempotency.scope == str(scope),
                ByteIdempotency.org_id == int(org_id),
                ByteIdempotency.key == str(key),
            )
        )
    ).scalar_one_or_none()
    now = datetime.now(UTC)
    if existing is None:
        session.add(
            ByteIdempotency(
                scope=str(scope),
                org_id=int(org_id),
                key=str(key),
                fingerprint=str(fingerprint),
                response_json=payload,
                status=str(status),
                updated_at=now,
            )
        )
    else:
        existing.fingerprint = str(fingerprint)
        existing.response_json = payload
        existing.status = str(status)
        existing.updated_at = now
    await session.flush()

def _json_loads_dict(value: Any) -> dict[str, Any]:
    """Parse a JSON string column to a dict, tolerating bad/empty data (returns {})."""
    try:
        parsed = json.loads(value) if isinstance(value, str) else (value or {})
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}

async def revenue_rollup(session: AsyncSession, org_id: int | None = None) -> dict[str, Any]:
    """The four-ledger revenue rollup for an org (or all orgs), in integer micro-USD + USD floats.

    Sums the immutable usage ledger (the billable population) plus the recurring platform fee from the org's
    subscription/plan. Asserts the reconciliation gross == sum(components) and net == gross - pass_through.
    A NULL ``org_id`` aggregates across orgs but NEVER co-mingles a single org's rows with another's - each
    component is a pure SUM over the scoped ledger. All money stays integer until the USD float view."""
    ledger_query = select(
        func.coalesce(func.sum(ByteUsageLedger.pass_through_micro_usd), 0),
        func.coalesce(func.sum(ByteUsageLedger.bcu_fee_micro_usd), 0),
        func.coalesce(func.sum(ByteUsageLedger.premium_micro_usd), 0),
        func.coalesce(func.sum(ByteUsageLedger.value_share_micro_usd), 0),
        func.coalesce(func.sum(ByteUsageLedger.customer_bill_micro_usd), 0),
        func.coalesce(func.sum(ByteUsageLedger.byte_supplier_cost_micro_usd), 0),
    )
    platform_query = (
        select(func.coalesce(func.sum(BytePlan.platform_fee_micro_usd), 0))
        .select_from(ByteSubscription)
        .join(BytePlan, BytePlan.id == ByteSubscription.plan_id)
        .where(ByteSubscription.status.in_(("trialing", "active", "past_due")))
    )
    if org_id is not None:
        ledger_query = ledger_query.where(ByteUsageLedger.org_id == int(org_id))
        platform_query = platform_query.where(ByteSubscription.org_id == int(org_id))
    pass_through_micro, bcu_micro, premium_micro, value_share_micro, customer_bill_micro, supplier_micro = (await session.execute(ledger_query)).one()
    platform_micro = int((await session.execute(platform_query)).scalar_one() or 0)
    pass_through_micro = int(pass_through_micro or 0)
    bcu_micro = int(bcu_micro or 0)
    premium_micro = int(premium_micro or 0)
    value_share_micro = int(value_share_micro or 0)
    customer_bill_micro = int(customer_bill_micro or 0)
    supplier_micro = int(supplier_micro or 0)

    gross_micro = pass_through_micro + platform_micro + bcu_micro + premium_micro + value_share_micro
    net_micro = gross_micro - pass_through_micro
    # Reconciliation: the per-request customer_bill (pass_through + bcu + premium + value_share, no platform)
    # must equal the ledger components excluding the platform fee. Asserted to the micro-cent.
    customer_components_micro = pass_through_micro + bcu_micro + premium_micro + value_share_micro
    assert customer_bill_micro == customer_components_micro, "BYTE_REVENUE_RECONCILE_CUSTOMER_BILL"
    assert gross_micro == customer_components_micro + platform_micro, "BYTE_REVENUE_RECONCILE_GROSS"
    assert net_micro == gross_micro - pass_through_micro, "BYTE_REVENUE_RECONCILE_NET"

    def _usd(micro: int) -> float:
        return float(money.from_micro_usd(int(micro)))

    return {
        "pass_through_micro_usd": pass_through_micro,
        "platform_micro_usd": platform_micro,
        "bcu_micro_usd": bcu_micro,
        "premium_micro_usd": premium_micro,
        "value_share_micro_usd": value_share_micro,
        "customer_bill_micro_usd": customer_bill_micro,
        "gross_billings_micro_usd": gross_micro,
        "net_revenue_micro_usd": net_micro,
        "byte_supplier_cost_micro_usd": supplier_micro,
        "pass_through_usd": _usd(pass_through_micro),
        "platform_usd": _usd(platform_micro),
        "bcu_usd": _usd(bcu_micro),
        "premium_usd": _usd(premium_micro),
        "value_share_usd": _usd(value_share_micro),
        "customer_bill_usd": _usd(customer_bill_micro),
        "gross_billings_usd": _usd(gross_micro),
        "net_revenue_usd": _usd(net_micro),
    }

async def get_subscription(session: AsyncSession, org_id: int) -> ByteSubscription | None:
    """The org's subscription (1:1) or None. Read-only."""
    return (await session.execute(select(ByteSubscription).where(ByteSubscription.org_id == int(org_id)))).scalar_one_or_none()

async def upsert_plan(
    session: AsyncSession,
    *,
    slug: str,
    name: str = "",
    platform_fee_micro_usd: int = 0,
    included_bcu_micro: int = 0,
    overage_rate_micro_usd: int = 10_000,
    seats: int = 1,
    provider_mode: str = byte_bcu.PROVIDER_MODE_BYOK,
    bcu_tier: str = "list",
    monthly_value_share_cap_micro_usd: int = 0,
    currency: str = "INR",
) -> BytePlan:
    """Create or update a plan by slug (idempotent on slug). Money args are integer micro-units."""
    plan = (await session.execute(select(BytePlan).where(BytePlan.slug == str(slug)))).scalar_one_or_none()
    mode = byte_bcu.normalize_provider_mode(provider_mode)
    if plan is None:
        plan = BytePlan(slug=str(slug))
        session.add(plan)
    plan.name = str(name or slug)
    plan.platform_fee_micro_usd = max(0, int(platform_fee_micro_usd))
    plan.included_bcu_micro = max(0, int(included_bcu_micro))
    plan.overage_rate_micro_usd = max(0, int(overage_rate_micro_usd))
    plan.seats = max(1, int(seats))
    plan.provider_mode = mode
    plan.bcu_tier = str(bcu_tier or "list")
    plan.monthly_value_share_cap_micro_usd = max(0, int(monthly_value_share_cap_micro_usd))
    plan.currency = (str(currency or "INR")).upper()
    await session.flush()
    return plan

async def subscribe_org(
    session: AsyncSession,
    *,
    org_id: int,
    plan_slug: str,
    seats_purchased: int = 0,
    invoice_currency: str = "",
    fx_rate: Decimal | float | int | str | None = None,
) -> ByteSubscription:
    """Subscribe an org to a plan (1:1, idempotent on org). Sets the FSM to trialing, pins the invoice
    currency + a frozen FX snapshot, and aligns the org's provider_mode + plan to the plan. LOCAL state only
    - the Razorpay customer/subscription binding is attached separately (and only when billing is enabled).

    Raises ``BYTE_PLAN_NOT_FOUND`` if the plan slug is unknown. No Razorpay call here (inert-safe)."""
    plan = (await session.execute(select(BytePlan).where(BytePlan.slug == str(plan_slug)))).scalar_one_or_none()
    if plan is None:
        raise ValueError("BYTE_PLAN_NOT_FOUND")
    org = await session.get(Organization, int(org_id))
    if org is None:
        raise ValueError("BYTE_ORG_NOT_FOUND")
    currency = (invoice_currency or plan.currency or get_settings().billing_currency_default).upper()
    # Freeze the FX snapshot. An explicit rate pins USD->invoice-currency; with no rate the snapshot is
    # identity (the invoice is treated as USD-denominated until an operator supplies the live FX rate).
    fx_micro = money.fx_micro_from_rate(fx_rate) if fx_rate is not None else money.FX_MICRO_IDENTITY
    sub = await get_subscription(session, org_id)
    now = datetime.now(UTC)
    if sub is None:
        sub = ByteSubscription(org_id=int(org_id))
        session.add(sub)
    sub.plan_id = int(plan.id)
    sub.status = "trialing"
    sub.current_period_start = now
    sub.current_period_end = now + timedelta(days=30)
    sub.seats_purchased = max(int(seats_purchased), int(plan.seats))
    sub.invoice_currency = currency
    sub.fx_usd_to_currency_micro = int(fx_micro)
    sub.fx_snapshot_id = f"fx-{currency}-{now.strftime('%Y%m%d')}"
    sub.updated_at = now
    # Align the org plan + provider_mode to the subscribed plan (drives the per-request meter + tier).
    org.plan = str(plan.slug)
    org.provider_mode = byte_bcu.normalize_provider_mode(plan.provider_mode)
    await session.flush()
    return sub

def _subscription_status_from_event(event_type: str) -> str | None:
    """Map a Razorpay event type to the LOCAL subscription FSM target state (or None to leave unchanged).

    Only LOCAL state is advanced from an event; the usage source of truth is never touched."""
    mapping = {
        "subscription.activated": "active",
        "subscription.charged": "active",
        "subscription.completed": "canceled",
        "subscription.cancelled": "canceled",
        "subscription.halted": "past_due",
        "subscription.pending": "past_due",
        "payment.captured": "active",
        "payment.failed": "past_due",
    }
    return mapping.get(str(event_type))

FSM_TERMINAL = {"canceled"}

async def current_seat_count(session: AsyncSession, org_id: int) -> int:
    """Active seats consumed by an org."""
    return int((await session.execute(select(func.count(ByteSeat.id)).where(ByteSeat.org_id == int(org_id), ByteSeat.status == "active"))).scalar_one() or 0)

async def seat_quota(session: AsyncSession, org_id: int) -> int:
    """The org's seat quota = max(subscription seats_purchased, plan seats); 0 (no subscription) -> unlimited
    is NOT assumed - a missing subscription returns a quota of 0 so the gate is explicit, but callers treat a
    no-subscription org as ungated (billing not provisioned). Returns the integer quota."""
    sub = await get_subscription(session, org_id)
    if sub is None:
        return 0
    plan = await session.get(BytePlan, int(sub.plan_id))
    return max(int(sub.seats_purchased or 0), int(getattr(plan, "seats", 0) or 0))

async def assign_seat(session: AsyncSession, *, org_id: int, principal_id: str) -> ByteSeat:
    """Assign a seat to a principal, enforcing the seat quota (429 on breach).

    Idempotent: re-assigning the same principal returns the existing seat (no double count). Raises
    ``BYTE_SEAT_QUOTA_EXCEEDED`` when a NEW seat would exceed the quota. A no-subscription org is ungated
    (billing not provisioned), so the seat is created without a quota check."""
    existing = (await session.execute(select(ByteSeat).where(ByteSeat.org_id == int(org_id), ByteSeat.principal_id == str(principal_id)))).scalar_one_or_none()
    if existing is not None:
        if existing.status != "active":
            existing.status = "active"
            await session.flush()
        return existing
    sub = await get_subscription(session, org_id)
    if sub is not None:
        quota = await seat_quota(session, org_id)
        used = await current_seat_count(session, org_id)
        if quota > 0 and used >= quota:
            raise ValueError("BYTE_SEAT_QUOTA_EXCEEDED")
    seat = ByteSeat(org_id=int(org_id), principal_id=str(principal_id), status="active")
    session.add(seat)
    await session.flush()
    return seat

async def accrue_usage_meter(session: AsyncSession, *, org_id: int, bcu_micro: int, customer_bill_micro: int) -> ByteUsageMeter:
    """Accrue the integer-cumulative per-(org, period) micro-BCU + customer_bill into the current period meter.

    Drives included-BCU drawdown + overage. ``committed = max(committed, metered)`` keeps the committed-use
    high-water mark. The period is the current calendar month (it crosses mid-month naturally because the
    cumulative is per period). Atomic upsert (col=col+delta UPDATE, else INSERT) for sqlite/postgres."""
    period_start = datetime.now(UTC).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    # Atomic col = col + delta UPDATE, else savepoint INSERT/retry for first-of-period races.
    return await _accrue_usage_meter_atomic(
        session,
        org_id=int(org_id),
        period_start=period_start,
        period_end=billing_period_end(period_start),
        bcu_micro=bcu_micro,
        customer_bill_micro=customer_bill_micro,
    )

async def enforce_usage_quota(session: AsyncSession, org_id: int) -> None:
    """Enforce the included-BCU + committed-use drawdown gate (Wave 3): 429 on a hard breach.

    A no-subscription org is ungated (billing not provisioned). With a subscription, the gate refuses
    (``BYTE_USAGE_QUOTA_EXCEEDED``) only when the plan has NO overage allowance (overage_rate == 0) AND the
    metered BCU has crossed the included allowance - i.e. a hard cap. Plans WITH an overage rate are
    never blocked here (the overage simply bills). Read-only; raises on breach, returns otherwise."""
    sub = await get_subscription(session, org_id)
    if sub is None:
        return
    plan = await session.get(BytePlan, int(sub.plan_id))
    if plan is None:
        return
    period_start = datetime.now(UTC).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    metered = int(
        (
            await session.execute(select(func.coalesce(ByteUsageMeter.metered_bcu_micro, 0)).where(ByteUsageMeter.org_id == int(org_id), ByteUsageMeter.period_start == period_start))
        ).scalar_one_or_none()
        or 0
    )
    if int(plan.overage_rate_micro_usd or 0) <= 0 and metered > int(plan.included_bcu_micro or 0) > 0:
        raise ValueError("BYTE_USAGE_QUOTA_EXCEEDED")

async def billing_ledger_totals(
    session: AsyncSession,
    *,
    org_id: int,
    period_start: datetime,
    period_end: datetime,
    checkpoint_id: int | None = None,
) -> tuple[int, int, int, int, int]:
    conditions = [
        ByteUsageLedger.org_id == int(org_id),
        ByteUsageLedger.created_at >= period_start,
        ByteUsageLedger.created_at < period_end,
    ]
    if checkpoint_id is not None:
        conditions.append(ByteUsageLedger.id <= int(checkpoint_id))
    row = (
        await session.execute(
            select(
                func.coalesce(func.sum(ByteUsageLedger.pass_through_micro_usd), 0),
                func.coalesce(func.sum(ByteUsageLedger.bcu_fee_micro_usd), 0),
                func.coalesce(func.sum(ByteUsageLedger.premium_micro_usd), 0),
                func.coalesce(func.sum(ByteUsageLedger.value_share_micro_usd), 0),
                func.coalesce(func.sum(ByteUsageLedger.customer_bill_micro_usd), 0),
            ).where(*conditions)
        )
    ).one()
    return (
        int(row[0] or 0),
        int(row[1] or 0),
        int(row[2] or 0),
        int(row[3] or 0),
        int(row[4] or 0),
    )


async def assemble_monthly_invoice(session: AsyncSession, *, org_id: int, period_start: datetime | None = None) -> ByteBillingInvoice:
    """Assemble (or refresh an OPEN) monthly invoice from the org's immutable usage ledger. LOCAL only.

    Razorpay has NO metered usage records, so the invoice is built from OUR ledger (the source of truth) and
    reconciles to it to the cent. The four revenue ledgers roll up here; the platform fee comes from the
    plan; ``total_minor_units`` is the ONE conversion to the invoice currency's minor unit (paise/cents) at
    the FX snapshot + invoice boundary. A SEALED (finalized) invoice is NEVER reopened - a late event lands
    in the next period; this only (re)builds an OPEN one. The ledger checkpoint head is the seal boundary:
    only rows up to the checkpoint are included."""
    sub = await get_subscription(session, org_id)
    currency = (sub.invoice_currency if sub is not None else get_settings().billing_currency_default).upper()
    fx_micro = int(sub.fx_usd_to_currency_micro) if sub is not None else money.FX_MICRO_IDENTITY
    period_start = (period_start or datetime.now(UTC)).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    period_end = billing_period_end(period_start)

    existing = (await session.execute(select(ByteBillingInvoice).where(ByteBillingInvoice.org_id == int(org_id), ByteBillingInvoice.period_start == period_start))).scalar_one_or_none()
    if existing is not None and bool(existing.sealed):
        # SEALED: never reopen. Return the sealed invoice unchanged (late events land in the next period).
        return existing
    if existing is not None and int(existing.fx_usd_to_currency_micro or 0) > 0:
        # FX is frozen at FIRST assembly: re-refreshing an OPEN invoice must reuse the snapshot it was
        # built on, or a mid-period FX move would silently re-price already-accrued rows.
        fx_micro = int(existing.fx_usd_to_currency_micro)

    # The seal boundary: the max ledger id at assembly time is the checkpoint head; only rows up to it count.
    checkpoint_id = int(
        (
            await session.execute(
                select(func.coalesce(func.max(ByteUsageLedger.id), 0)).where(
                    ByteUsageLedger.org_id == int(org_id),
                    ByteUsageLedger.created_at >= period_start,
                    ByteUsageLedger.created_at < period_end,
                )
            )
        ).scalar_one()
        or 0
    )
    pass_through_micro, bcu_micro, premium_micro, value_share_micro, customer_bill_micro = await billing_ledger_totals(
        session,
        org_id=org_id,
        period_start=period_start,
        period_end=period_end,
        checkpoint_id=checkpoint_id,
    )
    platform_micro = 0
    if sub is not None:
        plan = await session.get(BytePlan, int(sub.plan_id))
        platform_micro = int(getattr(plan, "platform_fee_micro_usd", 0) or 0)

    # Reconcile the breakdown to the ledger's authoritative customer_bill before the FX/invoice
    # boundary. customer_bill_micro IS the charge basis (each row's own summed field); the four
    # components are its breakdown. A mismatch can only be a corrupt/pre-invariant row, and a hard
    # assert here would 500 and permanently wedge the org's invoice (and under python -O it vanishes,
    # silently mis-displaying). Instead absorb the residual into the elastic value-share line so the
    # stored breakdown still sums to the authoritative total — the amount charged never drifts.
    _component_sum = pass_through_micro + bcu_micro + premium_micro + value_share_micro
    if customer_bill_micro != _component_sum:
        # Provably 0 in normal operation (each row's customer_bill equals its summed components); a non-zero
        # residual means a corrupt / pre-invariant ledger row, so surface it loudly before absorbing.
        logging.getLogger("byte_api.services").warning(
            "BYTE_INVOICE_RESIDUAL org_id=%s period_start=%s residual_micro=%s",
            int(org_id),
            period_start.isoformat(),
            customer_bill_micro - _component_sum,
        )
        value_share_micro += customer_bill_micro - _component_sum
    total_micro_usd = customer_bill_micro + platform_micro
    total_currency_micro = money.convert_micro_usd(total_micro_usd, fx_micro)
    total_minor_units = money.to_cents(total_currency_micro, currency)

    if existing is None:
        existing = ByteBillingInvoice(org_id=int(org_id), period_start=period_start)
        session.add(existing)
    existing.subscription_id = int(sub.id) if sub is not None else None
    existing.period_end = period_end
    existing.pass_through_micro_usd = pass_through_micro
    existing.platform_micro_usd = platform_micro
    existing.bcu_micro_usd = bcu_micro
    existing.premium_micro_usd = premium_micro
    existing.value_share_micro_usd = value_share_micro
    existing.customer_bill_micro_usd = customer_bill_micro
    existing.total_minor_units = int(total_minor_units)
    existing.invoice_currency = currency
    existing.fx_usd_to_currency_micro = int(fx_micro)
    existing.status = "open"
    existing.ledger_checkpoint_id = checkpoint_id
    existing.updated_at = datetime.now(UTC)
    await session.flush()
    return existing

async def collect_invoice_via_razorpay(session: AsyncSession, *, org_id: int, invoice: ByteBillingInvoice) -> dict[str, Any]:
    """Hand a finalized invoice to Razorpay to COLLECT (gated inert). Razorpay never meters; it bills exactly
    the amount we assembled from OUR ledger. INERT when billing is off (returns an ``accrued`` status, makes
    NO network call). Every Razorpay call carries a deterministic idempotency key from the durable table."""
    from .byte_billing import deterministic_idempotency_key, get_razorpay_client

    client = get_razorpay_client()
    if client is None:
        # Inert: charging disabled (flag off or keys absent). Record the accrued (not-yet-collected) state.
        return {"status": "accrued", "collected": False, "total_minor_units": int(invoice.total_minor_units)}
    sub = await get_subscription(session, org_id)
    customer_id = str(getattr(sub, "razorpay_customer_id", "") or "")
    idem_key = deterministic_idempotency_key("invoice", org_id, invoice.period_start.isoformat(), invoice.ledger_checkpoint_id)
    replay = await durable_idempotency_lookup(session, scope="razorpay_invoice", org_id=org_id, key=idem_key, fingerprint=str(invoice.total_minor_units))
    if replay is not None and replay.get("status") == "replay":
        return {"status": "collected", "collected": True, **replay.get("response", {})}
    await durable_idempotency_record(session, scope="razorpay_invoice", org_id=org_id, key=idem_key, fingerprint=str(invoice.total_minor_units), response={}, status="pending")
    result = client.create_invoice(
        customer_id=customer_id,
        amount_minor=int(invoice.total_minor_units),
        currency=str(invoice.invoice_currency),
        description=f"Byte usage {invoice.period_start.strftime('%Y-%m')}",
        idempotency_key=idem_key,
    )
    invoice.razorpay_invoice_id = str(result.get("id") or "")
    invoice.status = "finalized"
    invoice.sealed = True
    invoice.updated_at = datetime.now(UTC)
    await durable_idempotency_record(
        session, scope="razorpay_invoice", org_id=org_id, key=idem_key, fingerprint=str(invoice.total_minor_units), response={"razorpay_invoice_id": invoice.razorpay_invoice_id}, status="completed"
    )
    await session.flush()
    return {"status": "collected", "collected": True, "razorpay_invoice_id": invoice.razorpay_invoice_id}

async def handle_razorpay_webhook(session: AsyncSession, *, raw_body: bytes, signature: str) -> dict[str, Any]:
    """Verify + de-dup + apply a Razorpay webhook. LOCAL state only; never the usage source of truth.

    Steps:
      1. Verify the X-Razorpay-Signature HMAC-SHA256 over the RAW body with the webhook secret; reject
         (``BYTE_WEBHOOK_SIGNATURE_INVALID``) on mismatch.
      2. De-dup on the Razorpay event id (durable table): a replayed event id is ignored (idempotent).
      3. Advance ONLY the local subscription FSM / invoice state from the event; the usage ledger is never
         mutated. A terminal (canceled) subscription is never silently reactivated by a stale event.
      4. A late event for a SEALED invoice period lands in the next period (handled by assembly's seal),
         never reopening the sealed invoice.

    Returns ``{"status": "ok"|"duplicate", "event_type": ..., "event_id": ...}``."""
    secret = get_settings().razorpay_webhook_secret
    from .byte_billing import verify_webhook_signature

    if not verify_webhook_signature(raw_body, signature, secret):
        raise ValueError("BYTE_WEBHOOK_SIGNATURE_INVALID")
    payload = _json_loads_dict(raw_body.decode("utf-8") if isinstance(raw_body, bytes) else raw_body)
    event_id = str(payload.get("id") or payload.get("event_id") or "")
    event_type = str(payload.get("event") or payload.get("type") or "")
    if not event_id:
        raise ValueError("BYTE_WEBHOOK_EVENT_ID_MISSING")

    # De-dup on the event id (durable). A duplicate is acknowledged but applies nothing.
    existing = (await session.execute(select(ByteWebhookEvent).where(ByteWebhookEvent.provider == "razorpay", ByteWebhookEvent.event_id == event_id))).scalar_one_or_none()
    if existing is not None:
        return {"status": "duplicate", "event_type": event_type, "event_id": event_id}

    # Resolve the affected subscription from the event payload's razorpay subscription/customer id.
    entity = _razorpay_event_entity(payload)
    sub_rzp_id = str(entity.get("subscription_id") or entity.get("id") or "")
    customer_rzp_id = str(entity.get("customer_id") or "")
    sub = None
    if sub_rzp_id:
        sub = (await session.execute(select(ByteSubscription).where(ByteSubscription.razorpay_subscription_id == sub_rzp_id))).scalar_one_or_none()
    if sub is None and customer_rzp_id:
        sub = (await session.execute(select(ByteSubscription).where(ByteSubscription.razorpay_customer_id == customer_rzp_id))).scalar_one_or_none()
    org_id = int(getattr(sub, "org_id", 0) or 0)

    session.add(ByteWebhookEvent(provider="razorpay", event_id=event_id, event_type=event_type, org_id=org_id, status="processed"))

    if sub is not None:
        target = _subscription_status_from_event(event_type)
        # Razorpay event wall-clock (epoch seconds); webhooks can arrive out of order.
        event_at = _razorpay_event_created_at(payload)
        last_applied = sub.updated_at
        if last_applied is not None and last_applied.tzinfo is None:
            last_applied = last_applied.replace(tzinfo=UTC)
        # Never reactivate a terminally-canceled subscription, and never let a LATE event move the
        # FSM backward: skip a transition whose event predates the last applied one (e.g. a delayed
        # payment.failed landing after a newer payment.captured would otherwise revert active->past_due).
        stale = event_at is not None and last_applied is not None and event_at < last_applied
        if target is not None and str(sub.status) not in FSM_TERMINAL and not stale:
            sub.status = target
            sub.updated_at = event_at or datetime.now(UTC)
        if str(event_type) == "refund.processed" and org_id:
            # A refund updates only the LOCAL invoice state for the period; the usage ledger is untouched.
            invoice = (await session.execute(select(ByteBillingInvoice).where(ByteBillingInvoice.org_id == org_id).order_by(ByteBillingInvoice.period_start.desc()).limit(1))).scalar_one_or_none()
            if invoice is not None:
                invoice.status = "refunded"
                invoice.updated_at = datetime.now(UTC)
    await session.flush()
    return {"status": "ok", "event_type": event_type, "event_id": event_id, "org_id": org_id}

def _razorpay_event_created_at(payload: dict[str, Any]) -> datetime | None:
    """The event's wall-clock from Razorpay's top-level ``created_at`` (epoch seconds), UTC-aware.
    Used to order out-of-sequence webhooks so a late event can't move the FSM backward."""
    raw = payload.get("created_at")
    try:
        if raw is None:
            return None
        return datetime.fromtimestamp(int(raw), tz=UTC)
    except (TypeError, ValueError, OSError, OverflowError):
        return None

def _razorpay_event_entity(payload: dict[str, Any]) -> dict[str, Any]:
    """Pull the most relevant entity dict (subscription/payment/refund) from a Razorpay webhook payload.

    Razorpay nests entities under ``payload.<kind>.entity``; this flattens the common subscription/customer
    ids so the receiver can resolve the affected local subscription. Tolerant of a flat test payload too."""
    container = payload.get("payload") if isinstance(payload.get("payload"), dict) else {}
    for kind in ("subscription", "payment", "refund", "order", "invoice"):
        node = container.get(kind) if isinstance(container, dict) else None
        entity = node.get("entity") if isinstance(node, dict) else None
        if isinstance(entity, dict):
            flat = dict(entity)
            # Razorpay payment entities carry subscription_id; subscription entities carry id + customer_id.
            return {
                "id": str(flat.get("id") or ""),
                "subscription_id": str(flat.get("subscription_id") or (flat.get("id") if kind == "subscription" else "")),
                "customer_id": str(flat.get("customer_id") or ""),
            }
    # Flat fallback (used by tests + minimal payloads).
    return {
        "id": str(payload.get("id") or ""),
        "subscription_id": str(payload.get("subscription_id") or ""),
        "customer_id": str(payload.get("customer_id") or ""),
    }

def connection_fingerprint(base_url: str, secret_last4: str, adapter_profile: str) -> str:
    """Dedup fingerprint for a model connection = hash(base_url + secret_last4 + adapter). Used to
    upsert an existing connection instead of creating a second one with a random label suffix."""
    raw = f"{(base_url or '').strip().rstrip('/')}|{secret_last4 or ''}|{adapter_profile or ''}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()

async def find_connection_by_fingerprint(session: AsyncSession, org_id: int, *, base_url: str, secret_last4: str, adapter_profile: str) -> ByteModelConnection | None:
    """Return an existing org connection whose (base_url, secret_last4, adapter) fingerprint matches,
    else None. base_url is compared against the decrypted stored value; a row that fails to decrypt is
    skipped so one bad row never breaks the lookup. Additive: callers only use this when upserting."""
    target = connection_fingerprint(base_url, secret_last4, adapter_profile)
    result = await session.execute(select(ByteModelConnection).where(ByteModelConnection.org_id == org_id).order_by(ByteModelConnection.id.asc()))
    for row in result.scalars():
        try:
            stored_base = decrypt_text(row.base_url_cipher) if row.base_url_cipher else ""
        except ValueError:
            continue
        if connection_fingerprint(stored_base, row.secret_last4, row.adapter_profile) == target:
            return row
    return None
