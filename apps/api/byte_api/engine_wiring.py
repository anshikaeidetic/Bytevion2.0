from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from .crypto import decrypt_text
from .models import ByteAlias, ByteEndpoint, ByteEngineProfile
from .native_adapters import BYTE_COMPATIBLE, normalize_adapter_profile
from .provider_capabilities import is_non_chat_model

PROVIDER_FALLBACK_BACKEND = "byte_provider"


def org_fallback_slug(org_id: int, base_slug: str = "byte-provider-fallback") -> str:
    suffix = f"-{org_id}"
    return f"{(base_slug or 'byte-provider-fallback')[: 80 - len(suffix)]}{suffix}"


def _decrypt_config(value: str) -> str:
    try:
        return decrypt_text(value) if value else ""
    except Exception:
        return ""


def provider_engine_needs_model_status() -> dict[str, Any]:
    return {
        "status": "needs_model",
        "configured": False,
        "ready": False,
        "backend": PROVIDER_FALLBACK_BACKEND,
        "alias": "",
        "adapter_profile": BYTE_COMPATIBLE,
        "base_url_state": "default",
        "model_state": "not_configured",
        "plan_kind": "native_provider_fallback",
        "rank": 100,
        "reason_policy": "retryable_native_error",
        "preview_token_cap": 8192,
        "concurrency_cap": 64,
        "streaming_enabled": True,
        "claim_gate": True,
        "params": {},
        "fingerprint": "",
        "uptime_seconds": 0,
        "pid": None,
        "managed": False,
        "last_error": "BYTE_MODEL_ACCESS_REQUIRED",
        "reason": "Connect and enable at least one priced model to activate the Byte provider engine.",
    }


async def ensure_provider_fallback_from_enabled_alias(
    session: AsyncSession,
    org_id: int,
    *,
    base_slug: str = "byte-provider-fallback",
    exclude_alias: str = "",
    commit: bool = True,
) -> ByteEngineProfile | None:
    result = await session.execute(
        select(ByteAlias)
        .where(ByteAlias.org_id == org_id)
        .where(ByteAlias.enabled.is_(True))
        .order_by(ByteAlias.input_price_per_million.asc(), ByteAlias.output_price_per_million.asc(), ByteAlias.id.asc())
    )
    selected: tuple[ByteAlias, ByteEndpoint, str, str, str] | None = None
    for alias in result.scalars().all():
        if exclude_alias and alias.alias == exclude_alias:
            continue
        endpoint = await session.get(ByteEndpoint, alias.endpoint_id)
        if endpoint is None:
            continue
        endpoint_url = _decrypt_config(endpoint.endpoint_cipher).rstrip("/")
        model_ref = _decrypt_config(alias.model_cipher)
        secret_key = _decrypt_config(endpoint.secret_cipher)
        # The provider fallback serves CHAT traffic, so never pick an embedding/audio/image-only
        # model just because it is the cheapest enabled alias (it would 404 or, worse, answer a
        # chat call from an embeddings endpoint). Mirrors the chat-capability filter the primary
        # selectors use.
        if is_non_chat_model(model_ref):
            continue
        if endpoint_url and model_ref and secret_key:
            selected = (alias, endpoint, endpoint_url, model_ref, secret_key)
            break
    if selected is None:
        # No eligible alias remains (e.g. the previously-selected fallback alias was disabled).
        # The persisted profile row still carries the OLD alias's snapshot ciphers with
        # enabled=True/status=ready, so the fallback ladder would happily keep serving a model
        # the operator turned off. Disable the stale row before returning None.
        stale_slug = org_fallback_slug(org_id, base_slug)
        stale_result = await session.execute(
            select(ByteEngineProfile)
            .where(ByteEngineProfile.org_id == org_id)
            .where(ByteEngineProfile.backend == PROVIDER_FALLBACK_BACKEND)
            .where(ByteEngineProfile.slug == stale_slug)
        )
        stale = stale_result.scalar_one_or_none()
        if stale is not None and (stale.enabled or stale.status != "disabled"):
            stale.enabled = False
            stale.status = "disabled"
            if commit:
                await session.commit()
            else:
                await session.flush()
        return None
    alias, endpoint, endpoint_url, model_ref, secret_key = selected
    slug = org_fallback_slug(org_id, base_slug)
    profile_result = await session.execute(
        select(ByteEngineProfile)
        .where(ByteEngineProfile.org_id == org_id)
        .where(ByteEngineProfile.backend == PROVIDER_FALLBACK_BACKEND)
        .where(ByteEngineProfile.slug == slug)
    )
    profile = profile_result.scalar_one_or_none()
    if profile is None:
        profile = ByteEngineProfile(org_id=org_id, slug=slug, label="Byte Provider Fallback")
        session.add(profile)
    profile.backend = PROVIDER_FALLBACK_BACKEND
    profile.enabled = True
    profile.endpoint_id = endpoint.id
    profile.auto_alias = alias.alias
    profile.provider_base_url = endpoint_url
    profile.provider_port = 443
    profile.model_cipher = alias.model_cipher
    profile.secret_cipher = endpoint.secret_cipher
    profile.adapter_profile = normalize_adapter_profile(endpoint.adapter_profile or BYTE_COMPATIBLE)
    profile.fallback_policy = "retryable_native_error"
    profile.provider_plan_cipher = ""
    profile.rank = 100
    profile.streaming_enabled = True
    profile.claim_gate = True
    profile.reason_policy = "retryable_native_error"
    profile.preview_token_cap = 8192
    profile.concurrency_cap = 64
    profile.score_floor = 0.0
    profile.retry_budget = 1
    profile.provider_weight = 0
    profile.status = "ready" if model_ref and secret_key else "unconfigured"
    if commit:
        await session.commit()
        await session.refresh(profile)
    else:
        await session.flush()
    return profile
