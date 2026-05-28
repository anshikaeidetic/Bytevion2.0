"""byte_video_provider_arb — chooses the user-wired vision provider for a Q&A.

Reads enabled `ByteProviderModel` rows, filters to vision-capable models
(reuses `native_adapters.model_supports_vision`), and picks the cheapest
that satisfies the requested tier. Phase 3 ships the per-tier selection;
the cascade verifier (Tier 4) reuses existing `byte_provider_arbitrage`.
"""

from __future__ import annotations

from dataclasses import dataclass

from byte_api.crypto import decrypt_text
from byte_api.models import ByteModelConnection, ByteProviderModel
from byte_api.native_adapters import model_supports_vision, normalize_adapter_profile
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(slots=True)
class VideoProviderChoice:
    tier: int
    provider_alias: str
    provider_label: str
    adapter_profile: str
    base_url: str
    secret_key: str
    model_ref: str
    reason: str


@dataclass(slots=True)
class VideoProviderFailure:
    reason: str
    detail: str = ""


async def _vision_capable_models(session: AsyncSession, org_id: int) -> list[ByteProviderModel]:
    result = await session.execute(
        select(ByteProviderModel).where(
            ByteProviderModel.org_id == org_id,
            ByteProviderModel.enabled.is_(True),
        )
    )
    rows = list(result.scalars())
    candidates: list[ByteProviderModel] = []
    for model in rows:
        connection = await session.get(ByteModelConnection, int(model.connection_id))
        if connection is None:
            continue
        profile = normalize_adapter_profile(connection.adapter_profile)
        if model_supports_vision(profile, model.model_id):
            candidates.append(model)
    return candidates


async def choose(session: AsyncSession, *, org_id: int, tier: int) -> VideoProviderChoice | VideoProviderFailure:
    if not (1 <= tier <= 4):
        return VideoProviderFailure(reason="invalid_tier", detail=f"tier={tier}")
    candidates = await _vision_capable_models(session, org_id)
    if not candidates:
        return VideoProviderFailure(reason="no_vision_capable_connection", detail="No enabled provider model declares vision support.")

    candidates.sort(key=lambda m: float(m.input_price_per_million or 0.0))
    # Tier 1-2: cheapest vision model. Tier 3+: strongest (most expensive) for motion/detail queries.
    selected = candidates[0] if tier <= 2 else candidates[-1]

    connection = await session.get(ByteModelConnection, int(selected.connection_id))
    if connection is None:
        return VideoProviderFailure(reason="connection_missing", detail=f"model={selected.byte_alias}")
    try:
        base_url = decrypt_text(connection.base_url_cipher).strip().rstrip("/")
        secret_key = decrypt_text(connection.secret_cipher)
    except Exception:
        return VideoProviderFailure(reason="connection_decrypt_failed", detail=f"connection_id={connection.id}")
    if not base_url or not secret_key:
        return VideoProviderFailure(reason="connection_credentials_empty", detail=f"connection_id={connection.id}")
    return VideoProviderChoice(
        tier=tier,
        provider_alias=selected.byte_alias,
        provider_label=selected.display_label or selected.model_id,
        adapter_profile=normalize_adapter_profile(connection.adapter_profile),
        base_url=base_url,
        secret_key=secret_key,
        model_ref=selected.model_id,
        reason="cheapest_vision_capable",
    )
