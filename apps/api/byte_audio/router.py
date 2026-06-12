"""byte_voice_router — choose the user's wired alias for a transcription.

Reads `ByteProviderModel` entries enabled in the org, filters to
adapter_profile=byte_compatible (Phase 2's supported voice path), picks
the cheapest verified model that satisfies the requested tier. Phase 3
extends the filter to Gemini files-API for byte_generative.
"""

from __future__ import annotations

from dataclasses import dataclass

from byte_api.config import get_settings
from byte_api.crypto import decrypt_text
from byte_api.models import ByteModelConnection, ByteProviderModel
from byte_api.native_adapters import BYTE_COMPATIBLE, normalize_adapter_profile
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

TIER_1 = 1
TIER_2 = 2
TIER_3 = 3


@dataclass(slots=True)
class VoiceRouteChoice:
    tier: int
    provider_alias: str
    provider_label: str
    adapter_profile: str
    base_url: str
    secret_key: str
    model_ref: str
    # Per-million-input-token figure: orders candidates by cheapness ONLY.
    cost_rank: float
    # Real USD-per-minute transcription price; None until the catalog carries one,
    # so cost figures persist as unmeasured instead of token-price-as-minutes fiction.
    price_per_minute_usd: float | None
    reason: str


@dataclass(slots=True)
class VoiceRouteFailure:
    reason: str
    detail: str = ""


_VOICE_MODEL_MARKERS = ("whisper", "transcribe", "speech-to-text", "stt")


def _is_voice_capable(model: ByteProviderModel) -> bool:
    # Conservative match — anything OpenAI-compatible whose model_id mentions a
    # speech-to-text marker is treated as voice-capable. The arbiter can
    # expand this list as more providers expose first-class transcription.
    lowered = (model.model_id or "").lower()
    return any(marker in lowered for marker in _VOICE_MODEL_MARKERS)


def _cost_rank(model: ByteProviderModel) -> float:
    # Ranking signal ONLY: the per-million-input-token price orders models by
    # cheapness but is NOT a USD-per-minute audio price and must never be
    # multiplied into a dollar figure.
    return float(model.input_price_per_million or 0.0)


def _price_per_minute(model: ByteProviderModel) -> float | None:
    # The catalog has no per-minute transcription price column yet.
    _ = model
    return None


async def _enabled_voice_models(session: AsyncSession, org_id: int) -> list[ByteProviderModel]:
    result = await session.execute(
        select(ByteProviderModel).where(
            ByteProviderModel.org_id == org_id,
            ByteProviderModel.enabled.is_(True),
        )
    )
    rows = list(result.scalars())
    return [item for item in rows if _is_voice_capable(item)]


async def _connection_for_model(session: AsyncSession, model: ByteProviderModel) -> ByteModelConnection | None:
    return await session.get(ByteModelConnection, int(model.connection_id))


async def choose_tier(session: AsyncSession, *, org_id: int, duration_ms: int, slo_class: str = "default") -> VoiceRouteChoice | VoiceRouteFailure:
    settings = get_settings()
    candidates = await _enabled_voice_models(session, org_id)
    if not candidates:
        return VoiceRouteFailure(reason="no_voice_capable_connection", detail="No enabled provider model declares voice support.")

    # Cheapest-first ranking. Tier 1 reserved for the shortest path; if duration
    # exceeds the long-form ceiling we promote straight to Tier 2 so callers
    # can spend the higher-tier latency budget.
    candidates.sort(key=_cost_rank)
    tier = TIER_1 if duration_ms <= settings.voice_long_form_seconds * 1000 and slo_class != "quality" else TIER_2
    selected = candidates[0] if tier == TIER_1 else candidates[-1]

    connection = await _connection_for_model(session, selected)
    if connection is None:
        return VoiceRouteFailure(reason="connection_missing", detail=f"model={selected.byte_alias}")
    adapter_profile = normalize_adapter_profile(connection.adapter_profile)
    if adapter_profile != BYTE_COMPATIBLE:
        return VoiceRouteFailure(reason="adapter_profile_unsupported_phase_2", detail=adapter_profile)

    try:
        base_url = decrypt_text(connection.base_url_cipher).strip().rstrip("/")
        secret_key = decrypt_text(connection.secret_cipher)
    except Exception:
        return VoiceRouteFailure(reason="connection_decrypt_failed", detail=f"connection_id={connection.id}")

    if not base_url or not secret_key:
        return VoiceRouteFailure(reason="connection_credentials_empty", detail=f"connection_id={connection.id}")

    return VoiceRouteChoice(
        tier=tier,
        provider_alias=selected.byte_alias,
        provider_label=selected.display_label or selected.model_id,
        adapter_profile=adapter_profile,
        base_url=base_url,
        secret_key=secret_key,
        model_ref=selected.model_id,
        cost_rank=_cost_rank(selected),
        price_per_minute_usd=_price_per_minute(selected),
        reason="cheapest_voice_capable",
    )
