"""byte_image_provider_arb — pick the user-wired vision provider for the tier.

Reads enabled `ByteProviderModel` rows scoped to the org, filters to
vision-capable models (reuses `native_adapters.model_supports_vision`),
and picks the cheapest that satisfies the requested tier. Tier 2 picks
the absolute cheapest vision-capable; Tier 3 picks the second-cheapest
(or only one if that's all the user wired) on the assumption that the
strong model costs more but answers spatial/counting questions better.
"""

from __future__ import annotations

from dataclasses import dataclass

from byte_api.crypto import decrypt_text
from byte_api.models import ByteModelConnection, ByteProviderModel
from byte_api.native_adapters import model_supports_vision, normalize_adapter_profile
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(slots=True)
class ImageProviderChoice:
    tier: int
    provider_alias: str
    provider_label: str
    adapter_profile: str
    base_url: str
    secret_key: str
    model_ref: str
    reason: str
    input_price_per_million: float


@dataclass(slots=True)
class ImageProviderFailure:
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


async def choose(session: AsyncSession, *, org_id: int, tier: int) -> ImageProviderChoice | ImageProviderFailure:
    candidates = await _vision_capable_models(session, org_id)
    if not candidates:
        return ImageProviderFailure(reason="no_vision_capable_connection", detail="No enabled provider model declares vision support.")

    # Sort priced models cheapest-first; unpriced (0 or NULL) land last so
    # placeholders or self-hosted entries with no pricing metadata don't
    # outrank a real cheap provider just because their nominal "$0" sorts low.
    candidates = _order_by_price(candidates)
    if tier >= 3 and len(candidates) >= 2:
        selected = candidates[1]
        reason = "second_cheapest_for_spatial_detail"
    else:
        selected = candidates[0]
        reason = "cheapest_vision_capable"

    connection = await session.get(ByteModelConnection, int(selected.connection_id))
    if connection is None:
        return ImageProviderFailure(reason="connection_missing", detail=f"model={selected.byte_alias}")
    try:
        base_url = decrypt_text(connection.base_url_cipher).strip().rstrip("/")
        secret_key = decrypt_text(connection.secret_cipher)
    except Exception:
        return ImageProviderFailure(reason="connection_decrypt_failed", detail=f"connection_id={connection.id}")
    if not base_url or not secret_key:
        return ImageProviderFailure(reason="connection_credentials_empty", detail=f"connection_id={connection.id}")
    return ImageProviderChoice(
        tier=tier,
        provider_alias=selected.byte_alias,
        provider_label=selected.display_label or selected.model_id,
        adapter_profile=normalize_adapter_profile(connection.adapter_profile),
        base_url=base_url,
        secret_key=secret_key,
        model_ref=selected.model_id,
        reason=reason,
        input_price_per_million=float(selected.input_price_per_million or 0.0),
    )


def _order_by_price(candidates: list[ByteProviderModel]) -> list[ByteProviderModel]:
    """Priced cheapest-first, then any unpriced rows at the tail."""

    priced = [m for m in candidates if float(m.input_price_per_million or 0.0) > 0.0]
    unpriced = [m for m in candidates if float(m.input_price_per_million or 0.0) <= 0.0]
    priced.sort(key=lambda m: float(m.input_price_per_million or 0.0))
    return priced + unpriced


# Markers for non-chat models (speech, embedding, image-gen, rerank, moderation) that cannot serve a text turn.
_NON_CHAT_MARKERS = (
    "whisper", "transcribe", "speech-to-text", "stt", "tts",
    "embedding", "embed", "dall-e", "dalle", "stable-diffusion", "rerank", "reranker", "moderation",
)


async def _chat_capable_models(session: AsyncSession, org_id: int) -> list[ByteProviderModel]:
    """Enabled chat/text-capable models for the org. Any wired chat model works
    for a text turn (vision models do text too); non-chat models (speech,
    embedding, image-gen, rerank, moderation) are excluded. Used by text-only media paths (e.g. transcript rescore) so they
    don't require a VISION model the way the image/video Q&A paths do."""
    result = await session.execute(
        select(ByteProviderModel).where(
            ByteProviderModel.org_id == org_id,
            ByteProviderModel.enabled.is_(True),
        )
    )
    candidates: list[ByteProviderModel] = []
    for model in result.scalars():
        connection = await session.get(ByteModelConnection, int(model.connection_id))
        if connection is None:
            continue
        if any(marker in (model.model_id or "").lower() for marker in _NON_CHAT_MARKERS):
            continue
        candidates.append(model)
    return candidates


async def _build_choice(
    session: AsyncSession, *, selected: ByteProviderModel, tier: int, reason: str
) -> ImageProviderChoice | ImageProviderFailure:
    connection = await session.get(ByteModelConnection, int(selected.connection_id))
    if connection is None:
        return ImageProviderFailure(reason="connection_missing", detail=f"model={selected.byte_alias}")
    try:
        base_url = decrypt_text(connection.base_url_cipher).strip().rstrip("/")
        secret_key = decrypt_text(connection.secret_cipher)
    except Exception:
        return ImageProviderFailure(reason="connection_decrypt_failed", detail=f"connection_id={connection.id}")
    if not base_url or not secret_key:
        return ImageProviderFailure(reason="connection_credentials_empty", detail=f"connection_id={connection.id}")
    return ImageProviderChoice(
        tier=tier,
        provider_alias=selected.byte_alias,
        provider_label=selected.display_label or selected.model_id,
        adapter_profile=normalize_adapter_profile(connection.adapter_profile),
        base_url=base_url,
        secret_key=secret_key,
        model_ref=selected.model_id,
        reason=reason,
        input_price_per_million=float(selected.input_price_per_million or 0.0),
    )


async def choose_text(session: AsyncSession, *, org_id: int, tier: int = 2) -> ImageProviderChoice | ImageProviderFailure:
    """Pick the cheapest enabled chat/text model — for text-only media turns that
    must NOT be gated on vision capability (transcript rescore, transcript Q&A)."""
    candidates = await _chat_capable_models(session, org_id)
    if not candidates:
        return ImageProviderFailure(reason="no_chat_capable_connection", detail="No enabled provider model can serve a text turn.")
    selected = _order_by_price(candidates)[0]
    return await _build_choice(session, selected=selected, tier=tier, reason="cheapest_chat_capable")


async def baseline_user_default(session: AsyncSession, *, org_id: int) -> ImageProviderChoice | ImageProviderFailure:
    """The 'one model used for everything' baseline = the strongest enabled vision model.

    Used by `measure.py` for the multi-model dominance probe — what the user
    would have paid by sticking with one model regardless of question class.
    """

    candidates = await _vision_capable_models(session, org_id)
    if not candidates:
        return ImageProviderFailure(reason="no_vision_capable_connection")
    # Strongest = priciest known model; unpriced rows sit at the back so
    # placeholder $0 entries don't beat a real flagship.
    priced = [m for m in candidates if float(m.input_price_per_million or 0.0) > 0.0]
    unpriced = [m for m in candidates if float(m.input_price_per_million or 0.0) <= 0.0]
    priced.sort(key=lambda m: float(m.input_price_per_million or 0.0), reverse=True)
    candidates = priced + unpriced
    selected = candidates[0]
    connection = await session.get(ByteModelConnection, int(selected.connection_id))
    if connection is None:
        return ImageProviderFailure(reason="connection_missing", detail=f"model={selected.byte_alias}")
    try:
        base_url = decrypt_text(connection.base_url_cipher).strip().rstrip("/")
        secret_key = decrypt_text(connection.secret_cipher)
    except Exception:
        return ImageProviderFailure(reason="connection_decrypt_failed")
    if not base_url or not secret_key:
        return ImageProviderFailure(reason="connection_credentials_empty")
    return ImageProviderChoice(
        tier=99,
        provider_alias=selected.byte_alias,
        provider_label=selected.display_label or selected.model_id,
        adapter_profile=normalize_adapter_profile(connection.adapter_profile),
        base_url=base_url,
        secret_key=secret_key,
        model_ref=selected.model_id,
        reason="baseline_user_strongest",
        input_price_per_million=float(selected.input_price_per_million or 0.0),
    )
