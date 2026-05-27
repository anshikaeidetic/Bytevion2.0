"""byte_image_dominance — write ByteImageRouteDecision for one request.

The decision row captures every routing fact we need to explain *why* a
tier/provider was chosen, plus the bytes-uploaded vs bytes-avoided
delta. The paired single-model and multi-model baselines live on
ByteImageQualityProbe and are written by `measure.py`.
"""

from __future__ import annotations

from byte_api.models import ByteImageRouteDecision
from sqlalchemy.ext.asyncio import AsyncSession


async def record_route(
    session: AsyncSession,
    *,
    request_id: int | None,
    attachment_id: str,
    tier: int,
    provider_alias: str,
    chosen_alias: str,
    question_class: str,
    image_class: str,
    ocr_density: float,
    used_ocr_only_path: bool,
    bytes_uploaded: int,
    bytes_avoided: int,
    decision_reason: str,
) -> ByteImageRouteDecision:
    row = ByteImageRouteDecision(
        request_id=request_id,
        attachment_id=attachment_id,
        chosen_tier=tier,
        chosen_provider=provider_alias[:80],
        chosen_alias=chosen_alias[:160],
        question_class=question_class,
        image_class=image_class,
        ocr_density=ocr_density,
        used_ocr_only_path=used_ocr_only_path,
        bytes_uploaded=bytes_uploaded,
        bytes_avoided=bytes_avoided,
        decision_reason=(decision_reason or "")[:240],
    )
    session.add(row)
    await session.flush()
    return row
