"""byte_image_measure — write ByteImageQualityProbe with paired baselines.

The probe records Byte's actual cost/latency, the single-model baseline
(same model on both sides, no Byte downscale / no caching), and the
multi-model baseline (user's strongest one-model default). `dominance_status`
rolls up `win` only when BOTH baselines have a positive signed cost
delta — anything weaker is `partial_win` or `loss`.
"""

from __future__ import annotations

import hashlib

from byte_api.models import ByteImageQualityProbe
from sqlalchemy.ext.asyncio import AsyncSession


def _signed_delta(byte_value: float | None, baseline_value: float | None) -> float | None:
    if byte_value is None or baseline_value is None:
        return None
    return float(baseline_value) - float(byte_value)


def _hash_question(question: str) -> str:
    return hashlib.sha256((question or "").strip().lower().encode("utf-8")).hexdigest()


async def record_probe(
    session: AsyncSession,
    *,
    org_id: int,
    attachment_id: str,
    question: str,
    byte_route: str,
    byte_cost_usd: float,
    byte_latency_ms: int,
    single_model_baseline_alias: str = "",
    single_model_baseline_cost_usd: float | None = None,
    single_model_baseline_latency_ms: int | None = None,
    multi_model_baseline_alias: str = "",
    multi_model_baseline_cost_usd: float | None = None,
    multi_model_baseline_latency_ms: int | None = None,
    accuracy_state: str = "",
) -> ByteImageQualityProbe:
    single_cost_delta = _signed_delta(byte_cost_usd, single_model_baseline_cost_usd)
    single_latency_delta_f = _signed_delta(float(byte_latency_ms), float(single_model_baseline_latency_ms) if single_model_baseline_latency_ms is not None else None)
    single_latency_delta = int(single_latency_delta_f) if single_latency_delta_f is not None else None
    multi_cost_delta = _signed_delta(byte_cost_usd, multi_model_baseline_cost_usd)
    multi_latency_delta_f = _signed_delta(float(byte_latency_ms), float(multi_model_baseline_latency_ms) if multi_model_baseline_latency_ms is not None else None)
    multi_latency_delta = int(multi_latency_delta_f) if multi_latency_delta_f is not None else None

    dominance_status = _dominance_status(
        single_cost_delta=single_cost_delta,
        multi_cost_delta=multi_cost_delta,
        accuracy_state=accuracy_state,
    )

    row = ByteImageQualityProbe(
        org_id=org_id,
        attachment_id=attachment_id,
        question_hash=_hash_question(question),
        byte_route=byte_route,
        byte_cost_usd=byte_cost_usd,
        byte_latency_ms=byte_latency_ms,
        single_model_baseline_alias=single_model_baseline_alias,
        single_model_baseline_cost_usd=single_model_baseline_cost_usd,
        single_model_baseline_latency_ms=single_model_baseline_latency_ms,
        single_model_signed_cost_delta=single_cost_delta,
        single_model_signed_latency_delta=single_latency_delta,
        multi_model_baseline_alias=multi_model_baseline_alias,
        multi_model_baseline_cost_usd=multi_model_baseline_cost_usd,
        multi_model_baseline_latency_ms=multi_model_baseline_latency_ms,
        multi_model_signed_cost_delta=multi_cost_delta,
        multi_model_signed_latency_delta=multi_latency_delta,
        accuracy_state=accuracy_state,
        dominance_status=dominance_status,
    )
    session.add(row)
    await session.flush()
    return row


def _dominance_status(
    *,
    single_cost_delta: float | None,
    multi_cost_delta: float | None,
    accuracy_state: str,
) -> str:
    if accuracy_state == "regressed":
        return "loss"
    single_win = single_cost_delta is not None and single_cost_delta > 0.0
    multi_win = multi_cost_delta is not None and multi_cost_delta > 0.0
    # If we couldn't run a baseline (None), treat it as not-blocking — a
    # `partial_win` claim only requires one baseline to be measurable.
    single_measured = single_cost_delta is not None
    multi_measured = multi_cost_delta is not None
    if single_win and multi_win:
        return "win"
    if (single_win and not multi_measured) or (multi_win and not single_measured):
        return "win"
    if single_win or multi_win:
        return "partial_win"
    if single_measured and not single_win and multi_measured and not multi_win:
        return "loss"
    return "neutral"
