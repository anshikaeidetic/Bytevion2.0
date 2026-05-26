"""byte_video_measure — write per-request video probe + route decision rows.

Owns the `ByteVideoRouteDecision` and `ByteVideoQualityProbe` writes so the
orchestrator's main path stays focused on routing rather than telemetry.
"""

from __future__ import annotations

from dataclasses import dataclass

from byte_api.models import ByteVideoQualityProbe, ByteVideoRouteDecision
from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(slots=True)
class VideoRouteRecord:
    request_id: int | None
    attachment_id: str
    chosen_tier: int
    chosen_provider: str = ""
    question_class: str = ""
    transcript_confidence: float = 0.0
    ocr_density: float = 0.0
    motion_density: float = 0.0
    frames_uploaded: int = 0
    tokens_avoided: int = 0
    decision_reason: str = ""


@dataclass(slots=True)
class VideoQualityProbeRecord:
    attachment_id: str
    question_hash: str
    byte_route: str
    baseline_route: str
    byte_cost_usd: float
    baseline_cost_usd: float
    byte_latency_ms: int
    baseline_latency_ms: int
    accuracy_state: str = ""
    dominance_status: str = "neutral"


async def record_route(session: AsyncSession, record: VideoRouteRecord) -> ByteVideoRouteDecision:
    row = ByteVideoRouteDecision(
        request_id=record.request_id,
        attachment_id=record.attachment_id,
        chosen_tier=record.chosen_tier,
        chosen_provider=record.chosen_provider,
        question_class=record.question_class,
        transcript_confidence=record.transcript_confidence,
        ocr_density=record.ocr_density,
        motion_density=record.motion_density,
        frames_uploaded=record.frames_uploaded,
        tokens_avoided=record.tokens_avoided,
        decision_reason=record.decision_reason,
    )
    session.add(row)
    await session.flush()
    return row


async def record_quality_probe(session: AsyncSession, record: VideoQualityProbeRecord) -> ByteVideoQualityProbe:
    row = ByteVideoQualityProbe(
        attachment_id=record.attachment_id,
        question_hash=record.question_hash,
        byte_route=record.byte_route,
        baseline_route=record.baseline_route,
        byte_cost_usd=record.byte_cost_usd,
        baseline_cost_usd=record.baseline_cost_usd,
        byte_latency_ms=record.byte_latency_ms,
        baseline_latency_ms=record.baseline_latency_ms,
        accuracy_state=record.accuracy_state,
        dominance_status=record.dominance_status,
    )
    session.add(row)
    await session.flush()
    return row
