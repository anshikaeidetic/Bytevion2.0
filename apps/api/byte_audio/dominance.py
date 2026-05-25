"""byte_voice_dominance — write per-tier route + paired baseline probes.

The router emits one `ByteVoiceRouteDecision` per transcription. When the
sampler fires (`BYTE_AV_PROBE_RATE` Bernoulli), the orchestrator also
shadows the call against the same-model and the user's one-model-default
baselines and writes a paired `ByteMediaProbe` via `byte_av_dominance`.

This module owns only the `ByteVoiceRouteDecision` write — the paired
probe lives in `byte_api.byte_av_dominance`.
"""

from __future__ import annotations

from dataclasses import dataclass

from byte_api.models import ByteVoiceRouteDecision
from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(slots=True)
class RouteDecisionRecord:
    request_id: int | None
    attachment_id: str
    tier_chosen: int
    tier_escalated_from: int = -1
    escalation_reason: str = ""
    provider_chosen: str = ""
    provider_latency_ms: int = 0
    byte_overhead_ms: int = 0
    direct_cost_estimate_usd: float = 0.0
    byte_cost_usd: float = 0.0
    cost_delta_usd: float = 0.0
    latency_delta_ms: int = 0
    wer_delta: float = 0.0
    dominance_status: str = "neutral"


async def record_voice_route(session: AsyncSession, record: RouteDecisionRecord) -> ByteVoiceRouteDecision:
    row = ByteVoiceRouteDecision(
        request_id=record.request_id,
        attachment_id=record.attachment_id,
        tier_chosen=record.tier_chosen,
        tier_escalated_from=record.tier_escalated_from,
        escalation_reason=record.escalation_reason,
        provider_chosen=record.provider_chosen,
        provider_latency_ms=record.provider_latency_ms,
        byte_overhead_ms=record.byte_overhead_ms,
        direct_cost_estimate_usd=record.direct_cost_estimate_usd,
        byte_cost_usd=record.byte_cost_usd,
        cost_delta_usd=record.cost_delta_usd,
        latency_delta_ms=record.latency_delta_ms,
        wer_delta=record.wer_delta,
        dominance_status=record.dominance_status,
    )
    session.add(row)
    await session.flush()
    return row
