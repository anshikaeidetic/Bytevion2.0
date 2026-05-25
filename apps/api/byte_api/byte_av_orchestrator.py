"""Sequences the media pipeline stages.

Phase 1 stub — the orchestrator simply records the route plan and returns.
Phase 2/3 will sequence intake → understanding → cache → dominance write
across the audio and video packages.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from .byte_av_router import MediaRoutePlan
from .byte_av_telemetry import MediaSpan, open_span


@dataclass(slots=True)
class OrchestratorOutcome:
    ran: bool
    plan_reason: str
    modality: str
    spans: list[MediaSpan] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)


async def run(session: AsyncSession, *, plan: MediaRoutePlan, attachments: list[Any]) -> OrchestratorOutcome:
    outcome = OrchestratorOutcome(ran=False, plan_reason=plan.reason, modality=plan.modality)
    if not plan.enabled:
        return outcome
    span = open_span("byte_av_orchestrator.gate")
    span.close(modality=plan.modality, attachment_count=len(attachments))
    outcome.spans.append(span)
    outcome.ran = True
    outcome.diagnostics = {
        "phase": "phase_1_stub",
        "note": "Audio + video stage handlers land in subsequent phases.",
    }
    return outcome
