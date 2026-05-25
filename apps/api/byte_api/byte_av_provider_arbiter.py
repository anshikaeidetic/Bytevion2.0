"""Modality-aware provider chooser for the media pipeline.

Picks the cheapest user-wired `ByteModelConnection` whose enabled
`ByteProviderModel` entries support the requested modality. Phase 1 returns
a placeholder so the orchestrator can be wired up; Phase 2/3 hook into
`list_model_connections` / `list_provider_models` / `native_adapters` breaker
state to make real decisions.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class ProviderChoice:
    provider: str
    alias: str
    reason: str
    estimated_cost_usd: float


def empty_choice(reason: str) -> ProviderChoice:
    return ProviderChoice(provider="", alias="", reason=reason, estimated_cost_usd=0.0)


async def pick(*, modality: str, qclass: str, org_id: int, slo_class: str = "default") -> ProviderChoice:
    _ = (modality, qclass, org_id, slo_class)
    # Phase 1: arbiter is dormant until audio/video pipelines land. The router
    # gate is what actually decides whether anything runs at all.
    return empty_choice("byte_arbiter_phase1_stub")
