from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from byte_api.savings_runtime import _decide_alias_savings_route, _savings_floor


def test_verified_route_savings_floor_is_25_percent_for_live_presets() -> None:
    assert _savings_floor("balanced") == 0.25
    assert _savings_floor("max_savings") == 0.25
    assert _savings_floor("lowest_latency") == 0.25
    assert _savings_floor("manual") == 1.0


def test_alias_savings_decision_row_is_attributed_to_caller_org() -> None:
    """E3 regression: the alias-savings lane (cheap/fast/deep/code) must hand the CALLER's org_id to
    the decision recorder. The old call omitted it, so record_router_decision fell back to the seed
    org and every lane decision (prompt_hash included) was cross-tenant-written under org 1."""

    @dataclass
    class FakeAlias:
        alias: str

    captured: dict[str, Any] = {}

    async def resolve_alias_fn(session: Any, name: str, org_id: int | None = None) -> tuple[FakeAlias, Any]:
        return FakeAlias(alias="strong-alias"), None

    async def lowest_cost_enabled_alias_fn(session: Any, org_id: int) -> FakeAlias:
        return FakeAlias(alias="cheap-alias")

    async def billing_quote_for_alias_fn(session: Any, prompt_tokens: int, output_tokens: int, alias: FakeAlias) -> dict[str, Any]:
        return {"pricing_status": "verified", "cost_usd": 1.0 if alias.alias == "strong-alias" else 0.2}

    async def record_router_decision_fn(session: Any, decision: Any, surface: str, org_id: int | None = None) -> None:
        captured["org_id"] = org_id
        captured["selected_alias"] = decision.selected_alias

    def policy_fn(**_kwargs: Any) -> dict[str, Any]:
        return {"selected_policy": "efficiency"}

    decision, baseline_alias, policy = asyncio.run(_decide_alias_savings_route(
        session=None,
        org_id=4242,
        baseline_model="deep",
        prompt="rewrite the request parser module and keep the existing behaviour intact",
        surface="byte",
        preset="max_savings",
        quality_fallback_available=True,
        resolve_alias_fn=resolve_alias_fn,
        lowest_cost_enabled_alias_fn=lowest_cost_enabled_alias_fn,
        billing_quote_for_alias_fn=billing_quote_for_alias_fn,
        record_router_decision_fn=record_router_decision_fn,
        policy_fn=policy_fn,
    ))
    assert captured["org_id"] == 4242
    assert baseline_alias.alias == "strong-alias"
    assert policy["selected_policy"] == "efficiency"
    assert decision.selected_alias == captured["selected_alias"]
