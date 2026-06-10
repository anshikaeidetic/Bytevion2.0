from __future__ import annotations

import asyncio
import os

from byte_api.config import get_settings
from byte_api.db import SessionLocal, init_db
from byte_api.models import (
    ByteAlias,
    ByteModelCapabilityObservation,
    ByteModelConnection,
    ByteProviderModel,
    Organization,
)
from byte_api.services import decide_auto_route, enabled_model_candidates
from byte_router.ranking import rank_models

# A prompt the byte_matrix heuristic scores as "hard" so the difficulty blend and the pair pick
# are deterministic. The exact pair pick is always asserted against a flag-off run, never
# hard-coded, so the integration tests stay robust to scorer tuning.
_HARD_PROMPT = (
    "prove the theorem and derive the gradient of the loss function with full mathematical rigor, "
    "then analyze the eigenvalues of the resulting tensor and explain the convergence tradeoffs"
)


def _set_nway(mode: str) -> None:
    os.environ["BYTE_ROUTER_NWAY_MODE"] = mode
    # Keep the learned router and bandit out of the decision_score so the pair pick equals the
    # heuristic pick and the N-way difficulty signal is the deterministic heuristic score.
    os.environ["BYTE_ROUTER_LEARNED_MODE"] = "off"
    os.environ["BYTE_ROUTER_BANDIT_MODE"] = "off"
    get_settings.cache_clear()


def _reset_env() -> None:
    for key in ("BYTE_ROUTER_NWAY_MODE", "BYTE_ROUTER_LEARNED_MODE", "BYTE_ROUTER_BANDIT_MODE"):
        os.environ.pop(key, None)
    get_settings.cache_clear()


async def _seed_org(session, *, label: str, specs: list[dict[str, float]]) -> int:
    """Create a fresh org with one connection and `specs` enabled, verified-priced provider
    models (each linked to an enabled alias) plus a capability observation. Each spec:
    {alias, unit_in, unit_out, request_count, verifier_pass_rate, avg_latency_ms}."""
    org = Organization(name=label)
    session.add(org)
    await session.commit()
    await session.refresh(org)
    connection = ByteModelConnection(
        org_id=org.id, label=f"{label}-conn", base_url_cipher="x", secret_cipher="y",
        adapter_profile="byte_compatible", status="connected",
    )
    session.add(connection)
    await session.commit()
    await session.refresh(connection)
    for spec in specs:
        alias_name = str(spec["alias"])
        alias = ByteAlias(
            org_id=org.id, endpoint_id=0, alias=alias_name, model_cipher="m",
            input_price_per_million=float(spec["unit_in"]),
            output_price_per_million=float(spec["unit_out"]), enabled=True,
        )
        session.add(alias)
        await session.commit()
        await session.refresh(alias)
        session.add(ByteProviderModel(
            org_id=org.id, connection_id=connection.id, alias_id=alias.id,
            model_id=f"{alias_name}-model", byte_alias=f"{label}-{alias_name}",
            display_label=alias_name, enabled=True, compare_enabled=True,
            pricing_status="verified", price_snapshot_id=f"snap-{label}-{alias_name}",
            input_price_per_million=float(spec["unit_in"]),
            output_price_per_million=float(spec["unit_out"]), currency="USD",
        ))
        if "verifier_pass_rate" in spec:
            session.add(ByteModelCapabilityObservation(
                org_id=org.id, alias=alias_name, model_id=f"{alias_name}-model",
                request_count=int(spec.get("request_count", 0)),
                avg_latency_ms=float(spec.get("avg_latency_ms", 0.0)),
                verifier_pass_rate=float(spec["verifier_pass_rate"]),
            ))
        await session.commit()
    return org.id


# DATA A — quality-per-dollar set. The mid model has the best predicted quality-per-dollar (good
# quality at a low-ish cost), so cost/balanced/max_savings pick it over BOTH the cheapest (low
# quality) and the priciest (max quality, far costlier). reliability_first still picks the priciest.
def _qpd_specs(prefix: str) -> list[dict[str, float]]:
    return [
        {"alias": f"{prefix}-cheap", "unit_in": 0.1, "unit_out": 0.2, "request_count": 200,
         "verifier_pass_rate": 0.30, "avg_latency_ms": 300.0},
        {"alias": f"{prefix}-mid", "unit_in": 0.25, "unit_out": 0.35, "request_count": 200,
         "verifier_pass_rate": 0.96, "avg_latency_ms": 900.0},
        {"alias": f"{prefix}-pricey", "unit_in": 2.5, "unit_out": 3.5, "request_count": 200,
         "verifier_pass_rate": 0.99, "avg_latency_ms": 3000.0},
    ]


# DATA B — latency set. Qualities are near-equal so the lowest_latency quality-per-second
# objective is decided by avg_latency_ms (fast wins). reliability_first still separates on quality.
def _latency_specs(prefix: str) -> list[dict[str, float]]:
    return [
        {"alias": f"{prefix}-fast", "unit_in": 0.1, "unit_out": 0.2, "request_count": 200,
         "verifier_pass_rate": 0.90, "avg_latency_ms": 120.0},
        {"alias": f"{prefix}-medm", "unit_in": 0.25, "unit_out": 0.35, "request_count": 200,
         "verifier_pass_rate": 0.90, "avg_latency_ms": 800.0},
        {"alias": f"{prefix}-slow", "unit_in": 2.5, "unit_out": 3.5, "request_count": 200,
         "verifier_pass_rate": 0.92, "avg_latency_ms": 3000.0},
    ]


def test_flag_off_matches_two_model() -> None:
    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            org_id = await _seed_org(session, label="nway-off", specs=_qpd_specs("off"))
            _set_nway("off")
            try:
                trace_off: dict = {}
                d1 = await decide_auto_route(session, org_id, _HARD_PROMPT, "byte", preset="balanced", policy_trace=trace_off)
                # off => no N-way code runs at all.
                assert "nway" not in trace_off
                # The flag-off pick is stable run-to-run; this IS the 2-model pair pick.
                d2 = await decide_auto_route(session, org_id, _HARD_PROMPT, "byte", preset="balanced")
                assert d1.selected_alias == d2.selected_alias
                assert d1.selected_lane in {"efficiency", "precision"}
                # Pair pick is always one of the two endpoints, never the mid model.
                assert d1.selected_alias in {"off-cheap", "off-pricey"}
            finally:
                _reset_env()

    asyncio.run(run())


def test_shadow_records_trace_routes_pair() -> None:
    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            org_id = await _seed_org(session, label="nway-sh", specs=_qpd_specs("sh"))
            _set_nway("off")
            try:
                pair = await decide_auto_route(session, org_id, _HARD_PROMPT, "byte", preset="max_savings")
            finally:
                _reset_env()
            _set_nway("shadow")
            try:
                trace: dict = {}
                d = await decide_auto_route(session, org_id, _HARD_PROMPT, "byte", preset="max_savings", policy_trace=trace)
                # Shadow routes by the pair...
                assert d.selected_alias == pair.selected_alias
                # ...but records the full ranked candidate list.
                assert "nway" in trace
                nway = trace["nway"]
                assert nway["mode"] == "shadow"
                assert nway["candidate_count"] == 3
                assert len(nway["ranking"]) == 3
                assert {r["alias"] for r in nway["ranking"]} == {"sh-cheap", "sh-mid", "sh-pricey"}
                # The shadow trace's would-be pick is the mid model, but it is NOT served.
                assert nway["selected_alias"] == "sh-mid"
                assert d.selected_alias != "sh-mid"
            finally:
                _reset_env()

    asyncio.run(run())


def test_active_argmax_quality_per_dollar() -> None:
    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            org_id = await _seed_org(session, label="nway-act", specs=_qpd_specs("act"))
            _set_nway("active")
            try:
                trace: dict = {}
                d = await decide_auto_route(session, org_id, _HARD_PROMPT, "byte", preset="max_savings", policy_trace=trace)
                top = trace["nway"]["ranking"][0]
                # max_savings => quality-per-dollar argmax: the mid model dominates.
                assert top["alias"] == "act-mid"
                assert d.selected_alias == "act-mid"
                # The served alias differs from BOTH the cheapest and the priciest pair endpoints.
                assert d.selected_alias not in {"act-cheap", "act-pricey"}
                # Mid is not the priciest, so the lane is efficiency.
                assert d.selected_lane == "efficiency"
            finally:
                _reset_env()

    asyncio.run(run())


def test_preset_objectives() -> None:
    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            qpd = await _seed_org(session, label="nway-pq", specs=_qpd_specs("pq"))
            lat = await _seed_org(session, label="nway-lt", specs=_latency_specs("lt"))
            _set_nway("active")
            try:
                # max_savings => quality-per-dollar biases to the cheaper-but-adequate mid model.
                tm: dict = {}
                d_ms = await decide_auto_route(session, qpd, _HARD_PROMPT, "byte", preset="max_savings", policy_trace=tm)
                assert tm["nway"]["ranking"][0]["alias"] == "pq-mid"
                assert d_ms.selected_alias == "pq-mid"

                # lowest_latency => min avg_latency_ms wins the quality-per-second race (near-equal
                # qualities, so latency decides).
                tl: dict = {}
                d_lat = await decide_auto_route(session, lat, _HARD_PROMPT, "byte", preset="lowest_latency", policy_trace=tl)
                assert tl["nway"]["ranking"][0]["alias"] == "lt-fast"
                assert d_lat.selected_alias == "lt-fast"
            finally:
                _reset_env()

    asyncio.run(run())


def test_reliability_first_ranks_by_quality() -> None:
    # reliability_first carries the full savings floor in decide_auto_route (it always routes to the
    # strong baseline), so its N-way objective is verified at the pure ranking layer: rank by
    # predicted quality alone, ties to lower cost. The priciest, highest-pass-rate alias wins.
    from byte_router.engine import feature_vector, score_prompt

    cands = [
        _cand("cheap", 0.3, 0.30, verifier_pass_rate=0.60, request_count=200),
        _cand("mid", 0.6, 0.60, verifier_pass_rate=0.92, request_count=200),
        _cand("pricey", 6.0, 6.0, verifier_pass_rate=0.99, request_count=200),
    ]
    ranked = rank_models(
        cands, feature_vector(_HARD_PROMPT), score_prompt("byte_matrix", _HARD_PROMPT),
        "reliability_first", min_alias_requests=30,
    )
    assert ranked[0].alias == "pricey"
    assert ranked[0].verifier_pass_rate == 0.99


def test_fallback_under_three_candidates() -> None:
    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            specs = [
                {"alias": "pair-cheap", "unit_in": 0.1, "unit_out": 0.2, "request_count": 200,
                 "verifier_pass_rate": 0.9, "avg_latency_ms": 300.0},
                {"alias": "pair-pricey", "unit_in": 2.5, "unit_out": 3.5, "request_count": 200,
                 "verifier_pass_rate": 0.95, "avg_latency_ms": 1500.0},
            ]
            org_id = await _seed_org(session, label="nway-2", specs=specs)
            # Only 2 candidates -> below the min of 3.
            assert len(await enabled_model_candidates(session, org_id)) == 2
            _set_nway("off")
            try:
                pair = await decide_auto_route(session, org_id, _HARD_PROMPT, "byte", preset="max_savings")
            finally:
                _reset_env()
            _set_nway("active")
            try:
                trace: dict = {}
                d = await decide_auto_route(session, org_id, _HARD_PROMPT, "byte", preset="max_savings", policy_trace=trace)
                # N-way branch is a no-op: no trace, served alias == pair pick.
                assert "nway" not in trace
                assert d.selected_alias == pair.selected_alias
            finally:
                _reset_env()

    asyncio.run(run())


def test_lane_and_profile_invariants() -> None:
    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            org_id = await _seed_org(session, label="nway-inv", specs=_qpd_specs("inv"))
            _set_nway("active")
            try:
                # Only presets that clear the verified savings floor (0.25) reach the N-way branch
                # in decide_auto_route; reliability_first/cost carry a 1.0 floor and raise upstream.
                # Each routable preset must keep the profile + lane invariants in the active path.
                for preset in ("balanced", "max_savings", "lowest_latency", "maximum"):
                    d = await decide_auto_route(session, org_id, _HARD_PROMPT, "byte", preset=preset)
                    assert d.profile_slug == "auto"  # AUTO_ROUTER_PROFILE preserved
                    assert d.selected_lane in {"efficiency", "precision"}
                    assert d.router_kind == "byte_matrix"
            finally:
                _reset_env()

    asyncio.run(run())


# --- Pure unit tests for ranking.rank_models (no DB) ---


def _cand(alias: str, unit_cost: float, cost_usd: float, **kw) -> dict:
    return {
        "alias": alias, "role": kw.get("role", "mid"), "unit_cost": unit_cost,
        "cost_usd": cost_usd, "avg_latency_ms": kw.get("avg_latency_ms", 0.0),
        "verifier_pass_rate": kw.get("verifier_pass_rate", 0.0),
        "request_count": kw.get("request_count", 0),
    }


def test_rank_models_empty_and_deterministic_tiebreak() -> None:
    assert rank_models([], {}, 0.0, "cost") == []
    # Identical objective (same quality + cost) tie-breaks by alias ascending.
    cands = [
        _cand("b-alias", 1.0, 1.0, verifier_pass_rate=0.8, request_count=100),
        _cand("a-alias", 1.0, 1.0, verifier_pass_rate=0.8, request_count=100),
    ]
    ranked = rank_models(cands, {}, 0.0, "cost", min_alias_requests=30)
    assert [r.alias for r in ranked] == ["a-alias", "b-alias"]


def test_rank_models_cold_start_uses_cost_proxy() -> None:
    # request_count below the gate => measured pass_rate ignored; the cost-proxy prior makes the
    # priciest candidate the highest predicted quality.
    cands = [
        _cand("cheap", 0.5, 0.5, verifier_pass_rate=0.99, request_count=1),
        _cand("pricey", 5.0, 5.0, verifier_pass_rate=0.10, request_count=1),
    ]
    ranked = rank_models(cands, {}, 0.0, "reliability_first", min_alias_requests=30)
    assert ranked[0].alias == "pricey"
    assert ranked[0].predicted_quality > ranked[1].predicted_quality


def test_rank_models_difficulty_blend_lifts_pricey() -> None:
    cands = [
        _cand("cheap", 0.5, 0.5, verifier_pass_rate=0.80, request_count=200),
        _cand("pricey", 5.0, 5.0, verifier_pass_rate=0.90, request_count=200),
    ]
    easy = rank_models(cands, {}, 0.0, "reliability_first", min_alias_requests=30)
    hard = rank_models(cands, {}, 1.0, "reliability_first", min_alias_requests=30)
    pricey_easy = next(r for r in easy if r.alias == "pricey").predicted_quality_adj
    pricey_hard = next(r for r in hard if r.alias == "pricey").predicted_quality_adj
    # The difficulty lift raises the priciest alias's adjusted quality as the prompt gets harder.
    assert pricey_hard > pricey_easy
    assert hard[0].alias == "pricey"


# --- E6: lowest_latency never mixes per-dollar and per-millisecond denominators ---


def test_lowest_latency_unmeasured_candidate_cannot_capture_traffic() -> None:
    """E6 regression: an alias with NO latency evidence used to score quality/cost_usd (~1e3+)
    against measured candidates' quality/latency_ms (~1e-3), so any new alias instantly won every
    lowest_latency argmax. The pessimistic prior keeps it BEHIND comparable measured candidates."""
    cands = [
        _cand("measured-fast", 0.5, 0.5, verifier_pass_rate=0.90, request_count=200, avg_latency_ms=120.0),
        _cand("measured-slow", 0.6, 0.6, verifier_pass_rate=0.90, request_count=200, avg_latency_ms=2500.0),
        # Brand-new alias: zero observations, zero latency evidence.
        _cand("newcomer", 0.4, 0.4, verifier_pass_rate=0.0, request_count=0, avg_latency_ms=0.0),
    ]
    ranked = rank_models(cands, {}, 0.0, "lowest_latency", min_alias_requests=30)
    assert ranked[0].alias == "measured-fast"
    newcomer = next(r for r in ranked if r.alias == "newcomer")
    fast = next(r for r in ranked if r.alias == "measured-fast")
    slow = next(r for r in ranked if r.alias == "measured-slow")
    # The unmeasured candidate's objective sits in the measured candidates' unit (per-ms), strictly
    # below the slowest measured one (prior = 1.5x worst measured latency), not 1e6x above it.
    assert newcomer.objective < fast.objective
    assert newcomer.objective < slow.objective


def test_lowest_latency_all_unmeasured_falls_back_to_quality() -> None:
    # With no latency evidence anywhere, every candidate shares the same pessimistic prior, so the
    # ranking is decided by predicted quality (here the cost-proxy prior -> priciest first).
    cands = [
        _cand("cheap", 0.5, 0.5, verifier_pass_rate=0.0, request_count=0, avg_latency_ms=0.0),
        _cand("pricey", 5.0, 5.0, verifier_pass_rate=0.0, request_count=0, avg_latency_ms=0.0),
    ]
    ranked = rank_models(cands, {}, 0.0, "lowest_latency", min_alias_requests=30)
    assert ranked[0].alias == "pricey"
    # Same denominator => the objective ordering equals the quality ordering.
    assert ranked[0].predicted_quality_adj >= ranked[1].predicted_quality_adj
