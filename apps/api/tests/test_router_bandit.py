from __future__ import annotations

import asyncio
import random
from types import SimpleNamespace
from typing import Any

import byte_api.services as services
import pytest
from byte_api.config import get_settings
from byte_api.db import SessionLocal, init_db
from byte_api.models import ByteRouterPolicy
from byte_api.services import _update_router_policy, decide_auto_route, ensure_org
from byte_router import bandit
from sqlalchemy import select

# A seeded rng makes every draw deterministic so the bounded assertions below are stable.
_RNG = random.Random(1234)


# ----------------------------------------------------------------------------------------------
# Pure-math reward / sampling / blend (no I/O).
# ----------------------------------------------------------------------------------------------

def test_reward_sign_per_preset() -> None:
    # Efficiency held quality (passing gate) at a lower cost and faster -> positive reward.
    held = bandit.reward(
        quality_state="quality_held", quality_score=0.9,
        cost_delta_usd=-0.02, latency_delta_ms=-500, ttft_ms=0, preset="balanced",
    )
    assert held > 0.0
    # Efficiency regressed (failed gate) -> negative reward regardless of cost savings.
    regressed = bandit.reward(
        quality_state="failed_verification", quality_score=0.4,
        cost_delta_usd=-0.02, latency_delta_ms=-500, ttft_ms=0, preset="balanced",
    )
    assert regressed < 0.0
    # max_savings weights cost far more than reliability_first; lowest_latency weights latency.
    lam_savings, mu_savings = bandit.objective_weights("max_savings")
    lam_reliability, mu_reliability = bandit.objective_weights("reliability_first")
    lam_latency, mu_latency = bandit.objective_weights("lowest_latency")
    assert lam_savings > lam_reliability
    assert mu_latency > mu_savings
    assert lam_reliability <= 0.05 and mu_reliability <= 0.05
    # to_action maps reward sign to the dueling win label (1 == efficiency won).
    assert bandit.to_action(0.3) == 1
    assert bandit.to_action(-0.3) == 0


def test_thompson_sample_bounded() -> None:
    rng = random.Random(7)
    for _ in range(200):
        value = bandit.thompson_sample_strong(
            random.uniform(0.1, 50), random.uniform(0.1, 50),
            random.uniform(0.1, 50), random.uniform(0.1, 50), rng,
        )
        assert 0.0 <= value <= 1.0
    # Symmetric arms center near 0.5 over many draws.
    draws = [bandit.thompson_sample_strong(2.0, 2.0, 2.0, 2.0, rng) for _ in range(4000)]
    assert abs(sum(draws) / len(draws) - 0.5) < 0.05
    # A strong arm that keeps winning pushes P(strong) above 0.5 on average.
    strong_draws = [bandit.thompson_sample_strong(40.0, 2.0, 2.0, 40.0, rng) for _ in range(2000)]
    assert sum(strong_draws) / len(strong_draws) > 0.8


def test_posterior_blend_converges() -> None:
    point = 0.7
    sampled = 0.1
    # explore_pct == 0 -> no perturbation, blend equals the point estimate exactly.
    assert bandit.posterior_blend(point, sampled, 0, 0.0) == pytest.approx(point)
    # As n_samples grows the perturbation decays toward zero -> blend approaches the point.
    near = bandit.posterior_blend(point, sampled, 100000, 0.10)
    cold = bandit.posterior_blend(point, sampled, 0, 0.10)
    assert abs(near - point) < abs(cold - point)
    assert abs(near - point) < 1e-3
    # The perturbation is bounded by explore_pct at cold start.
    assert abs(cold - point) <= 0.10 * abs(point - sampled) + 1e-9
    # decay is monotonic decreasing in n_samples.
    assert bandit.decay(0) == pytest.approx(1.0)
    assert bandit.decay(40) == pytest.approx(0.5)
    assert bandit.decay(100) < bandit.decay(40)


# ----------------------------------------------------------------------------------------------
# DB write path: _update_router_policy upsert + Beta bump + version increment.
# ----------------------------------------------------------------------------------------------

def test_update_router_policy_upsert() -> None:
    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            org = await ensure_org(session)
            scope = dict(intent_class="analysis", risk_state="eligible", preset="balanced", kind="byte_matrix")

            # First call: a strong-win reward (negative) creates the row and bumps the strong arm.
            v1 = await _update_router_policy(session, org_id=org.id, action="route_strong", reward_value=-0.6, **scope)
            await session.commit()
            rows = (await session.execute(select(ByteRouterPolicy).where(ByteRouterPolicy.org_id == org.id))).scalars().all()
            assert len(rows) == 1
            row = rows[0]
            assert row.alpha_strong > 1.0  # strong arm reinforced
            assert row.beta_eff > 1.0
            assert row.losses == 1 and row.wins == 0
            assert row.n_samples == 1
            assert row.version == v1 == 2  # default 1 -> incremented to 2
            assert row.nudge_bias > 0.0  # negative reward nudges toward routing strong

            # Second call on the SAME scope: an efficiency-win reward (positive) bumps the
            # efficiency arm and is idempotent on the scope (still a single row).
            await _update_router_policy(session, org_id=org.id, action="route_efficiency", reward_value=0.5, **scope)
            await session.commit()
            rows = (await session.execute(select(ByteRouterPolicy).where(ByteRouterPolicy.org_id == org.id))).scalars().all()
            assert len(rows) == 1
            row = rows[0]
            assert row.alpha_eff > 1.0
            assert row.wins == 1 and row.losses == 1
            assert row.n_samples == 2
            assert row.version == 3

    asyncio.run(run())


# ----------------------------------------------------------------------------------------------
# Lane-aware updates (E4): a single strong-lane pass must never book a dueling efficiency win.
# ----------------------------------------------------------------------------------------------

def test_single_strong_observation_updates_strong_arm_only() -> None:
    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            org = await ensure_org(session)
            scope = dict(intent_class="lane-single", risk_state="eligible", preset="balanced", kind="byte_matrix")

            # A clean precision-lane pass (positive reward, e.g. quality held) observed ALONE.
            # The old dueling table read this as "efficiency won / strong lost" and bumped
            # beta_strong + alpha_eff — evidence about an arm that never ran.
            await _update_router_policy(session, org_id=org.id, action="route_strong", reward_value=0.6, observed="single", **scope)
            await session.commit()
            row = (await session.execute(
                select(ByteRouterPolicy).where(ByteRouterPolicy.org_id == org.id, ByteRouterPolicy.intent_class == "lane-single")
            )).scalar_one()
            assert row.alpha_strong > 1.0          # the strong arm's SUCCESS was recorded
            assert row.beta_strong == 1.0          # ...not a strong loss
            assert row.alpha_eff == 1.0 and row.beta_eff == 1.0  # efficiency arm untouched
            assert row.wins == 0 and row.losses == 0             # no dueling label fabricated
            assert row.nudge_bias == 0.0                         # no preference nudge either
            assert row.n_samples == 1

            # A failing strong-lane pass observed alone penalizes the strong arm only.
            await _update_router_policy(session, org_id=org.id, action="route_strong", reward_value=-0.4, observed="single", **scope)
            await session.commit()
            await session.refresh(row)
            assert row.beta_strong > 1.0
            assert row.alpha_eff == 1.0 and row.beta_eff == 1.0
            assert row.wins == 0 and row.losses == 0

    asyncio.run(run())


def test_single_efficiency_observation_keeps_dueling_table() -> None:
    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            org = await ensure_org(session)
            scope = dict(intent_class="lane-eff", risk_state="eligible", preset="balanced", kind="byte_matrix")
            # The efficiency lane ran and HELD quality: that IS the dueling question
            # ("was strong worth it?" — no), so the dueling update is kept.
            await _update_router_policy(session, org_id=org.id, action="route_efficiency", reward_value=0.5, observed="single", **scope)
            await session.commit()
            row = (await session.execute(
                select(ByteRouterPolicy).where(ByteRouterPolicy.org_id == org.id, ByteRouterPolicy.intent_class == "lane-eff")
            )).scalar_one()
            assert row.alpha_eff > 1.0 and row.beta_strong > 1.0
            assert row.wins == 1

    asyncio.run(run())


def test_paired_observation_keeps_dueling_table_for_strong_action() -> None:
    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            org = await ensure_org(session)
            scope = dict(intent_class="lane-pair", risk_state="eligible", preset="balanced", kind="byte_matrix")
            # A compare pair ran BOTH lanes: the dueling update is the right label even when the
            # reward says the strong lane won (regression guard for the compare finalizer).
            await _update_router_policy(session, org_id=org.id, action="route_strong", reward_value=-0.6, observed="paired", **scope)
            await session.commit()
            row = (await session.execute(
                select(ByteRouterPolicy).where(ByteRouterPolicy.org_id == org.id, ByteRouterPolicy.intent_class == "lane-pair")
            )).scalar_one()
            assert row.alpha_strong > 1.0 and row.beta_eff > 1.0
            assert row.losses == 1
            assert row.nudge_bias > 0.0

    asyncio.run(run())


# ----------------------------------------------------------------------------------------------
# decide_auto_route integration: off == identical (regression guard); active perturbs bounded;
# shadow writes but does not route.
# ----------------------------------------------------------------------------------------------

def _patch_pair(monkeypatch: pytest.MonkeyPatch) -> None:
    """An auto pair with a cheap efficiency alias and a pricier baseline (strong) alias, so
    decide_auto_route clears the savings floor without touching real billing/models."""
    eff = SimpleNamespace(alias="cheap")
    strong = SimpleNamespace(alias="strong")

    async def fake_pair(_session: Any, _org_id: int, **_kw: Any) -> dict[str, Any]:
        return {"ready": True, "efficiency_alias": eff, "baseline_alias": strong}

    async def fake_quote(_session: Any, _tin: int, _tout: int, alias: Any) -> dict[str, Any]:
        return {"cost_usd": 0.10 if alias.alias == "strong" else 0.01}

    monkeypatch.setattr(services, "auto_pair_status", fake_pair)
    monkeypatch.setattr(services, "billing_quote_for_alias", fake_quote)


_PROMPT = "summarize the meeting notes into three bullet points"


def test_decide_auto_route_off_is_identical(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BYTE_ROUTER_LEARNED_MODE", "off")
    monkeypatch.setenv("BYTE_ROUTER_BANDIT_MODE", "off")
    get_settings.cache_clear()
    _patch_pair(monkeypatch)

    async def run() -> tuple[float, str]:
        await init_db()
        async with SessionLocal() as session:
            await ensure_org(session)
            decision = await decide_auto_route(
                session, 1, _PROMPT, "byte_chat", preset="max_savings",
                intent_class="analysis", risk_state="eligible",
            )
            return float(decision.decision_score), str(decision.selected_alias)

    score_a, alias_a = asyncio.run(run())
    score_b, alias_b = asyncio.run(run())
    get_settings.cache_clear()
    # Bandit off -> the score and routed alias are stable and equal to the Phase 1 path.
    assert score_a == score_b
    assert alias_a == alias_b


def test_decide_auto_route_active_perturbs_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BYTE_ROUTER_LEARNED_MODE", "off")
    monkeypatch.setenv("BYTE_ROUTER_BANDIT_EXPLORE_PCT", "0.20")
    monkeypatch.setenv("BYTE_ROUTER_BANDIT_MIN_SAMPLES", "5")
    _patch_pair(monkeypatch)

    async def baseline_score() -> float:
        monkeypatch.setenv("BYTE_ROUTER_BANDIT_MODE", "off")
        get_settings.cache_clear()
        await init_db()
        async with SessionLocal() as session:
            await ensure_org(session)
            decision = await decide_auto_route(
                session, 1, _PROMPT, "byte_chat", preset="max_savings",
                intent_class="analysis", risk_state="eligible",
            )
            return float(decision.decision_score)

    async def active_score() -> float:
        monkeypatch.setenv("BYTE_ROUTER_BANDIT_MODE", "active")
        get_settings.cache_clear()
        async with SessionLocal() as session:
            org = await ensure_org(session)
            # Seed a strong-leaning posterior with enough samples to clear min_samples.
            scope_hash = services._router_bandit_scope(org.id, "analysis", "eligible", "max_savings", "byte_matrix")
            session.add(ByteRouterPolicy(
                org_id=org.id, scope_hash=scope_hash, intent_class="analysis", risk_state="eligible",
                preset="max_savings", kind="byte_matrix", action_key="route_strong",
                alpha_strong=60.0, beta_strong=2.0, alpha_eff=2.0, beta_eff=60.0, n_samples=5,
            ))
            await session.commit()
            decision = await decide_auto_route(
                session, org.id, _PROMPT, "byte_chat", preset="max_savings",
                intent_class="analysis", risk_state="eligible",
            )
            return float(decision.decision_score)

    base = asyncio.run(baseline_score())
    active = asyncio.run(active_score())
    get_settings.cache_clear()
    # The perturbation is bounded by explore_pct * decay(n_samples) of the [0,1] gap.
    bound = 0.20 * bandit.decay(5) * 1.0 + 1e-6
    assert abs(active - base) <= bound
    # A strongly-rewarded strong arm raises P(strong) -> the perturbed score >= the point.
    assert active >= base - 1e-9


def test_shadow_mode_writes_but_does_not_route(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BYTE_ROUTER_LEARNED_MODE", "off")
    monkeypatch.setenv("BYTE_ROUTER_BANDIT_MODE", "shadow")
    monkeypatch.setenv("BYTE_ROUTER_BANDIT_MIN_SAMPLES", "0")
    get_settings.cache_clear()
    _patch_pair(monkeypatch)

    async def routed_alias(mode: str) -> tuple[str, float, dict[str, Any]]:
        monkeypatch.setenv("BYTE_ROUTER_BANDIT_MODE", mode)
        get_settings.cache_clear()
        await init_db()
        async with SessionLocal() as session:
            await ensure_org(session)
            trace: dict[str, Any] = {}
            decision = await decide_auto_route(
                session, 1, _PROMPT, "byte_chat", preset="max_savings",
                intent_class="analysis", risk_state="eligible", policy_trace=trace,
            )
            return str(decision.selected_alias), float(decision.decision_score), trace

    off_alias, off_score, _ = asyncio.run(routed_alias("off"))
    shadow_alias, shadow_score, shadow_trace = asyncio.run(routed_alias("shadow"))
    get_settings.cache_clear()
    # Shadow records the sample yet routes by the Phase 1 estimate: alias + score unchanged.
    assert shadow_alias == off_alias
    assert shadow_score == off_score
    assert shadow_trace.get("router_bandit_mode") == "shadow"
    assert shadow_trace.get("router_bandit_applied") is False
    assert "router_bandit_sampled_strong" in shadow_trace


# ----------------------------------------------------------------------------------------------
# Dueling update from a synthetic compare pair (the strongest preference signal).
# ----------------------------------------------------------------------------------------------

def test_compare_dueling_update() -> None:
    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            org = await ensure_org(session)
            # A scope unique to this test so the shared SQLite DB / org from other tests cannot
            # contaminate the absolute counters asserted below.
            scope = dict(intent_class="dueling_synth", risk_state="eligible", preset="balanced", kind="byte_matrix")
            scope_hash = services._router_bandit_scope(org.id, scope["intent_class"], scope["risk_state"], scope["preset"], scope["kind"])
            scoped = select(ByteRouterPolicy).where(ByteRouterPolicy.scope_hash == scope_hash, ByteRouterPolicy.org_id == org.id)

            # Byte regressed (failed gate, paid more): strong was worth it -> strong arm rises.
            regressed_reward = bandit.reward(
                quality_state="failed_verification", quality_score=0.4,
                cost_delta_usd=0.03, latency_delta_ms=400, ttft_ms=0, preset="balanced",
            )
            await _update_router_policy(session, org_id=org.id, action="route_strong", reward_value=regressed_reward, **scope)
            await session.commit()
            row = (await session.execute(scoped)).scalars().first()
            assert row is not None
            assert row.alpha_strong > 1.0
            assert row.losses == 1

            alpha_strong_after_regress = float(row.alpha_strong)
            alpha_eff_before = float(row.alpha_eff)

            # Byte dominant (held quality at lower cost): efficiency sufficed -> efficiency arm rises.
            dominant_reward = bandit.reward(
                quality_state="quality_held", quality_score=0.95,
                cost_delta_usd=-0.05, latency_delta_ms=-600, ttft_ms=0, preset="balanced",
            )
            await _update_router_policy(session, org_id=org.id, action="route_efficiency", reward_value=dominant_reward, **scope)
            await session.commit()
            await session.refresh(row)
            assert row.alpha_eff > alpha_eff_before
            assert float(row.alpha_strong) == pytest.approx(alpha_strong_after_regress)  # strong arm untouched
            assert row.wins == 1 and row.losses == 1

    asyncio.run(run())
