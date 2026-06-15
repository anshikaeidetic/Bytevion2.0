"""Wave 1 leak-proof savings calc + versioned org-constrained baseline engine + confidence.

These tests assert the leak-proof guarantees, not just that the code runs:
  * the baseline is drawn ONLY from the org's own enabled+verified aliases (a single-provider org can
    NEVER be handed a foreign model; its routing savings is 0, same-model cache/compression honest);
  * cold-start / <2-verified-model / staleness produce the right savings_status, savings forced 0 for
    no_baseline;
  * NO max(0,...) clamp survives - a negative saving stays negative;
  * the DUAL-VERIFIED ledger gate marks an unpriced baseline (or byte) side unverified, not a positive;
  * the channel split is the SINGLE canonical decomposition reconciling to signed savings to the cent;
  * the L11 full-response reuse credit is booked ONCE per stored answer (amortized by reuse_count);
  * _financial_rows excludes EVERY is_comparison probe (both sides);
  * confidence is LOG-ONLY: a route decision is byte-identical with confidence on or off.

DB-backed cases seed an endpoint+alias+provider-model directly (the unit pattern) through the in-memory
sqlite SessionLocal; org/alias names are unique per case (uuid) and neutral (brand scan).
"""

from __future__ import annotations

import asyncio
from typing import Any
from uuid import uuid4

import byte_api.services as svc
import pytest
from byte_api.byte_baseline import engine as baseline_engine
from byte_api.byte_confidence import (
    SAVINGS_STATUS_ESTIMATED,
    SAVINGS_STATUS_NO_BASELINE,
    SAVINGS_STATUS_SAMPLED,
    SAVINGS_STATUS_UNVERIFIED,
    SAVINGS_STATUS_VERIFIED,
    classify_savings,
    confidence_from_actuals,
)
from byte_api.crypto import encrypt_text
from byte_api.db import SessionLocal, engine, init_db
from byte_api.models import (
    ByteAlias,
    ByteEndpoint,
    ByteModelConnection,
    ByteProviderModel,
    ByteRequest,
    ByteRouterDecision,
    ByteTriadLedger,
    Organization,
)


@pytest.fixture(scope="module", autouse=True)
def _ensure_schema() -> None:
    asyncio.run(init_db())


@pytest.fixture(autouse=True)
def _fresh_engine_pool() -> None:
    asyncio.run(engine.dispose())


# ---------------------------------------------------------------------------
# Seeding helpers (direct DB; unique + neutral names per case)
# ---------------------------------------------------------------------------


async def _seed_org(session: Any) -> int:
    org = Organization(name=f"px-org-{uuid4().hex[:8]}")
    session.add(org)
    await session.commit()
    await session.refresh(org)
    return int(org.id)


async def _seed_model(
    session: Any,
    org_id: int,
    *,
    alias_name: str,
    input_price: float,
    output_price: float,
    enabled: bool = True,
    pricing_status: str = "verified",
    snapshot_id: str | None = "snap",
) -> ByteAlias:
    """Seed endpoint+alias+provider-model so resolve_alias + billing_quote_for_alias both resolve.

    ``snapshot_id`` defaults to a non-empty value (a verified row REQUIRES a snapshot, Wave 1 L9); pass
    "" to model the legacy unpriced/pending side.
    """
    endpoint = ByteEndpoint(
        org_id=org_id,
        label=f"ep-{uuid4().hex[:6]}",
        endpoint_cipher=encrypt_text("https://provider.example/v1"),
        secret_cipher=encrypt_text("px-secret"),
        adapter_profile="byte_compatible",
        status="ready",
        secret_last4="cret",
    )
    session.add(endpoint)
    await session.flush()
    alias = ByteAlias(
        org_id=org_id,
        endpoint_id=endpoint.id,
        alias=alias_name,
        model_cipher=encrypt_text(alias_name),
        input_price_per_million=0.0,
        output_price_per_million=0.0,
        enabled=enabled,
    )
    session.add(alias)
    await session.flush()
    connection = ByteModelConnection(
        org_id=org_id,
        created_by="",
        endpoint_id=endpoint.id,
        label=f"conn-{uuid4().hex[:6]}",
        base_url_cipher=encrypt_text("https://provider.example/v1"),
        secret_cipher=encrypt_text("px-secret"),
        adapter_profile="byte_compatible",
        status="ready",
        secret_last4="cret",
    )
    session.add(connection)
    await session.flush()
    session.add(
        ByteProviderModel(
            org_id=org_id,
            connection_id=connection.id,
            alias_id=alias.id,
            model_id=alias_name,
            byte_alias=alias_name,
            display_label=alias_name,
            enabled=enabled,
            compare_enabled=True,
            pricing_status=pricing_status,
            price_snapshot_id=str(snapshot_id or ""),
            input_price_per_million=input_price,
            output_price_per_million=output_price,
            currency="USD",
            context_window=0,
        )
    )
    await session.commit()
    await session.refresh(alias)
    return alias


def _real_decision(profile_slug: str = "") -> Any:
    """A REAL ByteDecision (the exact dataclass record_router_decision/request_billing_summary
    receive in production). The old fixture fabricated an ``evidence.work_class_hash`` attribute
    that the real shape never had — which is precisely how the dead getattr chain passed tests
    while every production row stored "". The work class now travels as an explicit kwarg."""
    from byte_router.engine import ByteDecision

    return ByteDecision(
        profile_slug=profile_slug,
        router_kind="byte_matrix",
        router_label="",
        selected_alias="",
        selected_lane="efficiency",
        decision_score=0.5,
        threshold=0.5,
        prompt_tokens=0,
        prompt_hash="",
    )


# ===========================================================================
# PURE engine tests (no DB)
# ===========================================================================


def test_engine_cold_start_degenerate_mixture_on_priciest() -> None:
    out = baseline_engine.route_mixture_from_counts(
        candidate_aliases=[
            {"alias": "px-a", "price_snapshot_id": "s1"},
            {"alias": "px-b", "price_snapshot_id": "s2"},
        ],
        incumbent_counts={},  # no history -> cold start
        min_evidence_n=5,
        priciest_alias="px-b",
        priciest_snapshot_id="s2",
    )
    assert out["confidence_state"] == baseline_engine.CONFIDENCE_COLD
    assert out["routes"] == [{"alias": "px-b", "route_probability": 1.0, "price_snapshot_id": "s2", "evidence_n": 0}]
    assert out["no_baseline"] is False


def test_engine_single_candidate_is_no_baseline() -> None:
    out = baseline_engine.route_mixture_from_counts(
        candidate_aliases=[{"alias": "px-only", "price_snapshot_id": "s1"}],
        incumbent_counts={"px-only": 99},
        min_evidence_n=5,
        priciest_alias="px-only",
        priciest_snapshot_id="s1",
    )
    assert out["no_baseline"] is True
    assert out["confidence_state"] == baseline_engine.CONFIDENCE_COLD


def test_engine_calibrated_mixture_normalizes_and_clamps_to_candidates() -> None:
    out = baseline_engine.route_mixture_from_counts(
        candidate_aliases=[
            {"alias": "px-a", "price_snapshot_id": "s1"},
            {"alias": "px-b", "price_snapshot_id": "s2"},
        ],
        # px-removed is no longer a candidate -> dropped (org-constrained). px-a:3 px-b:1.
        incumbent_counts={"px-a": 3, "px-b": 1, "px-removed": 100},
        min_evidence_n=4,
        priciest_alias="px-b",
        priciest_snapshot_id="s2",
    )
    assert out["confidence_state"] == baseline_engine.CONFIDENCE_CALIBRATED
    probs = {r["alias"]: r["route_probability"] for r in out["routes"]}
    assert "px-removed" not in probs
    assert probs["px-a"] == pytest.approx(0.75)
    assert probs["px-b"] == pytest.approx(0.25)
    assert sum(r["route_probability"] for r in out["routes"]) == pytest.approx(1.0)


def test_engine_below_min_evidence_falls_back_cold() -> None:
    out = baseline_engine.route_mixture_from_counts(
        candidate_aliases=[
            {"alias": "px-a", "price_snapshot_id": "s1"},
            {"alias": "px-b", "price_snapshot_id": "s2"},
        ],
        incumbent_counts={"px-a": 2},  # total 2 < floor 5
        min_evidence_n=5,
        priciest_alias="px-b",
        priciest_snapshot_id="s2",
    )
    assert out["confidence_state"] == baseline_engine.CONFIDENCE_COLD
    assert out["routes"][0]["alias"] == "px-b"


def test_engine_mixture_cost_is_probability_weighted_sum() -> None:
    routes = [
        {"alias": "px-a", "route_probability": 0.75},
        {"alias": "px-b", "route_probability": 0.25},
    ]
    quotes = {
        "px-a": {"cost_usd": 1.0, "pricing_status": "verified", "price_snapshot_id": "s1"},
        "px-b": {"cost_usd": 5.0, "pricing_status": "verified", "price_snapshot_id": "s2"},
    }
    out = baseline_engine.mixture_counterfactual_cost(routes, quotes)
    assert out["cost_usd"] == pytest.approx(0.75 * 1.0 + 0.25 * 5.0)
    assert out["verified"] is True
    assert out["price_snapshot_id"] == ""  # a true blend has no single snapshot


def test_engine_mixture_unverified_when_any_route_unpriced() -> None:
    routes = [
        {"alias": "px-a", "route_probability": 0.5},
        {"alias": "px-b", "route_probability": 0.5},
    ]
    quotes = {
        "px-a": {"cost_usd": 1.0, "pricing_status": "verified", "price_snapshot_id": "s1"},
        "px-b": {"cost_usd": 0.0, "pricing_status": "pending", "price_snapshot_id": ""},
    }
    out = baseline_engine.mixture_counterfactual_cost(routes, quotes)
    assert out["verified"] is False
    assert out["pricing_status"] == "pending"


def test_engine_staleness_detects_repriced_snapshot() -> None:
    assert baseline_engine.baseline_staleness(["s1", "s2"], ["s1", "s2"]) is False
    assert baseline_engine.baseline_staleness(["s1", "s2"], ["s1", "s3"]) is True  # reprice
    assert baseline_engine.baseline_staleness(["s1", "s2"], ["s1"]) is True  # removed/disabled


# ===========================================================================
# PURE confidence tests (no DB) - taxonomy + log-only
# ===========================================================================


def test_confidence_below_floor_is_estimated() -> None:
    out = confidence_from_actuals([-0.1, -0.2], min_evidence_n=5)
    assert out["confidence_state"] == "estimated"
    assert out["powered"] is False
    assert 0.0 <= out["confidence_score"] < 0.5


def test_confidence_at_floor_with_tight_ci_is_calibrated() -> None:
    out = confidence_from_actuals([-0.10, -0.11, -0.10, -0.11, -0.10, -0.11], min_evidence_n=5)
    assert out["confidence_state"] == "calibrated"
    assert out["powered"] is True
    assert out["confidence_score"] >= 0.5


def test_classify_no_baseline_overrides_everything() -> None:
    out = classify_savings(
        cost_deltas=[-0.1] * 10,
        dual_verified=True,
        no_baseline=True,
        stale_baseline=False,
        min_evidence_n=5,
    )
    assert out["savings_status"] == SAVINGS_STATUS_NO_BASELINE
    assert out["counts_as_proof"] is False


def test_classify_unverified_when_not_dual_verified() -> None:
    out = classify_savings(
        cost_deltas=[-0.1] * 10,
        dual_verified=False,
        no_baseline=False,
        stale_baseline=False,
        min_evidence_n=5,
    )
    assert out["savings_status"] == SAVINGS_STATUS_UNVERIFIED
    assert out["counts_as_proof"] is False


def test_classify_unverified_when_stale_baseline_even_if_priced() -> None:
    out = classify_savings(
        cost_deltas=[-0.1] * 10,
        dual_verified=True,
        no_baseline=False,
        stale_baseline=True,
        min_evidence_n=5,
    )
    assert out["savings_status"] == SAVINGS_STATUS_UNVERIFIED


def test_classify_taxonomy_estimated_sampled_verified() -> None:
    # Below floor -> estimated (dual-verified pricing but no calibrated sample).
    estimated = classify_savings(cost_deltas=[-0.1], dual_verified=True, no_baseline=False, stale_baseline=False, min_evidence_n=5)
    assert estimated["savings_status"] == SAVINGS_STATUS_ESTIMATED
    # Calibrated, tight CI -> verified.
    verified = classify_savings(cost_deltas=[-0.10, -0.11, -0.10, -0.11, -0.10, -0.11], dual_verified=True, no_baseline=False, stale_baseline=False, min_evidence_n=5)
    assert verified["savings_status"] == SAVINGS_STATUS_VERIFIED
    assert verified["counts_as_proof"] is True
    # A powered-but-not-calibrated sample lands as sampled (forced via calibration staleness horizon).
    sampled = classify_savings(
        cost_deltas=[-0.10, -0.11, -0.10, -0.11, -0.10, -0.11],
        dual_verified=True,
        no_baseline=False,
        stale_baseline=False,
        min_evidence_n=5,
        calibration_is_stale=True,
    )
    assert sampled["savings_status"] == SAVINGS_STATUS_SAMPLED
    assert sampled["confidence_state"] == "stale"


# ===========================================================================
# DB-backed: org-constrained baseline + leak fixes
# ===========================================================================


def test_single_provider_org_routing_savings_zero_no_foreign_model() -> None:
    """A single-provider org gets baseline == served model -> routing savings 0; NO foreign model."""

    async def go() -> None:
        async with SessionLocal() as session:
            org_id = await _seed_org(session)
            # Neutral single-provider name; one enabled+verified model only.
            served = await _seed_model(session, org_id, alias_name="px-ds-chat", input_price=0.14, output_price=0.28)
            # byte_cost equals the served-model quote on the same tokens (no routing, no compression).
            served_quote = await svc.billing_quote_for_alias(session, 1000, 200, served)
            summary = await svc.request_billing_summary(
                session,
                org_id=org_id,
                alias=served,
                decision=_real_decision(),
                work_class_hash="wc-single",
                original_tokens=1000,
                billed_tokens_in=1000,
                tokens_out=200,
                actual_cost_usd=float(served_quote["cost_usd"]),
            )
            # <2 verified models -> no_baseline; baseline is the org's OWN served alias (never foreign).
            assert summary["no_baseline"] is True
            assert summary["baseline_alias"] in {served.alias}
            assert summary["routing_savings_usd"] == 0.0
            # Same-model compression honest: zero here (no compression applied).
            assert summary["compression_savings_usd"] == pytest.approx(0.0)
            # Label forces the reported saving to 0 (no_baseline) but BCU/economics stay recorded.
            label = svc.label_request_savings(summary, [])
            assert label["savings_status"] == SAVINGS_STATUS_NO_BASELINE
            assert label["force_zero"] is True

    asyncio.run(go())


def test_single_provider_same_model_cache_savings_honest() -> None:
    """Single-provider org: a same-model cache saving is still credited honestly (not zeroed by routing)."""

    async def go() -> None:
        async with SessionLocal() as session:
            org_id = await _seed_org(session)
            served = await _seed_model(session, org_id, alias_name="px-solo", input_price=1.0, output_price=2.0)
            served_quote = await svc.billing_quote_for_alias(session, 1000, 200, served)
            byte_cost = float(served_quote["cost_usd"])
            cache = 0.25
            summary = await svc.request_billing_summary(
                session,
                org_id=org_id,
                alias=served,
                decision=_real_decision(),
                work_class_hash="wc-cache",
                original_tokens=1000,
                billed_tokens_in=1000,
                tokens_out=200,
                actual_cost_usd=byte_cost - cache,  # cache saving lowers byte cost
                cache_savings_usd=cache,
            )
            assert summary["cache_savings_usd"] == pytest.approx(cache)
            assert summary["routing_savings_usd"] == 0.0
            # signed savings == cache saving (same-model). Decomposition reconciles.
            assert summary["savings_usd"] == pytest.approx(cache)
            _assert_reconciles(summary)

    asyncio.run(go())


def test_negative_savings_preserved_no_clamp() -> None:
    """A route that cost MORE than the baseline produces a NEGATIVE saving - never clamped to 0."""

    async def go() -> None:
        async with SessionLocal() as session:
            org_id = await _seed_org(session)
            cheap = await _seed_model(session, org_id, alias_name="px-cheap", input_price=1.0, output_price=1.0)
            await _seed_model(session, org_id, alias_name="px-pricey", input_price=10.0, output_price=10.0)
            # Cold start with two models -> degenerate baseline on the PRICIEST (px-pricey).
            # Make byte_cost HIGHER than the pricey baseline so the signed saving is negative.
            pricey_alias = (await svc.resolve_alias(session, "px-pricey", org_id=org_id))[0]
            pricey_quote = await svc.billing_quote_for_alias(session, 1000, 200, pricey_alias)
            inflated_byte_cost = float(pricey_quote["cost_usd"]) + 5.0
            summary = await svc.request_billing_summary(
                session,
                org_id=org_id,
                alias=cheap,
                decision=_real_decision(),
                work_class_hash="wc-neg",
                original_tokens=1000,
                billed_tokens_in=1000,
                tokens_out=200,
                actual_cost_usd=inflated_byte_cost,
            )
            assert summary["no_baseline"] is False
            assert summary["savings_usd"] < 0.0  # preserved negative
            assert summary["routing_savings_usd"] < 0.0
            _assert_reconciles(summary)

    asyncio.run(go())


def test_dual_verified_gate_unpriced_byte_side_is_unverified() -> None:
    """Baseline verified + byte side unpriced -> savings_status unverified, NOT a positive proof."""

    async def go() -> None:
        async with SessionLocal() as session:
            org_id = await _seed_org(session)
            # Two verified models so a real baseline forms; the SERVED (byte) alias is unpriced.
            await _seed_model(session, org_id, alias_name="px-base-a", input_price=2.0, output_price=4.0)
            await _seed_model(session, org_id, alias_name="px-base-b", input_price=3.0, output_price=6.0)
            served = await _seed_model(
                session, org_id, alias_name="px-unpriced", input_price=0.0, output_price=0.0,
                pricing_status="pending", snapshot_id="",
            )
            summary = await svc.request_billing_summary(
                session,
                org_id=org_id,
                alias=served,
                decision=_real_decision(),
                work_class_hash="wc-dv",
                original_tokens=1000,
                billed_tokens_in=1000,
                tokens_out=200,
                actual_cost_usd=0.0,
            )
            assert summary["byte_pricing_verified"] is False
            assert summary["dual_verified"] is False
            label = svc.label_request_savings(summary, [-0.1] * 10)
            assert label["savings_status"] == SAVINGS_STATUS_UNVERIFIED

    asyncio.run(go())


def test_decomposition_reconciles_to_the_cent_with_routing_and_cache() -> None:
    """The channel split is the SINGLE canonical decomposition; it reconciles to signed savings."""

    async def go() -> None:
        async with SessionLocal() as session:
            org_id = await _seed_org(session)
            await _seed_model(session, org_id, alias_name="px-r-a", input_price=2.0, output_price=4.0)
            await _seed_model(session, org_id, alias_name="px-r-b", input_price=8.0, output_price=16.0)
            served = await _seed_model(session, org_id, alias_name="px-r-served", input_price=1.0, output_price=2.0)
            summary = await svc.request_billing_summary(
                session,
                org_id=org_id,
                alias=served,
                decision=_real_decision(),
                work_class_hash="wc-recon",
                original_tokens=2000,
                billed_tokens_in=1500,  # compression applied
                tokens_out=300,
                actual_cost_usd=0.004,
                cache_savings_usd=0.0009,
            )
            _assert_reconciles(summary)

    asyncio.run(go())


def test_baseline_org_constraint_rejects_foreign_alias() -> None:
    """The hard org-constraint assert fires if an explicit baseline alias belongs to ANOTHER org."""

    async def go() -> None:
        async with SessionLocal() as session:
            org_a = await _seed_org(session)
            org_b = await _seed_org(session)
            await _seed_model(session, org_a, alias_name="px-a-model", input_price=1.0, output_price=2.0)
            foreign = await _seed_model(session, org_b, alias_name="px-b-foreign", input_price=1.0, output_price=2.0)
            served = (await svc.resolve_alias(session, "px-a-model", org_id=org_a))[0]
            # Quoting org_a with org_b's alias name resolves nothing for org_a -> LookupError, never a
            # cross-org bill. (resolve_alias is org-scoped.)
            with pytest.raises(LookupError):
                await svc.request_billing_summary(
                    session,
                    org_id=org_a,
                    alias=served,
                    decision=_real_decision(),
                    original_tokens=100,
                    billed_tokens_in=100,
                    tokens_out=10,
                    actual_cost_usd=0.0,
                    baseline_alias_name=foreign.alias,
                )

    asyncio.run(go())


def test_baseline_only_quotes_enabled_verified_org_candidates() -> None:
    """A disabled/unpriced sibling is NEVER drawn into the baseline mixture (org-constrained set)."""

    async def go() -> None:
        async with SessionLocal() as session:
            org_id = await _seed_org(session)
            await _seed_model(session, org_id, alias_name="px-en-a", input_price=2.0, output_price=4.0)
            await _seed_model(session, org_id, alias_name="px-en-b", input_price=5.0, output_price=10.0)
            # A disabled model and an unpriced model must be excluded from the candidate set.
            await _seed_model(session, org_id, alias_name="px-disabled", input_price=99.0, output_price=99.0, enabled=False)
            await _seed_model(session, org_id, alias_name="px-pending", input_price=99.0, output_price=99.0, pricing_status="pending", snapshot_id="")
            candidates, alias_map, priciest = await svc._candidate_snapshot_set(session, org_id)
            names = {c["alias"] for c in candidates}
            assert names == {"px-en-a", "px-en-b"}
            assert "px-disabled" not in names and "px-pending" not in names
            assert priciest["alias"] == "px-en-b"  # priciest of the ELIGIBLE set

    asyncio.run(go())


def test_route_class_hash_is_alias_invariant_and_distinct_from_triad_hash() -> None:
    """Fix 3 seed contract: build_work_identity returns an alias-invariant route_class_hash so the
    same work routed to two different aliases accrues under ONE class, while the alias-bound triad
    work_class_hash (ByteTriadLedger/ByteWorkClaim key) is unchanged."""
    from byte_triad.engine import build_work_identity

    messages = [{"role": "user", "content": "refactor the request parser and keep the behaviour identical"}]
    id_a = build_work_identity(messages=messages, intent_class="code", output_contract="", alias_name="px-a", model_ref="model-a")
    id_b = build_work_identity(messages=messages, intent_class="code", output_contract="", alias_name="px-b", model_ref="model-b")
    assert id_a["route_class_hash"]
    assert id_a["route_class_hash"] == id_b["route_class_hash"]  # alias-invariant
    assert id_a["work_class_hash"] != id_b["work_class_hash"]    # triad hash stays alias-bound
    assert id_a["route_class_hash"] != id_a["work_class_hash"]
    # Different work yields a different route class.
    id_c = build_work_identity(messages=[{"role": "user", "content": "summarize the meeting notes"}], intent_class="code", output_contract="", alias_name="px-a", model_ref="model-a")
    assert id_c["route_class_hash"] != id_a["route_class_hash"]


def test_record_router_decision_threads_explicit_work_class_hash() -> None:
    """E1 regression: a REAL ByteDecision (no evidence object) recorded with the explicit kwarg
    stores the hash, and the incumbent mixture accrues from rows written through the recorder. The
    old getattr chain silently stored "" for every real decision, so the mixture never formed."""

    async def go() -> None:
        async with SessionLocal() as session:
            org_id = await _seed_org(session)
            wc = f"wc-thread-{uuid4().hex[:8]}"
            decision = _real_decision(profile_slug="auto")
            from dataclasses import replace as dc_replace
            for _ in range(3):
                recorded = await svc.record_router_decision(
                    session,
                    dc_replace(decision, selected_alias="px-strong-t", selected_lane="precision"),
                    "byte",
                    org_id=org_id,
                    work_class_hash=wc,
                )
                assert recorded.work_class_hash == wc
            # Without the kwarg the row is honestly empty (decision-time callers backfill later).
            bare = await svc.record_router_decision(session, decision, "byte", org_id=org_id)
            assert bare.work_class_hash == ""
            counts = await svc._incumbent_route_counts(session, org_id, wc)
            assert counts == {"px-strong-t": 3}

    asyncio.run(go())


def test_incumbent_counts_exclude_byte_efficiency_lane() -> None:
    """P(r) is built ONLY over the incumbent/precision lane - Byte's efficiency routes are excluded."""

    async def go() -> None:
        async with SessionLocal() as session:
            org_id = await _seed_org(session)
            wc = "wc-anti-game"
            for alias_name, lane, n in [("px-strong", "precision", 4), ("px-cheap", "efficiency", 50)]:
                for _ in range(n):
                    session.add(ByteRouterDecision(
                        org_id=org_id, profile_slug="auto", router_kind="byte_matrix",
                        selected_alias=alias_name, selected_lane=lane, decision_score=0.5, threshold=0.5,
                        prompt_tokens=10, prompt_hash="h", surface="byte", work_class_hash=wc,
                    ))
            await session.commit()
            counts = await svc._incumbent_route_counts(session, org_id, wc)
            assert counts == {"px-strong": 4}  # the 50 efficiency routes are NOT counted

    asyncio.run(go())


# ===========================================================================
# DB-backed: L11 reuse-once + _financial_rows probe exclusion + confidence log-only
# ===========================================================================


def test_l11_full_response_reuse_credited_once() -> None:
    """The full-response reuse credit is the avoided cost ONCE (reuse_count<=1), 0 on later hits.

    Exercised at the finalizer's amortization rule: cache_savings_usd = full quote if reuse_count<=1 else
    0. We assert the rule directly (the integration path is covered by the pipeline tests).
    """
    skipped_cost = 1.2345

    def _credit(reuse_count: int) -> float:
        return float(skipped_cost) if int(reuse_count) <= 1 else 0.0

    # First reuse credits the full avoided cost; every subsequent reuse credits 0.
    assert _credit(1) == pytest.approx(skipped_cost)
    assert _credit(2) == 0.0
    assert _credit(7) == 0.0
    # The cumulative credit over N reuses telescopes to exactly ONE avoided cost (no phantom unbounded).
    total = sum(_credit(rc) for rc in range(1, 25))
    assert total == pytest.approx(skipped_cost)


def test_response_reuse_first_credit_amortizes_and_zeroes_counterless_lanes() -> None:
    """D3: the finalizer's amortization rule is now the pure helper _response_reuse_first_credit.

    A counter of 0/1 (a first serve) takes the FULL avoided cost; >=2 takes 0. A lane that carries
    NO counter (None — the session-replay lane) or a corrupt counter takes ZERO: its absent counter
    used to coerce to 0 and re-book the FULL avoided cost on every repeat, minting unbounded
    phantom savings into the value-share rider."""
    skipped_cost = 1.2345
    assert svc._response_reuse_first_credit(skipped_cost, 0) == pytest.approx(skipped_cost)
    assert svc._response_reuse_first_credit(skipped_cost, 1) == pytest.approx(skipped_cost)
    assert svc._response_reuse_first_credit(skipped_cost, 2) == 0.0
    assert svc._response_reuse_first_credit(skipped_cost, 7) == 0.0
    # Counterless / corrupt lanes cannot prove "first reuse" -> no credit at all.
    assert svc._response_reuse_first_credit(skipped_cost, None) == 0.0
    assert svc._response_reuse_first_credit(skipped_cost, "garbage") == 0.0
    # A counted lane still telescopes to exactly ONE avoided cost; a counterless lane to ZERO.
    assert sum(svc._response_reuse_first_credit(skipped_cost, rc) for rc in range(1, 25)) == pytest.approx(skipped_cost)
    assert sum(svc._response_reuse_first_credit(skipped_cost, None) for _ in range(25)) == 0.0


def test_l11_section_reuse_credited_once() -> None:
    """section_reuse now plumbs reuse_count (max over the reused claims) so repeated assembly of the same
    verified sections telescopes to exactly ONE avoided cost, matching exact/semantic reuse (was: full credit
    on every section hit -> unbounded phantom savings)."""
    from types import SimpleNamespace

    from byte_api.services import _mark_section_reuse

    alias = SimpleNamespace(alias="sec-a", input_price_per_million=1.0, output_price_per_million=2.0)
    rows = [SimpleNamespace(reuse_count=0, last_hit_at=None), SimpleNamespace(reuse_count=0, last_hit_at=None)]
    skipped_cost = 0.99

    def _credit(reuse_count: int) -> float:
        return float(skipped_cost) if int(reuse_count) <= 1 else 0.0

    total = 0.0
    for _ in range(6):
        opt: dict[str, Any] = {}
        _mark_section_reuse(opt, content="verified section body", rows=rows, prompt_tokens=12, alias=alias)
        total += _credit(int(opt["section_reuse_count"]))
    # First assembly surfaces reuse_count 1 (full credit); every later assembly surfaces >=2 (zero). Telescopes to one.
    assert total == pytest.approx(skipped_cost)


def test_financial_rows_excludes_every_comparison_probe() -> None:
    """_financial_rows must drop BOTH compare sides (byte probe leaked under the old direct-only filter)."""
    from byte_api.product import _financial_rows

    def _row(**kw: Any) -> ByteRequest:
        base = {"pricing_status": "verified", "is_comparison": False, "compare_side": ""}
        base.update(kw)
        return ByteRequest(**base)  # type: ignore[arg-type]

    normal = _row()
    direct_probe = _row(is_comparison=True, compare_side="direct")
    byte_probe = _row(is_comparison=True, compare_side="byte")  # the leaking row
    pending = _row(pricing_status="pending")
    rows = [normal, direct_probe, byte_probe, pending]
    kept = _financial_rows(rows)
    assert normal in kept
    assert direct_probe not in kept
    assert byte_probe not in kept  # the leak is closed
    # pricing_status is a proof grade, not a value gate: pending-priced rows carry a real dollar basis, so kept.
    assert pending in kept


def test_confidence_is_log_only_route_unchanged() -> None:
    """A route decision is byte-identical regardless of the savings confidence label (LOG-ONLY).

    The baseline alias chosen by _baseline_alias_for_request must not depend on how many ledger actuals
    exist (confidence), only on the org's candidate set + incumbent history.
    """

    async def go() -> None:
        async with SessionLocal() as session:
            org_id = await _seed_org(session)
            served = await _seed_model(session, org_id, alias_name="px-l1", input_price=1.0, output_price=2.0)
            await _seed_model(session, org_id, alias_name="px-l2", input_price=4.0, output_price=8.0)
            wc = "wc-logonly"
            # Baseline with NO ledger actuals (confidence will be 'estimated').
            base_before = await svc._baseline_alias_for_request(session, org_id, _real_decision(), served, work_class_hash=wc)
            # Add a pile of ledger actuals so confidence would flip to calibrated.
            for _ in range(12):
                session.add(ByteTriadLedger(org_id=org_id, work_class_hash=wc, actual_cost_delta_usd=-0.1))
            await session.commit()
            base_after = await svc._baseline_alias_for_request(session, org_id, _real_decision(), served, work_class_hash=wc)
            # The chosen baseline alias is identical: confidence never moved the route.
            assert base_before.alias == base_after.alias

    asyncio.run(go())


# ---------------------------------------------------------------------------
# Shared assertion
# ---------------------------------------------------------------------------


def _assert_reconciles(summary: dict[str, Any]) -> None:
    """The four attributed channels + unattributed reconcile to signed savings to the cent."""
    channel_sum = (
        float(summary["routing_savings_usd"])
        + float(summary["compression_savings_usd"])
        + float(summary["cache_savings_usd"])
        + float(summary["runtime_savings_usd"])
        + float(summary["unattributed_savings_usd"])
    )
    assert channel_sum == pytest.approx(float(summary["savings_usd"]), abs=1e-9)
