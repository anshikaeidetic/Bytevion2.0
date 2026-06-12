"""byte_exchange engine purity tests: calibration, deterministic selection, memo, outcomes."""

from __future__ import annotations

from byte_exchange import (
    ExchangePolicy,
    calibrate_bids,
    fold_outcome,
    plan_memo_get,
    plan_memo_put,
    reset_plan_memo,
    select_plan,
)


def _bid(key: str, tokens: int, latency: int, **extra: object) -> dict:
    return {"key": key, "expected_tokens": tokens, "expected_latency_ms": latency, "score": 50, "reason": "test", **extra}


def test_calibrate_bids_keeps_heuristic_until_sample_floor() -> None:
    bids = calibrate_bids([_bid("context_distill", 400, 18)], {"context_distill": {"samples": 2, "ewma_tokens_saved": 90.0, "ewma_latency_ms": 30.0, "regressions": 0}})
    assert bids[0]["expected_tokens"] == 400
    assert bids[0]["calibration"] == "heuristic_cold_start"


def test_calibrate_bids_reprices_from_measured_outcomes() -> None:
    bids = calibrate_bids([_bid("context_distill", 400, 18)], {"context_distill": {"samples": 12, "samples_with_latency": 12, "ewma_tokens_saved": 90.0, "ewma_latency_ms": 30.0, "regressions": 0}})
    assert bids[0]["expected_tokens"] == 90
    assert bids[0]["expected_latency_ms"] == 30
    assert bids[0]["calibration"] == "measured"


def test_calibrate_bids_keeps_heuristic_latency_when_never_measured() -> None:
    # An EWMA never fed a real latency (samples_with_latency == 0) must not overwrite the
    # heuristic with EWMA(0)=0; tokens still reprice from the measured EWMA.
    bids = calibrate_bids([_bid("context_distill", 400, 18)], {"context_distill": {"samples": 12, "ewma_tokens_saved": 90.0, "ewma_latency_ms": 0.0, "regressions": 0}})
    assert bids[0]["expected_tokens"] == 90
    assert bids[0]["expected_latency_ms"] == 18
    assert bids[0]["calibration"] == "measured"


def test_calibrate_bids_delists_regressing_actions() -> None:
    bids = calibrate_bids([_bid("rag_budget_controller", 300, 12)], {"rag_budget_controller": {"samples": 10, "ewma_tokens_saved": 250.0, "ewma_latency_ms": 12.0, "regressions": 4}})
    assert bids[0].get("delisted") is True


def test_select_plan_is_deterministic_and_budgeted() -> None:
    bids = [
        _bid("a_cheap_dense", 400, 10),
        _bid("b_expensive", 500, 200),
        _bid("c_thin", 5, 100),
    ]
    activated, skipped = select_plan(bids, latency_budget_ms=120)
    assert activated == ["a_cheap_dense", "c_thin"], f"unexpected: {activated}"
    assert {item["key"] for item in skipped} == {"b_expensive"}, "over-budget bid must be skipped"
    again, _ = select_plan(list(reversed(bids)), latency_budget_ms=120)
    assert again == activated, "order-independent determinism"


def test_select_plan_admits_calibration_only_bids_free() -> None:
    activated, _ = select_plan([_bid("observer", 0, 50, calibration_only=True), _bid("worker", 100, 100)], latency_budget_ms=100)
    assert "observer" in activated and "worker" in activated


def test_select_plan_skips_delisted() -> None:
    activated, skipped = select_plan([_bid("bad", 1000, 1, delisted=True, delist_reason="regressions")], latency_budget_ms=100)
    assert activated == []
    assert skipped[0]["key"] == "bad"


def test_fold_outcome_ewma_and_regressions() -> None:
    state = fold_outcome(None, tokens_saved=100, latency_ms=20, regression=False)
    assert state["samples"] == 1 and state["ewma_tokens_saved"] == 100.0
    assert state["samples_with_latency"] == 1 and state["ewma_latency_ms"] == 20.0
    state = fold_outcome(state, tokens_saved=0, latency_ms=40, regression=True)
    assert state["samples"] == 2
    assert 0.0 < state["ewma_tokens_saved"] < 100.0
    assert state["regressions"] == 1


def test_fold_outcome_signed_ewma_and_unmeasured_latency() -> None:
    state = fold_outcome(None, tokens_saved=-80, latency_ms=0, regression=True)
    assert state["ewma_tokens_saved"] == 0.0, "legacy field keeps its floor"
    assert state["ewma_tokens_saved_signed"] == -80.0, "net-negative action stays visible"
    assert state["samples_with_latency"] == 0 and state["ewma_latency_ms"] == 0.0
    state = fold_outcome(state, tokens_saved=-40, latency_ms=25, regression=True)
    assert state["ewma_tokens_saved_signed"] < 0.0
    assert state["samples_with_latency"] == 1
    assert state["ewma_latency_ms"] == 25.0, "first real measurement seeds the EWMA unpolluted"


def test_plan_memo_round_trip_ttl_and_versioning() -> None:
    reset_plan_memo()
    plan = {"activated_actions": ["context_distill"], "state": "active"}
    plan_memo_put(1, "wch", 3, plan, ttl_seconds=60, now=1000.0)
    assert plan_memo_get(1, "wch", 3, now=1030.0) == plan
    assert plan_memo_get(1, "wch", 4, now=1030.0) is None, "settings version invalidates"
    assert plan_memo_get(1, "wch", 3, now=1061.0) is None, "ttl expires"
    assert plan_memo_get(1, "", 3) is None
    reset_plan_memo()


def test_policy_gating() -> None:
    assert ExchangePolicy(mode="active").active
    assert ExchangePolicy(mode="shadow").engaged
    assert not ExchangePolicy(mode="off").engaged
