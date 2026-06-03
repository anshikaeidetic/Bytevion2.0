from __future__ import annotations

import types
from dataclasses import FrozenInstanceError

import pytest
from byte_api.byte_slo_runtime import (
    HEDGE_BUDGET,
    HedgeBudget,
    SloPolicy,
    attempt_timeout_seconds,
    capacity_from_pct,
    remaining_budget_ms,
    slo_policy_for_class,
)

FULL_TIMEOUT_SECONDS = 120
FULL_TIMEOUT_MS = FULL_TIMEOUT_SECONDS * 1000
ALL_CLASSES = ("interactive", "streaming", "repair", "batch", "background", "code")


def _settings(**overrides):
    base = {
        "request_timeout_seconds": FULL_TIMEOUT_SECONDS,
        "slo_scheduler_v2_enabled": False,
        "slo_hedge_enabled": False,
        "slo_hedge_budget_pct": 0.0,
        "slo_ttft_guard_enabled": False,
        "slo_breaker_consecutive_failures": 5,
    }
    base.update(overrides)
    return types.SimpleNamespace(**base)


# --------------------------------------------------------------------------------------
# slo_policy_for_class — cold default (scheduler disabled) must equal today
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("slo_class", (*ALL_CLASSES, "nonsense", ""))
def test_cold_default_never_hedges_and_uses_full_timeout(slo_class):
    policy = slo_policy_for_class(slo_class, _settings(slo_scheduler_v2_enabled=False))
    assert isinstance(policy, SloPolicy)
    # Deadline is exactly the full timeout used before the runtime existed.
    assert policy.deadline_ms == FULL_TIMEOUT_MS
    assert policy.ttft_deadline_ms == FULL_TIMEOUT_MS
    # A hedge can never fire: trigger is at/after the deadline and hedging is off.
    assert policy.hedge_enabled is False
    assert policy.hedge_delay_ms >= policy.deadline_ms
    assert policy.max_fallbacks == 8


def test_cold_default_ignores_hedge_flag_when_scheduler_off():
    # Even if hedge flag is on, the master scheduler switch keeps everything cold.
    policy = slo_policy_for_class(
        "interactive",
        _settings(slo_scheduler_v2_enabled=False, slo_hedge_enabled=True),
    )
    assert policy.hedge_enabled is False
    assert policy.hedge_delay_ms >= policy.deadline_ms
    assert policy.deadline_ms == FULL_TIMEOUT_MS


# --------------------------------------------------------------------------------------
# slo_policy_for_class — enabled (tuned) policies
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("slo_class", ALL_CLASSES)
def test_enabled_policy_stays_within_floor_and_full_timeout(slo_class):
    policy = slo_policy_for_class(slo_class, _settings(slo_scheduler_v2_enabled=True))
    # Never longer than the full timeout, never shorter than a safe floor.
    assert policy.deadline_ms <= FULL_TIMEOUT_MS
    assert policy.deadline_ms >= min(8000, FULL_TIMEOUT_MS)
    # Sub-deadlines never exceed the deadline and are strictly positive.
    assert 0 < policy.ttft_deadline_ms <= policy.deadline_ms
    assert 0 < policy.hedge_delay_ms <= policy.deadline_ms
    assert policy.max_fallbacks >= 1


def test_enabled_interactive_is_tighter_than_batch():
    interactive = slo_policy_for_class("interactive", _settings(slo_scheduler_v2_enabled=True))
    batch = slo_policy_for_class("batch", _settings(slo_scheduler_v2_enabled=True))
    assert interactive.deadline_ms < batch.deadline_ms
    assert interactive.ttft_deadline_ms < batch.ttft_deadline_ms


def test_streaming_has_real_ttft_deadline():
    streaming = slo_policy_for_class("streaming", _settings(slo_scheduler_v2_enabled=True))
    # A genuine first-token budget that is meaningfully shorter than the deadline.
    assert streaming.ttft_deadline_ms < streaming.deadline_ms


def test_unknown_class_falls_back_to_interactive_when_enabled():
    interactive = slo_policy_for_class("interactive", _settings(slo_scheduler_v2_enabled=True))
    unknown = slo_policy_for_class("totally-made-up", _settings(slo_scheduler_v2_enabled=True))
    assert unknown == interactive


def test_hedge_enabled_requires_both_flags():
    only_scheduler = slo_policy_for_class(
        "interactive", _settings(slo_scheduler_v2_enabled=True, slo_hedge_enabled=False)
    )
    assert only_scheduler.hedge_enabled is False
    # With hedging off the trigger sits at the deadline so it can never fire.
    assert only_scheduler.hedge_delay_ms == only_scheduler.deadline_ms

    both = slo_policy_for_class(
        "interactive", _settings(slo_scheduler_v2_enabled=True, slo_hedge_enabled=True)
    )
    assert both.hedge_enabled is True
    assert both.hedge_delay_ms < both.deadline_ms


def test_policy_is_frozen():
    policy = slo_policy_for_class("interactive", _settings())
    with pytest.raises(FrozenInstanceError):
        policy.deadline_ms = 1  # type: ignore[misc]


def test_policy_survives_missing_timeout_setting():
    # Missing/zero timeout must not raise and must yield a positive deadline.
    weird = types.SimpleNamespace(slo_scheduler_v2_enabled=False)
    policy = slo_policy_for_class("interactive", weird)
    assert policy.deadline_ms > 0
    assert policy.hedge_enabled is False


# --------------------------------------------------------------------------------------
# remaining_budget_ms — deterministic, clamps at zero
# --------------------------------------------------------------------------------------
def test_remaining_budget_full_when_no_time_elapsed():
    assert remaining_budget_ms(10_000, started_perf=100.0, now_perf=100.0) == 10_000


def test_remaining_budget_subtracts_elapsed_deterministically():
    # 2.5s elapsed against a 10s deadline -> 7.5s remaining.
    assert remaining_budget_ms(10_000, started_perf=100.0, now_perf=102.5) == 7_500


def test_remaining_budget_clamps_at_zero():
    assert remaining_budget_ms(1_000, started_perf=100.0, now_perf=200.0) == 0


def test_remaining_budget_uses_perf_counter_when_now_omitted(monkeypatch):
    fake_now = 500.0
    monkeypatch.setattr("byte_api.byte_slo_runtime.time.perf_counter", lambda: fake_now)
    assert remaining_budget_ms(10_000, started_perf=fake_now - 3.0) == 7_000


# --------------------------------------------------------------------------------------
# attempt_timeout_seconds — respects floor, never exceeds full timeout
# --------------------------------------------------------------------------------------
def test_attempt_timeout_passes_through_healthy_budget():
    assert attempt_timeout_seconds(45_000) == pytest.approx(45.0)


def test_attempt_timeout_honors_floor_when_budget_is_tiny():
    assert attempt_timeout_seconds(10) == pytest.approx(2.0)
    assert attempt_timeout_seconds(0) == pytest.approx(2.0)
    assert attempt_timeout_seconds(-500) == pytest.approx(2.0)


def test_attempt_timeout_custom_floor():
    assert attempt_timeout_seconds(100, floor_ms=5_000) == pytest.approx(5.0)
    assert attempt_timeout_seconds(9_000, floor_ms=5_000) == pytest.approx(9.0)


def test_attempt_timeout_never_exceeds_full_timeout_via_remaining():
    # Remaining is bounded by the deadline, so the attempt timeout it produces is
    # always <= the full per-attempt timeout used today.
    policy = slo_policy_for_class("interactive", _settings(slo_scheduler_v2_enabled=True))
    remaining = remaining_budget_ms(policy.deadline_ms, started_perf=0.0, now_perf=0.0)
    assert attempt_timeout_seconds(remaining) <= FULL_TIMEOUT_SECONDS


# --------------------------------------------------------------------------------------
# capacity_from_pct
# --------------------------------------------------------------------------------------
def test_capacity_from_pct_zero_is_zero():
    assert capacity_from_pct(0.0) == 0
    assert capacity_from_pct(-0.5) == 0


def test_capacity_from_pct_full_and_mid():
    assert capacity_from_pct(1.0) == 100
    assert capacity_from_pct(1.5) == 100
    assert capacity_from_pct(0.25) == 25
    assert capacity_from_pct(0.1, scale=10) == 1


def test_capacity_from_pct_bad_input_is_zero():
    assert capacity_from_pct(None) == 0  # type: ignore[arg-type]
    assert capacity_from_pct("nope") == 0  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------
# HedgeBudget — pct/capacity 0 never grants; capacity N grants exactly N
# --------------------------------------------------------------------------------------
def test_hedge_budget_pct_zero_never_grants():
    bucket = HedgeBudget(pct=0.0)
    assert bucket.capacity == 0
    assert bucket.try_consume(1) is False
    assert bucket.try_consume(2) is False


def test_hedge_budget_capacity_zero_never_grants():
    bucket = HedgeBudget(capacity=0)
    assert bucket.try_consume(7) is False


def test_hedge_budget_capacity_n_grants_exactly_n():
    bucket = HedgeBudget(capacity=3)
    org = 42
    assert bucket.try_consume(org) is True
    assert bucket.try_consume(org) is True
    assert bucket.try_consume(org) is True
    # Fourth attempt is denied — capacity exhausted.
    assert bucket.try_consume(org) is False
    assert bucket.in_flight(org) == 3


def test_hedge_budget_refund_restores_capacity():
    bucket = HedgeBudget(capacity=2)
    org = 9
    assert bucket.try_consume(org) is True
    assert bucket.try_consume(org) is True
    assert bucket.try_consume(org) is False
    bucket.refund(org)
    # A refunded slot can be reused.
    assert bucket.try_consume(org) is True
    assert bucket.try_consume(org) is False


def test_hedge_budget_is_per_org():
    bucket = HedgeBudget(capacity=1)
    assert bucket.try_consume(1) is True
    # Different org has its own independent slot.
    assert bucket.try_consume(2) is True
    assert bucket.try_consume(1) is False
    assert bucket.try_consume(2) is False


def test_hedge_budget_over_refund_is_safe():
    bucket = HedgeBudget(capacity=1)
    org = 5
    assert bucket.try_consume(org) is True
    bucket.refund(org)
    bucket.refund(org)  # extra refund must not push the counter negative
    assert bucket.in_flight(org) == 0
    assert bucket.try_consume(org) is True
    assert bucket.try_consume(org) is False


def test_hedge_budget_from_pct_matches_capacity():
    bucket = HedgeBudget(pct=0.05, scale=100)
    assert bucket.capacity == 5
    org = 1
    for _ in range(5):
        assert bucket.try_consume(org) is True
    assert bucket.try_consume(org) is False


def test_hedge_budget_configure_updates_capacity_and_keeps_in_flight():
    bucket = HedgeBudget(capacity=1)
    org = 3
    assert bucket.try_consume(org) is True
    assert bucket.in_flight(org) == 1
    bucket.configure(capacity=3)
    assert bucket.capacity == 3
    # In-flight reservation is preserved across reconfigure.
    assert bucket.in_flight(org) == 1
    assert bucket.try_consume(org) is True
    assert bucket.try_consume(org) is True
    assert bucket.try_consume(org) is False


def test_hedge_budget_bad_org_id_never_raises():
    bucket = HedgeBudget(capacity=3)
    assert bucket.try_consume("oops") is False  # type: ignore[arg-type]
    bucket.refund("oops")  # type: ignore[arg-type]
    assert bucket.in_flight("oops") == 0  # type: ignore[arg-type]


def test_hedge_budget_reset_clears_reservations():
    bucket = HedgeBudget(capacity=2)
    org = 11
    assert bucket.try_consume(org) is True
    assert bucket.try_consume(org) is True
    bucket.reset()
    assert bucket.in_flight(org) == 0
    assert bucket.try_consume(org) is True


# --------------------------------------------------------------------------------------
# Module singleton — defaults to disabled (capacity 0)
# --------------------------------------------------------------------------------------
def test_singleton_defaults_to_disabled():
    assert HEDGE_BUDGET.capacity == 0
    assert HEDGE_BUDGET.try_consume(1) is False


def test_singleton_can_be_configured_for_tests_and_reset():
    try:
        HEDGE_BUDGET.configure(capacity=1)
        assert HEDGE_BUDGET.try_consume(99) is True
        assert HEDGE_BUDGET.try_consume(99) is False
    finally:
        # Restore the inert default so other tests see a disabled singleton.
        HEDGE_BUDGET.reset()
        HEDGE_BUDGET.configure(capacity=0)
    assert HEDGE_BUDGET.try_consume(99) is False
