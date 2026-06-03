"""Tests for the read-only breaker bridge over the in-process channel-health EWMA store.

``channel_breaker_signal`` is a pure read of the same (canonical, channel) entry the snapshot
exposes; it folds the consecutive-failure run into an open/closed breaker decision without mutating
the store. These tests pin the cold default, the open transition at the threshold, the reset on a
following success, and the error_rate range.
"""

from __future__ import annotations

import pytest
from byte_api.arbitrage_health import (
    channel_breaker_signal,
    record_channel_outcome,
    reset_channel_health,
)


@pytest.fixture(autouse=True)
def _clean_channel_health():
    """Drop all in-process channel health around every test so runs never cross-contaminate."""
    reset_channel_health()
    yield
    reset_channel_health()


def test_unseen_channel_reads_cold_default():
    signal = channel_breaker_signal("byte-canonical-cold", "channel-cold")
    assert signal == {
        "consecutive_failures": 0,
        "error_rate": 0.0,
        "should_open": False,
    }
    assert signal["should_open"] is False


def test_breaker_opens_after_threshold_failures():
    canonical = "byte-canonical-open"
    channel = "channel-open"
    threshold = 5

    # One short of the threshold must stay closed.
    for _ in range(threshold - 1):
        record_channel_outcome(canonical, channel, latency_ms=120.0, ok=False)
    before = channel_breaker_signal(
        canonical, channel, consecutive_failure_threshold=threshold
    )
    assert before["should_open"] is False
    assert before["consecutive_failures"] == threshold - 1

    # Crossing the threshold trips the breaker.
    record_channel_outcome(canonical, channel, latency_ms=120.0, ok=False)
    after = channel_breaker_signal(
        canonical, channel, consecutive_failure_threshold=threshold
    )
    assert after["should_open"] is True
    assert after["consecutive_failures"] >= threshold


def test_default_threshold_matches_host_breaker():
    canonical = "byte-canonical-default"
    channel = "channel-default"

    # Default threshold is 5 (parity with native_adapters._BREAKER_FAILURE_THRESHOLD).
    for _ in range(5):
        record_channel_outcome(canonical, channel, latency_ms=90.0, ok=False)
    signal = channel_breaker_signal(canonical, channel)
    assert signal["should_open"] is True
    assert signal["consecutive_failures"] >= 5


def test_success_resets_consecutive_failures_and_closes_breaker():
    canonical = "byte-canonical-reset"
    channel = "channel-reset"
    threshold = 5

    for _ in range(threshold):
        record_channel_outcome(canonical, channel, latency_ms=150.0, ok=False)
    opened = channel_breaker_signal(
        canonical, channel, consecutive_failure_threshold=threshold
    )
    assert opened["should_open"] is True

    # A single success ends the consecutive-failure run and closes the breaker.
    record_channel_outcome(canonical, channel, latency_ms=80.0, ok=True)
    closed = channel_breaker_signal(
        canonical, channel, consecutive_failure_threshold=threshold
    )
    assert closed["consecutive_failures"] == 0
    assert closed["should_open"] is False


def test_error_rate_is_float_in_unit_interval():
    canonical = "byte-canonical-rate"
    channel = "channel-rate"

    # Mix of failures and a success keeps the EWMA strictly inside [0, 1].
    record_channel_outcome(canonical, channel, latency_ms=100.0, ok=False)
    record_channel_outcome(canonical, channel, latency_ms=100.0, ok=False)
    record_channel_outcome(canonical, channel, latency_ms=100.0, ok=True)
    signal = channel_breaker_signal(canonical, channel)
    assert isinstance(signal["error_rate"], float)
    assert 0.0 <= signal["error_rate"] <= 1.0


def test_cold_channel_error_rate_is_float_zero():
    signal = channel_breaker_signal("byte-canonical-zero", "channel-zero")
    assert isinstance(signal["error_rate"], float)
    assert signal["error_rate"] == 0.0
