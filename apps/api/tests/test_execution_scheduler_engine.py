"""byte_execution_scheduler engine purity tests: urgency tiering, price-surface selection, quota parsing, pacing, compression bands, determinism."""

from __future__ import annotations

from byte_execution_scheduler import (
    QuotaState,
    SurfaceChoice,
    classify_urgency,
    compression_intensity,
    pacing_delay_ms,
    quota_pressure,
    select_surface,
)


def _surface(name: str, kind: str, price_ratio: float, latency: int, available: bool = True) -> dict:
    return {"name": name, "kind": kind, "price_ratio": price_ratio, "expected_latency_ms": latency, "available": available}


def test_urgency_stream_is_interactive() -> None:
    assert classify_urgency(surface="anything", metadata={}, stream=True) == "interactive"
    assert classify_urgency(surface="byte_batch", metadata={"byte_execution": "batch"}, stream=True) == "interactive"


def test_urgency_live_surfaces_are_interactive() -> None:
    for surface in ("byte", "byte_chat", "byte_compare"):
        assert classify_urgency(surface=surface, metadata={}, stream=False) == "interactive"
    assert classify_urgency(surface="anything", metadata={"interactive": True}, stream=False) == "interactive"


def test_urgency_explicit_batch_is_background() -> None:
    assert classify_urgency(surface="anything", metadata={"byte_execution": "batch"}, stream=False) == "background"
    assert classify_urgency(surface="byte_batch", metadata={}, stream=False) == "background"
    assert classify_urgency(surface="anything", metadata={"byte_offline": True}, stream=False) == "background"


def test_urgency_unknown_defaults_interactive_so_a_live_turn_never_waits() -> None:
    # Never-worse: only an EXPLICIT deferrable/batch marker defers; an unrecognized request
    # stays interactive so a live turn is never silently delayed.
    assert classify_urgency(surface="some_async_job", metadata={}, stream=False) == "interactive"
    assert classify_urgency(surface="", metadata={"deferrable": True}, stream=False) == "deferrable"
    assert classify_urgency(surface=None, metadata=None, stream=None) == "interactive"
    assert classify_urgency(surface=None, metadata=None, stream=True) == "interactive"


def test_interactive_picks_cheapest_within_latency_budget() -> None:
    surfaces = [
        _surface("sync", "sync", 1.0, 800),
        _surface("offpeak", "offpeak", 0.5, 9000),
        _surface("batch", "batch", 0.2, 60000),
    ]
    choice = select_surface(urgency="interactive", surfaces=surfaces, latency_budget_ms=2000)
    assert isinstance(choice, SurfaceChoice)
    assert choice.name == "sync"
    assert choice.kind == "sync"
    assert choice.price_ratio == 1.0
    assert choice.reason == "interactive_cheapest_within_budget"


def test_interactive_prefers_cheaper_when_both_fit_budget() -> None:
    surfaces = [
        _surface("full", "sync", 1.0, 500),
        _surface("discount_sync", "sync", 0.7, 1500),
    ]
    choice = select_surface(urgency="interactive", surfaces=surfaces, latency_budget_ms=2000)
    assert choice.name == "discount_sync"
    assert choice.price_ratio == 0.7


def test_interactive_falls_back_to_fastest_when_none_fit() -> None:
    surfaces = [
        _surface("slow_cheap", "offpeak", 0.3, 9000),
        _surface("less_slow", "batch", 0.5, 6000),
    ]
    choice = select_surface(urgency="interactive", surfaces=surfaces, latency_budget_ms=1000)
    assert choice.name == "less_slow"
    assert choice.reason == "interactive_fastest_fallback"


def test_deferrable_picks_cheapest_ignoring_latency() -> None:
    surfaces = [
        _surface("sync", "sync", 1.0, 500),
        _surface("offpeak", "offpeak", 0.5, 9000),
        _surface("batch", "batch", 0.2, 60000),
    ]
    deferrable = select_surface(urgency="deferrable", surfaces=surfaces, latency_budget_ms=1000)
    background = select_surface(urgency="background", surfaces=surfaces, latency_budget_ms=1000)
    assert deferrable.name == "batch"
    assert deferrable.price_ratio == 0.2
    assert deferrable.reason == "deferred_cheapest"
    assert background.name == "batch"


def test_unavailable_surfaces_are_skipped() -> None:
    surfaces = [
        _surface("batch", "batch", 0.2, 60000, available=False),
        _surface("offpeak", "offpeak", 0.5, 9000, available=True),
    ]
    choice = select_surface(urgency="deferrable", surfaces=surfaces, latency_budget_ms=1000)
    assert choice.name == "offpeak"
    assert choice.price_ratio == 0.5


def test_no_surface_passthrough() -> None:
    empty = select_surface(urgency="interactive", surfaces=[], latency_budget_ms=1000)
    assert empty.name == ""
    assert empty.kind == "sync"
    assert empty.price_ratio == 1.0
    assert empty.reason == "no_alternate_surface"
    none_available = select_surface(
        urgency="deferrable",
        surfaces=[_surface("batch", "batch", 0.2, 60000, available=False)],
        latency_budget_ms=1000,
    )
    assert none_available.reason == "no_alternate_surface"


def test_quota_parsing_across_shapes() -> None:
    from_limit = quota_pressure({"x-ratelimit-remaining-tokens": "250", "x-ratelimit-limit-tokens": "1000"})
    assert abs(from_limit.remaining_ratio - 0.25) < 1e-9
    assert from_limit.throttled is False
    requests_shape = quota_pressure({"x-ratelimit-remaining-requests": "5", "x-ratelimit-limit-requests": "10"})
    assert abs(requests_shape.remaining_ratio - 0.5) < 1e-9
    generic_shape = quota_pressure({"ratelimit-remaining": "100", "ratelimit-limit": "400"})
    assert abs(generic_shape.remaining_ratio - 0.25) < 1e-9
    remaining_only = quota_pressure({"x-ratelimit-remaining-tokens": "900"})
    assert remaining_only.remaining_ratio == 1.0
    exhausted = quota_pressure({"x-ratelimit-remaining-tokens": "0"})
    assert exhausted.remaining_ratio == 0.0


def test_quota_garbage_and_missing_read_as_unknown() -> None:
    assert quota_pressure({}).remaining_ratio == 1.0
    assert quota_pressure(None).remaining_ratio == 1.0
    assert quota_pressure({"x-ratelimit-remaining-tokens": "garbage"}).remaining_ratio == 1.0
    assert quota_pressure("not-a-dict").remaining_ratio == 1.0
    assert quota_pressure({"x-ratelimit-remaining-tokens": None}).remaining_ratio == 1.0
    assert quota_pressure({}).throttled is False


def test_quota_throttled_detection() -> None:
    via_status = quota_pressure({"status": "429"})
    assert via_status.throttled is True
    via_retry = quota_pressure({"retry-after": "30"})
    assert via_retry.throttled is True
    via_retry_with_remaining = quota_pressure({"retry-after": "5", "x-ratelimit-remaining-tokens": "10", "x-ratelimit-limit-tokens": "100"})
    assert via_retry_with_remaining.throttled is True
    assert abs(via_retry_with_remaining.remaining_ratio - 0.1) < 1e-9


def test_pacing_throttled_honors_retry_after() -> None:
    quota = QuotaState(remaining_ratio=0.0, throttled=True, detail="t")
    assert pacing_delay_ms(quota=quota, base_delay_ms=30000) == 30000
    default_when_no_base = pacing_delay_ms(quota=quota)
    assert default_when_no_base > 0
    huge = QuotaState(remaining_ratio=0.0, throttled=True, detail="t")
    assert pacing_delay_ms(quota=huge, base_delay_ms=10_000_000) <= 120000


def test_pacing_healthy_quota_is_zero() -> None:
    healthy = QuotaState(remaining_ratio=0.9, throttled=False, detail="h")
    assert pacing_delay_ms(quota=healthy, base_delay_ms=200) == 0
    just_above_floor = QuotaState(remaining_ratio=0.2, throttled=False, detail="h")
    assert pacing_delay_ms(quota=just_above_floor, base_delay_ms=200) == 0


def test_pacing_low_quota_backoff_is_bounded_and_increasing() -> None:
    mild = QuotaState(remaining_ratio=0.14, throttled=False, detail="l")
    severe = QuotaState(remaining_ratio=0.01, throttled=False, detail="l")
    mild_delay = pacing_delay_ms(quota=mild, base_delay_ms=100)
    severe_delay = pacing_delay_ms(quota=severe, base_delay_ms=100)
    assert mild_delay > 0
    assert severe_delay >= mild_delay
    assert severe_delay <= 5000
    assert pacing_delay_ms(quota=severe, base_delay_ms=0) > 0


def test_compression_intensity_bands() -> None:
    assert compression_intensity(QuotaState(remaining_ratio=0.9, throttled=False, detail="")) == "standard"
    assert compression_intensity(QuotaState(remaining_ratio=0.51, throttled=False, detail="")) == "standard"
    assert compression_intensity(QuotaState(remaining_ratio=0.5, throttled=False, detail="")) == "tightened"
    assert compression_intensity(QuotaState(remaining_ratio=0.2, throttled=False, detail="")) == "tightened"
    assert compression_intensity(QuotaState(remaining_ratio=0.15, throttled=False, detail="")) == "aggressive"
    assert compression_intensity(QuotaState(remaining_ratio=0.05, throttled=False, detail="")) == "aggressive"
    assert compression_intensity(QuotaState(remaining_ratio=0.9, throttled=True, detail="")) == "aggressive"


def test_determinism() -> None:
    surfaces = [
        _surface("a", "sync", 0.8, 700),
        _surface("b", "offpeak", 0.5, 9000),
        _surface("c", "batch", 0.5, 60000),
    ]
    first = select_surface(urgency="deferrable", surfaces=surfaces, latency_budget_ms=2000)
    second = select_surface(urgency="deferrable", surfaces=surfaces, latency_budget_ms=2000)
    assert first == second
    headers = {"x-ratelimit-remaining-tokens": "300", "x-ratelimit-limit-tokens": "1000"}
    assert quota_pressure(headers) == quota_pressure(headers)
    quota = QuotaState(remaining_ratio=0.1, throttled=False, detail="")
    assert pacing_delay_ms(quota=quota, base_delay_ms=100) == pacing_delay_ms(quota=quota, base_delay_ms=100)
