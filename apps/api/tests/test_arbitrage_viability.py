from __future__ import annotations

import math

import pytest
from byte_api.arbitrage_health import (
    channel_health_snapshot,
    record_channel_outcome,
    reset_channel_health,
)
from byte_provider_arbitrage.engine import (
    arbitrage_metrics,
    build_arbitrage_registry,
    canonical_model_name,
    find_cheapest_channel,
)
from byte_provider_arbitrage.viability import (
    ChannelHealth,
    effective_price,
    never_worse,
    viability_score,
)


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def _alias(
    alias: str,
    model_ref: str,
    input_price: float,
    output_price: float,
    endpoint_url: str = "https://api.openai.com/v1",
    adapter_profile: str = "byte_compatible",
    enabled: bool = True,
) -> dict:
    return {
        "alias": alias,
        "model_ref": model_ref,
        "input_price_per_million": input_price,
        "output_price_per_million": output_price,
        "endpoint_url": endpoint_url,
        "adapter_profile": adapter_profile,
        "enabled": enabled,
    }


def _healthy(request_count: int = 100, **over) -> ChannelHealth:
    base = dict(
        avg_latency_ms=400.0,
        ewma_latency_ms=400.0,
        p95_latency_ms=600.0,
        error_rate=0.0,
        verifier_pass_rate=0.99,
        request_count=request_count,
        headroom=1.0,
        consecutive_failures=0,
        quality_drift=0.0,
    )
    base.update(over)
    return ChannelHealth(**base)


# --------------------------------------------------------------------------------------
# viability_score: bounds, cold-start prior, monotonicity
# --------------------------------------------------------------------------------------
def test_viability_score_in_unit_interval() -> None:
    for h in (
        _healthy(),
        _healthy(error_rate=1.0, verifier_pass_rate=0.0, ewma_latency_ms=999999.0, headroom=0.0,
                 quality_drift=1.0, consecutive_failures=10),
        _healthy(verifier_pass_rate=0.5, error_rate=0.3),
    ):
        score = viability_score(h)
        assert 0.0 < score <= 1.0


def test_viability_score_perfect_health_is_one() -> None:
    # All terms == 1.0 -> product == 1.0 (no penalty for a flawless, fully-observed channel).
    score = viability_score(_healthy(verifier_pass_rate=1.0, error_rate=0.0, ewma_latency_ms=10.0,
                                     headroom=1.0, quality_drift=0.0, consecutive_failures=0))
    assert score == pytest.approx(1.0)


def test_viability_score_cold_start_prior() -> None:
    # request_count below the floor -> conservative parity prior (~0.9), regardless of measured signals.
    cold = _healthy(request_count=5, verifier_pass_rate=1.0, error_rate=0.0)
    assert viability_score(cold, floor_requests=20) == pytest.approx(0.9)
    # An under-observed channel with great measured numbers still gets ONLY the prior, never > the prior
    # and never above a fully-observed healthy channel's 1.0.
    assert viability_score(cold, floor_requests=20) < viability_score(_healthy())


def test_viability_score_none_is_cold_prior() -> None:
    assert viability_score(None) == pytest.approx(0.9)


def test_viability_score_monotonic_pass_rate() -> None:
    high = viability_score(_healthy(verifier_pass_rate=0.99))
    low = viability_score(_healthy(verifier_pass_rate=0.70))
    assert low < high


def test_viability_score_monotonic_error_rate() -> None:
    clean = viability_score(_healthy(error_rate=0.0))
    flaky = viability_score(_healthy(error_rate=0.25))
    assert flaky < clean


def test_viability_score_monotonic_latency() -> None:
    fast = viability_score(_healthy(ewma_latency_ms=300.0))
    slow = viability_score(_healthy(ewma_latency_ms=6000.0))
    assert slow < fast


def test_viability_score_latency_below_target_no_penalty() -> None:
    # ewma at/under the target incurs no latency penalty; both score the same on that axis.
    a = viability_score(_healthy(ewma_latency_ms=100.0), target_latency_ms=1500.0)
    b = viability_score(_healthy(ewma_latency_ms=1500.0), target_latency_ms=1500.0)
    assert a == pytest.approx(b)


def test_viability_score_monotonic_headroom_and_drift_and_failures() -> None:
    assert viability_score(_healthy(headroom=0.2)) < viability_score(_healthy(headroom=1.0))
    assert viability_score(_healthy(quality_drift=0.4)) < viability_score(_healthy(quality_drift=0.0))
    assert viability_score(_healthy(consecutive_failures=3)) < viability_score(_healthy(consecutive_failures=0))


def test_viability_score_weight_zero_neutralises_term() -> None:
    # Zeroing the latency weight removes the latency penalty entirely.
    slow = _healthy(ewma_latency_ms=6000.0)
    penalised = viability_score(slow)
    neutral = viability_score(slow, weights={"latency": 0.0})
    assert penalised < neutral == pytest.approx(viability_score(_healthy(ewma_latency_ms=300.0)))


def test_viability_score_bad_weights_ignored() -> None:
    # Out-of-range / unknown weights must not break or invert the score.
    s = viability_score(_healthy(verifier_pass_rate=0.8), weights={"verifier_pass_rate": 9.0, "bogus": 5.0})
    assert 0.0 < s <= 1.0


# --------------------------------------------------------------------------------------
# effective_price: ordering
# --------------------------------------------------------------------------------------
def test_effective_price_healthy_equals_raw() -> None:
    assert effective_price(10.0, 1.0) == pytest.approx(10.0)


def test_effective_price_unhealthy_inflated() -> None:
    assert effective_price(10.0, 0.5) == pytest.approx(20.0)
    assert effective_price(10.0, 0.5) > 10.0


def test_effective_price_cheap_but_unhealthy_loses() -> None:
    # A cheaper but unhealthy channel must lose to a slightly pricier but healthy one.
    cheap_unhealthy = effective_price(8.0, viability_score(_healthy(error_rate=0.4, verifier_pass_rate=0.6)))
    pricier_healthy = effective_price(9.0, viability_score(_healthy()))
    assert pricier_healthy < cheap_unhealthy


def test_effective_price_zero_score_finite() -> None:
    # eps guard keeps it finite even for a pathological zero score.
    assert math.isfinite(effective_price(10.0, 0.0))


# --------------------------------------------------------------------------------------
# never_worse: THE admission gate
# --------------------------------------------------------------------------------------
def test_never_worse_equal_health_admits() -> None:
    assert never_worse(_healthy(), _healthy()) is True


def test_never_worse_blocks_quality_regression() -> None:
    incumbent = _healthy(verifier_pass_rate=0.95)
    worse_quality = _healthy(verifier_pass_rate=0.80)
    assert never_worse(worse_quality, incumbent) is False


def test_never_worse_blocks_latency_regression() -> None:
    incumbent = _healthy(ewma_latency_ms=400.0)
    much_slower = _healthy(ewma_latency_ms=4000.0)
    assert never_worse(much_slower, incumbent) is False


def test_never_worse_blocks_error_regression() -> None:
    incumbent = _healthy(error_rate=0.01)
    flaky = _healthy(error_rate=0.20)
    assert never_worse(flaky, incumbent) is False


def test_never_worse_blocks_under_observed_candidate() -> None:
    # Even a candidate with great numbers is NOT admitted until it clears the observation floor.
    incumbent = _healthy()
    cold_great = _healthy(request_count=3, verifier_pass_rate=1.0, error_rate=0.0, ewma_latency_ms=100.0)
    assert never_worse(cold_great, incumbent, floor_requests=20) is False


def test_never_worse_allows_small_latency_noise() -> None:
    # A tiny absolute latency bump on a fast lane is within the abs floor slack -> still admissible.
    incumbent = _healthy(ewma_latency_ms=100.0)
    slightly_slower = _healthy(ewma_latency_ms=130.0)
    assert never_worse(slightly_slower, incumbent) is True


def test_never_worse_allows_cheaper_better_candidate() -> None:
    incumbent = _healthy(verifier_pass_rate=0.90, error_rate=0.05, ewma_latency_ms=800.0)
    better = _healthy(verifier_pass_rate=0.97, error_rate=0.01, ewma_latency_ms=400.0)
    assert never_worse(better, incumbent) is True


def test_never_worse_none_holds_incumbent() -> None:
    assert never_worse(None, _healthy()) is False
    assert never_worse(_healthy(), None) is False


# --------------------------------------------------------------------------------------
# find_cheapest_channel with health=None reproduces today (back-compat replicas)
# --------------------------------------------------------------------------------------
def test_price_only_arbitraged_matches_today() -> None:
    aliases = [
        _alias("claude-direct", "claude-4.7-opus", 15.0, 75.0, "https://api.anthropic.com/v1", "byte_messages"),
        _alias("claude-bedrock", "anthropic.claude-4.7-opus", 10.0, 50.0, "https://bedrock.us-east-1.amazonaws.com", "bedrock"),
    ]
    registry = build_arbitrage_registry(aliases)
    result = find_cheapest_channel(
        registry,
        current_alias="claude-direct",
        current_model_ref="claude-4.7-opus",
        current_input_price=15.0,
        current_output_price=75.0,
        current_endpoint_url="https://api.anthropic.com/v1",
        current_adapter_profile="byte_messages",
    )
    assert result.status == "arbitraged"
    assert result.selected_alias == "claude-bedrock"
    assert result.savings_pct > 0.05
    assert result.selected_input_price == 10.0
    assert result.selected_output_price == 50.0
    # Price-only mode: viability fields stay inert.
    assert result.viability_score == 1.0
    assert result.effective_price == 0.0


def test_price_only_three_way_matches_today() -> None:
    aliases = [
        _alias("claude-direct", "claude-4.6-sonnet", 3.0, 15.0, "https://api.anthropic.com/v1", "byte_messages"),
        _alias("claude-bedrock", "anthropic.claude-4.6-sonnet", 2.5, 12.0, "https://bedrock.us-east-1.amazonaws.com", "bedrock"),
        _alias("claude-vertex", "claude-4.6-sonnet", 2.0, 10.0, "https://us-east1-aiplatform.googleapis.com", "vertex"),
    ]
    registry = build_arbitrage_registry(aliases)
    result = find_cheapest_channel(
        registry,
        current_alias="claude-direct",
        current_model_ref="claude-4.6-sonnet",
        current_input_price=3.0,
        current_output_price=15.0,
        current_endpoint_url="https://api.anthropic.com/v1",
        current_adapter_profile="byte_messages",
    )
    assert result.status == "arbitraged"
    assert result.selected_alias == "claude-vertex"
    assert result.savings_pct > 0.3


def test_price_only_current_is_cheapest_matches_today() -> None:
    aliases = [
        _alias("claude-bedrock", "anthropic.claude-4.7-opus", 10.0, 50.0, "https://bedrock.us-east-1.amazonaws.com", "bedrock"),
        _alias("claude-direct", "claude-4.7-opus", 15.0, 75.0, "https://api.anthropic.com/v1", "byte_messages"),
    ]
    registry = build_arbitrage_registry(aliases)
    result = find_cheapest_channel(
        registry,
        current_alias="claude-bedrock",
        current_model_ref="anthropic.claude-4.7-opus",
        current_input_price=10.0,
        current_output_price=50.0,
        current_endpoint_url="https://bedrock.us-east-1.amazonaws.com",
        current_adapter_profile="bedrock",
    )
    assert result.status == "current_is_cheapest"
    assert result.selected_alias == "claude-bedrock"


# --------------------------------------------------------------------------------------
# find_cheapest_channel with health: viability-weighted selection + never-worse gate
# --------------------------------------------------------------------------------------
def _two_channel_registry() -> dict:
    aliases = [
        _alias("claude-direct", "claude-4.7-opus", 15.0, 75.0, "https://api.anthropic.com/v1", "byte_messages"),
        _alias("claude-bedrock", "anthropic.claude-4.7-opus", 10.0, 50.0, "https://bedrock.us-east-1.amazonaws.com", "bedrock"),
    ]
    return build_arbitrage_registry(aliases)


def test_health_healthy_cheap_channel_is_arbitraged() -> None:
    # Cheaper channel is also healthy -> the gate admits it, exactly like the price-only case.
    registry = _two_channel_registry()
    health = {
        "claude-direct": _healthy(),
        "claude-bedrock": _healthy(),
    }
    result = find_cheapest_channel(
        registry,
        current_alias="claude-direct",
        current_model_ref="claude-4.7-opus",
        current_input_price=15.0,
        current_output_price=75.0,
        current_endpoint_url="https://api.anthropic.com/v1",
        current_adapter_profile="byte_messages",
        health_by_alias=health,
        incumbent_health=health["claude-direct"],
    )
    assert result.status == "arbitraged"
    assert result.selected_alias == "claude-bedrock"
    assert result.savings_pct > 0.05
    # _healthy() carries a 0.99 pass rate, so the score is high but not a perfect 1.0.
    assert result.viability_score > 0.9
    assert result.effective_price > 0.0


def test_health_holds_when_cheap_channel_quality_worse() -> None:
    # The cheaper channel is materially WORSE on quality -> never-worse gate holds the incumbent.
    registry = _two_channel_registry()
    health = {
        "claude-direct": _healthy(verifier_pass_rate=0.97),
        "claude-bedrock": _healthy(verifier_pass_rate=0.70, error_rate=0.0),
    }
    result = find_cheapest_channel(
        registry,
        current_alias="claude-direct",
        current_model_ref="claude-4.7-opus",
        current_input_price=15.0,
        current_output_price=75.0,
        current_endpoint_url="https://api.anthropic.com/v1",
        current_adapter_profile="byte_messages",
        health_by_alias=health,
        incumbent_health=health["claude-direct"],
    )
    assert result.status == "held_not_viable"
    assert result.selected_alias == "claude-direct"  # incumbent kept
    # The raw saving is still reported (it existed) but we declined to take it.
    assert result.savings_pct > 0.0


def test_health_holds_when_cheap_channel_latency_worse() -> None:
    # Cheaper channel WINS the effective-price objective (its latency is still under the no-penalty
    # target) but is materially slower than the fast incumbent -> the never-worse latency axis holds it.
    registry = _two_channel_registry()
    health = {
        "claude-direct": _healthy(ewma_latency_ms=100.0),   # incumbent: latency gate ~ 100*1.25+50 = 175ms
        "claude-bedrock": _healthy(ewma_latency_ms=700.0),  # candidate: > 175ms gate, < 1500ms score target
    }
    result = find_cheapest_channel(
        registry,
        current_alias="claude-direct",
        current_model_ref="claude-4.7-opus",
        current_input_price=15.0,
        current_output_price=75.0,
        current_endpoint_url="https://api.anthropic.com/v1",
        current_adapter_profile="byte_messages",
        health_by_alias=health,
        incumbent_health=health["claude-direct"],
    )
    assert result.status == "held_not_viable"
    assert result.selected_alias == "claude-direct"


def test_health_latency_so_bad_it_loses_objective() -> None:
    # A candidate so slow it no longer wins the effective-price objective is simply not selected
    # (current_is_cheapest), which is distinct from held_not_viable (a winner blocked by the gate).
    registry = _two_channel_registry()
    health = {
        "claude-direct": _healthy(ewma_latency_ms=400.0),
        "claude-bedrock": _healthy(ewma_latency_ms=20000.0),
    }
    result = find_cheapest_channel(
        registry,
        current_alias="claude-direct",
        current_model_ref="claude-4.7-opus",
        current_input_price=15.0,
        current_output_price=75.0,
        current_endpoint_url="https://api.anthropic.com/v1",
        current_adapter_profile="byte_messages",
        health_by_alias=health,
        incumbent_health=health["claude-direct"],
    )
    assert result.status == "current_is_cheapest"
    assert result.selected_alias == "claude-direct"


def test_health_holds_when_cheap_channel_under_observed() -> None:
    # Cheaper channel looks great but is under-observed -> parity prior + gate hold the incumbent.
    registry = _two_channel_registry()
    health = {
        "claude-direct": _healthy(),
        "claude-bedrock": _healthy(request_count=2),
    }
    result = find_cheapest_channel(
        registry,
        current_alias="claude-direct",
        current_model_ref="claude-4.7-opus",
        current_input_price=15.0,
        current_output_price=75.0,
        current_endpoint_url="https://api.anthropic.com/v1",
        current_adapter_profile="byte_messages",
        health_by_alias=health,
        incumbent_health=health["claude-direct"],
        floor_requests=20,
    )
    assert result.status == "held_not_viable"
    assert result.selected_alias == "claude-direct"


def test_health_cheap_unhealthy_loses_to_pricier_healthy_three_way() -> None:
    # cheapest is unhealthy, a mid-priced channel is healthy: effective price picks the healthy one,
    # and since it is genuinely cheaper than the incumbent AND not worse, it is arbitraged.
    aliases = [
        _alias("incumbent", "gpt-4o", 10.0, 30.0, "https://api.openai.com/v1", "byte_compatible"),
        _alias("mid-healthy", "gpt-4o", 7.0, 21.0, "https://azure-a.openai.azure.com", "byte_compatible"),
        _alias("cheap-broken", "gpt-4o", 3.0, 9.0, "https://azure-b.openai.azure.com", "byte_compatible"),
    ]
    registry = build_arbitrage_registry(aliases)
    health = {
        "incumbent": _healthy(verifier_pass_rate=0.92),
        "mid-healthy": _healthy(verifier_pass_rate=0.96, error_rate=0.0, ewma_latency_ms=400.0),
        "cheap-broken": _healthy(verifier_pass_rate=0.55, error_rate=0.5, ewma_latency_ms=8000.0),
    }
    result = find_cheapest_channel(
        registry,
        current_alias="incumbent",
        current_model_ref="gpt-4o",
        current_input_price=10.0,
        current_output_price=30.0,
        current_endpoint_url="https://api.openai.com/v1",
        current_adapter_profile="byte_compatible",
        health_by_alias=health,
        incumbent_health=health["incumbent"],
    )
    assert result.status == "arbitraged"
    assert result.selected_alias == "mid-healthy"  # NOT cheap-broken


def test_health_incumbent_inferred_from_map_when_not_passed() -> None:
    # incumbent_health omitted -> resolved from health_by_alias[current_alias].
    registry = _two_channel_registry()
    health = {
        "claude-direct": _healthy(verifier_pass_rate=0.97),
        "claude-bedrock": _healthy(verifier_pass_rate=0.70),
    }
    result = find_cheapest_channel(
        registry,
        current_alias="claude-direct",
        current_model_ref="claude-4.7-opus",
        current_input_price=15.0,
        current_output_price=75.0,
        current_endpoint_url="https://api.anthropic.com/v1",
        current_adapter_profile="byte_messages",
        health_by_alias=health,
    )
    assert result.status == "held_not_viable"


def test_health_empty_map_holds_via_cold_prior() -> None:
    # health_by_alias active but EMPTY: every channel scores at the parity prior and the gate (which
    # needs a real incumbent) holds -> never_worse fails -> incumbent kept. Never worse than today.
    registry = _two_channel_registry()
    result = find_cheapest_channel(
        registry,
        current_alias="claude-direct",
        current_model_ref="claude-4.7-opus",
        current_input_price=15.0,
        current_output_price=75.0,
        current_endpoint_url="https://api.anthropic.com/v1",
        current_adapter_profile="byte_messages",
        health_by_alias={},
    )
    assert result.status == "held_not_viable"
    assert result.selected_alias == "claude-direct"


def test_health_below_threshold_still_holds() -> None:
    # When the raw saving is below the threshold, viability mode still reports below_threshold (the
    # dollar guarantee is honoured before the gate is even consulted).
    aliases = [
        _alias("a", "gpt-4o", 10.0, 30.0, "https://api.openai.com/v1", "byte_compatible"),
        _alias("b", "gpt-4o", 9.9, 29.8, "https://azure.openai.azure.com", "byte_compatible"),
    ]
    registry = build_arbitrage_registry(aliases)
    health = {"a": _healthy(), "b": _healthy()}
    result = find_cheapest_channel(
        registry,
        current_alias="a",
        current_model_ref="gpt-4o",
        current_input_price=10.0,
        current_output_price=30.0,
        current_endpoint_url="https://api.openai.com/v1",
        current_adapter_profile="byte_compatible",
        min_savings_pct=0.10,
        health_by_alias=health,
        incumbent_health=health["a"],
    )
    assert result.status == "below_threshold"


def test_metrics_surface_viability_fields() -> None:
    registry = _two_channel_registry()
    health = {"claude-direct": _healthy(), "claude-bedrock": _healthy()}
    result = find_cheapest_channel(
        registry,
        current_alias="claude-direct",
        current_model_ref="claude-4.7-opus",
        current_input_price=15.0,
        current_output_price=75.0,
        current_endpoint_url="https://api.anthropic.com/v1",
        current_adapter_profile="byte_messages",
        health_by_alias=health,
        incumbent_health=health["claude-direct"],
    )
    metrics = arbitrage_metrics(result)
    assert metrics["viability_applied"] is True
    assert "viability_score" in metrics
    assert "effective_price" in metrics
    assert "quality_drift" in metrics


def test_metrics_price_only_marks_not_applied() -> None:
    registry = _two_channel_registry()
    result = find_cheapest_channel(
        registry,
        current_alias="claude-direct",
        current_model_ref="claude-4.7-opus",
        current_input_price=15.0,
        current_output_price=75.0,
    )
    metrics = arbitrage_metrics(result)
    assert metrics["viability_applied"] is False


# --------------------------------------------------------------------------------------
# equivalence_overrides: curated merges / splits (additive)
# --------------------------------------------------------------------------------------
def test_equivalence_override_merges_true_twins() -> None:
    # Two distinct canonicals curated into ONE group key become arbitrage twins.
    overrides = {"gpt-4o": "openai-flagship", "gpt-4.1": "openai-flagship"}
    assert canonical_model_name("gpt-4o", overrides) == "openai-flagship"
    assert canonical_model_name("gpt-4.1", overrides) == "openai-flagship"
    aliases = [
        _alias("a", "gpt-4o", 10.0, 30.0),
        _alias("b", "gpt-4.1", 8.0, 24.0),
    ]
    registry = build_arbitrage_registry(aliases, overrides)
    assert "openai-flagship" in registry
    assert len(registry["openai-flagship"]) == 2


def test_health_builder_uses_equivalence_overrides_for_curated_twins() -> None:
    from byte_api import services

    reset_channel_health()
    overrides = {"gpt-4o": "openai-flagship", "gpt-4.1": "openai-flagship"}
    incumbent = _alias(
        "openai-incumbent",
        "gpt-4o",
        10.0,
        30.0,
        "https://api.openai.com/v1",
        "byte_compatible",
    )
    incumbent.update({
        "verifier_pass_rate": 0.97,
        "error_rate": 0.01,
        "request_count": 100,
        "avg_latency_ms": 500.0,
    })
    cheaper = _alias(
        "azure-cheap",
        "gpt-4.1",
        6.0,
        18.0,
        "https://azure.openai.azure.com",
        "byte_compatible",
    )
    cheaper.update({
        "verifier_pass_rate": 0.99,
        "error_rate": 0.0,
        "request_count": 100,
        "avg_latency_ms": 350.0,
    })
    candidates = [incumbent, cheaper]

    canonical = canonical_model_name("gpt-4o", overrides)
    health_by_alias, incumbent_health = services._build_arbitrage_health(
        candidates,
        canonical,
        current_alias="openai-incumbent",
        current_endpoint_url="https://api.openai.com/v1",
        current_adapter_profile="byte_compatible",
        equivalence_overrides=overrides,
    )
    assert set(health_by_alias) == {"openai-incumbent", "azure-cheap"}
    registry = build_arbitrage_registry(candidates, overrides)
    result = find_cheapest_channel(
        registry,
        current_alias="openai-incumbent",
        current_model_ref="gpt-4o",
        current_input_price=10.0,
        current_output_price=30.0,
        current_endpoint_url="https://api.openai.com/v1",
        current_adapter_profile="byte_compatible",
        health_by_alias=health_by_alias,
        incumbent_health=incumbent_health,
        floor_requests=20,
        equivalence_overrides=overrides,
    )
    assert result.status == "arbitraged"
    assert result.selected_alias == "azure-cheap"


def test_health_builder_merges_raw_canonical_live_health_for_curated_twins() -> None:
    from byte_api import services

    reset_channel_health()
    overrides = {"gpt-4o": "openai-flagship", "gpt-4.1": "openai-flagship"}
    for _ in range(3):
        record_channel_outcome("gpt-4.1", "azure_openai", 3000.0, ok=False)

    incumbent = _alias(
        "openai-incumbent",
        "gpt-4o",
        10.0,
        30.0,
        "https://api.openai.com/v1",
        "byte_compatible",
    )
    incumbent.update({
        "verifier_pass_rate": 0.99,
        "error_rate": 0.0,
        "request_count": 100,
        "avg_latency_ms": 400.0,
    })
    cheaper = _alias(
        "azure-cheap",
        "gpt-4.1",
        6.0,
        18.0,
        "https://azure.openai.azure.com",
        "byte_compatible",
    )
    cheaper.update({
        "verifier_pass_rate": 0.99,
        "error_rate": 0.0,
        "request_count": 100,
        "avg_latency_ms": 500.0,
    })

    canonical = canonical_model_name("gpt-4o", overrides)
    health_by_alias, incumbent_health = services._build_arbitrage_health(
        [incumbent, cheaper],
        canonical,
        current_alias="openai-incumbent",
        current_endpoint_url="https://api.openai.com/v1",
        current_adapter_profile="byte_compatible",
        equivalence_overrides=overrides,
    )

    cheap_health = health_by_alias["azure-cheap"]
    assert channel_health_snapshot("openai-flagship", "azure_openai")["request_count"] == 0
    assert channel_health_snapshot("gpt-4.1", "azure_openai")["consecutive_failures"] == 3
    assert cheap_health.consecutive_failures == 3
    assert cheap_health.ewma_latency_ms == pytest.approx(3000.0)
    assert cheap_health.error_rate == pytest.approx(1.0)
    registry = build_arbitrage_registry([incumbent, cheaper], overrides)
    result = find_cheapest_channel(
        registry,
        current_alias="openai-incumbent",
        current_model_ref="gpt-4o",
        current_input_price=10.0,
        current_output_price=30.0,
        current_endpoint_url="https://api.openai.com/v1",
        current_adapter_profile="byte_compatible",
        health_by_alias=health_by_alias,
        incumbent_health=incumbent_health,
        floor_requests=20,
        equivalence_overrides=overrides,
    )
    assert result.status != "arbitraged"


def test_equivalence_override_keeps_non_equivalents_distinct() -> None:
    # A curated split: gpt-4o-mini explicitly mapped to its own distinct key stays separate from gpt-4o.
    overrides = {"gpt-4o-mini": "gpt-4o-mini-curated"}
    assert canonical_model_name("gpt-4o-mini", overrides) == "gpt-4o-mini-curated"
    assert canonical_model_name("gpt-4o", overrides) == "gpt-4o"


def test_equivalence_override_none_is_identical() -> None:
    assert canonical_model_name("claude-4.7-opus-20250514") == "claude-4.7-opus"
    assert canonical_model_name("claude-4.7-opus-20250514", None) == "claude-4.7-opus"
    assert canonical_model_name("gpt-4o", {}) == "gpt-4o"


# --------------------------------------------------------------------------------------
# arbitrage_health: EWMA store updates + reset
# --------------------------------------------------------------------------------------
def test_health_store_cold_snapshot() -> None:
    reset_channel_health()
    snap = channel_health_snapshot("gpt-4o", "openai_direct")
    assert snap["request_count"] == 0
    assert snap["ewma_latency_ms"] == 0.0
    assert snap["consecutive_failures"] == 0


def test_health_store_records_and_counts() -> None:
    reset_channel_health()
    record_channel_outcome("gpt-4o", "openai_direct", 500.0, ok=True)
    record_channel_outcome("gpt-4o", "openai_direct", 700.0, ok=True)
    snap = channel_health_snapshot("gpt-4o", "openai_direct")
    assert snap["request_count"] == 2
    # avg is the simple mean of the two samples.
    assert snap["avg_latency_ms"] == pytest.approx(600.0)
    assert snap["ewma_latency_ms"] > 0.0
    assert snap["error_rate"] == pytest.approx(0.0)


def test_health_store_peak_ewma_rises_fast_decays_slow() -> None:
    reset_channel_health()
    record_channel_outcome("m", "c", 200.0, ok=True)  # seed
    record_channel_outcome("m", "c", 1000.0, ok=True)  # spike up
    after_spike = channel_health_snapshot("m", "c")["ewma_latency_ms"]
    # UP factor 0.5: 200 + 0.5*(1000-200) = 600
    assert after_spike == pytest.approx(600.0)
    record_channel_outcome("m", "c", 200.0, ok=True)  # recovery down
    after_recovery = channel_health_snapshot("m", "c")["ewma_latency_ms"]
    # DOWN factor 0.2: 600 + 0.2*(200-600) = 520 -> decays slower than it rose.
    assert after_recovery == pytest.approx(520.0)
    assert after_recovery < after_spike
    assert after_recovery > 200.0


def test_health_store_consecutive_failures_and_reset_on_success() -> None:
    reset_channel_health()
    record_channel_outcome("m", "c", 100.0, ok=False)
    record_channel_outcome("m", "c", 100.0, ok=False)
    snap = channel_health_snapshot("m", "c")
    assert snap["consecutive_failures"] == 2
    # First-observation failure seeds error_rate to a full 1.0 (not a fraction).
    record_channel_outcome("m", "c", 100.0, ok=True)
    snap2 = channel_health_snapshot("m", "c")
    assert snap2["consecutive_failures"] == 0  # success resets the run


def test_health_store_error_rate_first_failure_is_one() -> None:
    reset_channel_health()
    record_channel_outcome("m", "c", 100.0, ok=False)
    assert channel_health_snapshot("m", "c")["error_rate"] == pytest.approx(1.0)


def test_health_store_ttft_tracked_when_present() -> None:
    reset_channel_health()
    record_channel_outcome("m", "c", 500.0, ok=True, ttft_ms=120.0)
    snap = channel_health_snapshot("m", "c")
    assert snap["ewma_ttft_ms"] == pytest.approx(120.0)


def test_health_store_reset_clears_all() -> None:
    reset_channel_health()
    record_channel_outcome("m", "c", 500.0, ok=True)
    assert channel_health_snapshot("m", "c")["request_count"] == 1
    reset_channel_health()
    assert channel_health_snapshot("m", "c")["request_count"] == 0


def test_health_store_keys_are_isolated() -> None:
    reset_channel_health()
    record_channel_outcome("model-a", "chan-x", 500.0, ok=True)
    record_channel_outcome("model-b", "chan-y", 800.0, ok=True)
    assert channel_health_snapshot("model-a", "chan-x")["request_count"] == 1
    assert channel_health_snapshot("model-b", "chan-y")["request_count"] == 1
    assert channel_health_snapshot("model-a", "chan-y")["request_count"] == 0


def test_health_store_scopes_organizations() -> None:
    reset_channel_health()
    record_channel_outcome("model-a", "chan-x", 500.0, ok=True, scope_id=7)

    assert channel_health_snapshot("model-a", "chan-x", scope_id=7)["request_count"] == 1
    assert channel_health_snapshot("model-a", "chan-x", scope_id=8)["request_count"] == 0


def test_health_store_empty_key_is_noop() -> None:
    reset_channel_health()
    record_channel_outcome("", "", 500.0, ok=True)  # nothing useful to key on
    # No row created for the empty key beyond the cold default.
    assert channel_health_snapshot("", "")["request_count"] == 0


def test_health_snapshot_is_a_copy() -> None:
    reset_channel_health()
    record_channel_outcome("m", "c", 500.0, ok=True)
    snap = channel_health_snapshot("m", "c")
    snap["request_count"] = 999  # mutating the snapshot must not corrupt the store
    assert channel_health_snapshot("m", "c")["request_count"] == 1


# --------------------------------------------------------------------------------------
# End-to-end: store -> ChannelHealth -> never_worse parity with the engine
# --------------------------------------------------------------------------------------
def test_store_snapshot_feeds_channel_health() -> None:
    reset_channel_health()
    for _ in range(25):
        record_channel_outcome("gpt-4o", "openai_direct", 450.0, ok=True)
    snap = channel_health_snapshot("gpt-4o", "openai_direct")
    health = ChannelHealth(
        avg_latency_ms=snap["avg_latency_ms"],
        ewma_latency_ms=snap["ewma_latency_ms"],
        error_rate=snap["error_rate"],
        verifier_pass_rate=0.98,  # parent merges this in from the persisted observation
        request_count=snap["request_count"],
        headroom=1.0,  # parent merges this in from native_adapters
        consecutive_failures=snap["consecutive_failures"],
        quality_drift=0.0,
    )
    assert health.request_count == 25
    assert 0.0 < viability_score(health) <= 1.0
    assert never_worse(health, health) is True
