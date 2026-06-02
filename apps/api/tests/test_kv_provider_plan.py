from __future__ import annotations

from byte_api.byte_utils import approx_tokens
from byte_api.single_model_governor import model_capability_profile
from byte_kv_cache.provider_plan import (
    ANTHROPIC_WRITE_PREMIUM_RATIO,
    BytePrefixTree,
    ProviderCachePlan,
    empty_ledger_snapshot,
    model_cache_floor,
    plan_provider_cache,
    update_ledger_snapshot,
)

# Roughly 4 chars per token (approx_tokens = max(1, (len+3)//4)).
_CHARS_PER_TOKEN = 4


def _system_text(tokens: int) -> str:
    """A system block whose approx_tokens lands near ``tokens``."""
    text = "byte cache policy line; preserve accuracy and source ids. " * ((tokens * _CHARS_PER_TOKEN) // 58 + 1)
    return text


def _anthropic_cap() -> dict:
    return model_capability_profile("byte_messages", "claude-sonnet-4")


def _opus_cap() -> dict:
    return model_capability_profile("byte_messages", "claude-opus-4")


def _openai_cap() -> dict:
    return model_capability_profile("byte_compatible", "gpt-5-mini")


def _gemini_cap() -> dict:
    return model_capability_profile("byte_generative", "gemini-2.5-pro")


def _warm_ledger(reads: int = 4, age_s: float = 30.0, ttl_class: str = "5m") -> dict:
    snap = empty_ledger_snapshot()
    snap["is_warm"] = True
    snap["observed_reads"] = reads
    snap["age_s"] = age_s
    snap["ttl_class"] = ttl_class
    snap["observed_write_tokens"] = 4096
    return snap


_PRICES = {"input_price_per_million": 15.0, "cached_input_price_ratio": 0.5}


# ---------------------------------------------------------------------------
# Provider classification + branch shapes.
# ---------------------------------------------------------------------------


def test_provider_classification_branches() -> None:
    big = [
        {"role": "system", "content": _system_text(1500)},
        {"role": "user", "content": "summarize the handoff"},
    ]
    anthropic = plan_provider_cache(
        capability=_anthropic_cap(), messages=big, route_key="org7:alias:chat",
        ledger_snapshot=_warm_ledger(), model_ref="claude-sonnet-4", prices=_PRICES,
    )
    openai = plan_provider_cache(
        capability=_openai_cap(), messages=big, route_key="org7:alias:chat",
        ledger_snapshot=_warm_ledger(), model_ref="gpt-5-mini", prices=_PRICES,
        extra={"org": "org7"},
    )
    gemini = plan_provider_cache(
        capability=_gemini_cap(), messages=big, route_key="org7:alias:chat",
        ledger_snapshot=_warm_ledger(), model_ref="gemini-2.5-pro", prices=_PRICES,
    )
    assert anthropic.provider_hint == "anthropic"
    # Anthropic places real cache_control breakpoints with no stable key.
    assert anthropic.breakpoints and anthropic.cache_key == ""
    assert all(bp.segment in {"tools", "system", "stable_history"} for bp in anthropic.breakpoints)

    assert openai.provider_hint == "openai"
    # OpenAI emits exactly one stable per-route cache key, no provider write tokens.
    assert openai.cache_key.startswith("byte_oai_org7_org7:alias:chat_")
    assert openai.predicted_write_tokens == 0
    assert len(openai.breakpoints) == 1 and openai.breakpoints[0].segment == "stable_route_key"

    assert gemini.provider_hint in {"gemini_explicit", "gemini_implicit"}


def test_openai_cache_key_is_stable_across_calls() -> None:
    messages = [
        {"role": "system", "content": _system_text(1500)},
        {"role": "user", "content": "first question that varies"},
    ]
    messages2 = [
        {"role": "system", "content": _system_text(1500)},
        {"role": "user", "content": "a completely different volatile question"},
    ]
    a = plan_provider_cache(
        capability=_openai_cap(), messages=messages, route_key="orgX:a:chat",
        ledger_snapshot=empty_ledger_snapshot(), model_ref="gpt-5-mini", prices=_PRICES,
    )
    b = plan_provider_cache(
        capability=_openai_cap(), messages=messages2, route_key="orgX:a:chat",
        ledger_snapshot=_warm_ledger(), model_ref="gpt-5-mini", prices=_PRICES,
    )
    # Same route + same stable prefix shape => identical key even though the user turn and
    # ledger warmth differ. This is the churn fix.
    assert a.cache_key == b.cache_key


def test_unsupported_provider_emits_nothing() -> None:
    plan = plan_provider_cache(
        capability={"family": "reasoning"}, messages=[{"role": "user", "content": "hi"}],
        route_key="r", ledger_snapshot=empty_ledger_snapshot(), model_ref="byte-reasoner", prices=_PRICES,
    )
    assert plan.emit is False
    assert plan.provider_hint == "none"
    assert plan.breakpoints == []


# ---------------------------------------------------------------------------
# Per-model floor (the Opus 2048 / else 1024 rule).
# ---------------------------------------------------------------------------


def test_model_cache_floor_values() -> None:
    assert model_cache_floor("claude-opus-4") == 2048
    assert model_cache_floor("claude-3-opus-20240229") == 2048
    assert model_cache_floor("claude-sonnet-4") == 1024
    assert model_cache_floor("gpt-5-mini") == 1024
    assert model_cache_floor("") == 1024


def test_opus_prefix_in_floor_gap_emits_zero_breakpoints() -> None:
    # A prefix in [1024, 2048): cacheable on Sonnet (floor 1024) but NOT on Opus (floor
    # 2048). The Opus plan must emit ZERO breakpoints (sub-floor => emit nothing).
    gap_tokens = 1500
    messages = [
        {"role": "system", "content": _system_text(gap_tokens)},
        {"role": "user", "content": "do the task"},
    ]
    prefix_tokens = approx_tokens(_system_text(gap_tokens))
    assert 1024 <= prefix_tokens < 2048  # guard the fixture sits in the gap

    opus = plan_provider_cache(
        capability=_opus_cap(), messages=messages, route_key="o:a:chat",
        ledger_snapshot=_warm_ledger(), model_ref="claude-opus-4", prices=_PRICES,
    )
    assert opus.breakpoints == []
    assert opus.emit is False
    assert opus.reason == "below_model_floor"
    assert opus.floor_tokens == 2048

    # The identical prefix on Sonnet (floor 1024) clears the floor and (warm) emits.
    sonnet = plan_provider_cache(
        capability=_anthropic_cap(), messages=messages, route_key="s:a:chat",
        ledger_snapshot=_warm_ledger(), model_ref="claude-sonnet-4", prices=_PRICES,
    )
    assert sonnet.breakpoints
    assert sonnet.emit is True


def test_opus_above_floor_emits() -> None:
    messages = [
        {"role": "system", "content": _system_text(2600)},
        {"role": "user", "content": "go"},
    ]
    opus = plan_provider_cache(
        capability=_opus_cap(), messages=messages, route_key="o:a:chat",
        ledger_snapshot=_warm_ledger(), model_ref="claude-opus-4", prices=_PRICES,
    )
    assert opus.emit is True
    assert opus.breakpoints
    assert opus.prefix_tokens >= 2048


# ---------------------------------------------------------------------------
# Amortization gate (never-worse).
# ---------------------------------------------------------------------------


def test_cold_one_shot_prefix_does_not_emit() -> None:
    # Big, cacheable prefix but a COLD ledger (never seen) => zero predicted reads =>
    # the write premium cannot be amortized => emit nothing (never-worse).
    messages = [
        {"role": "system", "content": _system_text(3000)},
        {"role": "user", "content": "one-shot question"},
    ]
    plan = plan_provider_cache(
        capability=_anthropic_cap(), messages=messages, route_key="cold:a:chat",
        ledger_snapshot=empty_ledger_snapshot(), model_ref="claude-sonnet-4", prices=_PRICES,
    )
    assert plan.emit is False
    assert plan.reason == "not_amortized"
    assert plan.predicted_reads == 0.0
    # The honest estimate for a single unread write is a net LOSS.
    assert plan.net_savings_est < 0.0


def test_warm_high_reuse_prefix_emits_with_positive_net_savings() -> None:
    messages = [
        {"role": "system", "content": _system_text(3000)},
        {"role": "user", "content": "repeated stable-prefix question"},
    ]
    plan = plan_provider_cache(
        capability=_anthropic_cap(), messages=messages, route_key="warm:a:chat",
        ledger_snapshot=_warm_ledger(reads=6), model_ref="claude-sonnet-4", prices=_PRICES,
    )
    assert plan.emit is True
    assert plan.reason == "amortized"
    assert plan.predicted_reads > 0.0
    assert plan.net_savings_est > 0.0


def test_net_savings_subtracts_the_write_premium() -> None:
    # Verify net_savings_est = predicted_reads * read_saving - 0.25 * input_price * prefix.
    messages = [
        {"role": "system", "content": _system_text(3000)},
        {"role": "user", "content": "q"},
    ]
    ledger = _warm_ledger(reads=5)
    plan = plan_provider_cache(
        capability=_anthropic_cap(), messages=messages, route_key="net:a:chat",
        ledger_snapshot=ledger, model_ref="claude-sonnet-4", prices=_PRICES,
    )
    assert plan.emit is True
    prefix_tokens = plan.prefix_tokens
    input_price = _PRICES["input_price_per_million"]
    cached_ratio = _PRICES["cached_input_price_ratio"]
    base_input_cost = input_price * (prefix_tokens / 1_000_000.0)
    read_saving = (1.0 - cached_ratio) * base_input_cost
    write_premium = ANTHROPIC_WRITE_PREMIUM_RATIO * base_input_cost
    expected_net = plan.predicted_reads * read_saving - write_premium
    assert abs(plan.net_savings_est - expected_net) < 1e-9
    # The write premium is exactly the 0.25x surcharge, surfaced for honest cost math.
    assert abs(plan.metrics["write_premium"] - write_premium) < 1e-9
    assert plan.predicted_write_tokens == prefix_tokens


def test_below_floor_emits_nothing_even_when_warm() -> None:
    # A tiny prefix below 1024 tokens never emits a breakpoint, warm or not.
    messages = [
        {"role": "system", "content": _system_text(200)},
        {"role": "user", "content": "tiny"},
    ]
    plan = plan_provider_cache(
        capability=_anthropic_cap(), messages=messages, route_key="tiny:a:chat",
        ledger_snapshot=_warm_ledger(reads=20), model_ref="claude-sonnet-4", prices=_PRICES,
    )
    assert plan.emit is False
    assert plan.breakpoints == []
    assert plan.reason == "below_model_floor"


def test_unknown_pricing_falls_back_to_floor_check() -> None:
    # With no price the honesty gate cannot run; a cacheable prefix still emits (matches
    # today's emit-on-floor behaviour) but is flagged pricing-unknown.
    messages = [
        {"role": "system", "content": _system_text(3000)},
        {"role": "user", "content": "q"},
    ]
    plan = plan_provider_cache(
        capability=_anthropic_cap(), messages=messages, route_key="np:a:chat",
        ledger_snapshot=empty_ledger_snapshot(), model_ref="claude-sonnet-4", prices=None,
    )
    assert plan.emit is True
    assert plan.reason == "floor_cleared_pricing_unknown"


# ---------------------------------------------------------------------------
# Anthropic multi-breakpoint placement + TTL classes.
# ---------------------------------------------------------------------------


def test_anthropic_multi_breakpoint_with_tools_and_history() -> None:
    messages = [
        {"role": "system", "content": _system_text(1400)},
        {"role": "user", "content": "older turn " * 400},
        {"role": "assistant", "content": "older answer " * 400},
        {"role": "user", "content": "the latest volatile question"},
    ]
    plan = plan_provider_cache(
        capability=_anthropic_cap(), messages=messages, route_key="multi:a:chat",
        ledger_snapshot=_warm_ledger(), model_ref="claude-sonnet-4",
        prices={**_PRICES, "tools_tokens": 1300},
    )
    assert plan.emit is True
    segments = {bp.segment for bp in plan.breakpoints}
    # tools + system + stable_history are all present and within the 4-breakpoint cap.
    assert "tools" in segments
    assert "system" in segments
    assert "stable_history" in segments
    assert 1 <= len(plan.breakpoints) <= 4
    # Cumulative spans are monotonically increasing front-to-back.
    spans = [bp.tokens for bp in plan.breakpoints]
    assert spans == sorted(spans)


def test_ttl_class_defaults_to_5m_and_escalates_on_cadence() -> None:
    messages = [
        {"role": "system", "content": _system_text(3000)},
        {"role": "user", "content": "q"},
    ]
    # Fresh warm read within the 5-minute window => default 5m.
    fast = plan_provider_cache(
        capability=_anthropic_cap(), messages=messages, route_key="t1:a:chat",
        ledger_snapshot=_warm_ledger(reads=4, age_s=20.0), model_ref="claude-sonnet-4", prices=_PRICES,
    )
    assert fast.ttl_class == "5m"
    assert fast.ttl_seconds == 300
    # Reuse cadence that spans past the 5-minute window => escalate to 1h.
    slow = plan_provider_cache(
        capability=_anthropic_cap(), messages=messages, route_key="t2:a:chat",
        ledger_snapshot=_warm_ledger(reads=3, age_s=280.0), model_ref="claude-sonnet-4", prices=_PRICES,
    )
    assert slow.ttl_class == "1h"
    assert slow.ttl_seconds == 3600


# ---------------------------------------------------------------------------
# Gemini explicit vs implicit.
# ---------------------------------------------------------------------------


def test_gemini_recommends_explicit_only_when_warm_and_large() -> None:
    big = [
        {"role": "system", "content": _system_text(4000)},
        {"role": "user", "content": "q"},
    ]
    explicit = plan_provider_cache(
        capability=_gemini_cap(), messages=big, route_key="g:a:chat",
        ledger_snapshot=_warm_ledger(reads=3), model_ref="gemini-2.5-pro", prices=_PRICES,
    )
    assert explicit.provider_hint == "gemini_explicit"
    assert explicit.emit is True
    assert explicit.breakpoints and explicit.breakpoints[0].segment == "explicit_cached_content"

    # Cold (no observed reuse) => implicit, even with a large stable context.
    implicit = plan_provider_cache(
        capability=_gemini_cap(), messages=big, route_key="g:a:chat",
        ledger_snapshot=empty_ledger_snapshot(), model_ref="gemini-2.5-pro", prices=_PRICES,
    )
    assert implicit.provider_hint == "gemini_implicit"
    assert implicit.emit is False


def test_gemini_small_context_is_implicit() -> None:
    small = [
        {"role": "system", "content": _system_text(300)},
        {"role": "user", "content": "q"},
    ]
    plan = plan_provider_cache(
        capability=_gemini_cap(), messages=small, route_key="g:a:chat",
        ledger_snapshot=_warm_ledger(reads=10), model_ref="gemini-2.5-pro", prices=_PRICES,
    )
    assert plan.provider_hint == "gemini_implicit"
    assert plan.emit is False


# ---------------------------------------------------------------------------
# Ledger snapshot pure helpers.
# ---------------------------------------------------------------------------


def test_empty_ledger_snapshot_shape() -> None:
    snap = empty_ledger_snapshot()
    assert snap == {
        "is_warm": False,
        "age_s": 0.0,
        "ttl_class": "",
        "observed_reads": 0,
        "observed_write_tokens": 0,
    }


def test_update_ledger_snapshot_is_pure_and_folds_outcomes() -> None:
    snap = empty_ledger_snapshot()
    # A write warms the prefix, accumulates write tokens, and resets age to 0.
    after_write = update_ledger_snapshot(snap, write_tokens=4096, ttl_class="5m", age_s=999.0)
    assert snap["observed_write_tokens"] == 0  # original untouched (pure)
    assert after_write["is_warm"] is True
    assert after_write["observed_write_tokens"] == 4096
    assert after_write["age_s"] == 0.0
    assert after_write["ttl_class"] == "5m"
    # A subsequent read bumps observed_reads and keeps it warm.
    after_read = update_ledger_snapshot(after_write, read_tokens=4096, age_s=42.0)
    assert after_read["observed_reads"] == 1
    assert after_read["is_warm"] is True
    assert after_read["age_s"] == 42.0
    assert after_read["observed_write_tokens"] == 4096


# ---------------------------------------------------------------------------
# BytePrefixTree.
# ---------------------------------------------------------------------------


def test_byte_prefix_tree_longest_shared_prefix_and_reuse_value() -> None:
    tree = BytePrefixTree()
    tree.insert([1, 2, 3, 4, 5], weight=2)
    tree.insert([1, 2, 3, 9], weight=1)
    # Longest shared prefix of [1,2,3,4,7] with stored paths is [1,2,3,4] => depth 4.
    assert tree.longest_prefix([1, 2, 3, 4, 7]) == 4
    # A divergent first token shares nothing.
    assert tree.longest_prefix([9, 9, 9]) == 0
    # reuse_value rewards the longer + hotter shared prefix.
    deep = tree.reuse_value([1, 2, 3, 4, 5])
    shallow = tree.reuse_value([1, 2, 3, 9])
    assert deep > shallow > 0.0
    assert tree.reuse_value([42]) == 0.0


def test_plan_returns_dataclass_with_model_dump() -> None:
    messages = [
        {"role": "system", "content": _system_text(3000)},
        {"role": "user", "content": "q"},
    ]
    plan = plan_provider_cache(
        capability=_anthropic_cap(), messages=messages, route_key="d:a:chat",
        ledger_snapshot=_warm_ledger(), model_ref="claude-sonnet-4", prices=_PRICES,
    )
    assert isinstance(plan, ProviderCachePlan)
    dumped = plan.model_dump()
    assert dumped["provider_hint"] == "anthropic"
    assert isinstance(dumped["breakpoints"], list)
    assert "net_savings_est" in dumped
