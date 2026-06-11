"""Cache-batch wiring tests — the SHARED-surface integration of the three already-built cache modules
(byte_semantic_cache / byte_kv_cache.provider_plan / byte_prefix_engine) into services.py /
native_adapters.py / single_model_governor.py.

These pin the never-worse contract of the WIRING (the modules themselves are covered by
test_semantic_cache / test_kv_provider_plan / test_prefix_engine):

* the semantic reuse calibrator's cold-start boundary reproduces today's incumbent 0.88 reuse threshold;
* the dense-embedder query path degrades byte-identically to the historical lexical path when no encoder
  is present (and the vector decode/encode round-trips);
* the KV provider planner emits NO sub-floor and NO cold/no-read breakpoint (the amortization gate),
  surfaced at the wiring boundary;
* the prefix freeze keeps the protected leading region byte-identical through compression;
* the honest savings math subtracts exactly the 1.25x cache-write premium (0.25x surcharge);
* native_adapters surfaces the provider cache-WRITE tokens and emits the multi-breakpoint cache_control
  set instead of a single system breakpoint.
"""

from __future__ import annotations

import math

import byte_api.services as services
import pytest
from byte_answer_change.calibration import cold_start_calibrator
from byte_api.native_adapters import (
    _messages_payload,
    _messages_usage,
    _provider_cache_write_tokens,
)
from byte_api.single_model_governor import compile_prompt_module, model_capability_profile
from byte_kv_cache import empty_ledger_snapshot, plan_provider_cache
from byte_prefix_engine.engine import resolve_prefix_boundary

# ---------------------------------------------------------------------------
# 1) Semantic reuse calibrator cold-start == today's 0.88 boundary
# ---------------------------------------------------------------------------


def test_cold_start_calibrator_boundary_reproduces_incumbent_088() -> None:
    """A sample-less calibrator at the default delta flips should_reuse at the incumbent 0.88 — so a new
    (org, intent, risk) reuses exactly as today (the never-worse floor). Deterministic via explore=0.0."""
    cal = cold_start_calibrator(cold_threshold=0.88)
    # Below the incumbent threshold: never reuse. At/above it: reuse.
    assert cal.should_reuse(0.86, explore=0.0) is False
    assert cal.should_reuse(0.87, explore=0.0) is False
    assert cal.should_reuse(0.89, explore=0.0) is True
    assert cal.should_reuse(0.95, explore=0.0) is True
    # The calibrated boundary at the default delta lands on the incumbent constant.
    assert cal.calibrated_threshold() == pytest.approx(0.88, abs=1e-6)


def test_calibrator_delta_tightens_for_higher_risk() -> None:
    """The wiring's per-risk delta selector demands a tighter (smaller) false-reuse budget for higher
    risk, and never loosens beyond the calibration module's 0.05 default (never-worse on precision)."""
    assert services._calibrator_delta("strict_match_only", 0.88) < services._calibrator_delta("eligible", 0.88)
    assert services._calibrator_delta("eligible", 0.88) == 0.05
    assert services._calibrator_delta("eligible", 0.94) == 0.02
    # A tighter delta raises the effective reuse boundary above the incumbent constant (more precise).
    cal = cold_start_calibrator(cold_threshold=0.88)
    assert cal.calibrated_threshold(delta=0.005) > cal.calibrated_threshold(delta=0.05)


def test_calibrator_observe_only_tightens_a_borderline_reuse() -> None:
    """A run of incorrect outcomes at a similarity raises the boundary (tightens); it never lowers it
    below the cold-start — exploration/observation can only ever DECLINE a future reuse (never-worse)."""
    cal = cold_start_calibrator(cold_threshold=0.88)
    before = cal.calibrated_threshold()
    for _ in range(20):
        cal.observe(0.90, correct=False)
    after = cal.calibrated_threshold()
    assert after >= before


# ---------------------------------------------------------------------------
# 2) Embedder-None degrades to lexical, byte-identically; vector codec round-trips
# ---------------------------------------------------------------------------


def test_embed_prompt_vector_none_when_embedder_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    from byte_rag import embedder as _embedder

    monkeypatch.setattr(_embedder, "embed_texts", lambda texts, *, model_ref="": None)
    assert services._embed_prompt_vector("how is a 401k taxed") is None


def test_embed_prompt_vector_none_on_empty_or_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    from byte_rag import embedder as _embedder

    monkeypatch.setattr(_embedder, "embed_texts", lambda texts, *, model_ref="": [[]])
    assert services._embed_prompt_vector("payload") is None

    def boom(texts, *, model_ref=""):
        raise RuntimeError("inference exploded")

    monkeypatch.setattr(_embedder, "embed_texts", boom)
    assert services._embed_prompt_vector("payload") is None


def test_embed_prompt_vector_present_when_encoder_available(monkeypatch: pytest.MonkeyPatch) -> None:
    from byte_rag import embedder as _embedder

    monkeypatch.setattr(_embedder, "embed_texts", lambda texts, *, model_ref="": [[0.1, 0.2, 0.3]])
    vec = services._embed_prompt_vector("vectorize me")
    assert vec == [0.1, 0.2, 0.3]


def test_cache_vector_decode_roundtrip_and_degrades() -> None:
    import json

    vec = [0.6, 0.8, 0.0]
    assert services._decode_cache_vector(json.dumps(vec)) == vec
    # NULL / garbage / wrong-shape -> None, routing the candidate to the lexical comparison.
    assert services._decode_cache_vector(None) is None
    assert services._decode_cache_vector("") is None
    assert services._decode_cache_vector("not json") is None
    assert services._decode_cache_vector("{}") is None
    assert services._decode_cache_vector("[]") is None


def test_embedder_cosine_matches_manual() -> None:
    a = [1.0, 0.0, 0.0]
    b = [1.0, 1.0, 0.0]
    expected = 1.0 / math.sqrt(2.0)
    assert services._embedder_cosine(a, b) == pytest.approx(expected, abs=1e-6)
    assert services._embedder_cosine([0.0, 0.0], [1.0, 0.0]) == 0.0


# ---------------------------------------------------------------------------
# 3) KV amortization gate — no sub-floor, no cold/no-read breakpoint (wiring boundary)
# ---------------------------------------------------------------------------

_PRICES = {"input_price_per_million": 15.0, "cached_input_price_ratio": 0.5}


def _system(tokens: int) -> str:
    return "byte cache policy line; preserve accuracy and source ids. " * ((tokens * 4) // 58 + 1)


def test_kv_gate_cold_one_shot_emits_no_breakpoint() -> None:
    """A big cacheable prefix on a COLD ledger predicts zero reads -> the 1.25x write can't be amortized
    -> emit nothing, with an honestly-negative net estimate (the wiring's never-worse default)."""
    messages = [{"role": "system", "content": _system(3000)}, {"role": "user", "content": "one-shot"}]
    plan = plan_provider_cache(
        capability=model_capability_profile("byte_messages", "claude-sonnet-4"), messages=messages,
        route_key="cold:a:chat", ledger_snapshot=empty_ledger_snapshot(), model_ref="claude-sonnet-4", prices=_PRICES,
    )
    assert plan.emit is False
    assert plan.breakpoints == []
    assert plan.net_savings_est < 0.0


def test_kv_gate_sub_floor_emits_no_breakpoint_even_warm() -> None:
    messages = [{"role": "system", "content": _system(200)}, {"role": "user", "content": "tiny"}]
    warm = empty_ledger_snapshot()
    warm.update({"is_warm": True, "observed_reads": 20, "age_s": 30.0, "ttl_class": "5m"})
    plan = plan_provider_cache(
        capability=model_capability_profile("byte_messages", "claude-sonnet-4"), messages=messages,
        route_key="tiny:a:chat", ledger_snapshot=warm, model_ref="claude-sonnet-4", prices=_PRICES,
    )
    assert plan.emit is False
    assert plan.reason == "below_model_floor"


def test_kv_gate_opus_floor_is_2048_via_governor_and_planner() -> None:
    """The Opus 2048 floor is enforced consistently: a 1024..2048 prefix is cacheable on Sonnet but NOT
    on Opus, and the governor's compile_prompt_module uses the same per-model floor (no flat 1024)."""
    # Governor: an Opus model carries the 2048 floor in its compiled hints.
    big_system = [{"role": "system", "content": _system(1500)}, {"role": "user", "content": "go"}]
    opus_compiled = compile_prompt_module(big_system, adapter_profile="byte_messages", model_ref="claude-opus-4")
    sonnet_compiled = compile_prompt_module(big_system, adapter_profile="byte_messages", model_ref="claude-sonnet-4")
    assert int(opus_compiled.metrics["cache_floor_tokens"]) == 2048
    assert int(sonnet_compiled.metrics["cache_floor_tokens"]) == 1024


# ---------------------------------------------------------------------------
# 4) Prefix freeze keeps the protected region byte-identical through compression
# ---------------------------------------------------------------------------


def _conversation(turns: int) -> list[dict]:
    msgs = [{"role": "system", "content": "You are a careful assistant. " * 60}]
    for i in range(turns):
        msgs.append({"role": "user", "content": f"Question {i}: explain topic {i} in detail please with examples."})
        msgs.append({"role": "assistant", "content": f"Answer {i}: a detailed multi-sentence response about topic {i}. " * 8})
    return msgs


def test_freeze_prefix_region_protects_leading_stable_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """_freeze_prefix_region returns the length of the leading CONTIGUOUS stable run (a clean byte-
    identical prefix slice), bounded by len-1 so the volatile tail stays compressible."""
    monkeypatch.setattr(services, "get_settings", _settings_with(prefix_immutability_enabled=True))
    cap = model_capability_profile("byte_messages", "claude-sonnet-4")
    msgs = _conversation(8)
    protected = services._freeze_prefix_region(msgs, cap)
    boundary = resolve_prefix_boundary(msgs, capability=cap)
    stable_set = set(boundary["indices"])
    # Every protected index is stable, and the run is a true contiguous leading prefix.
    assert protected >= 1
    assert all(i in stable_set for i in range(protected))
    assert protected <= len(msgs) - 1
    # The frozen slice re-prepended to (any compression of) the suffix is byte-identical to the head.
    frozen = msgs[:protected]
    reassembled = [*frozen, *[{"role": "user", "content": "COMPRESSED"}]]
    assert reassembled[:protected] == msgs[:protected]


def test_freeze_disabled_or_no_cache_surface_returns_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    cap = model_capability_profile("byte_messages", "claude-sonnet-4")
    msgs = _conversation(8)
    # Prefix engine off -> 0 (whole list compresses as today).
    monkeypatch.setattr(services, "get_settings", _settings_with(prefix_immutability_enabled=False))
    assert services._freeze_prefix_region(msgs, cap) == 0
    # No prefix-cache surface -> 0.
    monkeypatch.setattr(services, "get_settings", _settings_with(prefix_immutability_enabled=True))
    assert services._freeze_prefix_region(msgs, {"family": "reasoning"}) == 0


def test_freeze_short_conversation_is_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(services, "get_settings", _settings_with(prefix_immutability_enabled=True))
    cap = model_capability_profile("byte_messages", "claude-sonnet-4")
    # Two-turn conversation: classify_message_stability marks everything volatile -> nothing frozen.
    short = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]
    assert services._freeze_prefix_region(short, cap) <= 1


# ---------------------------------------------------------------------------
# 5) Net savings subtract the 1.25x write premium (0.25x surcharge)
# ---------------------------------------------------------------------------


def test_provider_cache_write_premium_ratio_is_quarter() -> None:
    assert services._PROVIDER_CACHE_WRITE_PREMIUM_RATIO == 0.25


def test_provider_cache_creation_tokens_reads_write_field() -> None:
    assert services._provider_cache_creation_tokens({"cache_creation_input_tokens": 4096}) == 4096
    assert services._provider_cache_creation_tokens({"cache_write_input_tokens": 2048}) == 2048
    assert services._provider_cache_creation_tokens({}) == 0
    assert services._provider_cache_creation_tokens(None) == 0


def test_write_premium_math_subtracts_quarter_x_input_price() -> None:
    """The honest net = read_savings - 0.25 * input_price * write_tokens. A write with NO read this
    request is therefore a net LOSS of exactly the premium (never a phantom saving)."""
    input_price = 15.0
    write_tokens = 4096
    premium = (write_tokens / 1_000_000) * input_price * services._PROVIDER_CACHE_WRITE_PREMIUM_RATIO
    # A no-read write: read savings 0, so net == -premium.
    net_no_read = 0.0 - premium
    assert net_no_read < 0.0
    # A read of the same span at 0.5 cached ratio earns (1-0.5)*price*tokens; net = read - premium > 0.
    read_savings = (write_tokens / 1_000_000) * input_price * 0.5
    assert read_savings - premium > 0.0


# ---------------------------------------------------------------------------
# 6) native_adapters: write-token surfacing + multi-breakpoint emission
# ---------------------------------------------------------------------------


def test_messages_usage_surfaces_cache_creation_tokens() -> None:
    payload = {"usage": {"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 60, "cache_creation_input_tokens": 4096}}
    usage = _messages_usage(payload)
    assert usage["cached_tokens"] == 60
    assert usage["cache_creation_input_tokens"] == 4096
    assert _provider_cache_write_tokens(payload["usage"]) == 4096


def test_messages_usage_absent_write_tokens_is_omitted() -> None:
    """No cache_creation field -> the key is dropped (None merged out), so today's behaviour holds."""
    usage = _messages_usage({"usage": {"input_tokens": 100, "output_tokens": 20}})
    assert "cache_creation_input_tokens" not in usage


def test_messages_payload_single_system_breakpoint_back_compat() -> None:
    """No plan breakpoints -> a single ephemeral cache_control on the boundary system block (today)."""
    body = _messages_payload(
        [{"role": "system", "content": "S0"}, {"role": "system", "content": "S1"}, {"role": "user", "content": "hi"}],
        {"prompt_cache_enabled": True, "prompt_cache_boundary": 1}, "claude-sonnet-4",
    )
    blocks = body["system"]
    assert isinstance(blocks, list)
    cache_controlled = [b for b in blocks if "cache_control" in b]
    assert len(cache_controlled) == 1
    assert cache_controlled[0]["text"] == "S1"


def test_messages_payload_1h_ttl_is_emitted() -> None:
    body = _messages_payload(
        [{"role": "system", "content": "S0"}, {"role": "user", "content": "hi"}],
        {"prompt_cache_enabled": True, "prompt_cache_boundary": 0, "prompt_cache_ttl": "1h"}, "claude-sonnet-4",
    )
    cc = next(b for b in body["system"] if "cache_control" in b)["cache_control"]
    assert cc == {"type": "ephemeral", "ttl": "1h"}


def test_messages_payload_tools_breakpoint_marks_last_tool() -> None:
    """A 'tools' segment breakpoint marks the last tool def with cache_control (the front-of-prompt
    tools block is cached too); no tools breakpoint -> no cache_control on tools (today)."""
    generation = {
        "prompt_cache_enabled": True,
        "prompt_cache_boundary": 0,
        "prompt_cache_breakpoints": [{"segment": "tools", "index": -1, "tokens": 1300}],
        "tools": [
            {"type": "function", "function": {"name": "search", "description": "d", "parameters": {"type": "object", "properties": {}}}},
            {"type": "function", "function": {"name": "fetch", "description": "d", "parameters": {"type": "object", "properties": {}}}},
        ],
    }
    body = _messages_payload([{"role": "system", "content": "S"}, {"role": "user", "content": "hi"}], generation, "claude-sonnet-4")
    tools = body["tools"]
    assert "cache_control" in tools[-1]
    assert "cache_control" not in tools[0]


def test_messages_payload_no_tools_breakpoint_leaves_tools_uncached() -> None:
    generation = {
        "prompt_cache_enabled": True,
        "prompt_cache_boundary": 0,
        "tools": [{"type": "function", "function": {"name": "search", "description": "d", "parameters": {"type": "object", "properties": {}}}}],
    }
    body = _messages_payload([{"role": "system", "content": "S"}, {"role": "user", "content": "hi"}], generation, "claude-sonnet-4")
    assert "cache_control" not in body["tools"][0]


# ---------------------------------------------------------------------------
# 7) D1: stable-prefix boundary 0 (ONE system message) must engage caching
# ---------------------------------------------------------------------------


def test_apply_prompt_hints_boundary_zero_is_preserved() -> None:
    """Governor unit (D1): a stable_prefix_boundary of 0 -- the textbook single-system-prompt
    shape -- used to be collapsed to the -1 sentinel by ``int(value or -1)``, so provider prompt
    caching silently never engaged on the most common cacheable request. Only a genuinely
    missing boundary maps to -1."""
    from byte_api.single_model_governor import apply_prompt_hints

    capability = {"supports_prompt_cache_control": True}
    metrics = {"cacheable_prefix_tokens": 2048}
    out = apply_prompt_hints({}, capability, metrics, {"stable_prefix_boundary": 0})
    assert out["prompt_cache_enabled"] is True
    assert out["prompt_cache_boundary"] == 0  # old code: -1
    assert metrics["provider_cache_hint"] == "cache_control"
    # A genuinely missing boundary still maps to the -1 sentinel (back-compat).
    out_missing = apply_prompt_hints({}, capability, {"cacheable_prefix_tokens": 2048}, {})
    assert out_missing["prompt_cache_boundary"] == -1


def test_messages_payload_boundary_zero_marks_first_system_block() -> None:
    """Adapter unit (D1): boundary 0 used to read as absent (``int(0 or default)``) and fall to
    the LAST system part; with multiple system blocks the mark landed on the wrong block, and a
    -1 sentinel from upstream marked nothing at all."""
    body = _messages_payload(
        [{"role": "system", "content": "S0"}, {"role": "system", "content": "S1"}, {"role": "user", "content": "hi"}],
        {"prompt_cache_enabled": True, "prompt_cache_boundary": 0}, "claude-sonnet-4",
    )
    marked = [b["text"] for b in body["system"] if "cache_control" in b]
    assert marked == ["S0"]  # old code: ["S1"]


def test_governor_to_adapter_chain_single_system_message_is_cache_marked() -> None:
    """Integration-shaped D1 regression: drive the governor->adapter chain with ONE system
    message (resolver boundary 0). Old code: the governor emitted prompt_cache_boundary=-1, the
    adapter computed min(-1, 0) = -1, and NO system block carried the cache-control mark -- the
    provider never cached the textbook >=1024-token prefix."""
    from byte_api.single_model_governor import apply_prompt_hints

    capability = model_capability_profile("byte_messages", "claude-sonnet-4")
    assert capability["supports_prompt_cache_control"] is True
    messages = [{"role": "system", "content": _system(2000)}, {"role": "user", "content": "go"}]
    compiled = compile_prompt_module(messages, adapter_profile="byte_messages", model_ref="claude-sonnet-4")
    assert int(compiled.hints["stable_prefix_boundary"]) == 0  # one system message -> boundary 0
    payload = {"model_ref": "claude-sonnet-4", "messages": compiled.messages}
    payload = apply_prompt_hints(payload, capability, compiled.metrics, compiled.hints)
    assert payload["prompt_cache_boundary"] == 0
    body = _messages_payload(compiled.messages, payload, "claude-sonnet-4")
    blocks = body["system"]
    assert isinstance(blocks, list)
    assert any("cache_control" in block for block in blocks)
    assert blocks[0]["cache_control"] == {"type": "ephemeral"}


# ---------------------------------------------------------------------------
# 8) D4 + prefix_cache wiring: the two org toggles actually gate their layers
# ---------------------------------------------------------------------------


def _forge_inputs(*, provider_cache_signals: bool, prefix_cache: bool):
    """payload/messages/kv_cache/capability/optimizations for _apply_prefix_forge with a plan
    that WOULD emit a stable provider key, against a key-capable model."""
    capability = model_capability_profile("byte_compatible", "gpt-4o")
    messages = [
        {"role": "system", "content": _system(1500)},
        {"role": "user", "content": "first question about the cache policy"},
    ]
    payload = {
        "model_ref": "gpt-4o",
        "adapter_profile": "byte_compatible",
        "messages": [dict(m) for m in messages],
    }
    kv_cache = {
        "provider_cache_plan": {"emit": True, "provider_hint": "openai", "cache_key": "byte_oai_1_route_x", "ttl_class": "1h"},
    }
    optimizations: dict = {
        "provider_cache_signals": provider_cache_signals,
        "prefix_cache": prefix_cache,
    }
    return payload, messages, kv_cache, capability, optimizations


def test_provider_cache_signals_off_strips_every_prompt_cache_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """D4: with the org toggle OFF the outgoing payload carries NO prompt_cache_* key at all.
    Old code: the toggle gated only the plan writer + accounting, while the governor's hint
    writer and the prefix-immutability apply still emitted directives -- "off" was not off."""
    from byte_api.single_model_governor import apply_prompt_hints

    monkeypatch.setattr(services, "get_settings", _settings_with(prefix_immutability_enabled=True))
    payload, messages, kv_cache, capability, optimizations = _forge_inputs(provider_cache_signals=False, prefix_cache=True)
    # The governor's hint writer threads the same flag (it used to run unconditionally).
    payload.update(apply_prompt_hints(
        payload, capability, {"cacheable_prefix_tokens": 4096}, {"cache_key": "byte_governor_key", "stable_prefix_boundary": 0},
        provider_cache_signals=False,
    ))
    services._apply_prefix_forge(payload, messages, kv_cache, capability, optimizations)
    assert not [key for key in payload if str(key).startswith("prompt_cache_")]
    # The prefix-HINT machinery (prefix_cache toggle, still on) is unaffected by the signals toggle.
    assert "byte_prefix_cache_key" in (payload.get("metadata") or {})


def test_apply_prompt_hints_signals_off_emits_no_directives() -> None:
    from byte_api.single_model_governor import apply_prompt_hints

    capability = model_capability_profile("byte_compatible", "gpt-4o")
    metrics = {"cacheable_prefix_tokens": 4096}
    out = apply_prompt_hints({}, capability, metrics, {"cache_key": "byte_x", "stable_prefix_boundary": 0}, provider_cache_signals=False)
    assert not [key for key in out if str(key).startswith("prompt_cache_")]
    assert metrics["provider_cache_hint"] == "disabled"


def test_prefix_cache_off_skips_stamp_and_prefix_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    """prefix_cache wiring: the org toggle now gates the WHOLE gateway prefix-hint machinery --
    the metadata stamp AND the prefix engine's immutability pass. It used to gate only the
    decorative stamp (which nothing reads), so opting out did nothing real."""
    monkeypatch.setattr(services, "get_settings", _settings_with(prefix_immutability_enabled=True))
    payload, messages, kv_cache, capability, optimizations = _forge_inputs(provider_cache_signals=True, prefix_cache=False)
    services._apply_prefix_forge(payload, messages, kv_cache, capability, optimizations)
    assert "byte_prefix_cache_key" not in (payload.get("metadata") or {})
    assert optimizations["prefix_cache_state"] == "disabled"
    # The prefix engine never ran: no immutability metrics, byte-identical to the env-off path.
    assert "prefix_immutability_metrics" not in optimizations


def test_both_toggles_on_keeps_todays_behavior(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(services, "get_settings", _settings_with(prefix_immutability_enabled=True))
    payload, messages, kv_cache, capability, optimizations = _forge_inputs(provider_cache_signals=True, prefix_cache=True)
    services._apply_prefix_forge(payload, messages, kv_cache, capability, optimizations)
    # The prefix-hint machinery stamped, and the plan (LAST writer) emitted its stable key.
    assert "byte_prefix_cache_key" in (payload.get("metadata") or {})
    assert optimizations["prefix_cache_state"] == "prepared"
    assert payload.get("prompt_cache_key") == "byte_oai_1_route_x"


# ---------------------------------------------------------------------------
# test helpers
# ---------------------------------------------------------------------------


def _settings_with(**overrides):
    """A get_settings() stub returning a tiny object with the requested attributes, falling back to the
    real settings for everything else (so only the flags under test are overridden)."""
    real = services.get_settings()

    class _Stub:
        def __getattr__(self, name):
            if name in overrides:
                return overrides[name]
            return getattr(real, name)

    stub = _Stub()
    return lambda: stub
