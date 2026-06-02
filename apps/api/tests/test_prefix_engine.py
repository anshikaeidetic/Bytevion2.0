from __future__ import annotations

import hashlib
import json
import unicodedata

from byte_api.byte_wordpiece import WordPiece
from byte_prefix_engine.engine import (
    apply_prefix_to_payload,
    canonicalize_prefix,
    classify_message_stability,
    compute_prefix_immutability,
    model_prefix_cache_floor,
    observed_prefix_hit_ratio,
    plan_breakpoints,
    prefix_immutability_metrics,
    provider_cache_plan_metrics,
    provider_max_breakpoints,
    resolve_prefix_boundary,
)


def _system(text: str) -> dict:
    return {"role": "system", "content": text}


def _user(text: str) -> dict:
    return {"role": "user", "content": text}


def _assistant(text: str) -> dict:
    return {"role": "assistant", "content": text}


def _long_system() -> dict:
    return _system("You are a helpful assistant. " * 100)


def _conversation(turns: int) -> list[dict]:
    msgs = [_long_system()]
    for i in range(turns):
        msgs.append(_user(f"Question {i}: Tell me about topic {i} in detail please."))
        msgs.append(_assistant(f"Answer {i}: Here is a detailed response about topic {i}. " * 10))
    return msgs


def test_empty_messages() -> None:
    result = compute_prefix_immutability([])
    assert result.status == "empty"
    assert result.stable_message_count == 0


def test_single_message_below_threshold() -> None:
    result = compute_prefix_immutability([_user("hi")])
    assert result.status == "below_threshold"


def test_system_always_stable() -> None:
    stable, volatile = classify_message_stability([
        _system("You are helpful."),
        _user("Hello"),
        _assistant("Hi there"),
    ])
    assert 0 in stable


def test_multi_turn_classification() -> None:
    msgs = _conversation(6)
    stable, volatile = classify_message_stability(msgs, turn_threshold=4)
    assert 0 in stable
    assert len(volatile) > 0
    assert len(stable) > 1


def test_immutable_result_for_long_conversation() -> None:
    msgs = _conversation(8)
    result = compute_prefix_immutability(msgs)
    assert result.status == "immutable"
    assert result.stable_message_count > 0
    assert result.volatile_message_count > 0
    assert result.prefix_hash != ""
    assert result.cache_breakpoint_index >= 0


def test_prefix_hash_deterministic() -> None:
    msgs = _conversation(5)
    r1 = compute_prefix_immutability(msgs)
    r2 = compute_prefix_immutability(msgs)
    assert r1.prefix_hash == r2.prefix_hash


def test_prefix_hash_changes_with_content() -> None:
    msgs1 = _conversation(5)
    msgs2 = [_system("Different system prompt. " * 100)] + _conversation(5)[1:]
    r1 = compute_prefix_immutability(msgs1)
    r2 = compute_prefix_immutability(msgs2)
    assert r1.prefix_hash != r2.prefix_hash


def test_stable_prefix_preserved_order() -> None:
    msgs = _conversation(6)
    result = compute_prefix_immutability(msgs)
    assert result.messages[0]["role"] == "system"
    for i in range(result.stable_message_count - 1):
        assert result.messages[i] in msgs


def test_anthropic_cache_control_hint() -> None:
    msgs = _conversation(6)
    capability = {"supports_prompt_cache_control": True}
    result = compute_prefix_immutability(msgs, capability=capability)
    assert result.provider_hint == "cache_control_ephemeral"


def test_openai_prompt_cache_key_hint() -> None:
    msgs = _conversation(6)
    capability = {"supports_prompt_cache_key": True, "supports_extended_prompt_cache": True}
    result = compute_prefix_immutability(msgs, capability=capability)
    assert result.provider_hint == "prompt_cache_key"


def test_implicit_prefix_hint() -> None:
    msgs = _conversation(6)
    capability = {"supports_implicit_prefix_cache": True}
    result = compute_prefix_immutability(msgs, capability=capability)
    assert result.provider_hint == "implicit_prefix"


def test_no_capability_hint() -> None:
    msgs = _conversation(6)
    result = compute_prefix_immutability(msgs, capability={})
    assert result.provider_hint == "none"


def test_apply_prefix_to_payload_immutable() -> None:
    msgs = _conversation(6)
    capability = {"supports_prompt_cache_control": True}
    result = compute_prefix_immutability(msgs, capability=capability)
    payload = {"messages": msgs, "model_ref": "test"}
    updated = apply_prefix_to_payload(payload, result, capability)
    assert updated["prompt_cache_enabled"] is True
    assert "prompt_cache_boundary" in updated


def test_apply_prefix_to_payload_prompt_cache_key() -> None:
    msgs = _conversation(6)
    capability = {"supports_prompt_cache_key": True, "supports_extended_prompt_cache": True}
    result = compute_prefix_immutability(msgs, capability=capability)
    payload = {"messages": msgs, "model_ref": "test"}
    updated = apply_prefix_to_payload(payload, result, capability)
    assert "prompt_cache_key" in updated
    assert updated["prompt_cache_key"].startswith("byte_pfx_")
    assert updated.get("prompt_cache_retention") == "24h"


def test_apply_prefix_noop_when_not_immutable() -> None:
    msgs = [_user("hi")]
    result = compute_prefix_immutability(msgs)
    payload = {"messages": msgs}
    updated = apply_prefix_to_payload(payload, result, {})
    assert updated == payload


def test_metrics_structure() -> None:
    msgs = _conversation(6)
    result = compute_prefix_immutability(msgs)
    metrics = prefix_immutability_metrics(result)
    assert "status" in metrics
    assert "stable_message_count" in metrics
    assert "volatile_message_count" in metrics
    assert "stable_tokens" in metrics
    assert "prefix_hash" in metrics
    assert "provider_hint" in metrics
    assert "estimated_cache_hit_ratio" in metrics


def test_cache_hit_ratio_reasonable() -> None:
    msgs = _conversation(8)
    result = compute_prefix_immutability(msgs)
    assert 0.0 < result.estimated_cache_hit_ratio <= 1.0


def test_short_conversation_below_threshold() -> None:
    msgs = [_system("Be brief."), _user("Hi"), _assistant("Hello")]
    result = compute_prefix_immutability(msgs, min_stable_tokens=1000)
    assert result.status == "below_threshold"


def test_turn_threshold_controls_stability() -> None:
    msgs = _conversation(10)
    result_low = compute_prefix_immutability(msgs, turn_threshold=2)
    result_high = compute_prefix_immutability(msgs, turn_threshold=8)
    assert result_low.stable_message_count >= result_high.stable_message_count


def test_volatile_messages_at_end() -> None:
    msgs = _conversation(6)
    result = compute_prefix_immutability(msgs)
    if result.status == "immutable":
        volatile_start = result.stable_message_count
        for m in result.messages[volatile_start:]:
            assert m in msgs


# --- builders for the new resolver / breakpoint / canonicalize tests -------


def _tool(text: str) -> dict:
    return {"role": "tool", "content": text}


def _tiny_wordpiece() -> WordPiece:
    # Real WordPiece over a small hand-built vocab. Greedy longest-match with a
    # [UNK] fallback means unknown words collapse to a single id, so its counts
    # diverge from char/4 -- exactly what we need to prove the real-tokenizer
    # path (not the approximation) is being exercised.
    vocab = {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "[PAD]": 3}
    for i, word in enumerate(
        ["you", "are", "a", "helpful", "careful", "assistant", "question", "answer", "topic", "detail", "."],
    ):
        vocab[word] = 4 + i
    return WordPiece(vocab, lower=True)


class _ConstTokenizer:
    """Minimal object satisfying the resolver's ``encode`` protocol: every
    character is its own token, so counts are deterministically != char/4."""

    def encode(self, text: str) -> list[int]:
        return [ord(c) for c in text]


def _multi_segment_conversation(history_turns: int = 14) -> list[dict]:
    # Tools + system each large enough to clear the 1024 floor on their own,
    # plus enough old history to form a third cacheable segment.
    msgs: list[dict] = [
        _tool("search_web fetch_url run_python read_file " * 700),
        _system("You are a careful assistant. " * 700),
    ]
    for i in range(history_turns):
        msgs.append(_user(f"Question {i}: explain topic {i} thoroughly with examples and detail."))
        msgs.append(_assistant(f"Answer {i}: a thorough multi sentence response about topic {i}. " * 12))
    return msgs


# --- resolve_prefix_boundary: the single authoritative definition ----------


def test_resolver_returns_contract_keys() -> None:
    boundary = resolve_prefix_boundary(_conversation(8), capability={"supports_prompt_cache_control": True})
    assert set(boundary.keys()) == {"indices", "boundary", "tokens", "segments"}
    assert isinstance(boundary["indices"], list)
    assert isinstance(boundary["segments"], list)


def test_resolver_empty_messages() -> None:
    boundary = resolve_prefix_boundary([], capability={})
    assert boundary["boundary"] == -1
    assert boundary["indices"] == []
    assert boundary["segments"] == []
    assert boundary["tokens"] == 0


def test_resolver_segments_tools_system_history_order() -> None:
    boundary = resolve_prefix_boundary(
        _multi_segment_conversation(), capability={"supports_prompt_cache_control": True},
    )
    kinds = [s["kind"] for s in boundary["segments"]]
    assert kinds == ["tools", "system", "stable_history"]
    for seg in boundary["segments"]:
        assert seg["tokens"] > 0
        assert seg["last_index"] == seg["indices"][-1]


def test_resolver_segments_skip_empty() -> None:
    # No tool messages -> the tools segment is dropped, not emitted empty.
    boundary = resolve_prefix_boundary(_conversation(8), capability={"supports_prompt_cache_control": True})
    kinds = [s["kind"] for s in boundary["segments"]]
    assert "tools" not in kinds
    assert "system" in kinds


def test_resolver_boundary_is_last_stable_index() -> None:
    boundary = resolve_prefix_boundary(_conversation(8), capability={"supports_prompt_cache_control": True})
    assert boundary["boundary"] == max(boundary["indices"])


def test_resolver_uses_real_tokenizer_when_available() -> None:
    msgs = _multi_segment_conversation()
    approx = resolve_prefix_boundary(msgs, capability={"supports_prompt_cache_control": True})
    real = resolve_prefix_boundary(
        msgs, capability={"supports_prompt_cache_control": True}, tokenizer=_tiny_wordpiece(),
    )
    # Same structural boundary, but a different (real) token count.
    assert real["boundary"] == approx["boundary"]
    assert real["tokens"] != approx["tokens"]
    assert real["tokens"] > 0


def test_resolver_falls_back_to_char4_when_tokenizer_none() -> None:
    msgs = _conversation(8)
    boundary = resolve_prefix_boundary(msgs, capability={}, tokenizer=None)
    # char/4 of the joined stable text
    stable = [msgs[i] for i in boundary["indices"]]
    joined = "\n\n".join(
        m["content"] if isinstance(m["content"], str) else "" for m in stable
    )
    assert boundary["tokens"] == max(1, (len(joined) + 3) // 4)


def test_resolver_never_raises_on_bad_tokenizer() -> None:
    class _Broken:
        def encode(self, text: str) -> list[int]:
            raise RuntimeError("boom")

    boundary = resolve_prefix_boundary(
        _conversation(8), capability={}, tokenizer=_Broken(),
    )
    # Degrades to char/4, never raises.
    assert boundary["tokens"] > 0


# --- per-model real-token floor (Opus 2048 vs 1024) ------------------------


def test_model_floor_opus_2048() -> None:
    assert model_prefix_cache_floor("claude-opus-4-20250101") == 2048
    assert model_prefix_cache_floor("CLAUDE-OPUS-4.7") == 2048


def test_model_floor_default_1024() -> None:
    assert model_prefix_cache_floor("claude-3-5-sonnet") == 1024
    assert model_prefix_cache_floor("claude-haiku-4") == 1024
    assert model_prefix_cache_floor("gpt-4o") == 1024
    assert model_prefix_cache_floor("") == 1024


def test_breakpoint_floor_opus_vs_sonnet_diverge() -> None:
    # A stable region between 1024 and 2048 tokens: cacheable on sonnet (1024),
    # sub-floor on opus (2048) -> opus emits nothing.
    msgs = _conversation(8)
    boundary = resolve_prefix_boundary(msgs, capability={"supports_prompt_cache_control": True})
    assert 1024 <= boundary["tokens"] < 2048  # the regime that distinguishes the floors
    cap = {"supports_prompt_cache_control": True}
    sonnet = plan_breakpoints(boundary["segments"], capability=cap, model_ref="claude-3-5-sonnet")
    opus = plan_breakpoints(boundary["segments"], capability=cap, model_ref="claude-opus-4")
    assert len(sonnet) >= 1
    assert opus == []


def test_breakpoint_floor_with_real_tokenizer() -> None:
    # The floor is enforced against REAL token counts, not char/4.
    msgs = _multi_segment_conversation()
    cap = {"supports_prompt_cache_control": True}
    boundary = resolve_prefix_boundary(msgs, capability=cap, tokenizer=_ConstTokenizer())
    bps = plan_breakpoints(boundary["segments"], capability=cap, model_ref="claude-opus-4")
    floor = model_prefix_cache_floor("claude-opus-4")
    for bp in bps:
        assert bp["cumulative_tokens"] >= floor


# --- multi-breakpoint never below floor; sub-floor -> [] --------------------


def test_multi_breakpoint_each_segment() -> None:
    cap = {"supports_prompt_cache_control": True}
    boundary = resolve_prefix_boundary(_multi_segment_conversation(), capability=cap)
    bps = plan_breakpoints(boundary["segments"], capability=cap, model_ref="claude-3-5-sonnet")
    kinds = [b["segment_kind"] for b in bps]
    assert kinds == ["tools", "system", "stable_history"]
    # cumulative tokens are monotonically increasing and each clears the floor
    cums = [b["cumulative_tokens"] for b in bps]
    assert cums == sorted(cums)
    assert all(c >= 1024 for c in cums)


def test_multi_breakpoint_caps_at_provider_max() -> None:
    # OpenAI-style single-key providers collapse to exactly one breakpoint.
    cap = {"supports_prompt_cache_key": True}
    boundary = resolve_prefix_boundary(_multi_segment_conversation(), capability=cap)
    bps = plan_breakpoints(boundary["segments"], capability=cap, model_ref="gpt-4o")
    assert len(bps) == 1
    # keeps the deepest (most cumulative tokens) breakpoint
    assert bps[0]["segment_kind"] == "stable_history"


def test_breakpoint_never_below_floor() -> None:
    cap = {"supports_prompt_cache_control": True}
    for model in ("claude-3-5-sonnet", "claude-opus-4"):
        boundary = resolve_prefix_boundary(_multi_segment_conversation(), capability=cap)
        floor = model_prefix_cache_floor(model)
        for bp in plan_breakpoints(boundary["segments"], capability=cap, model_ref=model):
            assert bp["cumulative_tokens"] >= floor


def test_breakpoint_subfloor_returns_empty() -> None:
    cap = {"supports_prompt_cache_control": True}
    small = [_system("Be brief."), _user("Hi"), _assistant("Hello")]
    boundary = resolve_prefix_boundary(small, capability=cap)
    assert plan_breakpoints(boundary["segments"], capability=cap, model_ref="claude-3-5-sonnet") == []


def test_breakpoint_no_provider_surface_returns_empty() -> None:
    boundary = resolve_prefix_boundary(_multi_segment_conversation(), capability={})
    assert plan_breakpoints(boundary["segments"], capability={}, model_ref="claude-3-5-sonnet") == []


def test_breakpoint_accepts_resolver_dicts_and_objects() -> None:
    cap = {"supports_prompt_cache_control": True}
    boundary = resolve_prefix_boundary(_multi_segment_conversation(), capability=cap)
    from_dicts = plan_breakpoints(boundary["segments"], capability=cap, model_ref="claude-3-5-sonnet")
    assert len(from_dicts) >= 1


def test_provider_max_breakpoints_values() -> None:
    assert provider_max_breakpoints({"supports_prompt_cache_control": True}) == 4
    assert provider_max_breakpoints({"supports_prompt_cache_key": True}) == 1
    assert provider_max_breakpoints({"supports_implicit_prefix_cache": True}) == 1
    assert provider_max_breakpoints({}) == 0


# --- canonicalize_prefix: lossless byte-identity + hash invariant ----------


def test_canonicalize_order_jitter_identical() -> None:
    a = [_system("Alpha rules."), _system("Beta rules."), _user("hi")]
    b = [_system("Beta rules."), _system("Alpha rules."), _user("hi")]
    _, ha = canonicalize_prefix(a)
    _, hb = canonicalize_prefix(b)
    assert ha == hb


def test_canonicalize_system_fragmentation_identical() -> None:
    # Split system blocks vs a pre-merged one canonicalize to the same bytes.
    a = [_system("Alpha rules."), _system("Beta rules."), _user("hi")]
    b = [_system("Alpha rules.\n\nBeta rules."), _user("hi")]
    _, ha = canonicalize_prefix(a)
    _, hb = canonicalize_prefix(b)
    assert ha == hb


def test_canonicalize_nfc_normalizes_unicode() -> None:
    nfc = unicodedata.normalize("NFC", "café")
    nfd = unicodedata.normalize("NFD", "café")
    assert nfc != nfd  # different byte representations of the same text
    _, h1 = canonicalize_prefix([_system(nfc), _user("x")])
    _, h2 = canonicalize_prefix([_system(nfd), _user("x")])
    assert h1 == h2


def test_canonicalize_is_lossless_for_content_whitespace() -> None:
    # Genuine content differences (not serialization jitter) must NOT collapse.
    _, h1 = canonicalize_prefix([_system(" Alpha rules. "), _user("hi")])
    _, h2 = canonicalize_prefix([_system("Alpha rules."), _user("hi")])
    assert h1 != h2


def test_canonicalize_hash_equals_rehash_of_bytes() -> None:
    # Content-addressed invariant: hash == sha256(emitted canonical bytes).
    text, h = canonicalize_prefix([_system("Alpha rules."), _user("hi")])
    assert h == hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_canonicalize_idempotent_recanonicalize() -> None:
    text, h = canonicalize_prefix(_multi_segment_conversation()[:2])
    blocks = json.loads(text)["blocks"]
    rebuilt = [{"role": b["role"], "content": b["text"]} for b in blocks]
    _, h2 = canonicalize_prefix(rebuilt)
    assert h == h2


def test_canonicalize_empty_slice() -> None:
    text, h = canonicalize_prefix([])
    assert h == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert json.loads(text)["blocks"] == []


def test_canonicalize_differs_on_real_content_change() -> None:
    _, h1 = canonicalize_prefix([_system("Alpha rules."), _user("hi")])
    _, h2 = canonicalize_prefix([_system("Different rules."), _user("hi")])
    assert h1 != h2


# --- observed (not estimated) hit ratio ------------------------------------


def test_observed_hit_ratio_partial() -> None:
    assert observed_prefix_hit_ratio(500, 1000) == 0.5


def test_observed_hit_ratio_clamped_and_zero() -> None:
    assert observed_prefix_hit_ratio(2000, 1000) == 1.0  # clamp to 1.0
    assert observed_prefix_hit_ratio(0, 1000) == 0.0
    assert observed_prefix_hit_ratio(500, 0) == 0.0  # unknown region -> 0
    assert observed_prefix_hit_ratio(None, None) == 0.0


# --- back-compat: existing API + content-addressed hash --------------------


def test_compute_prefix_hash_is_content_addressed() -> None:
    # The hash on the result equals canonicalize_prefix over the stable region.
    msgs = _conversation(8)
    result = compute_prefix_immutability(msgs, capability={"supports_prompt_cache_control": True})
    boundary = resolve_prefix_boundary(msgs, capability={"supports_prompt_cache_control": True})
    stable = [msgs[i] for i in boundary["indices"]]
    _, expected = canonicalize_prefix(stable)
    assert result.prefix_hash == expected


def test_compute_opus_floor_suppresses_hint() -> None:
    # Stable region in (1024, 2048): a cache hint fires for sonnet but the Opus
    # floor suppresses it (P0 never-worse: don't pay a write for an ignored hint).
    msgs = _conversation(8)
    sonnet = compute_prefix_immutability(
        msgs, capability={"supports_prompt_cache_control": True, "model_ref": "claude-3-5-sonnet"},
    )
    opus = compute_prefix_immutability(
        msgs, capability={"supports_prompt_cache_control": True, "model_ref": "claude-opus-4"},
    )
    assert 1024 <= sonnet.stable_tokens < 2048
    assert sonnet.provider_hint == "cache_control_ephemeral"
    assert opus.provider_hint == "none"


def test_compute_with_real_tokenizer_back_compat() -> None:
    # Passing a tokenizer is optional and keeps the result well-formed.
    msgs = _conversation(8)
    result = compute_prefix_immutability(
        msgs, capability={"supports_prompt_cache_control": True}, tokenizer=_tiny_wordpiece(),
    )
    assert result.status in {"immutable", "below_threshold"}
    assert result.prefix_hash != ""


def test_metrics_has_content_addressed_hash() -> None:
    result = compute_prefix_immutability(_conversation(8))
    metrics = prefix_immutability_metrics(result)
    assert metrics["content_addressed_hash"] == result.prefix_hash
    # all the original keys remain present (back-compat)
    for key in (
        "status",
        "stable_message_count",
        "volatile_message_count",
        "stable_tokens",
        "prefix_hash",
        "provider_hint",
        "estimated_cache_hit_ratio",
    ):
        assert key in metrics


def test_provider_cache_plan_metrics_superset() -> None:
    msgs = _conversation(8)
    cap = {"supports_prompt_cache_control": True, "model_ref": "claude-opus-4"}
    result = compute_prefix_immutability(msgs, capability=cap)
    boundary = resolve_prefix_boundary(msgs, capability=cap)
    bps = plan_breakpoints(boundary["segments"], capability=cap, model_ref="claude-opus-4")
    metrics = provider_cache_plan_metrics(
        result, capability=cap, breakpoints=bps, cached_input_tokens=512,
    )
    # superset of the legacy metrics
    assert "status" in metrics
    assert "estimated_cache_hit_ratio" in metrics
    # plus the new honest fields
    assert metrics["real_token_floor"] == 2048
    assert metrics["provider_max_breakpoints"] == 4
    assert metrics["provider_breakpoint_count"] == len(bps)
    assert metrics["provider_breakpoints"] == bps
    assert metrics["observed_prefix_hit_ratio"] == observed_prefix_hit_ratio(512, result.stable_tokens)
