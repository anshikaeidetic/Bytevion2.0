from __future__ import annotations

from byte_prefix_engine.engine import (
    apply_prefix_to_payload,
    classify_message_stability,
    compute_prefix_immutability,
    prefix_immutability_metrics,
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
