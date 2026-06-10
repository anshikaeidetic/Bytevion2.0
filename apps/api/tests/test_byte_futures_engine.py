"""byte_futures engine purity tests: transitions, speculation shapes, short-circuit admission."""

from __future__ import annotations

import json

from byte_futures import (
    FuturesPolicy,
    continuation_prompt,
    loop_short_circuit_admitted,
    loop_trace_entry,
    speculative_messages,
    synthetic_tool_turns,
    transition_prediction,
)
from byte_futures.engine import serialize_loop_trace


def test_transition_prediction_picks_dominant_continuation() -> None:
    prediction = transition_prediction([("hash_a", 6), ("hash_b", 2)], min_count=3, min_share=0.5)
    assert prediction is not None
    to_hash, share = prediction
    assert to_hash == "hash_a" and share == 0.75


def test_transition_prediction_respects_floors() -> None:
    assert transition_prediction([("a", 2)], min_count=3, min_share=0.5) is None
    assert transition_prediction([("a", 3), ("b", 3), ("c", 3)], min_count=3, min_share=0.5) is None
    assert transition_prediction([], min_count=1, min_share=0.0) is None
    tie = transition_prediction([("b", 3), ("a", 3)], min_count=3, min_share=0.0)
    assert tie is not None and tie[0] == "b", "deterministic tie-break"


def test_continuation_prompt_by_intent() -> None:
    assert continuation_prompt("code_example") == "Show the complete code."
    assert continuation_prompt("unknown_intent") == "Continue."
    assert continuation_prompt("") == "Continue."


def test_speculative_messages_extends_transcript() -> None:
    base = [{"role": "user", "content": "Summarize the ledger."}]
    out = speculative_messages(base, "The ledger records signed savings.", "Explain that in more detail.")
    assert len(out) == 3
    assert out[1] == {"role": "assistant", "content": "The ledger records signed savings."}
    assert out[2]["role"] == "user"
    assert base == [{"role": "user", "content": "Summarize the ledger."}], "input untouched"


def test_loop_short_circuit_requires_opt_in_and_active_mode() -> None:
    active = FuturesPolicy(loop_short_circuit_mode="active")
    assert loop_short_circuit_admitted({"byte_loop": "gateway"}, active)
    assert not loop_short_circuit_admitted({"byte_loop": "harness"}, active)
    assert not loop_short_circuit_admitted({}, active)
    assert not loop_short_circuit_admitted(None, active)
    shadow = FuturesPolicy(loop_short_circuit_mode="shadow")
    assert not loop_short_circuit_admitted({"byte_loop": "gateway"}, shadow)
    disabled = FuturesPolicy(loop_short_circuit_mode="active", loop_short_circuit_org_enabled=False)
    assert not loop_short_circuit_admitted({"byte_loop": "gateway"}, disabled)


def test_synthetic_tool_turns_shape() -> None:
    calls = [{"id": "c1", "function": {"name": "read_file", "arguments": '{"path": "a.py"}'}}]
    turns = synthetic_tool_turns("", calls, {"c1": "file body"})
    assert turns[0]["role"] == "assistant" and turns[0]["tool_calls"][0]["id"] == "c1"
    assert turns[1] == {"role": "tool", "tool_call_id": "c1", "content": "file body"}


def test_loop_trace_entry_is_auditable_and_serializable() -> None:
    calls = [{"id": "c1", "function": {"name": "read_file", "arguments": '{"path": "a.py"}'}}]
    entry = loop_trace_entry(hop=1, tool_calls=calls, sources={"c1": "tool_result_cache"}, tokens_in=120, tokens_out=30)
    assert entry["hop"] == 1
    assert entry["satisfied_calls"][0]["name"] == "read_file"
    assert entry["satisfied_calls"][0]["source"] == "tool_result_cache"
    parsed = json.loads(serialize_loop_trace([entry]))
    assert parsed[0]["tokens_in"] == 120


def test_policy_gating() -> None:
    assert FuturesPolicy(mode="active").active
    assert FuturesPolicy(mode="shadow").engaged
    assert not FuturesPolicy(mode="off").engaged
    assert FuturesPolicy(loop_short_circuit_mode="active").loop_active
    assert not FuturesPolicy(loop_short_circuit_mode="shadow").loop_active
