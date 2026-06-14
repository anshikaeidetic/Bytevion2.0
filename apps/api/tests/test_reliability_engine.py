"""byte_reliability engine purity tests: failure prediction, attention-sink fit planning, prevented-cost telemetry."""

from __future__ import annotations

from byte_reliability import (
    SALIENCE_RE,
    fit_plan,
    predict_failure,
    prevented_cost_tokens,
)


def _count(text: str) -> int:
    return len(text.split())


def _msg(role: str, content: str, **extra: object) -> dict:
    return {"role": role, "content": content, **extra}


def _well_paired() -> list[dict]:
    return [
        _msg("user", "fix the bug"),
        _msg("assistant", "", tool_calls=[{"id": "c1", "function": {"name": "read_file", "arguments": "{}"}}]),
        _msg("tool", "file body", tool_call_id="c1"),
    ]


def test_overflow_detected_first() -> None:
    risk = predict_failure(request_tokens=900, output_reservation=200, model_window=1000, messages=[])
    assert risk.kind == "context_overflow"
    assert risk.headroom_tokens == -100
    assert "exceeds window" in risk.detail


def test_no_overflow_within_window() -> None:
    risk = predict_failure(request_tokens=400, output_reservation=200, model_window=1000, messages=[])
    assert risk.kind == "none"
    assert risk.headroom_tokens == 400


def test_unknown_window_is_always_none() -> None:
    assert predict_failure(request_tokens=10_000, output_reservation=5_000, model_window=0, messages=[]).kind == "none"
    assert predict_failure(request_tokens=10_000, output_reservation=5_000, model_window=-5, messages=[]).kind == "none"


def test_orphan_tool_message_is_broken() -> None:
    orphan = [_msg("user", "hi"), _msg("tool", "stray result", tool_call_id="z9")]
    risk = predict_failure(request_tokens=10, output_reservation=10, model_window=1000, messages=orphan)
    assert risk.kind == "tool_pairing_broken"
    assert "without a preceding" in risk.detail


def test_well_paired_tool_is_not_broken() -> None:
    risk = predict_failure(request_tokens=10, output_reservation=10, model_window=1000, messages=_well_paired())
    assert risk.kind == "none"


def test_overflow_takes_precedence_over_orphan() -> None:
    orphan = [_msg("tool", "stray", tool_call_id="z")]
    risk = predict_failure(request_tokens=900, output_reservation=200, model_window=1000, messages=orphan)
    assert risk.kind == "context_overflow"


def test_output_truncation_risk_on_tight_window() -> None:
    risk = predict_failure(request_tokens=850, output_reservation=100, model_window=1000, messages=[])
    assert risk.kind == "output_truncation_risk"
    assert risk.headroom_tokens == 50
    roomy = predict_failure(request_tokens=400, output_reservation=200, model_window=1000, messages=[])
    assert roomy.kind == "none"
    assert roomy.headroom_tokens == 400


def test_fit_passthrough_when_already_under_target() -> None:
    messages = [_msg("user", "one two three"), _msg("assistant", "four five")]
    plan = fit_plan(messages, target_tokens=100, count_tokens=_count)
    assert plan.status == "passthrough"
    assert plan.keep_indexes == (0, 1)
    assert plan.drop_indexes == ()
    assert plan.kept_tokens == 5
    assert plan.dropped_tokens == 0


def test_fit_keeps_sink_recent_salient_and_drops_middle() -> None:
    messages = [_msg("role", f"sink one {i}") for i in range(2)]
    messages += [_msg("role", f"middle plain filler {i}") for i in range(8)]
    messages[5] = _msg("role", "middle critical error traceback here now")
    messages += [_msg("role", f"recent tail words {i}") for i in range(6)]
    plan = fit_plan(messages, target_tokens=60, count_tokens=_count, sink_keep=2, recent_keep=6)
    assert plan.status == "planned"
    assert 0 in plan.keep_indexes and 1 in plan.keep_indexes
    for tail_index in range(10, 16):
        assert tail_index in plan.keep_indexes
    assert 5 in plan.keep_indexes
    assert set(plan.drop_indexes).issubset(set(range(2, 10)) - {5})
    assert plan.drop_indexes
    assert plan.kept_tokens <= 60
    assert plan.kept_tokens + plan.dropped_tokens == sum(_count(_msg_text) for _msg_text in [m["content"] for m in messages])


def test_fit_drops_oldest_middle_first() -> None:
    messages = [_msg("role", "sink a"), _msg("role", "sink b")]
    messages += [_msg("role", f"mid filler block {i} padding padding") for i in range(6)]
    messages += [_msg("role", "recent z")]
    plan = fit_plan(messages, target_tokens=20, count_tokens=_count, sink_keep=2, recent_keep=1)
    assert plan.status == "planned"
    assert plan.drop_indexes[0] == 2
    assert list(plan.drop_indexes) == sorted(plan.drop_indexes)


def test_fit_never_drops_protected_at_impossible_target() -> None:
    messages = [_msg("role", f"sink {i}") for i in range(2)]
    messages += [_msg("role", "must always keep this exception")]
    messages += [_msg("role", f"recent {i}") for i in range(6)]
    plan = fit_plan(messages, target_tokens=0, count_tokens=_count, sink_keep=2, recent_keep=6)
    assert plan.status == "insufficient"
    assert plan.keep_indexes == tuple(range(len(messages)))
    assert plan.drop_indexes == ()
    assert plan.dropped_tokens == 0


def test_fit_is_pure_and_deterministic() -> None:
    messages = [_msg("role", f"mid filler chunk {i} words words words") for i in range(12)]
    snapshot = [dict(m) for m in messages]
    first = fit_plan(messages, target_tokens=15, count_tokens=_count, sink_keep=1, recent_keep=1)
    second = fit_plan(messages, target_tokens=15, count_tokens=_count, sink_keep=1, recent_keep=1)
    assert first == second
    assert messages == snapshot


def test_salience_regex_matches_expected_terms() -> None:
    for term in ("ERROR", "fail", "Exception", "traceback", "denied", "must", "never", "always", "todo", "fixme"):
        assert SALIENCE_RE.search(f"line with {term} inside")
    assert not SALIENCE_RE.search("ordinary calm sentence")


def test_prevented_cost_is_the_fitted_delta_on_real_overflow() -> None:
    # The honest figure is the tokens actually removed to fit (original - fitted), not the
    # whole request — claiming the full original would overstate the avoided waste.
    assert prevented_cost_tokens(original_request_tokens=5000, fitted_request_tokens=3000, risk_kind="context_overflow") == 2000
    assert prevented_cost_tokens(original_request_tokens=5000, fitted_request_tokens=5000, risk_kind="context_overflow") == 0
    assert prevented_cost_tokens(original_request_tokens=5000, fitted_request_tokens=3000, risk_kind="output_truncation_risk") == 0
    assert prevented_cost_tokens(original_request_tokens=5000, fitted_request_tokens=3000, risk_kind="none") == 0
    # Negative/garbage token counts clamp to 0 — never a phantom prevented figure.
    assert prevented_cost_tokens(original_request_tokens=-10, fitted_request_tokens=-20, risk_kind="context_overflow") == 0


def test_fit_plan_keeps_tool_units_atomic_no_orphan() -> None:
    # A salient tool result must NOT be kept while its declaring assistant is dropped (or the
    # reverse) - that orphan is the exact 400 this engine prevents.
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u0"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "filler body one two three four five " * 40},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "read", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c2", "content": "ERROR traceback salient body " * 40},
        {"role": "user", "content": "final"},
    ]
    plan = fit_plan(messages, target_tokens=50, count_tokens=lambda t: len(t.split()), sink_keep=2, recent_keep=1)
    kept = set(plan.keep_indexes)
    # For every kept tool message, its declaring assistant is also kept (no orphan), and vice versa.
    for index, msg in enumerate(messages):
        if msg.get("role") == "tool" and index in kept:
            assert (index - 1) in kept, f"orphan tool at {index}"
        if msg.get("role") == "assistant" and msg.get("tool_calls") and index in kept:
            assert (index + 1) in kept, f"orphan assistant tool_calls at {index}"
