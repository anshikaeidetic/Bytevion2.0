"""byte_loop_sentinel engine purity tests: linking, detectors, ladder text, turn classes."""

from __future__ import annotations

from byte_loop_sentinel import (
    SentinelPolicy,
    TrajectoryState,
    advisory_text,
    classify_turn,
    detect_findings,
    link_candidates,
    register_key,
    tool_call_signature,
    trajectory_scope,
    update_state,
)


def _call(name: str, arguments: str = "{}") -> dict:
    return {"id": "c", "function": {"name": name, "arguments": arguments}}


def test_tool_call_signature_normalizes_arguments() -> None:
    a = tool_call_signature(_call("run_tests", '{"path": "x", "k": 1}'))
    b = tool_call_signature(_call("run_tests", '{"k": 1, "path": "x"}'))
    assert a == b
    assert a.startswith("run_tests:")
    assert tool_call_signature(_call("run_tests", '{"k": 2}')) != a


def test_trajectory_scope_reads_metadata() -> None:
    assert trajectory_scope({"byte_session": "abc"}) == "abc"
    assert trajectory_scope({"session_id": "s1"}) == "s1"
    assert trajectory_scope({}) == ""
    assert trajectory_scope(None) == ""


def test_prefix_linking_finds_the_parent_turn() -> None:
    turn1 = [
        {"role": "system", "content": "agent"},
        {"role": "user", "content": "fix the bug"},
    ]
    registered = register_key(turn1)
    turn2 = [
        *turn1,
        {"role": "assistant", "content": "", "tool_calls": [_call("read_file")]},
        {"role": "tool", "tool_call_id": "c", "content": "file content"},
    ]
    assert registered in link_candidates(turn2)


def test_cycle_detection_fires_at_threshold() -> None:
    # A cycle is the same call AND the same outcome: each turn replays the prior
    # turn's call + identical tool result, then emits the call again.
    state = TrajectoryState(trajectory_id="t")
    policy = SentinelPolicy(mode="active", cycle_threshold=3)
    prior_turn = [
        {"role": "assistant", "content": "", "tool_calls": [_call("run_tests", '{"k": "x"}')]},
        {"role": "tool", "tool_call_id": "c", "content": "FAILED test_x - exit code 1"},
    ]
    for turn in range(3):
        update_state(
            state,
            messages=[] if turn == 0 else prior_turn,
            emitted_tool_calls=[_call("run_tests", '{"k": "x"}')],
            tokens_spent=100,
        )
    findings = detect_findings(state, policy)
    assert any(f.kind == "tool_cycle" and f.count == 3 for f in findings)
    text = advisory_text(findings)
    assert text is not None and "run_tests" in text and text.startswith("Byte loop notice:")


def test_cycle_requires_an_unchanged_result() -> None:
    # Same call with improving results is healthy retry traffic, never a cycle.
    state = TrajectoryState(trajectory_id="t")
    policy = SentinelPolicy(mode="active", cycle_threshold=3)
    for turn in range(3):
        prior_turn = [
            {"role": "assistant", "content": "", "tool_calls": [_call("run_tests", '{"k": "x"}')]},
            {"role": "tool", "tool_call_id": "c", "content": f"progress {turn}"},
        ]
        update_state(
            state,
            messages=[] if turn == 0 else prior_turn,
            emitted_tool_calls=[_call("run_tests", '{"k": "x"}')],
            tokens_spent=100,
        )
    assert not any(f.kind == "tool_cycle" for f in detect_findings(state, policy))


def test_error_streak_detection() -> None:
    state = TrajectoryState(trajectory_id="t")
    policy = SentinelPolicy(mode="active", error_streak_threshold=2)
    error_turn = [{"role": "tool", "tool_call_id": "c", "content": "exit code 1\nFAILED test"}]
    update_state(state, messages=error_turn, emitted_tool_calls=[], tokens_spent=10)
    update_state(state, messages=error_turn, emitted_tool_calls=[], tokens_spent=10)
    findings = detect_findings(state, policy)
    assert any(f.kind == "error_streak" for f in findings)
    clean_turn = [{"role": "tool", "tool_call_id": "c", "content": "exit code 0\nall passed"}]
    update_state(state, messages=clean_turn, emitted_tool_calls=[], tokens_spent=10)
    assert state.error_streak == 0


def test_episode_budget_detection() -> None:
    state = TrajectoryState(trajectory_id="t")
    policy = SentinelPolicy(mode="active", episode_budget_tokens=500)
    update_state(state, messages=[], emitted_tool_calls=[], tokens_spent=600)
    findings = detect_findings(state, policy)
    assert any(f.kind == "episode_budget" for f in findings)
    assert detect_findings(state, SentinelPolicy(mode="active", episode_budget_tokens=0)) == [] or all(
        f.kind != "episode_budget" for f in detect_findings(state, SentinelPolicy(mode="active", episode_budget_tokens=0))
    )


def test_advisory_is_silent_without_findings() -> None:
    assert advisory_text([]) is None


def test_classify_turn() -> None:
    assert classify_turn([{"role": "user", "content": "do x"}]) == "planning"
    assert (
        classify_turn(
            [
                {"role": "user", "content": "do x"},
                {"role": "assistant", "content": "", "tool_calls": [_call("read_file")]},
                {"role": "tool", "tool_call_id": "c", "content": "data"},
            ]
        )
        == "mechanical_continuation"
    )
    assert classify_turn([{"role": "assistant", "content": "done"}]) == "synthesis"
    assert classify_turn([]) == "synthesis"


def test_policy_gating() -> None:
    assert SentinelPolicy(mode="active").active
    assert SentinelPolicy(mode="shadow").engaged
    assert not SentinelPolicy(mode="off").engaged
    assert not SentinelPolicy(mode="active", org_enabled=False).active
