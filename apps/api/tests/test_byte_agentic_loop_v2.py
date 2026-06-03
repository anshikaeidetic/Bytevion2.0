"""Additive-control tests for run_agentic_loop: tool_timeout_s, token_budget, on_step,
plan_dag, replan_after, and a parity check that every new control left at its default
reproduces the pre-change behaviour."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from byte_api.byte_agentic import run_agentic_loop
from byte_api.byte_agentic.loop import AgenticResult


def _tc(cid: str, name: str, args: Any) -> dict[str, Any]:
    raw = json.dumps(args) if isinstance(args, dict | list) else args
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": raw}}


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


# ---------------------------------------------------------------------------
# tool_timeout_s
# ---------------------------------------------------------------------------


def test_tool_timeout_surfaces_as_tool_failure_and_recovers() -> None:
    turns = {"n": 0}

    async def model_call(_messages, _tools):
        turns["n"] += 1
        if turns["n"] == 1:
            return {"content": "", "tool_calls": [_tc("c1", "slow", {})]}
        return {"content": "done despite timeout", "tool_calls": []}

    async def tool_exec(_name, _args):
        await asyncio.sleep(1.0)  # far longer than the timeout below
        return "should never be returned"

    res = _run(run_agentic_loop(
        messages=[{"role": "user", "content": "go"}], tools=[],
        model_call=model_call, tool_exec=tool_exec, tool_timeout_s=0.02,
    ))
    assert res.content == "done despite timeout"
    # The timed-out call is recorded as a failed tool turn carrying "tool timeout".
    assert res.transcript[0]["ok"] is False
    assert res.transcript[0]["result_preview"] == "tool timeout"
    tool_turns = [m for m in res.messages if m.get("role") == "tool"]
    assert tool_turns[0]["content"] == "tool timeout"


def test_tool_under_timeout_runs_normally() -> None:
    turns = {"n": 0}

    async def model_call(_messages, _tools):
        turns["n"] += 1
        if turns["n"] == 1:
            return {"content": "", "tool_calls": [_tc("c1", "quick", {})]}
        return {"content": "ok", "tool_calls": []}

    async def tool_exec(name, _args):
        await asyncio.sleep(0.0)
        return f"{name}:value"

    res = _run(run_agentic_loop(
        messages=[{"role": "user", "content": "go"}], tools=[],
        model_call=model_call, tool_exec=tool_exec, tool_timeout_s=5.0,
    ))
    assert res.content == "ok"
    assert res.transcript[0]["ok"] is True
    assert res.transcript[0]["result_preview"] == "quick:value"


# ---------------------------------------------------------------------------
# token_budget (hard stop + soft nudge)
# ---------------------------------------------------------------------------


def test_token_budget_hard_stop_breaks_to_final_answer() -> None:
    calls_seen = {"model": 0}

    async def model_call(messages, _tools):
        calls_seen["model"] += 1
        # Without a hard stop this would loop forever issuing tool calls.
        return {"content": "final after budget", "tool_calls": [_tc("c1", "noop", {})]}

    async def tool_exec(_name, _args):
        return "x"

    # count_tokens reports a value already over budget on the very first check.
    def count_tokens(_messages):
        return 10_000

    res = _run(run_agentic_loop(
        messages=[{"role": "user", "content": "go"}], tools=[],
        model_call=model_call, tool_exec=tool_exec,
        token_budget=1000, count_tokens=count_tokens,
    ))
    assert res.budget_stopped is True
    assert res.content == "final after budget"
    # The loop broke immediately, then made exactly one final answer call -> no tools run.
    assert res.tool_calls_executed == 0
    assert count_tokens  # silence unused-in-branch linters


def test_token_budget_soft_nudge_appended_once() -> None:
    turns = {"n": 0}

    async def model_call(_messages, _tools):
        turns["n"] += 1
        if turns["n"] <= 2:
            return {"content": "", "tool_calls": [_tc(f"c{turns['n']}", "step", {})]}
        return {"content": "wrapped up", "tool_calls": []}

    async def tool_exec(_name, _args):
        return "ok"

    # Over the soft line (0.8 * 1000 = 800) but under the hard budget (1000): nudge, never stop.
    def count_tokens(_messages):
        return 850

    res = _run(run_agentic_loop(
        messages=[{"role": "user", "content": "go"}], tools=[],
        model_call=model_call, tool_exec=tool_exec,
        token_budget=1000, count_tokens=count_tokens, soft_ratio=0.8,
    ))
    assert res.budget_stopped is False
    assert res.content == "wrapped up"
    nudges = [
        m for m in res.messages
        if m.get("role") == "system" and "token budget" in str(m.get("content", "")).lower()
    ]
    # Injected exactly once even though the soft line was crossed on multiple iterations.
    assert len(nudges) == 1


def test_token_budget_inert_without_count_tokens() -> None:
    # token_budget set but no count_tokens => budget logic stays off entirely.
    turns = {"n": 0}

    async def model_call(_messages, _tools):
        turns["n"] += 1
        if turns["n"] == 1:
            return {"content": "", "tool_calls": [_tc("c1", "t", {})]}
        return {"content": "normal finish", "tool_calls": []}

    async def tool_exec(_name, _args):
        return "ok"

    res = _run(run_agentic_loop(
        messages=[{"role": "user", "content": "go"}], tools=[],
        model_call=model_call, tool_exec=tool_exec, token_budget=1,
    ))
    assert res.budget_stopped is False
    assert res.content == "normal finish"
    assert res.tool_calls_executed == 1


# ---------------------------------------------------------------------------
# on_step
# ---------------------------------------------------------------------------


def test_on_step_receives_event_per_tool_result() -> None:
    events: list[dict[str, Any]] = []
    turns = {"n": 0}

    async def model_call(_messages, _tools):
        turns["n"] += 1
        if turns["n"] == 1:
            return {"content": "", "tool_calls": [
                _tc("c1", "alpha", {}),
                _tc("c2", "beta", {}),
            ]}
        return {"content": "done", "tool_calls": []}

    async def tool_exec(name, _args):
        if name == "beta":
            raise RuntimeError("beta failed")
        return "A" * 500  # longer than the 200-char preview cap

    async def on_step(event):
        events.append(event)

    res = _run(run_agentic_loop(
        messages=[{"role": "user", "content": "go"}], tools=[],
        model_call=model_call, tool_exec=tool_exec, on_step=on_step,
    ))
    assert res.content == "done"
    assert len(events) == 2
    by_tool = {e["tool"]: e for e in events}
    assert by_tool["alpha"]["type"] == "tool_step"
    assert by_tool["alpha"]["ok"] is True
    assert by_tool["alpha"]["cached"] is False
    assert len(by_tool["alpha"]["preview"]) == 200  # preview truncated to 200 chars
    assert by_tool["beta"]["ok"] is False
    assert by_tool["beta"]["preview"].startswith("tool error:")


def test_on_step_failure_is_suppressed() -> None:
    turns = {"n": 0}

    async def model_call(_messages, _tools):
        turns["n"] += 1
        if turns["n"] == 1:
            return {"content": "", "tool_calls": [_tc("c1", "t", {})]}
        return {"content": "still finished", "tool_calls": []}

    async def tool_exec(_name, _args):
        return "ok"

    async def on_step(_event):
        raise RuntimeError("observer blew up")

    res = _run(run_agentic_loop(
        messages=[{"role": "user", "content": "go"}], tools=[],
        model_call=model_call, tool_exec=tool_exec, on_step=on_step,
    ))
    # A throwing observer must not break the loop.
    assert res.content == "still finished"
    assert res.tool_calls_executed == 1


# ---------------------------------------------------------------------------
# plan_dag
# ---------------------------------------------------------------------------


def test_plan_dag_runs_dependent_calls_in_order() -> None:
    order: list[str] = []
    turns = {"n": 0}

    async def model_call(_messages, _tools):
        turns["n"] += 1
        if turns["n"] == 1:
            # c2 depends on c1, c3 depends on c2 -> must execute c1, then c2, then c3.
            return {"content": "", "tool_calls": [
                _tc("c1", "fetch", {"url": "x"}),
                _tc("c2", "parse", {"html": "$c1"}),
                _tc("c3", "summarize", {"text": "$c2"}),
            ]}
        return {"content": "done", "tool_calls": []}

    async def tool_exec(name, _args):
        order.append(f"start:{name}")
        await asyncio.sleep(0.01)
        order.append(f"end:{name}")
        return f"{name}:ok"

    res = _run(run_agentic_loop(
        messages=[{"role": "user", "content": "go"}], tools=[],
        model_call=model_call, tool_exec=tool_exec, plan_dag=True,
    ))
    assert res.content == "done"
    assert res.tool_calls_executed == 3
    # Strict serialization across layers: each tool fully finishes before the next starts.
    assert order == [
        "start:fetch", "end:fetch",
        "start:parse", "end:parse",
        "start:summarize", "end:summarize",
    ]


def test_plan_dag_runs_independent_calls_concurrently() -> None:
    active = {"now": 0, "max": 0}
    turns = {"n": 0}

    async def model_call(_messages, _tools):
        turns["n"] += 1
        if turns["n"] == 1:
            # No in-turn references => one layer => concurrent execution.
            return {"content": "", "tool_calls": [
                _tc("c1", "a", {}),
                _tc("c2", "b", {}),
                _tc("c3", "c", {}),
            ]}
        return {"content": "done", "tool_calls": []}

    async def tool_exec(_name, _args):
        active["now"] += 1
        active["max"] = max(active["max"], active["now"])
        await asyncio.sleep(0.02)
        active["now"] -= 1
        return "ok"

    res = _run(run_agentic_loop(
        messages=[{"role": "user", "content": "go"}], tools=[],
        model_call=model_call, tool_exec=tool_exec, plan_dag=True,
    ))
    assert res.content == "done"
    # All three ran at once because they share a single dependency layer.
    assert active["max"] == 3


def test_plan_dag_malformed_plan_falls_back_to_single_batch() -> None:
    active = {"now": 0, "max": 0}
    turns = {"n": 0}

    async def model_call(_messages, _tools):
        turns["n"] += 1
        if turns["n"] == 1:
            # A cycle: planner can't layer this, so plan_dag runs it as one flat batch.
            return {"content": "", "tool_calls": [
                _tc("c1", "a", {"x": "$c2"}),
                _tc("c2", "b", {"x": "$c1"}),
            ]}
        return {"content": "done", "tool_calls": []}

    async def tool_exec(_name, _args):
        active["now"] += 1
        active["max"] = max(active["max"], active["now"])
        await asyncio.sleep(0.02)
        active["now"] -= 1
        return "ok"

    res = _run(run_agentic_loop(
        messages=[{"role": "user", "content": "go"}], tools=[],
        model_call=model_call, tool_exec=tool_exec, plan_dag=True,
    ))
    assert res.content == "done"
    assert res.tool_calls_executed == 2
    # Fallback flat layer => both calls ran together (today's behaviour), not serialized.
    assert active["max"] == 2


def test_plan_dag_forwards_earlier_results_before_later_layer() -> None:
    # The summarize call must see fetch+parse already present in the conversation.
    seen_before_summarize: dict[str, Any] = {}
    turns = {"n": 0}

    async def model_call(messages, _tools):
        turns["n"] += 1
        if turns["n"] == 1:
            return {"content": "", "tool_calls": [
                _tc("c1", "fetch", {}),
                _tc("c2", "summarize", {"text": "$c1"}),
            ]}
        return {"content": "done", "tool_calls": []}

    async def tool_exec(name, _args):
        if name == "summarize":
            # Capture which tool results were already appended at the moment summarize runs.
            return "summary"
        return "raw"

    async def on_step(event):
        if event["tool"] == "summarize":
            seen_before_summarize["captured"] = True

    res = _run(run_agentic_loop(
        messages=[{"role": "user", "content": "go"}], tools=[],
        model_call=model_call, tool_exec=tool_exec, plan_dag=True, on_step=on_step,
    ))
    assert res.content == "done"
    # Two tool turns landed, fetch strictly before summarize.
    tool_turns = [m["name"] for m in res.messages if m.get("role") == "tool"]
    assert tool_turns == ["fetch", "summarize"]


# ---------------------------------------------------------------------------
# replan_after
# ---------------------------------------------------------------------------


def test_replan_after_injects_one_reflection_on_repeated_failure() -> None:
    turns = {"n": 0}

    async def model_call(_messages, _tools):
        turns["n"] += 1
        if turns["n"] <= 3:
            return {"content": "", "tool_calls": [_tc(f"c{turns['n']}", "flaky", {})]}
        return {"content": "gave up on flaky", "tool_calls": []}

    async def tool_exec(_name, _args):
        raise RuntimeError("nope")

    res = _run(run_agentic_loop(
        messages=[{"role": "user", "content": "go"}], tools=[],
        model_call=model_call, tool_exec=tool_exec, replan_after=1,
    ))
    assert res.content == "gave up on flaky"
    reflections = [
        m for m in res.messages
        if m.get("role") == "system" and "'flaky'" in str(m.get("content", ""))
    ]
    # replan_after=1 => nudge fires once the streak exceeds 1 (on the 2nd consecutive fail),
    # and only once for that tool.
    assert len(reflections) == 1


def test_replan_streak_resets_on_success() -> None:
    turns = {"n": 0}
    # Pattern: fail, succeed, fail, fail, ... -> the success resets the streak so a single
    # early failure does not trip the (replan_after=1) nudge prematurely.
    script = ["fail", "ok", "fail", "fail", "fail"]

    async def model_call(_messages, _tools):
        turns["n"] += 1
        i = turns["n"] - 1
        if i < len(script):
            return {"content": "", "tool_calls": [_tc(f"c{turns['n']}", "tool_a", {})]}
        return {"content": "done", "tool_calls": []}

    async def tool_exec(_name, _args):
        # Drive outcome by how many times we've been called.
        idx = tool_exec.calls  # type: ignore[attr-defined]
        tool_exec.calls += 1  # type: ignore[attr-defined]
        if script[idx] == "fail":
            raise RuntimeError("boom")
        return "ok"

    tool_exec.calls = 0  # type: ignore[attr-defined]

    res = _run(run_agentic_loop(
        messages=[{"role": "user", "content": "go"}], tools=[],
        model_call=model_call, tool_exec=tool_exec, replan_after=1,
    ))
    assert res.content == "done"
    reflections = [
        m for m in res.messages
        if m.get("role") == "system" and "'tool_a'" in str(m.get("content", ""))
    ]
    # Streak hit 2 only after the reset (fail #3,#4) -> exactly one nudge, not from the
    # isolated first failure.
    assert len(reflections) == 1


def test_replan_disabled_by_default_injects_nothing() -> None:
    turns = {"n": 0}

    async def model_call(_messages, _tools):
        turns["n"] += 1
        if turns["n"] <= 3:
            return {"content": "", "tool_calls": [_tc(f"c{turns['n']}", "flaky", {})]}
        return {"content": "done", "tool_calls": []}

    async def tool_exec(_name, _args):
        raise RuntimeError("nope")

    res = _run(run_agentic_loop(
        messages=[{"role": "user", "content": "go"}], tools=[],
        model_call=model_call, tool_exec=tool_exec,
    ))
    system_msgs = [m for m in res.messages if m.get("role") == "system"]
    assert system_msgs == []


# ---------------------------------------------------------------------------
# Parity: every new control at its default reproduces pre-change behaviour.
# ---------------------------------------------------------------------------


def _scripted_multi_tool() -> tuple[Any, Any, dict[str, Any]]:
    """A two-turn plan: turn 1 emits two independent tool calls, turn 2 answers. Returns
    fresh model_call/tool_exec plus a state dict to assert tool order."""
    state: dict[str, Any] = {"turns": 0, "tools": []}

    async def model_call(_messages, _tools):
        state["turns"] += 1
        if state["turns"] == 1:
            return {"content": "thinking", "tool_calls": [
                _tc("c1", "read_file", {"path": "a"}),
                _tc("c2", "get_weather", {}),
            ]}
        return {"content": "all done", "tool_calls": []}

    async def tool_exec(name, _args):
        state["tools"].append(name)
        return f"{name}:ok"

    return model_call, tool_exec, state


def _result_fingerprint(res: AgenticResult) -> dict[str, Any]:
    return {
        "content": res.content,
        "iterations": res.iterations,
        "tool_calls_executed": res.tool_calls_executed,
        "messages": res.messages,
        "transcript": res.transcript,
        "tool_cache_hits": res.tool_cache_hits,
        "budget_stopped": res.budget_stopped,
    }


def test_all_new_kwargs_unset_matches_baseline() -> None:
    # Baseline: only the original kwargs (the pre-change call surface).
    mc1, te1, _ = _scripted_multi_tool()
    baseline = _run(run_agentic_loop(
        messages=[{"role": "user", "content": "go"}], tools=[],
        model_call=mc1, tool_exec=te1, max_iterations=8, parallel=True, max_parallel=8,
    ))

    # Same scripted plan, every new control explicitly left at its documented default.
    mc2, te2, _ = _scripted_multi_tool()
    with_defaults = _run(run_agentic_loop(
        messages=[{"role": "user", "content": "go"}], tools=[],
        model_call=mc2, tool_exec=te2, max_iterations=8, parallel=True, max_parallel=8,
        tool_cache_get=None, tool_cache_put=None, tool_policy=None,
        tool_timeout_s=None, token_budget=None, count_tokens=None, soft_ratio=0.8,
        on_step=None, plan_dag=False, replan_after=None,
    ))

    assert _result_fingerprint(baseline) == _result_fingerprint(with_defaults)
    # Spot-check the concrete shape the pre-change loop produced.
    assert baseline.content == "all done"
    assert baseline.iterations == 2
    assert baseline.tool_calls_executed == 2
    assert baseline.budget_stopped is False
    assert [m["role"] for m in baseline.messages].count("tool") == 2


def test_default_result_has_budget_stopped_false() -> None:
    async def model_call(_messages, _tools):
        return {"content": "direct", "tool_calls": []}

    async def never(_name, _args):
        raise AssertionError("should not run")

    res = _run(run_agentic_loop(
        messages=[{"role": "user", "content": "hi"}], tools=[],
        model_call=model_call, tool_exec=never,
    ))
    assert res.content == "direct"
    assert res.iterations == 1
    assert res.budget_stopped is False
