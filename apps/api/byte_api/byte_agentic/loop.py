from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from .plan import build_call_dag

# model_call(messages, tools) -> {"content": str, "tool_calls": list[dict]}
ModelCall = Callable[[list[dict[str, Any]], list[dict[str, Any]]], Awaitable[dict[str, Any]]]
# tool_exec(name, arguments) -> result text (raises on failure)
ToolExec = Callable[[str, dict[str, Any]], Awaitable[str]]
# tool_cache_get(name, arguments) -> cached result text, or None on a miss. May be sync or async.
ToolCacheGet = Callable[[str, dict[str, Any]], Any]
# tool_cache_put(name, arguments, result_text, latency_ms) -> None. May be sync or async.
ToolCachePut = Callable[[str, dict[str, Any], str, float], Any]
# tool_policy(name) -> True/False/None -- cacheability gate consulted before a lookup. Optional.
ToolPolicy = Callable[[str], Any]
# count_tokens(messages) -> int -- approximate token count for the running conversation. Optional.
CountTokens = Callable[[list[dict[str, Any]]], int]
# on_step(event) -> None -- best-effort per-tool-step callback for streaming progress. Optional.
OnStep = Callable[[dict[str, Any]], Awaitable[None]]


@dataclass(slots=True)
class AgenticResult:
    content: str
    iterations: int
    tool_calls_executed: int
    messages: list[dict[str, Any]]
    transcript: list[dict[str, Any]] = field(default_factory=list)
    tool_cache_hits: int = 0
    # True only when a token budget forced the loop to stop early (see token_budget).
    # Defaults False so every existing construction stays unaffected.
    budget_stopped: bool = False


def _parse_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw or "{}")
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


async def _maybe_await(value: Any) -> Any:
    """Await `value` if it is awaitable, else return it as-is. Lets the cache and
    policy callbacks be plain sync functions or coroutines interchangeably."""
    if asyncio.iscoroutine(value) or isinstance(value, Awaitable):
        return await value
    return value


async def run_agentic_loop(
    *,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    model_call: ModelCall,
    tool_exec: ToolExec,
    max_iterations: int = 8,
    parallel: bool = True,
    max_parallel: int = 8,
    tool_cache_get: ToolCacheGet | None = None,
    tool_cache_put: ToolCachePut | None = None,
    tool_policy: ToolPolicy | None = None,
    tool_timeout_s: float | None = None,
    token_budget: int | None = None,
    count_tokens: CountTokens | None = None,
    soft_ratio: float = 0.8,
    on_step: OnStep | None = None,
    plan_dag: bool = False,
    replan_after: int | None = None,
) -> AgenticResult:
    """Drive a tool-using conversation to completion. Each turn: ask the model; if it
    returns tool calls, execute them (independent calls in a turn run concurrently), append
    the results, and loop. Returns when the model answers without tool calls or the
    iteration cap is hit.

    Tool result cache (opt-in, off by default). When `tool_cache_get` is supplied
    and returns a non-None result for a call, that call is answered from cache: the
    normal {"role":"tool", ...} turn is appended with the cached content and the
    real tool is NOT executed. Because the model receives an answered tool call, it
    will not re-issue it -- this binds the reuse into the conversation. On a miss the
    tool runs, its latency is measured, and `tool_cache_put(name,args,result,ms)` is
    called. `tool_policy(name)` (when given) gates whether a call is even eligible
    for a cache lookup. With all three None the loop's behavior is byte-for-byte the
    same as before these hooks existed.

    Additive controls (each defaults so the loop is byte-for-byte identical when unset):

    - `tool_timeout_s`: per-call wall-clock cap. When set, each tool execution is wrapped in
      `asyncio.wait_for`; a timeout is surfaced as the normal tool-result turn carrying the
      text `tool timeout` (same tuple shape and failure handling as a `tool error:`). None
      leaves the call unwrapped exactly as today.
    - `token_budget` + `count_tokens` (+ `soft_ratio`, default 0.8): when both are set, the
      running conversation is measured before each model call. At or above
      `soft_ratio * token_budget` a single nudge to wrap up is appended; at or above the full
      budget the loop breaks to one final answer turn and `AgenticResult.budget_stopped` is
      True. With either unset, no measuring happens.
    - `on_step`: best-effort progress callback awaited after each tool result is appended,
      receiving `{"type","tool","ok","cached","preview"}`. Failures are suppressed. None is a
      no-op.
    - `plan_dag`: when True and a turn returns more than one tool call, the calls are grouped
      into dependency layers (see `build_call_dag`) and run layer-by-layer through the same
      semaphore, feeding earlier results forward. Any plan it can't make safely collapses to a
      single batch -- today's behaviour. False keeps the single-batch path.
    - `replan_after`: per-tool consecutive-failure threshold tracked across iterations. When a
      tool fails more than this many times in a row, one reflection nudge is appended steering
      the model toward a different approach. None disables the tracking."""
    convo: list[dict[str, Any]] = list(messages)
    executed = 0
    cache_hits = 0
    transcript: list[dict[str, Any]] = []
    budget_stopped = False
    # Token-budget bookkeeping: nudge once when we cross the soft line.
    soft_nudged = False
    budget_active = token_budget is not None and count_tokens is not None
    # Per-tool consecutive-failure counts for the replan nudge; the set of tool names we've
    # already nudged about so we inject at most one reflection per offending tool.
    fail_streak: dict[str, int] = {}
    replanned: set[str] = set()

    async def run_one(call: dict[str, Any]) -> tuple[str, str, str, bool, bool]:
        fn = call.get("function") if isinstance(call.get("function"), dict) else {}
        name = str(fn.get("name") or "")
        args = _parse_args(fn.get("arguments"))
        call_id = str(call.get("id") or "")
        # Cache read: only when a getter is wired and (if a policy is wired) the
        # tool is policy-eligible. A None getter == today's path (always a miss).
        if tool_cache_get is not None:
            eligible = True
            if tool_policy is not None:
                try:
                    decision = await _maybe_await(tool_policy(name))
                except Exception:
                    decision = None
                # None means "no opinion" -> stay eligible; an explicit False blocks.
                eligible = decision is not False
            if eligible:
                try:
                    cached = await _maybe_await(tool_cache_get(name, args))
                except Exception:
                    cached = None
                if cached is not None:
                    return call_id, name, str(cached), True, True
        # Cache miss (or no cache): execute the tool, timing it for the put hook. When a
        # per-call timeout is configured the execution is bounded by asyncio.wait_for; a
        # timeout is reported through the same failure channel as any other tool error.
        started = time.monotonic()
        try:
            if tool_timeout_s is not None:
                result = await asyncio.wait_for(tool_exec(name, args), tool_timeout_s)
            else:
                result = await tool_exec(name, args)
        except TimeoutError:
            # asyncio.wait_for raises asyncio.TimeoutError, which is the builtin TimeoutError
            # on this runtime. Surface it through the normal tool-failure channel.
            return call_id, name, "tool timeout", False, False
        except Exception as exc:
            return call_id, name, f"tool error: {exc}", False, False
        latency_ms = (time.monotonic() - started) * 1000.0
        if tool_cache_put is not None:
            # Caching is best-effort; a put failure must never fail the call.
            with contextlib.suppress(Exception):
                await _maybe_await(tool_cache_put(name, args, result, latency_ms))
        return call_id, name, result, True, False

    async def run_batch(batch: list[dict[str, Any]]) -> list[tuple[str, str, str, bool, bool]]:
        """Execute one set of mutually-independent calls. Concurrent (semaphore-guarded
        gather) when parallel is on and there's more than one call, else sequential -- the
        exact decision the loop has always used for a turn's calls."""
        if parallel and len(batch) > 1:
            limiter = asyncio.Semaphore(max(1, max_parallel))

            async def guarded(call: dict[str, Any], _limiter: asyncio.Semaphore = limiter) -> tuple[str, str, str, bool, bool]:
                async with _limiter:
                    return await run_one(call)

            return await asyncio.gather(*[guarded(tc) for tc in batch])
        return [await run_one(tc) for tc in batch]

    async def absorb(results: list[tuple[str, str, str, bool, bool]]) -> None:
        """Fold a batch's results into the conversation: record them, append the tool turns,
        emit best-effort progress steps, and maintain the per-tool failure streaks that drive
        the replan nudge. Shared by the flat and layered execution paths."""
        nonlocal executed, cache_hits
        for call_id, name, result, ok, cached in results:
            executed += 1
            if cached:
                cache_hits += 1
            transcript.append({"tool": name, "ok": ok, "cached": cached, "result_preview": result[:200]})
            convo.append({"role": "tool", "tool_call_id": call_id, "name": name, "content": result})
            if on_step is not None:
                with contextlib.suppress(Exception):
                    await on_step({"type": "tool_step", "tool": name, "ok": ok, "cached": cached, "preview": result[:200]})
            if replan_after is not None:
                if ok:
                    fail_streak[name] = 0
                else:
                    streak = fail_streak.get(name, 0) + 1
                    fail_streak[name] = streak
                    if streak > replan_after and name not in replanned:
                        replanned.add(name)
                        convo.append({
                            "role": "system",
                            "content": (
                                f"The tool '{name}' has failed {streak} times in a row. "
                                "Stop retrying it the same way: try a different tool, adjust the "
                                "arguments, or work toward the answer without it."
                            ),
                        })

    for iteration in range(1, max_iterations + 1):
        if budget_active:
            used = count_tokens(convo)  # type: ignore[misc]
            if used >= token_budget:  # type: ignore[operator]
                budget_stopped = True
                break
            if used >= int(soft_ratio * token_budget) and not soft_nudged:  # type: ignore[operator]
                soft_nudged = True
                convo.append({
                    "role": "system",
                    "content": "You are close to the token budget for this task. Give your best final answer now using what you already have; avoid further tool calls.",
                })

        out = await model_call(convo, tools)
        content = str(out.get("content") or "")
        tool_calls = [tc for tc in (out.get("tool_calls") or []) if isinstance(tc, dict)]
        if not tool_calls:
            return AgenticResult(content=content, iterations=iteration, tool_calls_executed=executed, messages=convo, transcript=transcript, tool_cache_hits=cache_hits, budget_stopped=budget_stopped)

        convo.append({"role": "assistant", "content": content or None, "tool_calls": tool_calls})

        if plan_dag and len(tool_calls) > 1:
            # Run dependency layers in order, feeding each layer's tool turns back into the
            # conversation before the next layer runs. A plan the planner can't make safely
            # comes back as a single flat layer -- identical to the batch path below.
            for layer in build_call_dag(tool_calls):
                await absorb(await run_batch(layer))
        else:
            await absorb(await run_batch(tool_calls))

    # Iteration cap reached - one last answer turn (tools still offered, but we stop looping).
    out = await model_call(convo, tools)
    return AgenticResult(content=str(out.get("content") or ""), iterations=max_iterations, tool_calls_executed=executed, messages=convo, transcript=transcript, tool_cache_hits=cache_hits, budget_stopped=budget_stopped)
