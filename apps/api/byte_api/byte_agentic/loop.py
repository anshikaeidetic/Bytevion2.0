from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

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


@dataclass(slots=True)
class AgenticResult:
    content: str
    iterations: int
    tool_calls_executed: int
    messages: list[dict[str, Any]]
    transcript: list[dict[str, Any]] = field(default_factory=list)
    tool_cache_hits: int = 0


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
    same as before these hooks existed."""
    convo: list[dict[str, Any]] = list(messages)
    executed = 0
    cache_hits = 0
    transcript: list[dict[str, Any]] = []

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
        # Cache miss (or no cache): execute the tool, timing it for the put hook.
        started = time.monotonic()
        try:
            result = await tool_exec(name, args)
        except Exception:
            # Don't fold the raw exception (paths/creds/urls) into the model context or
            # the persisted transcript; a fixed, name-scoped string is enough for the model.
            return call_id, name, f"tool error: {name} failed", False, False
        latency_ms = (time.monotonic() - started) * 1000.0
        if tool_cache_put is not None:
            # Caching is best-effort; a put failure must never fail the call.
            with contextlib.suppress(Exception):
                await _maybe_await(tool_cache_put(name, args, result, latency_ms))
        return call_id, name, result, True, False

    for iteration in range(1, max_iterations + 1):
        out = await model_call(convo, tools)
        content = str(out.get("content") or "")
        tool_calls = [tc for tc in (out.get("tool_calls") or []) if isinstance(tc, dict)]
        if not tool_calls:
            return AgenticResult(content=content, iterations=iteration, tool_calls_executed=executed, messages=convo, transcript=transcript, tool_cache_hits=cache_hits)

        convo.append({"role": "assistant", "content": content or None, "tool_calls": tool_calls})

        if parallel and len(tool_calls) > 1:
            limiter = asyncio.Semaphore(max(1, max_parallel))

            async def guarded(call: dict[str, Any], _limiter: asyncio.Semaphore = limiter) -> tuple[str, str, str, bool, bool]:
                async with _limiter:
                    return await run_one(call)

            results = await asyncio.gather(*[guarded(tc) for tc in tool_calls])
        else:
            results = [await run_one(tc) for tc in tool_calls]

        for call_id, name, result, ok, cached in results:
            executed += 1
            if cached:
                cache_hits += 1
            transcript.append({"tool": name, "ok": ok, "cached": cached, "result_preview": result[:200]})
            convo.append({"role": "tool", "tool_call_id": call_id, "name": name, "content": result})

    # Iteration cap reached - one last answer turn (tools still offered, but we stop looping).
    out = await model_call(convo, tools)
    return AgenticResult(content=str(out.get("content") or ""), iterations=max_iterations, tool_calls_executed=executed, messages=convo, transcript=transcript, tool_cache_hits=cache_hits)
