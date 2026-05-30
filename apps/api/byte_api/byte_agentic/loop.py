from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

# model_call(messages, tools) -> {"content": str, "tool_calls": list[dict]}
ModelCall = Callable[[list[dict[str, Any]], list[dict[str, Any]]], Awaitable[dict[str, Any]]]
# tool_exec(name, arguments) -> result text (raises on failure)
ToolExec = Callable[[str, dict[str, Any]], Awaitable[str]]


@dataclass(slots=True)
class AgenticResult:
    content: str
    iterations: int
    tool_calls_executed: int
    messages: list[dict[str, Any]]
    transcript: list[dict[str, Any]] = field(default_factory=list)


def _parse_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw or "{}")
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


async def run_agentic_loop(
    *,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    model_call: ModelCall,
    tool_exec: ToolExec,
    max_iterations: int = 8,
    parallel: bool = True,
    max_parallel: int = 8,
) -> AgenticResult:
    """Drive a tool-using conversation to completion. Each turn: ask the model; if it
    returns tool calls, execute them (independent calls in a turn run concurrently), append
    the results, and loop. Returns when the model answers without tool calls or the
    iteration cap is hit."""
    convo: list[dict[str, Any]] = list(messages)
    executed = 0
    transcript: list[dict[str, Any]] = []

    async def run_one(call: dict[str, Any]) -> tuple[str, str, str, bool]:
        fn = call.get("function") if isinstance(call.get("function"), dict) else {}
        name = str(fn.get("name") or "")
        args = _parse_args(fn.get("arguments"))
        try:
            result = await tool_exec(name, args)
            return str(call.get("id") or ""), name, result, True
        except Exception as exc:
            return str(call.get("id") or ""), name, f"tool error: {exc}", False

    for iteration in range(1, max_iterations + 1):
        out = await model_call(convo, tools)
        content = str(out.get("content") or "")
        tool_calls = [tc for tc in (out.get("tool_calls") or []) if isinstance(tc, dict)]
        if not tool_calls:
            return AgenticResult(content=content, iterations=iteration, tool_calls_executed=executed, messages=convo, transcript=transcript)

        convo.append({"role": "assistant", "content": content or None, "tool_calls": tool_calls})

        if parallel and len(tool_calls) > 1:
            limiter = asyncio.Semaphore(max(1, max_parallel))

            async def guarded(call: dict[str, Any], _limiter: asyncio.Semaphore = limiter) -> tuple[str, str, str, bool]:
                async with _limiter:
                    return await run_one(call)

            results = await asyncio.gather(*[guarded(tc) for tc in tool_calls])
        else:
            results = [await run_one(tc) for tc in tool_calls]

        for call_id, name, result, ok in results:
            executed += 1
            transcript.append({"tool": name, "ok": ok, "result_preview": result[:200]})
            convo.append({"role": "tool", "tool_call_id": call_id, "name": name, "content": result})

    # Iteration cap reached — one last answer turn (tools still offered, but we stop looping).
    out = await model_call(convo, tools)
    return AgenticResult(content=str(out.get("content") or ""), iterations=max_iterations, tool_calls_executed=executed, messages=convo, transcript=transcript)
