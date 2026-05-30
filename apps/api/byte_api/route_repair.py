from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any


async def attempt_efficient_route_repair(
    *,
    payload: dict[str, Any],
    request_messages: list[dict[str, Any]],
    draft_content: str,
    native_complete_fn: Callable[[dict[str, Any], float], Awaitable[Any]],
    timeout_seconds: float,
) -> tuple[str, dict[str, Any]] | None:
    if not draft_content.strip():
        return None
    repair_payload = dict(payload)
    repair_payload["messages"] = [
        {
            "role": "system",
            "content": "Byte repair pass: keep the same model lane, preserve factual intent, satisfy the user's explicit requirements, and return only the corrected final answer.",
        },
        *request_messages,
        {"role": "assistant", "content": draft_content},
        {"role": "user", "content": "Repair the draft so it satisfies the request without adding unrelated filler."},
    ]
    result = await native_complete_fn(repair_payload, timeout_seconds)
    repaired = str(getattr(result, "content", "") or "")
    if not repaired.strip():
        return None
    telemetry = dict(getattr(result, "usage", {}) or {})
    finish_reason = str(getattr(result, "finish_reason", "") or "")
    if finish_reason:
        telemetry["finish_reason"] = finish_reason
    return repaired, telemetry


async def attempt_verified_efficient_route_repair(
    *,
    payload: dict[str, Any],
    request_messages: list[dict[str, Any]],
    draft_content: str,
    native_complete_fn: Callable[[dict[str, Any], float], Awaitable[Any]],
    timeout_seconds: float,
    preview_fn: Callable[[str, dict[str, Any]], dict[str, Any]],
    pass_states: set[str],
    enabled: bool,
    preset: str,
    first_cost_usd: float,
    first_tokens_in: int,
    first_tokens_out: int,
    original_state: str,
) -> tuple[str, dict[str, Any], dict[str, Any]] | None:
    if not enabled or preset not in {"max_savings", "lowest_latency", "balanced", "maximum"}:
        return None
    try:
        repaired = await attempt_efficient_route_repair(
            payload=payload,
            request_messages=request_messages,
            draft_content=draft_content,
            native_complete_fn=native_complete_fn,
            timeout_seconds=timeout_seconds,
        )
    except Exception:
        return None
    if repaired is None:
        return None
    repaired_content, repaired_telemetry = repaired
    preview = preview_fn(repaired_content, repaired_telemetry)
    state = str(preview.get("state") or "")
    if state not in pass_states:
        return None
    repaired_telemetry["byte_extra_cost_usd"] = first_cost_usd
    repaired_telemetry["byte_extra_tokens_in"] = first_tokens_in
    repaired_telemetry["byte_extra_tokens_out"] = first_tokens_out
    return repaired_content, repaired_telemetry, {
        "quality_fallback_state": "efficient_repair",
        "quality_fallback_reason": original_state,
        "repair_status": "efficient_route_repaired",
        "decision_reason": "efficient route repaired and passed deterministic guard",
        "triad_state": "repaired",
        "triad_mode": "efficient_repair",
        "triad_reason": "cheap route preserved with bounded repair",
    }
