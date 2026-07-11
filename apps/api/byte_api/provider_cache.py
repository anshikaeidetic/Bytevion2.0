from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit


@dataclass(frozen=True, slots=True)
class _CacheSegments:
    messages: list[dict[str, Any]]
    stable: list[dict[str, Any]]
    system: list[dict[str, Any]]
    history: list[dict[str, Any]]
    stable_tokens: int
    system_tokens: int
    tool_tokens: int
    history_tokens: int
    floor_tokens: int


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _estimated_tokens(value: Any) -> int:
    if not isinstance(value, str):
        value = _canonical_json(value)
    return max(0, (len(value.encode("utf-8")) + 3) // 4)


def _cache_segments(payload: dict[str, Any]) -> _CacheSegments:
    messages = [
        message
        for message in payload.get("messages", [])
        if isinstance(message, dict)
    ]
    stable = messages[:-1] if len(messages) > 1 else messages
    system = [
        message
        for message in messages
        if str(message.get("role") or "") in {"system", "developer"}
    ]
    history = [
        message
        for message in stable
        if str(message.get("role") or "") not in {"system", "developer"}
    ]
    host = str(urlsplit(str(payload.get("endpoint_url") or "")).hostname or "").lower()
    return _CacheSegments(
        messages=messages,
        stable=stable,
        system=system,
        history=history,
        stable_tokens=_estimated_tokens(stable),
        system_tokens=_estimated_tokens(system),
        tool_tokens=_estimated_tokens(payload.get("tools") or []),
        history_tokens=_estimated_tokens(history),
        floor_tokens=64 if host == "api.mistral.ai" else 1024,
    )


def _message_breakpoints(
    segments: _CacheSegments, *, has_tools: bool
) -> list[dict[str, str]]:
    breakpoints: list[dict[str, str]] = []
    cumulative = 0
    candidates = (
        ("system", bool(segments.system), segments.system_tokens),
        ("tools", has_tools, segments.tool_tokens),
        ("stable_history", bool(segments.history), segments.history_tokens),
    )
    for name, present, tokens in candidates:
        if not present:
            continue
        cumulative += tokens
        if cumulative >= segments.floor_tokens:
            breakpoints.append({"segment": name})
    return breakpoints[-4:]


def _affinity_key(payload: dict[str, Any], messages: list[dict[str, Any]]) -> tuple[str, str]:
    leading_system: list[dict[str, Any]] = []
    first_task: dict[str, Any] | None = None
    for message in messages:
        role = str(message.get("role") or "")
        if role in {"system", "developer"}:
            leading_system.append(message)
            continue
        if role == "user":
            first_task = message
        break
    affinity = _sha256(
        {
            "credential": hashlib.sha256(
                str(payload.get("secret_key") or "").encode("utf-8")
            ).hexdigest(),
            "adapter": str(payload.get("adapter_profile") or ""),
            "model": str(payload.get("model_ref") or ""),
            "system": leading_system,
            "tools": payload.get("tools") or [],
            "first_task": first_task or {},
            "user": payload.get("user"),
        }
    )
    return f"byte-{affinity[:59]}", affinity


def _apply_message_control(
    payload: dict[str, Any], segments: _CacheSegments, result: dict[str, Any]
) -> None:
    breakpoints = _message_breakpoints(
        segments, has_tools=bool(payload.get("tools"))
    )
    if not breakpoints:
        result["reason"] = "no_valid_cache_breakpoint"
        return
    payload["prompt_cache_enabled"] = True
    payload["prompt_cache_breakpoints"] = breakpoints
    payload["prompt_cache_ttl"] = "5m"
    if segments.system:
        payload["prompt_cache_boundary"] = len(segments.system) - 1
    result["status"] = "applied"
    result["selected_breakpoints"] = breakpoints


def _apply_affinity_control(
    payload: dict[str, Any], segments: _CacheSegments, control: str, result: dict[str, Any]
) -> None:
    cache_key, affinity = _affinity_key(payload, segments.messages)
    field = "prompt_cache_affinity" if control == "header" else "prompt_cache_key"
    payload[field] = cache_key
    result.update(
        {
            "status": "applied",
            "affinity_key_digest": affinity,
            "affinity_key_stable": True,
            "control": control,
        }
    )


def provider_prefix_hint(
    payload: dict[str, Any], *, cache_control: str = "none"
) -> dict[str, Any]:
    started = time.perf_counter()
    segments = _cache_segments(payload)
    result: dict[str, Any] = {
        "status": "no_safe_opportunity",
        "stable_tokens": segments.stable_tokens,
        "segment_tokens": {
            "system": segments.system_tokens,
            "tools": segments.tool_tokens,
            "stable_history": segments.history_tokens,
        },
        "provider_floor_tokens": segments.floor_tokens,
        "overhead_ms": 0.0,
    }
    if segments.stable_tokens + segments.tool_tokens < segments.floor_tokens:
        result["reason"] = "prefix_below_provider_floor"
    elif cache_control == "messages":
        _apply_message_control(payload, segments, result)
    elif cache_control in {"key", "header"}:
        _apply_affinity_control(payload, segments, cache_control, result)
    else:
        result["reason"] = "provider_cache_control_unavailable"
    result["overhead_ms"] = (time.perf_counter() - started) * 1000.0
    return result


def content_blocks(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, list):
        return [block for block in content if isinstance(block, dict)]
    text = str(content or "")
    return [{"type": "text", "text": text}] if text else []


def apply_messages_history_cache_breakpoint(
    messages: list[dict[str, Any]], generation: dict[str, Any]
) -> list[dict[str, Any]]:
    breakpoints = generation.get("prompt_cache_breakpoints")
    selected = generation.get("prompt_cache_enabled") and isinstance(
        breakpoints, list
    ) and any(
        isinstance(breakpoint, dict)
        and str(breakpoint.get("segment") or breakpoint.get("segment_kind") or "")
        == "stable_history"
        for breakpoint in breakpoints
    )
    if not selected or not messages:
        return messages
    updated = list(messages)
    last = dict(updated[-1])
    blocks = content_blocks(last.get("content"))
    if not blocks:
        return messages
    cache_control = {"type": "ephemeral"}
    if str(generation.get("prompt_cache_ttl") or "") == "1h":
        cache_control["ttl"] = "1h"
    blocks[-1] = {**blocks[-1], "cache_control": cache_control}
    last["content"] = blocks
    updated[-1] = last
    return updated


def cache_affinity_headers(payload: dict[str, Any]) -> dict[str, str]:
    host = str(urlsplit(str(payload.get("endpoint_url") or "")).hostname or "").lower()
    affinity = str(payload.get("prompt_cache_affinity") or "")
    if host != "api.x.ai" or not affinity:
        return {}
    return {"x-grok-conv-id": affinity[:128]}
