from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PrefixImmutabilityResult:
    status: str
    messages: list[dict[str, Any]]
    stable_message_count: int
    volatile_message_count: int
    stable_tokens: int
    prefix_hash: str
    cache_breakpoint_index: int
    provider_hint: str
    estimated_cache_hit_ratio: float


def _message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(item.get("text") or "") for item in content if isinstance(item, dict))
    return str(content or "")


def _approx_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def _stable_fingerprint(messages: list[dict[str, Any]]) -> str:
    parts = []
    for msg in messages:
        role = str(msg.get("role") or "user")
        text = _message_text(msg)
        parts.append(f"{role}:{text}")
    joined = "\n\n".join(parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:32]


def classify_message_stability(
    messages: list[dict[str, Any]],
    *,
    turn_threshold: int = 4,
) -> tuple[list[int], list[int]]:
    stable_indexes: list[int] = []
    volatile_indexes: list[int] = []

    user_assistant_messages = [
        (i, m) for i, m in enumerate(messages) if str(m.get("role") or "") != "system"
    ]

    for i, msg in enumerate(messages):
        role = str(msg.get("role") or "user")
        if role == "system":
            stable_indexes.append(i)
            continue

        position_in_conversation = len([
            j for j, m in enumerate(messages[:i])
            if str(m.get("role") or "") != "system"
        ])

        non_system_total = len(user_assistant_messages)
        if non_system_total <= 2:
            volatile_indexes.append(i)
        elif position_in_conversation < non_system_total - turn_threshold:
            stable_indexes.append(i)
        else:
            volatile_indexes.append(i)

    return stable_indexes, volatile_indexes


def compute_prefix_immutability(
    messages: list[dict[str, Any]],
    *,
    adapter_profile: str = "",
    capability: dict[str, Any] | None = None,
    turn_threshold: int = 4,
    min_stable_tokens: int = 64,
) -> PrefixImmutabilityResult:
    capability = capability or {}
    if not messages:
        return PrefixImmutabilityResult(
            status="empty",
            messages=messages,
            stable_message_count=0,
            volatile_message_count=0,
            stable_tokens=0,
            prefix_hash="",
            cache_breakpoint_index=-1,
            provider_hint="none",
            estimated_cache_hit_ratio=0.0,
        )

    stable_indexes, volatile_indexes = classify_message_stability(
        messages, turn_threshold=turn_threshold,
    )

    stable_messages = [messages[i] for i in stable_indexes]
    stable_text = "\n\n".join(_message_text(m) for m in stable_messages)
    stable_tokens = _approx_tokens(stable_text)

    if stable_tokens < min_stable_tokens:
        return PrefixImmutabilityResult(
            status="below_threshold",
            messages=messages,
            stable_message_count=len(stable_indexes),
            volatile_message_count=len(volatile_indexes),
            stable_tokens=stable_tokens,
            prefix_hash=_stable_fingerprint(stable_messages),
            cache_breakpoint_index=-1,
            provider_hint="none",
            estimated_cache_hit_ratio=0.0,
        )

    prefix_hash = _stable_fingerprint(stable_messages)
    breakpoint_index = max(stable_indexes) if stable_indexes else -1

    reordered = _freeze_stable_prefix(messages, stable_indexes, volatile_indexes)

    provider_hint = _select_provider_hint(capability, stable_tokens)

    total_tokens = _approx_tokens("\n\n".join(_message_text(m) for m in messages))
    cache_ratio = min(1.0, stable_tokens / max(1, total_tokens))

    return PrefixImmutabilityResult(
        status="immutable",
        messages=reordered,
        stable_message_count=len(stable_indexes),
        volatile_message_count=len(volatile_indexes),
        stable_tokens=stable_tokens,
        prefix_hash=prefix_hash,
        cache_breakpoint_index=breakpoint_index,
        provider_hint=provider_hint,
        estimated_cache_hit_ratio=round(cache_ratio, 4),
    )


def _freeze_stable_prefix(
    messages: list[dict[str, Any]],
    stable_indexes: list[int],
    volatile_indexes: list[int],
) -> list[dict[str, Any]]:
    stable = [messages[i] for i in sorted(stable_indexes)]
    volatile = [messages[i] for i in sorted(volatile_indexes)]
    return stable + volatile


def _select_provider_hint(capability: dict[str, Any], stable_tokens: int) -> str:
    # Anthropic's prompt-cache minimum is 1024 tokens (2048 for Opus). Sending
    # cache_control on shorter prefixes burns the 1.25x write premium for nothing
    # because the provider silently ignores the hint below the floor.
    if capability.get("supports_prompt_cache_control") and stable_tokens >= 1024:
        return "cache_control_ephemeral"
    if capability.get("supports_prompt_cache_key") and stable_tokens >= 1024:
        return "prompt_cache_key"
    if capability.get("supports_implicit_prefix_cache"):
        return "implicit_prefix"
    return "none"


def apply_prefix_to_payload(
    payload: dict[str, Any],
    result: PrefixImmutabilityResult,
    capability: dict[str, Any],
) -> dict[str, Any]:
    if result.status != "immutable":
        return dict(payload)

    next_payload = dict(payload)
    next_payload["messages"] = result.messages

    if result.provider_hint == "cache_control_ephemeral":
        next_payload["prompt_cache_enabled"] = True
        # Only compute the boundary when the caller has not already set one.
        # apply_prompt_hints (single_model_governor) sets prompt_cache_boundary
        # from stable_prefix_boundary which is authoritative.  Recomputing it
        # here from a raw system-message count can disagree when the compiled
        # message list has been deduplicated or when system_count is 0
        # (producing max(0, -1) == 0 instead of the correct -1 sentinel).
        if "prompt_cache_boundary" not in payload:
            system_count = sum(
                1 for m in result.messages
                if str(m.get("role") or "") == "system"
            )
            next_payload["prompt_cache_boundary"] = system_count - 1

    elif result.provider_hint == "prompt_cache_key":
        next_payload["prompt_cache_key"] = f"byte_pfx_{result.prefix_hash[:24]}"
        if capability.get("supports_extended_prompt_cache"):
            next_payload["prompt_cache_retention"] = "24h"

    return next_payload


def prefix_immutability_metrics(result: PrefixImmutabilityResult) -> dict[str, Any]:
    return {
        "status": result.status,
        "stable_message_count": result.stable_message_count,
        "volatile_message_count": result.volatile_message_count,
        "stable_tokens": result.stable_tokens,
        "prefix_hash": result.prefix_hash,
        "cache_breakpoint_index": result.cache_breakpoint_index,
        "provider_hint": result.provider_hint,
        "estimated_cache_hit_ratio": result.estimated_cache_hit_ratio,
    }
