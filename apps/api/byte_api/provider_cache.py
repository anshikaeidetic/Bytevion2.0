from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import re
import threading
import time
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit


@dataclass(frozen=True, slots=True)
class _CacheSegments:
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    stable: list[dict[str, Any]]
    system: list[dict[str, Any]]
    history: list[dict[str, Any]]
    stable_tokens: int
    system_tokens: int
    tool_tokens: int
    history_tokens: int
    floor_tokens: int


@dataclass(frozen=True, slots=True)
class _PrefixNode:
    segment: str
    digest: str
    cumulative_tokens: int
    survival_probability: float


@dataclass(slots=True)
class _SurvivalState:
    observations: int = 0
    survivals: int = 0


@dataclass(frozen=True, slots=True)
class _SurvivalTransition:
    scope: tuple[int, int, str, str]
    segment: str
    prefix_digest: str
    survived: bool
    probability: float


_SURVIVAL_LOCK = threading.Lock()
_SURVIVAL_STATS: dict[tuple[int, int, str, str, str, str], _SurvivalState] = {}
_SEGMENT_STATS: dict[tuple[int, int, str, str, str], _SurvivalState] = {}
_LAST_PREFIXES: dict[tuple[int, int, str, str], set[tuple[str, str]]] = {}
_PERSIST_TASKS: set[asyncio.Task[None]] = set()
_PERSIST_LOCKS: dict[int, asyncio.Lock] = {}
_SURVIVAL_PRIORS = {
    "system": 0.995,
    "tools": 0.985,
    "stable_history": 0.72,
}
_PRIOR_WEIGHT = 4.0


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
    tools = [tool for tool in payload.get("tools", []) if isinstance(tool, dict)]
    host = str(urlsplit(str(payload.get("endpoint_url") or "")).hostname or "").lower()
    return _CacheSegments(
        messages=messages,
        tools=tools,
        stable=stable,
        system=system,
        history=history,
        stable_tokens=_estimated_tokens(stable),
        system_tokens=_estimated_tokens(system),
        tool_tokens=_estimated_tokens(tools),
        history_tokens=_estimated_tokens(history),
        floor_tokens=64 if host == "api.mistral.ai" else 1024,
    )


def _prefix_nodes(segments: _CacheSegments) -> list[_PrefixNode]:
    nodes: list[_PrefixNode] = []
    cumulative = 0
    parent_digest = _sha256({"byte_prefix_root": 1})
    candidates = (
        (
            "system",
            bool(segments.system),
            segments.system_tokens,
            _SURVIVAL_PRIORS["system"],
            {"system": segments.system},
        ),
        (
            "tools",
            bool(segments.tools),
            segments.tool_tokens,
            _SURVIVAL_PRIORS["tools"],
            {"system": segments.system, "tools": segments.tools},
        ),
        (
            "stable_history",
            bool(segments.history),
            segments.history_tokens,
            _SURVIVAL_PRIORS["stable_history"],
            {
                "system": segments.system,
                "tools": segments.tools,
                "history": segments.history,
            },
        ),
    )
    for name, present, tokens, survival, exact_prefix in candidates:
        if not present:
            continue
        cumulative += tokens
        leaf_digest = _sha256({"segment": name, "content": exact_prefix})
        parent_digest = _sha256(
            {
                "parent": parent_digest,
                "leaf": leaf_digest,
                "segment": name,
            }
        )
        if cumulative >= segments.floor_tokens:
            nodes.append(
                _PrefixNode(
                    segment=name,
                    digest=parent_digest,
                    cumulative_tokens=cumulative,
                    survival_probability=survival,
                )
            )
    return nodes


def _scope(payload: dict[str, Any]) -> tuple[int, int, str, str] | None:
    try:
        org_id = int(payload.get("byte_org_id") or 0)
        provider_account_id = int(payload.get("byte_provider_account_id") or 0)
    except (TypeError, ValueError):
        return None
    if org_id <= 0 or provider_account_id <= 0:
        return None
    return (
        org_id,
        provider_account_id,
        str(payload.get("model_ref") or "")[:240],
        str(payload.get("native_api_surface") or "chat")[:80],
    )


def _probability(state: _SurvivalState | None, prior: float) -> float:
    if state is None:
        return prior
    return (state.survivals + prior * _PRIOR_WEIGHT) / (
        state.observations + _PRIOR_WEIGHT
    )


def _learned_prefix_nodes(
    payload: dict[str, Any], nodes: list[_PrefixNode]
) -> list[_PrefixNode]:
    scope = _scope(payload)
    if scope is None or not nodes:
        return nodes
    current = {(node.segment, node.digest) for node in nodes}
    transitions: list[_SurvivalTransition] = []
    with _SURVIVAL_LOCK:
        previous = _LAST_PREFIXES.get(scope)
        if previous is not None:
            for segment, digest in previous:
                survived = (segment, digest) in current
                exact_key = (*scope, segment, digest)
                segment_key = (*scope, segment)
                exact_state = _SURVIVAL_STATS.setdefault(
                    exact_key, _SurvivalState()
                )
                segment_state = _SEGMENT_STATS.setdefault(
                    segment_key, _SurvivalState()
                )
                exact_state.observations += 1
                segment_state.observations += 1
                if survived:
                    exact_state.survivals += 1
                    segment_state.survivals += 1
                probability = _probability(
                    exact_state, _SURVIVAL_PRIORS.get(segment, 0.5)
                )
                transitions.append(
                    _SurvivalTransition(
                        scope=scope,
                        segment=segment,
                        prefix_digest=digest,
                        survived=survived,
                        probability=probability,
                    )
                )
        learned: list[_PrefixNode] = []
        for node in nodes:
            prior = _SURVIVAL_PRIORS.get(node.segment, node.survival_probability)
            exact_state = _SURVIVAL_STATS.get((*scope, node.segment, node.digest))
            segment_state = _SEGMENT_STATS.get((*scope, node.segment))
            state = exact_state if exact_state and exact_state.observations else segment_state
            learned.append(
                replace(
                    node,
                    survival_probability=max(
                        0.0, min(1.0, _probability(state, prior))
                    ),
                )
            )
        _LAST_PREFIXES[scope] = current
    _schedule_survival_persistence(transitions)
    return learned


async def _persist_survival_transitions(
    transitions: list[_SurvivalTransition],
) -> None:
    from sqlalchemy import select

    from .db import SessionLocal
    from .models import BytePrefixSurvivalStat

    loop_key = id(asyncio.get_running_loop())
    lock = _PERSIST_LOCKS.setdefault(loop_key, asyncio.Lock())
    async with lock, SessionLocal() as session:
        for transition in transitions:
            org_id, provider_account_id, model_revision, native_surface = (
                transition.scope
            )
            row = (
                await session.execute(
                    select(BytePrefixSurvivalStat).where(
                        BytePrefixSurvivalStat.org_id == org_id,
                        BytePrefixSurvivalStat.provider_account_id
                        == provider_account_id,
                        BytePrefixSurvivalStat.model_revision == model_revision,
                        BytePrefixSurvivalStat.native_surface == native_surface,
                        BytePrefixSurvivalStat.segment == transition.segment,
                        BytePrefixSurvivalStat.prefix_digest
                        == transition.prefix_digest,
                    )
                )
            ).scalar_one_or_none()
            if row is None:
                row = BytePrefixSurvivalStat(
                    org_id=org_id,
                    provider_account_id=provider_account_id,
                    model_revision=model_revision,
                    native_surface=native_surface,
                    segment=transition.segment,
                    prefix_digest=transition.prefix_digest,
                    observations=0,
                    survivals=0,
                )
                session.add(row)
            row.observations = int(row.observations or 0) + 1
            row.survivals = int(row.survivals or 0) + int(transition.survived)
            row.survival_probability = transition.probability
            row.last_seen_at = datetime.now(UTC)
        await session.commit()


def _schedule_survival_persistence(
    transitions: list[_SurvivalTransition],
) -> None:
    if not transitions:
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    task = loop.create_task(_persist_survival_transitions(transitions))
    _PERSIST_TASKS.add(task)

    def consume(done: asyncio.Task[None]) -> None:
        _PERSIST_TASKS.discard(done)
        with contextlib.suppress(asyncio.CancelledError, Exception):
            done.result()

    task.add_done_callback(consume)


async def warm_prefix_survival_cache(limit: int = 50_000) -> int:
    from sqlalchemy import select

    from .db import SessionLocal
    from .models import BytePrefixSurvivalStat

    async with SessionLocal() as session:
        rows = list(
            (
                await session.execute(
                    select(BytePrefixSurvivalStat)
                    .order_by(BytePrefixSurvivalStat.last_seen_at.desc())
                    .limit(max(0, limit))
                )
            ).scalars()
        )
    with _SURVIVAL_LOCK:
        _SURVIVAL_STATS.clear()
        _SEGMENT_STATS.clear()
        _LAST_PREFIXES.clear()
        for row in rows:
            scope = (
                int(row.org_id),
                int(row.provider_account_id),
                str(row.model_revision),
                str(row.native_surface),
            )
            state = _SurvivalState(
                observations=max(0, int(row.observations or 0)),
                survivals=max(0, int(row.survivals or 0)),
            )
            _SURVIVAL_STATS[(*scope, str(row.segment), str(row.prefix_digest))] = state
            aggregate = _SEGMENT_STATS.setdefault(
                (*scope, str(row.segment)), _SurvivalState()
            )
            aggregate.observations += state.observations
            aggregate.survivals += state.survivals
    return len(rows)


async def shutdown_prefix_survival_tasks() -> None:
    tasks = list(_PERSIST_TASKS)
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)


def _reset_prefix_survival_state() -> None:
    with _SURVIVAL_LOCK:
        _SURVIVAL_STATS.clear()
        _SEGMENT_STATS.clear()
        _LAST_PREFIXES.clear()


def _optimize_breakpoints(
    nodes: list[_PrefixNode],
    *,
    expected_reuses: float = 3.0,
    cache_read_ratio: float = 0.1,
    cache_write_ratio: float = 1.25,
) -> tuple[list[_PrefixNode], float]:
    if not nodes:
        return [], 0.0

    max_breakpoints = min(4, len(nodes))
    states: list[list[tuple[float, tuple[int, ...]] | None]] = [
        [None] * (max_breakpoints + 1) for _ in nodes
    ]

    def edge_value(previous_index: int, current_index: int) -> float:
        previous_tokens = (
            nodes[previous_index].cumulative_tokens if previous_index >= 0 else 0
        )
        node = nodes[current_index]
        incremental = max(0, node.cumulative_tokens - previous_tokens)
        read_value = (
            expected_reuses
            * node.survival_probability
            * incremental
            * (1.0 - cache_read_ratio)
        )
        write_cost = incremental * max(0.0, cache_write_ratio - 1.0)
        return read_value - write_cost

    best_value = 0.0
    best_path: tuple[int, ...] = ()
    for current_index in range(len(nodes)):
        value = edge_value(-1, current_index)
        states[current_index][1] = (value, (current_index,))
        if value > best_value:
            best_value, best_path = value, (current_index,)
        for count in range(2, max_breakpoints + 1):
            candidate: tuple[float, tuple[int, ...]] | None = None
            for previous_index in range(current_index):
                previous = states[previous_index][count - 1]
                if previous is None:
                    continue
                next_value = previous[0] + edge_value(
                    previous_index,
                    current_index,
                )
                if candidate is None or next_value > candidate[0]:
                    candidate = (next_value, (*previous[1], current_index))
            states[current_index][count] = candidate
            if candidate is not None and candidate[0] > best_value:
                best_value, best_path = candidate
    return [nodes[index] for index in best_path], best_value


def _affinity_key(payload: dict[str, Any], messages: list[dict[str, Any]]) -> tuple[str, str]:
    leading_system: list[dict[str, Any]] = []
    for message in messages:
        role = str(message.get("role") or "")
        if role in {"system", "developer"}:
            leading_system.append(message)
            continue
        break
    affinity = _sha256(
        {
            "byte_org_id": int(payload.get("byte_org_id") or 0),
            "provider_account": str(payload.get("byte_provider_account_id") or ""),
            "adapter": str(payload.get("adapter_profile") or ""),
            "model": str(payload.get("model_ref") or ""),
            "api_surface": str(payload.get("native_api_surface") or "chat"),
            "system": leading_system,
            "tools": payload.get("tools") or [],
        }
    )
    return f"byte-{affinity[:59]}", affinity


def _apply_message_control(
    payload: dict[str, Any], segments: _CacheSegments, result: dict[str, Any]
) -> None:
    breakpoints = [
        {"segment": str(segment)}
        for segment in result.get("selected_breakpoints") or []
    ]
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
    model_ref = str(payload.get("model_ref") or "").lower()
    match = re.search(r"(?:^|[-_])gpt[-_](\d+)(?:[._-](\d+))?", model_ref)
    explicit_supported = bool(
        match
        and (
            int(match.group(1)) > 5
            or (
                int(match.group(1)) == 5
                and int(match.group(2) or 0) >= 6
            )
        )
    )
    selected = {
        str(value) for value in result.get("selected_breakpoints") or []
    }
    payload["prompt_cache_breakpoints"] = [
        {"segment": value} for value in sorted(selected)
    ]
    if control == "key" and explicit_supported and selected & {
        "system",
        "stable_history",
    }:
        payload["prompt_cache_options"] = {"mode": "explicit", "ttl": "30m"}
        payload["prompt_cache_explicit"] = True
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
    nodes = _learned_prefix_nodes(payload, _prefix_nodes(segments))
    selected, token_value = _optimize_breakpoints(
        nodes,
        expected_reuses=float(payload.get("byte_expected_prefix_reuses") or 3.0),
        cache_read_ratio=float(payload.get("byte_cache_read_ratio") or 0.1),
        cache_write_ratio=float(payload.get("byte_cache_write_ratio") or 1.25),
    )
    input_price = max(0.0, float(payload.get("input_price_per_million") or 0.0))
    result: dict[str, Any] = {
        "status": "no_safe_opportunity",
        "stable_tokens": segments.stable_tokens,
        "prefix_nodes": [
            {
                "segment": node.segment,
                "digest": node.digest,
                "cumulative_tokens": node.cumulative_tokens,
                "survival_probability": node.survival_probability,
            }
            for node in nodes
        ],
        "selected_breakpoints": [node.segment for node in selected],
        "expected_net_token_value": round(token_value, 4),
        "expected_net_savings_usd": round(
            token_value * input_price / 1_000_000.0,
            10,
        ),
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
    elif not selected:
        result["reason"] = "cache_lattice_not_profitable"
    elif cache_control == "messages":
        _apply_message_control(payload, segments, result)
    elif cache_control in {"key", "header"}:
        _apply_affinity_control(payload, segments, cache_control, result)
    elif cache_control == "bedrock":
        payload["prompt_cache_enabled"] = True
        payload["prompt_cache_breakpoints"] = [
            {"segment": node.segment} for node in selected
        ]
        payload["prompt_cache_ttl"] = "5m"
        result["status"] = "applied"
        result["control"] = cache_control
    elif cache_control == "gemini":
        # Interactions and Gemini 2.5+ already use implicit exact-prefix caching.
        # GenerateContent can additionally attach an explicit cachedContents handle,
        # which the asynchronous cache-object worker places in cached_content_name.
        payload["prompt_cache_enabled"] = True
        payload["prompt_cache_breakpoints"] = [
            {"segment": node.segment} for node in selected
        ]
        model_ref = str(payload.get("model_ref") or "").lower()
        implicit_supported = bool(
            re.search(r"gemini-(?:[3-9](?:\.|-)|2\.(?:[5-9]|\d{2,}))", model_ref)
        )
        if payload.get("cached_content_name"):
            result["status"] = "applied"
            result["control"] = "gemini_explicit"
        elif (
            str(payload.get("native_api_surface") or "") == "interactions"
            or implicit_supported
        ):
            result["status"] = "applied"
            result["control"] = "gemini_implicit"
        else:
            result["status"] = "planned"
            result["reason"] = "explicit_cache_object_required"
            result["control"] = cache_control
    else:
        result["reason"] = "provider_cache_control_unavailable"
    result["overhead_ms"] = (time.perf_counter() - started) * 1000.0
    return result


def apply_openai_explicit_cache_breakpoints(
    messages: list[dict[str, Any]],
    payload: dict[str, Any],
    *,
    text_type: str,
) -> list[dict[str, Any]]:
    if not payload.get("prompt_cache_explicit"):
        return messages
    selected = {
        str(item.get("segment") or item.get("segment_kind") or "")
        for item in payload.get("prompt_cache_breakpoints") or []
        if isinstance(item, dict)
    }
    targets: set[int] = set()
    if "system" in selected:
        system_indexes = [
            index
            for index, message in enumerate(messages)
            if str(message.get("role") or "") in {"system", "developer"}
        ]
        if system_indexes:
            targets.add(system_indexes[-1])
    if "stable_history" in selected and len(messages) > 1:
        targets.add(len(messages) - 2)
    if not targets:
        return messages
    updated = [dict(message) for message in messages]
    for index in sorted(targets):
        message = dict(updated[index])
        content = message.get("content")
        if isinstance(content, str):
            blocks: list[dict[str, Any]] = [{"type": text_type, "text": content}]
        elif isinstance(content, list):
            blocks = [
                dict(block)
                if isinstance(block, dict)
                else {"type": text_type, "text": str(block)}
                for block in content
            ]
        else:
            continue
        if not blocks:
            continue
        blocks[-1]["prompt_cache_breakpoint"] = {"mode": "explicit"}
        message["content"] = blocks
        updated[index] = message
    return updated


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
