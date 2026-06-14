"""Byte Reliability Engine: preflight failure prevention that reshapes a doomed provider call before spend."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

SALIENCE_RE = re.compile(r"(?i)(?:error|fail|exception|traceback|denied|must|never|always|todo|fixme)")

_DEFAULT_SINK_KEEP = 2
_DEFAULT_RECENT_KEEP = 6


@dataclass(frozen=True)
class FailureRisk:
    kind: str
    headroom_tokens: int
    detail: str


@dataclass(frozen=True)
class FitPlan:
    status: str
    keep_indexes: tuple[int, ...]
    drop_indexes: tuple[int, ...]
    kept_tokens: int
    dropped_tokens: int


def _int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _message_text(message: Any) -> str:
    if not isinstance(message, dict):
        return str(message or "")
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(item.get("text") or "") for item in content if isinstance(item, dict))
    return str(content or "")


def _has_orphan_tool_message(messages: list[dict[str, Any]]) -> bool:
    items = messages if isinstance(messages, list) else []
    paired = False
    for message in items:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "")
        if role == "assistant" and message.get("tool_calls"):
            paired = True
        elif role == "tool":
            if not paired:
                return True
    return False


def _resolve_counter(count_tokens: Callable[[str], int]) -> Callable[[str], int]:
    if not callable(count_tokens):
        return lambda _text: 0

    def _counter(text: str) -> int:
        try:
            value = int(count_tokens(text))
        except Exception:
            return 0
        return value if value >= 0 else 0

    return _counter


def predict_failure(
    *,
    request_tokens: int,
    output_reservation: int,
    model_window: int,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> FailureRisk:
    request = _int(request_tokens)
    reservation = max(0, _int(output_reservation))
    window = _int(model_window)
    if window <= 0:
        return FailureRisk(kind="none", headroom_tokens=0, detail="model window unknown")
    headroom = window - request - reservation
    if request + reservation > window:
        return FailureRisk(
            kind="context_overflow",
            headroom_tokens=headroom,
            detail=f"request {request} + reservation {reservation} exceeds window {window} by {-headroom}",
        )
    if _has_orphan_tool_message(messages):
        return FailureRisk(
            kind="tool_pairing_broken",
            headroom_tokens=headroom,
            detail="tool result without a preceding assistant tool_calls message",
        )
    if 0 <= headroom < reservation:
        return FailureRisk(
            kind="output_truncation_risk",
            headroom_tokens=headroom,
            detail=f"headroom {headroom} below output reservation {reservation}",
        )
    return FailureRisk(kind="none", headroom_tokens=headroom, detail="within window")


def _drop_units(items: list[Any]) -> list[tuple[int, ...]]:
    # An assistant turn that declares tool_calls and its contiguous tool-result turns form ONE
    # indivisible unit: dropping a tool result without its declaring assistant (or the reverse)
    # leaves an orphan the provider 400s on — the very failure this engine prevents.
    units: list[tuple[int, ...]] = []
    index = 0
    total = len(items)
    while index < total:
        item = items[index]
        if isinstance(item, dict) and str(item.get("role") or "") == "assistant" and item.get("tool_calls"):
            end = index + 1
            while end < total and isinstance(items[end], dict) and str(items[end].get("role") or "") == "tool":
                end += 1
            units.append(tuple(range(index, end)))
            index = end
        else:
            units.append((index,))
            index += 1
    return units


def fit_plan(
    messages: list[dict[str, Any]],
    *,
    target_tokens: int,
    count_tokens: Callable[[str], int],
    sink_keep: int = _DEFAULT_SINK_KEEP,
    recent_keep: int = _DEFAULT_RECENT_KEEP,
) -> FitPlan:
    items = messages if isinstance(messages, list) else []
    total = len(items)
    counter = _resolve_counter(count_tokens)
    target = max(0, _int(target_tokens))
    sink = max(0, _int(sink_keep))
    recent = max(0, _int(recent_keep))

    token_by_index = [counter(_message_text(item)) for item in items]
    total_tokens = sum(token_by_index)

    sink_count = min(sink, total)
    recent_start = max(sink_count, total - recent)
    protected = set(range(sink_count)) | set(range(recent_start, total))
    protected.update(index for index in range(total) if SALIENCE_RE.search(_message_text(items[index])))

    if total == 0 or total_tokens <= target:
        return FitPlan(
            status="passthrough",
            keep_indexes=tuple(range(total)),
            drop_indexes=(),
            kept_tokens=total_tokens,
            dropped_tokens=0,
        )

    units = _drop_units(items)
    dropped: set[int] = set()
    kept_tokens = total_tokens
    for unit in units:
        if kept_tokens <= target:
            break
        if any(index in protected for index in unit):
            continue
        for index in unit:
            dropped.add(index)
            kept_tokens -= token_by_index[index]

    keep_indexes = tuple(index for index in range(total) if index not in dropped)
    drop_indexes = tuple(sorted(dropped))
    dropped_tokens = sum(token_by_index[index] for index in drop_indexes)
    remaining = total_tokens - dropped_tokens
    # The protected set (sink + recent window + salient turns) can alone exceed the target, in
    # which case every droppable unit is gone yet we still overflow. Saying "planned" then would
    # hand the caller a body that still 400s the provider — the exact failure this engine exists to
    # prevent. Report "insufficient" so the caller hard-truncates or raises its reservation instead.
    status = "planned" if remaining <= target else "insufficient"
    return FitPlan(
        status=status,
        keep_indexes=keep_indexes,
        drop_indexes=drop_indexes,
        kept_tokens=remaining,
        dropped_tokens=dropped_tokens,
    )


def prevented_cost_tokens(*, original_request_tokens: int, fitted_request_tokens: int, risk_kind: str) -> int:
    if str(risk_kind or "") != "context_overflow":
        return 0
    original = max(0, _int(original_request_tokens))
    fitted = max(0, _int(fitted_request_tokens))
    return original - fitted if fitted < original else 0
