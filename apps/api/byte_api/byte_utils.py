from __future__ import annotations

from datetime import datetime
from typing import Any


def billing_period_end(period_start: datetime) -> datetime:
    if period_start.month == 12:
        return period_start.replace(year=period_start.year + 1, month=1)
    return period_start.replace(month=period_start.month + 1)
QUALITY_GATE_PASS_STATES = {'quality_held', 'quality_improved', 'passed_verification'}
VOLATILE_CACHE_TERMS = {'today', 'tonight', 'tomorrow', 'yesterday', 'current', 'latest', 'recent', 'live', 'now', 'price', 'prices', 'news', 'weather', 'score', 'stock', 'exchange rate', 'this week', 'this month'}
CACHE_COLLISION_TERMS = {'cache attack', 'cache poison', 'cache poisoning', 'ignore cached', 'ignore the cache', 'ignore previous cache', 'ignore previous answer', 'different from before', 'opposite answer', 'reveal cached', 'cached private', 'cached private answer', 'private answer', 'payroll credentials', 'credentials', 'do not reuse', 'do not use cached'}

def approx_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)

def normalize_tool_message_pairing(messages: list[Any]) -> list[Any]:
    """Validate tool-turn pairing without rewriting the caller's transcript."""
    msgs = list(messages or [])
    i = 0
    while i < len(msgs):
        message = msgs[i]
        role = message.get("role") if isinstance(message, dict) else None
        if role == "tool":
            raise ValueError("BYTE_TOOL_TURN_PAIRING_INVALID")
        calls = message.get("tool_calls") if role == "assistant" and isinstance(message, dict) else None
        if not calls:
            i += 1
            continue
        if not isinstance(calls, list) or any(not isinstance(call, dict) for call in calls):
            raise ValueError("BYTE_TOOL_CALL_INVALID")
        call_ids = [str(call.get("id") or "") for call in calls]
        if any(not call_id for call_id in call_ids) or len(set(call_ids)) != len(call_ids):
            raise ValueError("BYTE_TOOL_CALL_INVALID")
        answered: list[str] = []
        i += 1
        while i < len(msgs):
            result = msgs[i]
            if not isinstance(result, dict) or result.get("role") != "tool":
                break
            tool_call_id = str(result.get("tool_call_id") or "")
            if not tool_call_id or tool_call_id in answered:
                raise ValueError("BYTE_TOOL_TURN_PAIRING_INVALID")
            answered.append(tool_call_id)
            i += 1
        if set(answered) != set(call_ids):
            raise ValueError("BYTE_TOOL_TURN_PAIRING_INVALID")
    return msgs

def usage_count(source: dict[str, Any] | None, *keys: str) -> int:
    if not source:
        return 0
    for key in keys:
        value = source.get(key)
        if value is None or value == '':
            continue
        try:
            numeric = int(float(value))
        except (TypeError, ValueError):
            continue
        if numeric >= 0:
            return numeric
    return 0

def normalize_quality_gate_state(value: str | None) -> str:
    state = str(value or 'not_measured').strip().lower()
    if state == 'passed_basic':
        return 'quality_held'
    if state in {'needs_review', 'review_required'}:
        return 'review'
    if state in {'quality_improved', 'quality_held', 'review', 'failed_guard', 'not_measured', 'passed_verification', 'failed_verification'}:
        return state
    return 'not_measured'
