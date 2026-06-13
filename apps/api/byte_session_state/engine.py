"""Byte Agentic Memory engine — hierarchical session state planning for cross-harness session teleport."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

_PINNED_CAP = 32
_RECENT_KEEP = 6
_WARM_WINDOW = 6
_SUMMARY_MAX_CHARS = 1200
_TURN_POINT_CHARS = 120
_SHORT_TRANSCRIPT_SLACK = 2

FACT_MARKER_RE = re.compile(
    r"(?i)\b(?:must|never|always|require(?:d|ment|s)?|constraint(?:s)?|"
    r"the answer is|chose|decided|api key|endpoint|version|path=)\b"
    r"|\bpath\s*="
)
SALIENCE_RE = re.compile(
    r"(?i)(?:error|fail|exception|denied|timeout|"
    r"must|never|always|require|constraint|decided|chose|the answer is|"
    r"api key|endpoint|version|path=)"
)

_FACT_TOKEN_RE = re.compile(
    r"https?://\S+"
    r"|\"[^\"]+\""
    r"|'[^']+'"
    r"|`[^`]+`"
    r"|\b[\w./+-]*\d[\w./+-]*\b"
    r"|\b[A-Za-z_][A-Za-z0-9_]*(?:[._/-][A-Za-z0-9_]+)+\b"
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class StatePlan:
    status: str
    summary: str
    pinned: tuple[str, ...]
    hot_indexes: tuple[int, ...]
    recall_indexes: tuple[int, ...]


def _message_text(message: Any) -> str:
    if not isinstance(message, dict):
        return str(message or "")
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(item.get("text") or "") for item in content if isinstance(item, dict))
    return str(content or "")


def _message_role(message: Any) -> str:
    if isinstance(message, dict):
        return str(message.get("role") or "")
    return ""


def _normalize(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def _fragments(text: str) -> list[str]:
    fragments: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        for sentence in _SENTENCE_SPLIT_RE.split(line):
            sentence = sentence.strip()
            if sentence:
                fragments.append(sentence)
    return fragments


def _is_durable_fact(fragment: str) -> bool:
    return bool(FACT_MARKER_RE.search(fragment) and _FACT_TOKEN_RE.search(fragment))


def pin_facts(messages: list[dict]) -> tuple[str, ...]:
    items = messages if isinstance(messages, list) else []
    pinned: list[str] = []
    seen: set[str] = set()
    for message in items:
        for fragment in _fragments(_message_text(message)):
            normalized = _normalize(fragment)
            if not normalized or normalized in seen:
                continue
            if _is_durable_fact(normalized):
                seen.add(normalized)
                pinned.append(normalized)
                if len(pinned) >= _PINNED_CAP:
                    return tuple(pinned)
    return tuple(pinned)


def _turn_point(turn: Any) -> str:
    role = _message_role(turn) or "turn"
    point = _normalize(_message_text(turn))[:_TURN_POINT_CHARS]
    return f"{role}: {point}" if point else f"{role}:"


def _is_salient(turn: Any) -> bool:
    return bool(SALIENCE_RE.search(_message_text(turn)))


def roll_summary(*, prior_summary: str, turns: list[dict], max_chars: int = _SUMMARY_MAX_CHARS) -> str:
    head = prior_summary if isinstance(prior_summary, str) else ""
    items = turns if isinstance(turns, list) else []
    try:
        limit = int(max_chars)
    except (TypeError, ValueError):
        limit = _SUMMARY_MAX_CHARS
    if limit <= 0:
        limit = _SUMMARY_MAX_CHARS
    appended = [_turn_point(turn) for turn in items if _is_salient(turn)]
    if not appended:
        return head
    while appended:
        body = "\n".join(appended)
        candidate = f"{head}\n{body}" if head else body
        if len(candidate) <= limit:
            return candidate
        appended.pop(0)
    return head


def tier_for_turn(*, index: int, total: int, recent_keep: int = _RECENT_KEEP, is_salient: bool) -> str:
    try:
        position = int(index)
        count = int(total)
        keep = max(0, int(recent_keep))
    except (TypeError, ValueError):
        return "hot"
    if position >= count - keep or is_salient:
        return "hot"
    if position < count - keep - _WARM_WINDOW:
        return "recall"
    return "warm"


def plan_state(messages: list[dict], *, prior_summary: str = "", recent_keep: int = _RECENT_KEEP) -> StatePlan:
    items = messages if isinstance(messages, list) else []
    total = len(items)
    head = prior_summary if isinstance(prior_summary, str) else ""
    keep = max(0, int(recent_keep)) if isinstance(recent_keep, int) else _RECENT_KEEP
    if total <= keep + _SHORT_TRANSCRIPT_SLACK:
        return StatePlan(status="passthrough", summary=head, pinned=(), hot_indexes=(), recall_indexes=())
    hot_start = total - keep
    hot: list[int] = []
    recall: list[int] = []
    for index, message in enumerate(items):
        if tier_for_turn(index=index, total=total, recent_keep=keep, is_salient=_is_salient(message)) == "hot":
            hot.append(index)
        elif index < hot_start and tier_for_turn(index=index, total=total, recent_keep=keep, is_salient=False) == "recall":
            recall.append(index)
    pre_hot = [items[index] for index in range(hot_start) if index not in set(hot)]
    summary = roll_summary(prior_summary=head, turns=pre_hot)
    return StatePlan(
        status="planned",
        summary=summary,
        pinned=pin_facts(items),
        hot_indexes=tuple(hot),
        recall_indexes=tuple(recall),
    )
