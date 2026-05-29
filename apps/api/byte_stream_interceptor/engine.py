from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

_FILLER_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"(?i)\b(?:in\s+summary|to\s+summarize|in\s+conclusion)\b"),
    re.compile(r"(?i)\b(?:let\s+me\s+know\s+if|feel\s+free\s+to|don'?t\s+hesitate\s+to)\b"),
    re.compile(r"(?i)\b(?:i\s+hope\s+this\s+helps|hope\s+that\s+helps|hope\s+this\s+is\s+helpful)\b"),
    re.compile(r"(?i)\b(?:is\s+there\s+anything\s+else|if\s+you\s+have\s+(?:any\s+)?(?:more\s+)?questions)\b"),
    re.compile(r"(?i)\b(?:happy\s+to\s+(?:help|assist|elaborate)|glad\s+to\s+help)\b"),
    re.compile(r"(?i)\b(?:as\s+(?:always|mentioned|noted|discussed)\s*,)"),
    re.compile(r"(?i)\b(?:it'?s?\s+worth\s+(?:noting|mentioning)|it\s+should\s+be\s+noted)\b"),
]

_REPETITION_WINDOW = 6


@dataclass
class InterceptorState:
    tokens: list[str] = field(default_factory=list)
    brace_depth: int = 0
    bracket_depth: int = 0
    code_fence_count: int = 0
    in_code_block: bool = False
    json_detected: bool = False
    json_root_closed: bool = False
    structural_complete: bool = False
    filler_detected: bool = False
    filler_reason: str = ""
    repetition_detected: bool = False
    total_chars: int = 0
    content_chars: int = 0
    filler_chars: int = 0
    min_content_chars: int = 200
    terminated: bool = False
    termination_reason: str = ""


@dataclass(frozen=True)
class InterceptorSignal:
    should_terminate: bool
    reason: str
    tokens_seen: int
    content_chars: int
    filler_chars: int


@dataclass(frozen=True)
class InterceptorResult:
    status: str
    tokens_total: int
    tokens_at_termination: int
    content_chars: int
    filler_chars: int
    termination_reason: str
    estimated_tokens_saved: int


def create_interceptor(
    *,
    intent_class: str = "",
    preset: str = "balanced",
    has_code_context: bool = False,
    has_json_format: bool = False,
) -> InterceptorState:
    state = InterceptorState()
    if has_json_format:
        state.json_detected = True
    if intent_class in ("full_generation",):
        state.min_content_chars = 800
    elif intent_class in ("short_answer", "conversation"):
        state.min_content_chars = 80
    elif preset == "max_savings":
        state.min_content_chars = 120
    return state


def feed_token(state: InterceptorState, token: str) -> InterceptorSignal:
    state.tokens.append(token)
    state.total_chars += len(token)

    if state.terminated:
        return InterceptorSignal(
            should_terminate=True,
            reason=state.termination_reason,
            tokens_seen=len(state.tokens),
            content_chars=state.content_chars,
            filler_chars=state.filler_chars,
        )

    _track_structure(state, token)
    _track_filler(state)
    _track_repetition(state)

    should_terminate = False
    reason = ""

    if state.total_chars >= state.min_content_chars:
        if state.json_root_closed and not state.in_code_block:
            # Verify the accumulated text actually parses before terminating --
            # matched braces aren't the same as valid JSON (commas, quotes,
            # escapes can still be wrong). Keep streaming if parse fails so the
            # model gets a chance to self-correct in the remaining tokens.
            if _accumulated_json_parses(state):
                should_terminate = True
                reason = "json_structure_complete"
            else:
                state.json_root_closed = False  # let it heal
        elif state.structural_complete and state.code_fence_count > 0 and state.code_fence_count % 2 == 0 and not state.in_code_block:
            should_terminate = True
            reason = "code_structure_complete"
        elif state.filler_detected and not state.in_code_block:
            should_terminate = True
            reason = f"filler_detected:{state.filler_reason}"
        elif state.repetition_detected and not state.in_code_block:
            should_terminate = True
            reason = "content_repetition"

    if should_terminate:
        state.terminated = True
        state.termination_reason = reason

    return InterceptorSignal(
        should_terminate=should_terminate,
        reason=reason,
        tokens_seen=len(state.tokens),
        content_chars=state.content_chars,
        filler_chars=state.filler_chars,
    )


def interceptor_result(state: InterceptorState, total_tokens_after: int = 0) -> InterceptorResult:
    tokens_at_term = len(state.tokens) if state.terminated else 0
    final_total = total_tokens_after if total_tokens_after else len(state.tokens)
    saved = max(0, final_total - tokens_at_term) if state.terminated else 0
    return InterceptorResult(
        status="terminated" if state.terminated else "completed",
        tokens_total=final_total,
        tokens_at_termination=tokens_at_term,
        content_chars=state.content_chars,
        filler_chars=state.filler_chars,
        termination_reason=state.termination_reason,
        estimated_tokens_saved=saved,
    )


def interceptor_metrics(result: InterceptorResult) -> dict[str, Any]:
    return {
        "status": result.status,
        "tokens_total": result.tokens_total,
        "tokens_at_termination": result.tokens_at_termination,
        "estimated_tokens_saved": result.estimated_tokens_saved,
        "termination_reason": result.termination_reason,
        "content_chars": result.content_chars,
        "filler_chars": result.filler_chars,
    }


def _accumulated_json_parses(state: InterceptorState) -> bool:
    """Try to parse the accumulated stream as JSON. Strips a leading code fence
    if the model wrapped the JSON in ```json. Returns True on a valid parse."""
    text = "".join(state.tokens).strip()
    if not text:
        return False
    fence_match = re.search(r"```(?:json|JSON|)\s*(.+?)```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()
    try:
        json.loads(text)
        return True
    except (ValueError, json.JSONDecodeError):
        return False


def _track_structure(state: InterceptorState, token: str) -> None:
    for char in token:
        state.content_chars += 1

        if char == "{" and not state.in_code_block:
            state.brace_depth += 1
            if not state.json_detected and state.brace_depth == 1 and state.total_chars < 40:
                state.json_detected = True
        elif char == "}" and not state.in_code_block:
            state.brace_depth = max(0, state.brace_depth - 1)
            if state.json_detected and state.brace_depth == 0 and state.total_chars > 10:
                state.json_root_closed = True
        elif char == "[" and not state.in_code_block:
            state.bracket_depth += 1
            if not state.json_detected and state.bracket_depth == 1 and state.total_chars < 40:
                state.json_detected = True
        elif char == "]" and not state.in_code_block:
            state.bracket_depth = max(0, state.bracket_depth - 1)
            if state.json_detected and state.bracket_depth == 0 and state.brace_depth == 0 and state.total_chars > 10:
                state.json_root_closed = True

    # Fence parity can only change when a backtick arrives, so skip the O(n)
    # re-join on plain-prose tokens — otherwise this is O(n^2) over the stream.
    # Any backtick (including one completing a boundary-split ```) triggers a
    # full, exact recount, so behavior is unchanged.
    if "`" in (state.tokens[-1] if state.tokens else ""):
        fence_count = "".join(state.tokens).count("```")
        if fence_count != state.code_fence_count:
            state.code_fence_count = fence_count
            state.in_code_block = fence_count % 2 == 1

    if (
        state.brace_depth == 0
        and state.bracket_depth == 0
        and state.code_fence_count % 2 == 0
        and state.total_chars > state.min_content_chars
    ):
        state.structural_complete = True


def _track_filler(state: InterceptorState) -> None:
    if state.filler_detected or state.in_code_block:
        return
    window = "".join(state.tokens[-12:])
    for pattern in _FILLER_PATTERNS:
        match = pattern.search(window)
        if match:
            state.filler_detected = True
            state.filler_reason = match.group(0).strip().lower()[:40]
            state.filler_chars = len(window) - match.start()
            return


def _track_repetition(state: InterceptorState) -> None:
    if state.repetition_detected or state.in_code_block or len(state.tokens) < 30:
        return
    recent = state.tokens[-_REPETITION_WINDOW:]
    earlier = state.tokens[-(2 * _REPETITION_WINDOW): -_REPETITION_WINDOW]
    if not earlier:
        return
    recent_text = "".join(recent).strip().lower()
    earlier_text = "".join(earlier).strip().lower()
    if len(recent_text) > 20 and recent_text == earlier_text:
        state.repetition_detected = True
