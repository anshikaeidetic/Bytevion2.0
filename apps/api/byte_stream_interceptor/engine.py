from __future__ import annotations

import json
import re
from collections import deque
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

# P2-1 (D1/D2) termination honesty. Intents whose contract legitimately continues
# past a closed structure (the Java incident: explanation after the code block)
# are never structurally terminated; long-form/creative/explanatory intents are
# never cut on filler phrasing.
_NO_STRUCTURAL_TERMINATION_INTENTS = frozenset({"explanation", "code_example"})
_NO_FILLER_TERMINATION_INTENTS = frozenset({"full_generation", "creative", "explanation"})

# A structural cut fires only after this much trailing LOW-INFORMATION lookahead
# past the closed fence — never ON the fence itself. Substantive trailing prose
# (>= _TRAIL_WORD_CHARS word characters) cancels the cut: the answer continues.
_TRAIL_LOOKAHEAD_CHARS = 48
_TRAIL_WORD_CHARS = 12
# A filler cut fires only after this much trail with no substantive markers.
_FILLER_TRAIL_CHARS = 32
# Filler heuristics only apply in the final ~15% of a KNOWN output budget; with
# no budget the phrasing could be mid-answer, so no cut is ever made.
_FILLER_BUDGET_POSITION = 0.85

# Content markers that make a trail SUBSTANTIVE (numbers, code, lists, headings,
# structured data) — a candidate cut is cancelled when one appears.
_SUBSTANTIVE_TRAIL_RE = re.compile(r"\d|```|[{[]|^[ \t]*(?:[-*#]|\d+\.)\s", re.MULTILINE)
_WORD_CHAR_RE = re.compile(r"\w")

# Fixed mask written in place of any matched secret/PII span. Constant width so
# the redactor never leaks length information about the original token.
_REDACTION_MASK = "[REDACTED]"

# Hard upper bound on characters scanned per redact_span call. Redaction runs on
# a bounded lookahead window before emit, so this is a belt-and-suspenders guard
# that keeps the pass strictly O(n) even if a caller hands in a huge string.
_REDACT_SCAN_BUDGET = 65536

# Secret / PII patterns. Ordered most-specific first; each only matches a genuine
# credential-shaped or contact-shaped span so clean prose is never altered. The
# generic high-entropy rule (last) requires a digit + length floor + a word
# boundary so ordinary long English words (no digits) can never match.
_REDACTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    # JWT: three base64url segments separated by dots, header begins "eyJ".
    re.compile(r"\beyJ[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}\b"),
    # Bearer / Authorization token: keep the scheme word, mask the credential.
    re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._~+/=-]{8,}"),
    # Secret-key tokens: sk- / sk-proj- / rk- followed by a long token body.
    re.compile(r"\b(?:sk|rk)-(?:proj-)?[A-Za-z0-9_-]{16,}\b"),
    # AWS access key id: AKIA/ASIA/AGPA/AIDA + 16 uppercase alphanumerics.
    re.compile(r"\b(?:AKIA|ASIA|AGPA|AIDA|AROA|AIPA|ANPA|ANVA)[A-Z0-9]{16}\b"),
    # GitHub-style fine-grained / classic PATs.
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{16,}\b"),
    # Email address.
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    # Generic high-entropy credential: a long base64/hex run that contains at
    # least one digit. The digit requirement plus the length floor keep ordinary
    # words (and ordinary prose with short numbers) from matching. "=" is treated
    # only as trailing base64 padding (never interior) so an adjacent label such
    # as "token=" is not bridged into the value; the lookbehind allows a value to
    # start right after such a label while still refusing to begin mid-run.
    re.compile(
        r"(?<![A-Za-z0-9+/_-])"
        r"(?=[A-Za-z0-9][A-Za-z0-9+/_-]*[0-9])"
        r"[A-Za-z0-9][A-Za-z0-9+/_-]{31,}={0,2}"
    ),
)


@dataclass
class InterceptorState:
    tokens: list[str] = field(default_factory=list)
    pending: deque[str] = field(default_factory=deque)
    max_lookahead: int = 0
    redactions: int = 0
    provider_stream_closed: bool = False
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
    # P2-1 termination-candidate state. A closed fence / matched filler phrase is a
    # CANDIDATE, not a cut: the cut happens only after a low-information trail, and
    # substantive trailing content cancels it (the answer was still going).
    intent_class: str = ""
    expected_budget_tokens: int = 0
    structural_candidate: bool = False
    structural_trail: str = ""
    structural_cancelled: bool = False
    filler_candidate: bool = False
    filler_trail: str = ""
    filler_disabled: bool = False
    # String-awareness for the brace/bracket counter (BYTE-4 hardening). A JSON string value can
    # legitimately contain {, }, [, ] (e.g. code in a "newString" field), and counting those as
    # structure falsely closes the root early. We carry the "currently inside a double-quoted span"
    # and "previous char was a backslash" state ACROSS tokens, since a string (or an escape) can
    # straddle a token boundary in a streamed delta.
    in_string: bool = False
    string_escape: bool = False
    # Consecutive-backtick run carried across token boundaries so fence parity flips
    # INLINE - a whole ```json{...}``` block arriving in one delta must not arm the
    # JSON terminator before the fence is seen.
    backtick_streak: int = 0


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
    provider_stream_closed: bool = False
    redactions: int = 0


def create_interceptor(
    *,
    intent_class: str = "",
    preset: str = "balanced",
    has_code_context: bool = False,
    has_json_format: bool = False,
    expected_budget_tokens: int = 0,
) -> InterceptorState:
    state = InterceptorState()
    state.intent_class = intent_class
    state.expected_budget_tokens = max(0, int(expected_budget_tokens or 0))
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
    _track_candidates(state, token)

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
        if not should_terminate:
            verdict = _structural_verdict(state)
            if verdict:
                should_terminate = True
                reason = verdict
        if not should_terminate:
            verdict = _filler_verdict(state)
            if verdict:
                should_terminate = True
                reason = verdict
        if not should_terminate and state.repetition_detected and not state.in_code_block:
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
    # P2-1: only a VERIFIED-PARSE JSON close is provably surplus. Tokens cut on
    # code-structure/filler/repetition heuristics are potential content, so they
    # are never booked as savings (the cut itself stays visible via
    # tokens_at_termination / termination_reason).
    if state.termination_reason != "json_structure_complete":
        saved = 0
    return InterceptorResult(
        status="terminated" if state.terminated else "completed",
        tokens_total=final_total,
        tokens_at_termination=tokens_at_term,
        content_chars=state.content_chars,
        filler_chars=state.filler_chars,
        termination_reason=state.termination_reason,
        estimated_tokens_saved=saved,
        provider_stream_closed=state.provider_stream_closed,
        redactions=state.redactions,
    )


def interceptor_metrics(result: InterceptorResult) -> dict[str, Any]:
    return {
        "status": result.status,
        "tokens_total": result.tokens_total,
        "tokens_at_termination": result.tokens_at_termination,
        "estimated_tokens_saved": result.estimated_tokens_saved,
        # $-savings are only real when the upstream was actually cancelled. The
        # estimate above is the gross potential; this is what the cost ledger
        # should credit, gated on the integrator confirming the close.
        "provider_stream_closed": result.provider_stream_closed,
        "confirmed_tokens_saved": result.estimated_tokens_saved if result.provider_stream_closed else 0,
        "redactions": result.redactions,
        "termination_reason": result.termination_reason,
        "content_chars": result.content_chars,
        "filler_chars": result.filler_chars,
    }


def redact_span(text: str) -> tuple[str, int]:
    """Mask secret / PII spans in ``text`` and return ``(masked_text, n_redactions)``.

    Only matched credential- or contact-shaped spans are replaced with a fixed
    mask; every non-matching character is left exactly as-is, so a clean answer
    round-trips unchanged with ``n_redactions == 0``. Pure regex, no new deps.

    The pass is O(n): each pattern scans once and substitution is linear. A hard
    scan budget caps the work even on a pathologically large input -- anything
    past the budget is appended verbatim and never inspected.
    """
    if not text:
        return text, 0
    if len(text) > _REDACT_SCAN_BUDGET:
        head, tail = text[:_REDACT_SCAN_BUDGET], text[_REDACT_SCAN_BUDGET:]
    else:
        head, tail = text, ""

    total = 0
    for pattern in _REDACTION_PATTERNS:
        # Bearer/Authorization keeps its scheme word (group 1) and masks only the
        # credential; every other pattern masks the whole matched span.
        if pattern.groups:
            head, count = pattern.subn(_redact_keep_group1, head)
        else:
            head, count = pattern.subn(_REDACTION_MASK, head)
        total += count

    return head + tail, total


def _redact_keep_group1(match: re.Match[str]) -> str:
    """Replacement that preserves the first capture group (e.g. the ``Bearer``
    scheme word) and masks the rest of the matched span."""
    prefix = match.group(1)
    return f"{prefix} {_REDACTION_MASK}"


def _redact_each(tokens: list[str]) -> tuple[list[str], int]:
    """Redact a list of token strings in order, returning the masked tokens and
    the total number of redactions made across them."""
    out: list[str] = []
    total = 0
    for tok in tokens:
        masked, n = redact_span(tok)
        out.append(masked)
        total += n
    return out, total


def shape_pending(
    state: InterceptorState,
    token: str,
    signal: InterceptorSignal,
    *,
    redact: bool = False,
) -> list[str]:
    """Buffer ``token`` in a bounded lookahead window and return the tokens that
    are now safe to emit (FIFO), so the integrator can emit delta[i-k] only after
    it has already inspected delta[i].

    With ``max_lookahead == 0`` (the default) this is a pure pass-through: the
    token just appended is immediately the oldest and is returned right away, so
    output is byte-identical to emitting the raw token. With ``max_lookahead == k``
    the window holds up to ``k`` tokens; once it would exceed ``k`` the oldest
    token is released. Returns ``[]`` while the window is still filling.

    ``signal`` is the :func:`feed_token` result for this token; it is accepted so
    the integrator always passes its inspection alongside the token, and so future
    intent-aware holds can be added without changing the call contract. It never
    alters pass-through (k=0) behavior.
    """
    state.pending.append(token)
    if len(state.pending) > state.max_lookahead:
        oldest = state.pending.popleft()
        if redact:
            masked, n = redact_span(oldest)
            state.redactions += n
            return [masked]
        return [oldest]
    return []


def flush_pending(state: InterceptorState, *, redact: bool = False) -> list[str]:
    """Drain every token still held in the lookahead window, in FIFO order,
    redacting each first when ``redact`` is set. Clears the window. Returns ``[]``
    when nothing is buffered (the k=0 steady state)."""
    if not state.pending:
        return []
    drained = list(state.pending)
    state.pending.clear()
    if redact:
        masked, n = _redact_each(drained)
        state.redactions += n
        return masked
    return drained


def interceptor_stop_sequences(state: InterceptorState) -> list[str]:
    """Provider-side stop sequences the interceptor wants injected: NONE (P2-1/D3).

    The old version emitted bare ``}`` / ``]`` for JSON formats and ``\\u0060\\u0060\\u0060``
    inside code blocks. A bare ``}`` stop halts the provider at the FIRST closing
    brace anywhere — a nested ``response_format`` object came back truncated and
    unparseable; a fence stop swallowed the closing fence and any prose after it
    (the incident's missing explanation). Structured output now ends client-side
    only, via the verified full-parse check in :func:`feed_token`
    (``json_structure_complete``), which sees the complete text before cutting.
    """
    return []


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
    # The byte OFFSET of each char in the whole stream (total_chars already includes
    # this token). JSON detection keys on where the "{" SITS, not on the running
    # total — a provider whose first delta is a 120-char chunk still opens with "{".
    token_start = state.total_chars - len(token)
    for offset, char in enumerate(token):
        char_position = token_start + offset
        state.content_chars += 1

        # String-aware brace/bracket counting (BYTE-4): a {, }, [ or ] inside a double-quoted JSON
        # string value (e.g. code in a "newString" field) is DATA, not structure, so it must not move
        # the depth counters or close the root. Mirrors the string-aware matcher at
        # byte_verifier/engine.py:1014-1015. The in_string / escape state is carried on ``state`` so a
        # string (or a backslash escape) that straddles a streamed-token boundary is handled correctly.
        # Code-block tokens already short-circuit structure tracking (the elif chain below is guarded on
        # ``not in_code_block``), so string-state only needs to advance outside a code fence.
        if not state.in_code_block:
            if state.in_string:
                if state.string_escape:
                    state.string_escape = False
                elif char == "\\":
                    state.string_escape = True
                elif char == '"':
                    state.in_string = False
                # Any other char inside a string (including {, }, [, ]) is data: skip structure.
                continue
            if char == '"':
                state.in_string = True
                continue

        # Fence parity flips inline (outside JSON strings), so structure chars later in
        # the SAME delta already see in_code_block - a whole fenced JSON block arriving
        # in one chunk can no longer arm the JSON terminator. The post-loop recount
        # stays as exact reconciliation.
        if char == "`":
            state.backtick_streak += 1
            if state.backtick_streak == 3:
                state.in_code_block = not state.in_code_block
                state.code_fence_count += 1
                state.backtick_streak = 0
            continue
        state.backtick_streak = 0

        if char == "{" and not state.in_code_block:
            state.brace_depth += 1
            if not state.json_detected and state.brace_depth == 1 and char_position < 40:
                state.json_detected = True
        elif char == "}" and not state.in_code_block:
            state.brace_depth = max(0, state.brace_depth - 1)
            if state.json_detected and state.brace_depth == 0 and char_position > 10:
                state.json_root_closed = True
        elif char == "[" and not state.in_code_block:
            state.bracket_depth += 1
            if not state.json_detected and state.bracket_depth == 1 and char_position < 40:
                state.json_detected = True
        elif char == "]" and not state.in_code_block:
            state.bracket_depth = max(0, state.bracket_depth - 1)
            if state.json_detected and state.bracket_depth == 0 and state.brace_depth == 0 and char_position > 10:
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
    if state.filler_candidate or state.filler_disabled or state.in_code_block:
        return
    window = "".join(state.tokens[-12:])
    for pattern in _FILLER_PATTERNS:
        match = pattern.search(window)
        if match:
            state.filler_detected = True
            state.filler_reason = match.group(0).strip().lower()[:40]
            state.filler_chars = len(window) - match.start()
            # D2: a filler phrase is a cut CANDIDATE only in the final stretch of a
            # KNOWN output budget — anywhere earlier it can head a legitimate closing
            # section ("In conclusion, ..."), so no candidate is armed and the stream
            # is rescanned if the phrasing recurs near the end. Position is measured
            # in CHARS (~4 per token): a delta is an arbitrary chunk, never a token.
            if (
                state.expected_budget_tokens > 0
                and state.total_chars >= _FILLER_BUDGET_POSITION * state.expected_budget_tokens * 4
            ):
                state.filler_candidate = True
                state.filler_trail = window[match.end():]
            return


def _track_candidates(state: InterceptorState, token: str) -> None:
    """Maintain the structural-cut candidate + the trailing-lookahead buffers (P2-1).

    A closed code fence ARMS a candidate; the cut itself is decided later by
    :func:`_structural_verdict` over the trail that accumulates here. A re-opened
    block voids the candidate (more content was coming). The filler trail mirrors
    the same pattern for :func:`_filler_verdict`."""
    if state.in_code_block:
        state.structural_candidate = False
        state.structural_trail = ""
    elif (
        not state.structural_cancelled
        and state.code_fence_count > 0
        and state.code_fence_count % 2 == 0
    ):
        if not state.structural_candidate:
            state.structural_candidate = True
            # The arming token may carry trailing text after the closing fence.
            state.structural_trail = token.rsplit("```", 1)[1] if "```" in token else ""
        else:
            state.structural_trail = (state.structural_trail + token)[-256:]
    if state.filler_candidate:
        state.filler_trail = (state.filler_trail + token)[-256:]


def _structural_verdict(state: InterceptorState) -> str:
    """Fire/cancel the fence-close candidate. Never terminates ON the fence (D1):
    the cut needs a low-information trail, and substantive trailing prose (the
    incident's cut explanation) cancels structural termination for the stream."""
    if state.structural_cancelled or not state.structural_candidate or state.in_code_block:
        return ""
    if state.intent_class in _NO_STRUCTURAL_TERMINATION_INTENTS:
        return ""
    if not (state.structural_complete and state.code_fence_count > 0 and state.code_fence_count % 2 == 0):
        return ""
    if len(_WORD_CHAR_RE.findall(state.structural_trail)) >= _TRAIL_WORD_CHARS:
        state.structural_cancelled = True
        state.structural_candidate = False
        state.structural_trail = ""
        return ""
    if len(state.structural_trail) >= _TRAIL_LOOKAHEAD_CHARS:
        return "code_structure_complete"
    return ""


def _filler_verdict(state: InterceptorState) -> str:
    """Fire/cancel the filler candidate (D2): only near the end of a KNOWN budget,
    never for long-form intents, and never with substantive content in the trail."""
    if state.filler_disabled or not state.filler_candidate or state.in_code_block:
        return ""
    if state.intent_class in _NO_FILLER_TERMINATION_INTENTS:
        return ""
    if _SUBSTANTIVE_TRAIL_RE.search(state.filler_trail):
        state.filler_disabled = True
        state.filler_candidate = False
        state.filler_trail = ""
        return ""
    if len(state.filler_trail) >= _FILLER_TRAIL_CHARS:
        return f"filler_detected:{state.filler_reason}"
    return ""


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
