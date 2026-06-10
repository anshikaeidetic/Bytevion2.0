"""byte_voice_rescorer — flagged-window rescore via the user's chat alias.

When the confidence gate flags segments (`needs_rescore`), the escalate
endpoint asks the user's wired chat alias to re-read ONLY the flagged
windows (each with one neighbor of context per side) and return strict-JSON
corrections. Charges only for the flagged windows, never the whole
transcript.

This module is pure logic — prompt assembly and correction application.
The provider call, persistence, and metering live in the endpoint
orchestration (`byte_api.media_routes._voice_escalate_impl`), mirroring the
video Q&A split.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .clean import SegmentLike

_PROMPT_HEADER = (
    "You are verifying an automatic speech transcript. The numbered segments below include "
    "low-confidence segments (marked NEEDS_REVIEW) plus their immediate neighbors for context.\n"
    "For each NEEDS_REVIEW segment decide the most likely intended text: fix mis-heard words, keep "
    "already-correct text unchanged, and never invent content that is not plausibly in the audio.\n"
    'Reply with STRICT JSON only: {"corrections": [{"seq": <int>, "text": "<corrected text>"}]}. '
    "Include an entry ONLY for NEEDS_REVIEW segments whose text should change; reply "
    '{"corrections": []} when everything is already correct.'
)


@dataclass(slots=True)
class RescoreOutcome:
    """Result of applying a rescore response: the full segment list (corrections
    applied to flagged seqs only), which seqs changed, and whether the raw
    response parsed at all."""

    segments: list[SegmentLike]
    changed_seqs: tuple[int, ...]
    parsed: bool
    reason: str


def build_rescore_prompt(segments: list[SegmentLike], flagged_seqs: list[int], *, context_radius: int = 1) -> str:
    """Render the flagged windows: each flagged segment ± `context_radius` neighbors.

    Segments outside every window are omitted entirely — that is the cost contract
    (the prompt covers flagged windows, not the transcript)."""
    flagged = set(flagged_seqs)
    ordered = sorted(segments, key=lambda seg: seg.seq)
    include: set[int] = set()
    for index, segment in enumerate(ordered):
        if segment.seq in flagged:
            low = max(0, index - context_radius)
            high = min(len(ordered) - 1, index + context_radius)
            include.update(range(low, high + 1))
    lines = [_PROMPT_HEADER, "", "Segments:"]
    for index in sorted(include):
        segment = ordered[index]
        marker = " NEEDS_REVIEW" if segment.seq in flagged else ""
        lines.append(f'seq {segment.seq} [{segment.start_ms}-{segment.end_ms}ms]{marker}: "{segment.text}"')
    return "\n".join(lines)


def _first_json_object(raw: str) -> dict[str, Any] | None:
    """Lenient extraction: the first balanced ``{...}`` substring that parses as a JSON object.

    Models often wrap JSON in prose or code fences; scanning for the first balanced
    object tolerates both. Returns None when nothing parses."""
    text = raw or ""
    start = text.find("{")
    while start != -1:
        depth = 0
        for end in range(start, len(text)):
            char = text[end]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json.loads(text[start : end + 1])
                    except (TypeError, ValueError):
                        break
                    return parsed if isinstance(parsed, dict) else None
        start = text.find("{", start + 1)
    return None


def apply_corrections(segments: list[SegmentLike], flagged_seqs: list[int], raw_response: str) -> RescoreOutcome:
    """Apply model corrections to the flagged segments only. Never raises.

    - corrections for non-flagged or unknown seqs are ignored;
    - empty / identical replacement text is a no-op;
    - a malformed response yields the original segments with ``parsed=False``."""
    flagged = set(flagged_seqs)
    out = [SegmentLike(seq=seg.seq, start_ms=seg.start_ms, end_ms=seg.end_ms, text=seg.text, confidence=seg.confidence) for seg in segments]
    payload = _first_json_object(raw_response)
    if payload is None:
        return RescoreOutcome(segments=out, changed_seqs=(), parsed=False, reason="rescore_response_unparseable")
    corrections = payload.get("corrections")
    if not isinstance(corrections, list):
        return RescoreOutcome(segments=out, changed_seqs=(), parsed=False, reason="rescore_corrections_missing")
    by_seq = {seg.seq: seg for seg in out}
    changed: set[int] = set()
    for entry in corrections:
        if not isinstance(entry, dict):
            continue
        try:
            seq = int(entry.get("seq"))
        except (TypeError, ValueError):
            continue
        if seq not in flagged:
            continue
        segment = by_seq.get(seq)
        if segment is None:
            continue
        text = str(entry.get("text") or "").strip()
        if not text or text == segment.text:
            continue
        segment.text = text
        changed.add(seq)
    reason = "rescored" if changed else "verified_no_changes"
    return RescoreOutcome(segments=out, changed_seqs=tuple(sorted(changed)), parsed=True, reason=reason)
