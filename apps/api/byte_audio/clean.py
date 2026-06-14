"""byte_voice_clean — rule-based hallucination + repetition filter.

Some providers (especially older Whisper-class models) emit looped or
fixed-string hallucinations on silence ("Thanks for watching", repeated
words, etc.). This module screens segments by heuristic rules — no ML —
and marks the offenders so `byte_voice_intake` drops them before they
land in the persisted transcript.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_REPETITION = re.compile(r"\b(\w{2,})\b(?:\s+\1\b){2,}", re.IGNORECASE)
_KNOWN_FIXED_LOOPS = (
    "thanks for watching",
    "thank you for watching",
    "subscribe to my channel",
    "music plays",
    "applause",
)


@dataclass(slots=True)
class SegmentLike:
    seq: int
    start_ms: int
    end_ms: int
    text: str
    confidence: float


@dataclass(slots=True)
class CleanResult:
    kept: list[SegmentLike]
    dropped: list[SegmentLike]
    hallucination_score: float  # 0.0 = clean; 1.0 = everything was hallucinated


def _is_repetition(text: str) -> bool:
    return bool(_REPETITION.search(text))


def _is_known_fixed_loop(text: str) -> bool:
    lowered = text.strip().lower()
    if not lowered:
        return False
    return any(marker in lowered for marker in _KNOWN_FIXED_LOOPS)


def clean(segments: list[SegmentLike], *, silence_spans_ms: list[tuple[int, int]] | None = None) -> CleanResult:
    """Drop segments that look like provider hallucinations.

    A segment is dropped when (a) its text contains a 3+-word repetition,
    (b) it matches a known fixed-loop phrase, or (c) it is entirely within
    a known silence span (when `silence_spans_ms` is supplied).
    """

    kept: list[SegmentLike] = []
    dropped: list[SegmentLike] = []
    silence_spans = silence_spans_ms or []
    considered = 0  # non-empty segments only — the hallucination_score denominator

    for segment in segments:
        text = (segment.text or "").strip()
        if not text:
            # An empty segment is not transcript content and is not a
            # hallucination — drop it silently without skewing the score.
            continue
        considered += 1
        if _is_repetition(text) or _is_known_fixed_loop(text):
            dropped.append(segment)
            continue
        if _is_inside_any_silence(segment.start_ms, segment.end_ms, silence_spans):
            dropped.append(segment)
            continue
        kept.append(segment)

    score = len(dropped) / considered if considered else 0.0
    return CleanResult(kept=kept, dropped=dropped, hallucination_score=score)


def _is_inside_any_silence(start_ms: int, end_ms: int, spans: list[tuple[int, int]]) -> bool:
    # Contract: drop only when the segment is ENTIRELY within a silence span.
    return any(span_start <= start_ms and end_ms <= span_end for span_start, span_end in spans)
