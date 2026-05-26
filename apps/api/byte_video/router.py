"""byte_video_router — tier selector for a video Q&A request.

Inputs: preflight probe + scene/chapter index + question text.
Output: a `VideoRoutePlan` naming the tier (0-4), the question class, and
the rough provider hint. The orchestrator/provider_arb consumes the plan
to pick a concrete user-wired alias.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

SUMMARY_TERMS = ("summarize", "summary", "overview", "tl;dr", "what is this about", "main idea")
QUOTE_TERMS = ("what did", "say", "mention", "quote", "speaker")
OCR_TERMS = ("slide", "title", "caption", "text on", "what does it say", "shown on screen", "label")
MOTION_TERMS = ("happens", "in what order", "when does", "transition", "scene", "action")
TIMEPOINT_RE = re.compile(r"\bat\s+(\d{1,2}):(\d{2})\b|\bminute\s+\d+\b|\bsecond\s+\d+\b")


@dataclass(slots=True)
class VideoRoutePlan:
    enabled: bool
    reason: str
    tier: int = -1
    question_class: str = ""
    transcript_confidence: float = 0.0
    ocr_density: float = 0.0
    motion_density: float = 0.0
    frames_uploaded_estimate: int = 0


def classify_question(question: str) -> str:
    lowered = (question or "").strip().lower()
    if not lowered:
        return "summary"
    if any(term in lowered for term in OCR_TERMS):
        return "ocr"
    if any(term in lowered for term in MOTION_TERMS):
        return "motion"
    if TIMEPOINT_RE.search(lowered):
        return "timepoint"
    if any(term in lowered for term in SUMMARY_TERMS):
        return "summary"
    if any(term in lowered for term in QUOTE_TERMS):
        return "quote"
    return "visual"


def select_tier(
    *,
    question: str,
    transcript_confidence: float,
    ocr_density: float,
    motion_density: float,
    scene_count: int,
    scene_span_ms: int,
) -> VideoRoutePlan:
    qclass = classify_question(question)

    # Tier 1 — transcript-only. Best-case: a summary or quote question on a
    # video whose transcript is high-confidence, low-OCR, low-motion.
    if qclass in {"summary", "topic", "quote", "speaker"} and transcript_confidence >= 0.85 and ocr_density < 0.10 and motion_density < 0.20:
        return VideoRoutePlan(
            enabled=True,
            reason="transcript_sufficient",
            tier=1,
            question_class=qclass,
            transcript_confidence=transcript_confidence,
            ocr_density=ocr_density,
            motion_density=motion_density,
            frames_uploaded_estimate=0,
        )

    # Tier 2 — small VLM with ≤4 keyframes when the question is visual/OCR
    # and no motion-critical span is at stake.
    if qclass in {"visual", "ocr"} and scene_count <= 3 and motion_density < 0.40:
        return VideoRoutePlan(
            enabled=True,
            reason="small_vlm_window",
            tier=2,
            question_class=qclass,
            transcript_confidence=transcript_confidence,
            ocr_density=ocr_density,
            motion_density=motion_density,
            frames_uploaded_estimate=min(4, scene_count * 2),
        )

    # Tier 3 — short-clip upload when motion matters or the answer is
    # genuinely temporal. Bound at the GOP-aligned ≤30 s slice elsewhere.
    if motion_density >= 0.5 or qclass in {"motion", "timepoint"} or scene_span_ms <= 30_000:
        return VideoRoutePlan(
            enabled=True,
            reason="short_segment_upload",
            tier=3,
            question_class=qclass,
            transcript_confidence=transcript_confidence,
            ocr_density=ocr_density,
            motion_density=motion_density,
            frames_uploaded_estimate=min(6, scene_count * 3),
        )

    return VideoRoutePlan(
        enabled=True,
        reason="default_small_vlm",
        tier=2,
        question_class=qclass,
        transcript_confidence=transcript_confidence,
        ocr_density=ocr_density,
        motion_density=motion_density,
        frames_uploaded_estimate=4,
    )
