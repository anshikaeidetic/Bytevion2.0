"""byte_image_router — tier selector for an image Q&A request.

5 tiers:

  0  fingerprint hit — answer reused from a prior identical image
  1  OCR-only — image is text-dense AND question is text-answerable
  2  cheap VLM with sweet-spot downscaled image
  3  strong VLM with larger sweet spot (when class needs spatial detail)
  4  cross-provider verifier ensemble (reuses byte_provider_arbitrage)

The orchestrator/provider_arb consumes the plan to pick a concrete
user-wired alias.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

OCR_TEXT_TERMS = (
    "what does it say",
    "what is written",
    "what's written",
    "whats written",
    "transcribe",
    "what text",
    "extract text",
    "ocr",
    "translate",
    "read the",
    "read ",
    "what does the text",
    "caption",
    "label",
    "text say",
    "text says",
    "text in",
    "title say",
    "title says",
    "heading say",
    "heading says",
    "what does the title",
    "say at the",
    "written at",
    "sign",
    "subtitle",
    "subtitles",
    "document",
    "writing",
    "handwritten",
    "printed",
    "typed",
)
SPATIAL_TERMS = (
    "where is",
    "where are",
    "left",
    "right",
    "top",
    "bottom",
    "above",
    "below",
    "next to",
    "behind",
    "in front of",
    "center",
    "middle",
    "corner",
    "corners",
    "edge",
    "edges",
    "side",
    "location",
    "positioned",
    "placed",
)
# Verbatim text-extraction intents: the ONLY ones where the raw OCR dump is a
# correct answer. A broader ocr_text question (translate/explain/classify the
# text) must still go to a VLM, not short-circuit to the OCR text.
VERBATIM_OCR_TERMS = (
    "what does it say",
    "what is written",
    "what's written",
    "whats written",
    "transcribe",
    "what text",
    "extract text",
    "ocr",
    "read the",
    "read ",
    "what does the text",
    "text say",
    "text says",
    "title say",
    "title says",
    "heading say",
    "heading says",
    "what does the title",
    "say at the",
    "written at",
)
COUNTING_TERMS = ("how many", "count the", "number of")
COMPARE_TERMS = ("compare", "difference", "differ", "versus", " vs ")
EMOTION_TERMS = ("emotion", "feeling", "mood", "expression", "looks like")
TIMEPOINT_RE = re.compile(r"\bbefore\b|\bafter\b|\bduring\b")


@dataclass(slots=True)
class ImageRoutePlan:
    enabled: bool
    reason: str
    tier: int = -1
    question_class: str = ""
    image_class: str = ""
    ocr_density: float = 0.0
    used_ocr_only_path: bool = False
    target_short_side_px: int = 768


def _is_verbatim_ocr(question: str) -> bool:
    lowered = (question or "").strip().lower()
    return any(term in lowered for term in VERBATIM_OCR_TERMS)


def classify_question(question: str) -> str:
    lowered = (question or "").strip().lower()
    if not lowered:
        return "summary"
    if any(term in lowered for term in OCR_TEXT_TERMS):
        return "ocr_text"
    if any(term in lowered for term in COUNTING_TERMS):
        return "counting"
    if any(term in lowered for term in SPATIAL_TERMS):
        return "spatial"
    if any(term in lowered for term in COMPARE_TERMS):
        return "compare"
    if any(term in lowered for term in EMOTION_TERMS):
        return "emotion"
    if TIMEPOINT_RE.search(lowered):
        return "narrative"
    return "summary"


def select_tier(
    *,
    question: str,
    image_class: str,
    ocr_density: float,
    fingerprint_hit: bool,
) -> ImageRoutePlan:
    qclass = classify_question(question)

    if fingerprint_hit:
        return ImageRoutePlan(
            enabled=True,
            reason="fingerprint_hit",
            tier=0,
            question_class=qclass,
            image_class=image_class,
            ocr_density=ocr_density,
            used_ocr_only_path=False,
            target_short_side_px=0,
        )

    # Tier 1 — OCR is enough. Text-dense image + VERBATIM extraction intent only.
    # A broader ocr_text question (translate/explain/classify) needs the VLM, so
    # returning the raw OCR dump for it would be a wrong answer.
    if qclass == "ocr_text" and _is_verbatim_ocr(question) and ocr_density >= 4.0 and image_class in {"document", "ui", "screenshot", "chart"}:
        return ImageRoutePlan(
            enabled=True,
            reason="ocr_only_sufficient",
            tier=1,
            question_class=qclass,
            image_class=image_class,
            ocr_density=ocr_density,
            used_ocr_only_path=True,
            target_short_side_px=0,
        )

    # Tier 3 — questions that depend on fine spatial / counting detail need
    # the larger sweet spot and a stronger model.
    if qclass in {"counting", "spatial", "compare"} and image_class in {"photo", "diagram", "chart", "ui", "screenshot"}:
        return ImageRoutePlan(
            enabled=True,
            reason="spatial_detail_needed",
            tier=3,
            question_class=qclass,
            image_class=image_class,
            ocr_density=ocr_density,
            used_ocr_only_path=False,
            target_short_side_px=896,
        )

    # Tier 2 — default cheap-VLM path with sweet-spot downscaled image.
    return ImageRoutePlan(
        enabled=True,
        reason="default_cheap_vlm",
        tier=2,
        question_class=qclass,
        image_class=image_class,
        ocr_density=ocr_density,
        used_ocr_only_path=False,
        target_short_side_px=512,
    )
