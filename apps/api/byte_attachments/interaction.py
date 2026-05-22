"""Classify how a question relates to its attachments.

extraction     -- the answer is a fact present, more or less verbatim, in the
                  document; a cheap model that can read it is enough.
synthesis      -- the answer requires reasoning across the document.
transformation -- the answer is a re-shaped version of the input.

Deterministic, no model call -- it runs in the request's planning window.
"""

from __future__ import annotations

from dataclasses import dataclass

from .engine import CanonicalDocument
from .optimizer import _query_signal, _score_sections

_EXTRACTION_CUES = (
    "what is", "what are", "what was", "find", "list ", "extract", "when ", "who ",
    "where ", "how many", "how much", "value of", "the date", "the name", "look up", "which ",
)
_SYNTHESIS_CUES = (
    "explain", "why ", "compare", "summarize", "summarise", "analyze", "analyse",
    "implication", "overall", "across", "trade-off", "tradeoff", "evaluate", "assess", "how does",
)
_TRANSFORMATION_CUES = (
    "rewrite", "convert", "translate", "reformat", "to json", "to csv", "to a table",
    "refactor", "rephrase", "turn this into", "format as",
)

_STRUCTURED_KINDS = frozenset({"table", "data", "spreadsheet", "notebook"})


@dataclass(frozen=True)
class InteractionClass:
    kind: str  # "extraction" | "synthesis" | "transformation"
    anchor_strength: float
    doc_structure_score: float
    confidence: float


def _doc_structure_score(documents: list[CanonicalDocument]) -> float:
    if not documents:
        return 0.0
    structured = 0.0
    for document in documents:
        if document.file_kind in _STRUCTURED_KINDS:
            structured += 1.0
        elif len(document.sections) >= 6 and all(section.title.strip() for section in document.sections):
            structured += 0.6
    return min(1.0, structured / len(documents))


def _anchor_strength(question: str, documents: list[CanonicalDocument]) -> float:
    query_terms, phrases = _query_signal(question)
    best = 0.0
    for document in documents:
        if document.sections:
            scores = _score_sections(document.sections, query_terms, phrases)
            if scores:
                best = max(best, max(scores))
    return min(1.0, best / 6.0)


def classify_interaction(question: str, documents: list[CanonicalDocument]) -> InteractionClass:
    """Label a (question x documents) request -- deterministic, no model call."""
    lowered = " " + question.lower().strip() + " "
    structure = _doc_structure_score(documents)
    anchor = _anchor_strength(question, documents)
    transformation_hit = any(cue in lowered for cue in _TRANSFORMATION_CUES)
    extraction_hit = any(cue in lowered for cue in _EXTRACTION_CUES)
    synthesis_hit = any(cue in lowered for cue in _SYNTHESIS_CUES)
    if transformation_hit:
        kind, confidence = "transformation", 0.8
    elif synthesis_hit and not (extraction_hit and anchor > 0.5):
        kind, confidence = "synthesis", 0.7
    elif extraction_hit and anchor > 0.0:
        kind, confidence = "extraction", min(1.0, 0.6 + 0.4 * anchor)
    else:
        kind = "extraction" if anchor >= 0.4 else "synthesis"
        confidence = 0.5
    return InteractionClass(kind=kind, anchor_strength=anchor, doc_structure_score=structure, confidence=confidence)
