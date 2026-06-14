"""Byte faithfulness guard — decide whether a compressed prompt still carries the original's
meaning, so the savings cap can be lifted past the old flat 62%-keep floor without dropping
answer-bearing content.

Two tiers, both pure-Python and deterministic:
  - T0 ratio floor: the compressed text must keep at least ``min_keep_ratio`` of the original
    tokens (a per-content-type floor the caller picks — prose can go lower than RAG/history).
  - T-entity retention: salient anchors extracted from the original — numbers, URLs, quoted
    strings, and code-style identifiers — must survive in the compressed text. This catches
    *meaning* loss the token-count check cannot (dropping the one sentence with the answer's
    number/name still passes a ratio check).

The caller backs off one step (keeps more) on a failed verdict rather than reverting wholesale.
Structural content (code/JSON/tables) is already protected upstream by the segmenter, so the
guard focuses on prose anchors.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

# Fraction of original anchors that must survive for the compression to be judged faithful.
_ENTITY_RETENTION_FLOOR = 0.9
# P2-3 (D9): with this few anchors, every single one is load-bearing — the 10% loss
# allowance only makes sense over a large anchor population.
_STRICT_RETENTION_MAX_ANCHORS = 20

_URL_RE = re.compile(r"https?://\S+")
_QUOTED_RE = re.compile(r"\"[^\"\n]{1,80}\"|'[^'\n]{1,80}'")
_NUMBER_RE = re.compile(r"\d[\d,.]*\d|\d")
# snake_case, CamelCase, or ALL-CAPS acronyms — the identifier shapes that carry meaning in prose.
_IDENT_RE = re.compile(r"\b[a-z]+_[a-z0-9_]+\b|\b[A-Za-z]*[a-z][A-Z][A-Za-z]*\b|\b[A-Z]{2,}\b")
# A figure WITH its trailing unit word is ONE anchor ("1.5 weeks", "4096 tokens", "99.9% uptime"):
# compression that keeps the number but drops its unit produced the incident's unitless duration
# ("in 1.5" → "one unit of time"). Function words after a number are not units and are filtered.
_NUMBER_UNIT_RE = re.compile(r"\d[\d,.]*%?\s+[A-Za-z][A-Za-z/-]{0,11}\b")
_UNIT_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "but", "by", "for", "from", "if", "in", "is", "it",
    "more", "of", "off", "on", "or", "out", "over", "than", "the", "then", "to", "was", "were", "with",
})
# P2-3 (D9): proper names ("Lakshay Sethi", "Kae Capital") — a capitalized run of two+
# words mid-prose is somebody/something the answer will be about.
_NAME_RE = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b")
# P2-3 (D9): a dropped negation FLIPS meaning ("do not deploy" -> "deploy"). The negation
# is anchored WITH its target words so survival means the negated statement survived.
_NEGATION_RE = re.compile(
    r"\b(?:not|never|no longer|without|unless|except|cannot|can't|don't|doesn't|won't|"
    r"shouldn't|mustn't|must not|do not|does not)\s+\w+(?:\s+\w+)?",
    re.IGNORECASE,
)


@dataclass(slots=True)
class GuardVerdict:
    ok: bool
    state: str                              # "held" | "ratio_floor" | "entity_loss"
    score: float                            # entity retention in [0,1]
    missing: list[str] = field(default_factory=list)


def _anchors(text: str) -> list[str]:
    found: list[str] = []
    for rx in (_URL_RE, _QUOTED_RE, _NUMBER_UNIT_RE, _NUMBER_RE, _IDENT_RE, _NAME_RE, _NEGATION_RE):
        for m in rx.finditer(text):
            anchor = m.group(0)
            if rx is _NUMBER_UNIT_RE and anchor.split()[-1].lower() in _UNIT_STOPWORDS:
                continue
            found.append(anchor)
    seen: set[str] = set()
    ordered: list[str] = []
    for a in found:
        if a not in seen:
            seen.add(a)
            ordered.append(a)
    return ordered


def _retained(anchor: str, compressed: str) -> bool:
    # Substring containment falsely passes a load-bearing short anchor when it survives only
    # as a fragment of an unrelated token ("5" inside "2025", "id" inside "video"). Require a
    # boundary-delimited occurrence, guarding each END of the anchor by what abuts it there: a
    # numeric edge must not be flanked by a digit/decimal point, a word edge must sit on a word
    # boundary. (A number+unit anchor like "4096 tokens" has a numeric head and a word tail, so
    # the guards differ per end.) Quoted spans / URLs carry their own delimiters -> plain match.
    if not anchor:
        return True
    head, tail = anchor[0], anchor[-1]
    if not (head.isalnum() or head in "+-"):
        return anchor in compressed
    lead = r"(?<![\d.])" if (head.isdigit() or head in "+-") else r"(?<!\w)"
    trail = r"(?!\d)(?!\.\d)" if tail.isdigit() else (r"(?!\w)" if tail.isalnum() else "")
    return re.search(lead + re.escape(anchor) + trail, compressed) is not None


def faithfulness(
    original: str,
    compressed: str,
    *,
    min_keep_ratio: float,
    count_tokens: Callable[[str], int],
) -> GuardVerdict:
    """Judge whether ``compressed`` faithfully preserves ``original``. ``count_tokens`` is the real
    tokenizer (so the ratio is accurate). ``min_keep_ratio`` is the per-content-type floor."""
    original_tokens = count_tokens(original)
    if original_tokens <= 0:
        return GuardVerdict(True, "held", 1.0, [])
    ratio = count_tokens(compressed) / original_tokens

    anchors = _anchors(original)
    missing = [a for a in anchors if not _retained(a, compressed)]
    retention = 1.0 - (len(missing) / len(anchors)) if anchors else 1.0
    # P2-3 (D9): a sparse prompt (<= 20 anchors) keeps EVERY anchor — there is no
    # crowd for the 10% loss allowance to hide in.
    retention_floor = 1.0 if len(anchors) <= _STRICT_RETENTION_MAX_ANCHORS else _ENTITY_RETENTION_FLOOR

    if ratio < min_keep_ratio:
        return GuardVerdict(False, "ratio_floor", round(min(retention, ratio), 4), missing)
    if retention < retention_floor:
        return GuardVerdict(False, "entity_loss", round(retention, 4), missing)
    return GuardVerdict(True, "held", round(retention, 4), missing)


__all__ = ["GuardVerdict", "faithfulness"]
