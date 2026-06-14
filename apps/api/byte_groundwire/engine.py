"""Byte Groundwire — typed anchor grounding for gateway-injected sources (Pillar 3, round 2).

THE PROBLEM (the production incident, content side): when Byte injects a document into a
prompt (dense digest, distilled sections, full splice), the model's answer can corrupt the
source's load-bearing SPANS — "1.5 weeks" becomes "one unit of time", "$4.2M" becomes
"4.2", a date loses its day. The verifier judges claims; nothing protects the literal
figures of the source the gateway itself injected.

THE MECHANISM (three stateless stages, all pure-Python):

1. ANCHOR SET — :func:`extract_anchor_set` pulls a typed, bounded set of anchors from the
   INJECTED source text only (never the user's words): number+unit figures, money figures,
   dates, and code-shaped identifiers. Each anchor keeps its exact source span.

2. CONTRACT — :func:`grounding_contract` renders one suffix instruction (≤ ~120 tokens)
   listing the anchors verbatim: "copy these exactly when you reference them". It rides as
   a SYSTEM message, which the compressor never touches (system role is not compressible),
   so the contract cannot itself be pruned away.

3. AUDIT + RESTORE — :func:`audit_answer` flags REFERENCED-anchor corruption only: the
   answer mentions an anchor's mantissa but drops its unit, or shifts its magnitude. It
   never demands the answer cite every anchor (an answer that ignores a figure is not
   corrupt). :func:`restore_anchor_spans` is the free repair rung (rung-0g): a violation
   whose corrupted span maps to exactly ONE source anchor (the uniqueness rule) is
   replaced by the exact source span. The caller re-verifies the restored answer in full
   and keeps it only on a clean pass — repair_status "repaired_grounding", cost 0.

HONESTY: Groundwire never emits savings. The contract tokens ride tokens_in as real spend
(an honest negative); the win is measured accuracy (verifier pass-rate) on grounded work.

Shadow-first: BYTE_GROUNDWIRE_MODE defaults to "shadow" (extract + audit + log, never
inject or mutate); "active" enables the contract suffix and the restore rung. The org
column ``grounding_contract_enabled`` (migration 0106) is the per-org opt-out.

Kill criterion (measured): any restore that survives re-verification but is judged a
false correction (verified wrong-fact injection) — tracked as restore keep-rate; below
0.98 the layer is demoted to shadow.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_UNIT_WORD = r"[A-Za-z][A-Za-z/%-]{0,11}"
# A figure WITH its unit word ("1.5 weeks", "4096 tokens", "99.9% uptime").
_NUMBER_UNIT_RE = re.compile(r"\b(\d[\d,]*(?:\.\d+)?%?)\s+(" + _UNIT_WORD + r")\b")
# Money with currency symbol + optional magnitude suffix ("$4.2M", "€3bn").
_MONEY_RE = re.compile(r"[$€£¥₹]\s?\d[\d,]*(?:\.\d+)?\s?(?:[KkMmBbTt][nN]?(?![A-Za-z]))?")
# ISO and slash dates.
_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b")
# Code-shaped identifiers (snake_case / dotted.paths / UPPER_CASE constants).
_IDENT_RE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b|\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b")

# Unit words that are function words, not units (mirrors the compressor guard).
_UNIT_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "but", "by", "for", "from", "if", "in", "is", "it",
    "more", "of", "off", "on", "or", "out", "over", "than", "the", "then", "to", "was", "were",
    "with", "per", "each", "every",
})

_MAX_ANCHORS = 24
_CONTRACT_TOKEN_BUDGET = 120


@dataclass(frozen=True)
class GroundAnchor:
    kind: str          # "number_unit" | "money" | "date" | "identifier"
    span: str          # the EXACT source span
    mantissa: str      # the bare numeric token ("1.5", "4.2") — "" for identifiers


@dataclass(frozen=True)
class GroundViolation:
    kind: str          # "unit_stripped" | "magnitude_mismatch"
    anchor: GroundAnchor
    found: str         # the corrupted span in the answer
    # The exact character offset of ``found`` in the audited answer. Restore anchors the rewrite
    # here, not at the first textual occurrence, so a correct earlier mention of the same span is
    # never clobbered. -1 means unknown (restore then falls back to a single-occurrence replace).
    start: int = -1
    end: int = -1


@dataclass(frozen=True)
class GroundwirePolicy:
    mode: str = "shadow"          # off | shadow | active
    org_enabled: bool = True

    @property
    def engaged(self) -> bool:
        return self.mode in {"shadow", "active"} and self.org_enabled

    @property
    def active(self) -> bool:
        return self.mode == "active" and self.org_enabled


def _mantissa(token: str) -> str:
    cleaned = token.replace(",", "").lstrip("$€£¥₹ ").rstrip("%")
    match = re.match(r"\d+(?:\.\d+)?", cleaned)
    return match.group(0) if match else ""


def extract_anchor_set(source_text: str, *, max_anchors: int = _MAX_ANCHORS) -> list[GroundAnchor]:
    """The typed anchor set of an INJECTED source. Bounded, deduped, source-ordered."""
    if not source_text:
        return []
    anchors: list[GroundAnchor] = []
    seen: set[str] = set()

    def add(kind: str, span: str, mantissa: str) -> None:
        cleaned = span.strip()
        if not cleaned or cleaned in seen or len(anchors) >= max_anchors:
            return
        seen.add(cleaned)
        anchors.append(GroundAnchor(kind=kind, span=cleaned, mantissa=mantissa))

    for match in _MONEY_RE.finditer(source_text):
        add("money", match.group(0), _mantissa(match.group(0)))
    for match in _DATE_RE.finditer(source_text):
        add("date", match.group(0), "")
    for match in _NUMBER_UNIT_RE.finditer(source_text):
        unit = match.group(2)
        if unit.lower() in _UNIT_STOPWORDS:
            continue
        add("number_unit", match.group(0), match.group(1).replace(",", ""))
    for match in _IDENT_RE.finditer(source_text):
        add("identifier", match.group(0), "")
    return anchors


def grounding_contract(anchors: list[GroundAnchor], *, budget_tokens: int = _CONTRACT_TOKEN_BUDGET) -> str:
    """One suffix instruction listing the anchors verbatim. Empty when nothing to ground."""
    if not anchors:
        return ""
    header = "[Byte grounding] When referencing the attached source, copy these spans exactly (value, unit, and magnitude): "
    budget_chars = budget_tokens * 4
    parts: list[str] = []
    used = len(header)
    for anchor in anchors:
        piece = f'"{anchor.span}"'
        if used + len(piece) + 2 > budget_chars:
            break
        parts.append(piece)
        used += len(piece) + 2
    if not parts:
        return ""
    return header + ", ".join(parts) + "."


def audit_answer(answer: str, anchors: list[GroundAnchor]) -> list[GroundViolation]:
    """REFERENCED-anchor corruption only.

    A violation needs the answer to MENTION the anchor's mantissa (so the model was
    talking about that figure) while the exact source span is absent:
      * number_unit: the bare mantissa appears without its unit word adjacent
        ("in 1.5" / "1.5 units of time" where the source said "1.5 weeks").
      * money: the mantissa appears without the currency symbol or without the
        magnitude suffix ("4.2" or "4.2 M" where the source said "$4.2M").
    EVERY occurrence of the mantissa is audited: when ANY occurrence carries the
    unit (spaced, hyphenated, glued, or singular/plural variant), the anchor is
    not corrupted. Dates and identifiers are exact-presence spans: an answer
    either carries them or does not reference them — there is no partial form to
    confuse, so they are never flagged (the contract still instructs exact copying).
    """
    if not answer or not anchors:
        return []
    violations: list[GroundViolation] = []
    for anchor in anchors:
        if anchor.kind not in {"number_unit", "money"} or not anchor.mantissa:
            continue
        if anchor.span in answer:
            continue
        # The answer must reference the mantissa as a standalone figure.
        mantissa_re = re.compile(r"(?<![\d.])" + re.escape(anchor.mantissa) + r"(?![\d.])")
        matches = list(mantissa_re.finditer(answer))
        if not matches:
            continue
        if anchor.kind == "number_unit":
            unit = anchor.span.split()[-1]
            if any(_unit_adjacent(answer[m.end(): m.end() + 16], unit) for m in matches):
                continue  # the unit survived at some occurrence — not a corruption
            found = matches[0]
            span = _found_span(answer, found.start(), found.end())
            violations.append(GroundViolation(kind="unit_stripped", anchor=anchor, found=span, start=found.start(), end=found.start() + len(span)))
        else:  # money
            suffix = re.sub(r"^[$€£¥₹]\s?[\d,.]+", "", anchor.span).strip()
            if any(_money_intact(answer, m, suffix) for m in matches):
                continue
            found = matches[0]
            span = _found_span(answer, found.start(), found.end())
            violations.append(GroundViolation(kind="magnitude_mismatch", anchor=anchor, found=span, start=found.start(), end=found.start() + len(span)))
    return violations


def _money_intact(answer: str, match: re.Match[str], suffix: str) -> bool:
    """Currency symbol survived before the mantissa AND the magnitude suffix (when
    the source had one) survived after — spaced, hyphenated, or glued."""
    before = answer[max(0, match.start() - 2): match.start()]
    if not any(symbol in before for symbol in "$€£¥₹"):
        return False
    window = answer[match.end(): match.end() + 16]
    return not suffix or bool(re.match(r"[\s-]?" + re.escape(suffix), window, re.IGNORECASE))


def _unit_adjacent(window: str, unit: str) -> bool:
    """Unit carried right after the mantissa — spaced, hyphenated, or glued, with a
    singular/plural tail tolerance ("week"/"weeks")."""
    base = unit[:-1] if unit.lower().endswith("s") else unit
    return bool(re.match(r"[\s-]?" + re.escape(base) + r"s?\b", window, re.IGNORECASE))


def _found_span(answer: str, start: int, end: int) -> str:
    """The corrupted span: the mantissa plus its trailing word — including glued or
    hyphenated suffixes ("4.2M", "1.5-week") so a restore replaces the WHOLE shape
    and can never emit "4.2MM" / "1.5 weeks-week"."""
    tail = re.match(r"[\s-]*[A-Za-z][A-Za-z/-]{0,11}", answer[end: end + 16])
    return answer[start: end + (tail.end() if tail else 0)]


def restore_anchor_spans(answer: str, violations: list[GroundViolation]) -> tuple[str, int]:
    """Rung-0g: replace each corrupted span with its exact source span — UNIQUENESS rule.

    A restore happens only when the violation's mantissa maps to exactly ONE anchor among
    the violations (two source figures sharing a mantissa are ambiguous: restoring would
    guess). Returns (restored_answer, n_restored). Pure string surgery, cost 0; the caller
    must fully re-verify and keep the result only on a clean pass.
    """
    if not violations:
        return answer, 0
    by_mantissa: dict[str, list[GroundViolation]] = {}
    for violation in violations:
        by_mantissa.setdefault(violation.anchor.mantissa, []).append(violation)
    restorable = [group[0] for mantissa, group in by_mantissa.items() if mantissa and len(group) == 1]
    restored = answer
    count = 0
    # Apply at the AUDITED offset, highest first so each replacement leaves the earlier offsets
    # valid (replacement length differs from the corrupted span). The slice must still equal the
    # span we audited; otherwise fall back to a unique-occurrence replace, and never guess.
    for violation in sorted(restorable, key=lambda v: v.start, reverse=True):
        if not violation.found:
            continue
        if violation.start >= 0 and restored[violation.start: violation.end] == violation.found:
            restored = restored[: violation.start] + violation.anchor.span + restored[violation.end:]
            count += 1
        elif restored.count(violation.found) == 1:
            restored = restored.replace(violation.found, violation.anchor.span, 1)
            count += 1
    return restored, count


__all__ = [
    "GroundAnchor",
    "GroundViolation",
    "GroundwirePolicy",
    "audit_answer",
    "extract_anchor_set",
    "grounding_contract",
    "restore_anchor_spans",
]
