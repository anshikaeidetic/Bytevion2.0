"""Byte Lexicon — verified-motif macro compression: the model writes [[byte:m1]], the
gateway pays for two tokens and ships the full verified sentence.

THE PROBLEM: recurring workloads (boilerplate reports, contract sections, runbook
answers) regenerate the same sentences across answers, and every regeneration bills
output tokens for text the gateway has already shipped — and already VERIFIED — many
times.

THE MECHANISM:

1. MINE — :func:`mine_motifs` shingles VERIFIED answers (sentence-level, normalized)
   per scope; a motif is a sentence recurring >= 3 times, 30..400 chars, carrying no
   secrets/PII shape. Bounded per scope.

2. OFFER — :func:`offer_block` renders "[Byte macros]" naming at most THREE motifs:
   "where your answer would contain exactly this sentence, write [[byte:m1]] instead".
   EV gate: the offer's token cost must be under the expected expansion saving
   (motif tokens x historical use-rate).

3. EXPAND — :func:`expand_macros` replaces [[byte:mN]] with the motif text BEFORE
   verification, caching, and billing-side token accounting, so the verifier judges
   the FULL answer and the customer reads normal prose. ``lexicon_expanded_tokens``
   is stamped on the request so the compare divergence guard can subtract
   gateway-authored expansion from any cross-lane token math (it is Byte-authored
   text, not model savings to credit twice).

HONESTY: the saving is provider-bill REAL — the model simply emitted fewer output
tokens. It appears as ONE typed attribution row (the natural smaller tokens_out),
never as a separate ledger credit (that would double-count). Unexpanded macros that
survive to the answer are a hard failure -> the whole answer is re-generated... never
shipped with raw markers (the caller enforces: any unexpanded marker => treat as
verification failure).

Shadow-first: BYTE_LEXICON_MODE defaults to "shadow" (mine + log would-offer, never
offer or expand). Org column ``lexicon_macros_enabled`` (0106). Per-scope COMPLIANCE
EWMA (:func:`fold_compliance`): a model that ignores offers (< 0.4 use-rate) delists
the scope — the offer tokens were pure waste there.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

_MARKER_RE = re.compile(r"\[\[byte:(m\d{1,2})\]\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_SECRETISH_RE = re.compile(r"\b(?:sk|rk)-[A-Za-z0-9_-]{8,}|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|\beyJ[A-Za-z0-9_-]{6,}\b")

_MIN_OCCURRENCES = 3
_MIN_CHARS = 30
_MAX_CHARS = 400
_MAX_OFFERED = 3
_MAX_MOTIFS_PER_SCOPE = 12
# Occurrences decay each mining pass a motif does NOT recur, so a sentence that stops
# appearing falls back below _MIN_OCCURRENCES and stops being offered instead of offering
# forever on a count it earned long ago. A steadily-recurring motif still clears the floor.
_OCCURRENCE_DECAY = 0.5
_DELIST_COMPLIANCE = 0.4
_EWMA_ALPHA = 0.3
# EV gate inputs: the offer line wraps the motif text in '[[byte:mN]] = "..."',
# and the saved tokens are OUTPUT tokens, which bill roughly 3x the offer's
# input tokens at typical provider price ratios.
_OFFER_MARKER_OVERHEAD_TOKENS = 6
_OUTPUT_INPUT_PRICE_WEIGHT = 3.0


@dataclass
class LexiconMotif:
    motif_id: str       # "m1".."m12" within a scope
    text: str
    occurrences: int = 0
    offered: int = 0
    used: int = 0
    compliance_ewma: float = 1.0
    delisted: bool = False

    def model_dump(self) -> dict[str, Any]:
        return {
            "motif_id": self.motif_id,
            "text": self.text,
            "occurrences": self.occurrences,
            "offered": self.offered,
            "used": self.used,
            "compliance_ewma": round(self.compliance_ewma, 6),
            "delisted": self.delisted,
        }

    @classmethod
    def from_dict(cls, body: dict[str, Any]) -> LexiconMotif:
        return cls(
            motif_id=str(body.get("motif_id") or ""),
            text=str(body.get("text") or ""),
            occurrences=int(body.get("occurrences") or 0),
            offered=int(body.get("offered") or 0),
            used=int(body.get("used") or 0),
            compliance_ewma=float(body.get("compliance_ewma") or 1.0),
            delisted=bool(body.get("delisted")),
        )


@dataclass(frozen=True)
class LexiconPolicy:
    mode: str = "shadow"
    org_enabled: bool = True

    @property
    def engaged(self) -> bool:
        return self.mode in {"shadow", "active"} and self.org_enabled

    @property
    def active(self) -> bool:
        return self.mode == "active" and self.org_enabled


def lexicon_scope(model_ref: str, work_class_hash: str) -> str:
    model_hash = hashlib.sha256((model_ref or "").encode("utf-8")).hexdigest()[:12]
    return f"{model_hash}:{(work_class_hash or 'unclassed')[:24]}"


def _normalize_sentence(sentence: str) -> str:
    return re.sub(r"\s+", " ", sentence).strip()


def mine_motifs(verified_answers: list[str], *, existing: list[LexiconMotif] | None = None) -> list[LexiconMotif]:
    """Shingle verified answers into recurring-sentence motifs (bounded, deterministic).

    ``existing`` motifs keep their ids and learned compliance; new motifs are appended
    while ids remain free. Secret-shaped sentences never become motifs.
    """
    counts: dict[str, int] = {}
    for answer in verified_answers:
        seen_in_answer: set[str] = set()
        for raw in _SENTENCE_SPLIT_RE.split(answer or ""):
            sentence = _normalize_sentence(raw)
            if not (_MIN_CHARS <= len(sentence) <= _MAX_CHARS) or _SECRETISH_RE.search(sentence):
                continue
            if sentence in seen_in_answer:
                continue  # count once per answer: recurrence must be ACROSS answers
            seen_in_answer.add(sentence)
            counts[sentence] = counts.get(sentence, 0) + 1

    motifs = [LexiconMotif.from_dict(motif.model_dump()) for motif in (existing or [])]
    known_texts = {motif.text for motif in motifs}
    used_ids = {motif.motif_id for motif in motifs}
    for motif in motifs:
        if motif.text in counts:
            motif.occurrences += counts[motif.text]
        else:
            # Stale this pass: decay so a motif that stopped recurring eventually drops below
            # the offer floor rather than offering indefinitely on a long-ago count.
            motif.occurrences = int(motif.occurrences * _OCCURRENCE_DECAY)

    # New sentences enter as CANDIDATES with their batch count — recurrence accrues
    # ACROSS calls (answers usually arrive one at a time), and only a motif whose
    # accumulated occurrences clear the floor is ever OFFERED (offer_block gates).
    # When the slots are full, a single-occurrence never-offered squatter is evicted
    # so the scope can never be permanently filled by sentences that don't recur.
    candidates = sorted(
        ((sentence, count) for sentence, count in counts.items() if count >= 1 and sentence not in known_texts),
        key=lambda item: (-item[1] * len(item[0]), item[0]),
    )
    for sentence, count in candidates:
        if len(motifs) >= _MAX_MOTIFS_PER_SCOPE:
            evictable = [motif for motif in motifs if motif.occurrences <= 1 and motif.offered == 0 and motif.used == 0]
            if not evictable:
                break
            victim = min(evictable, key=lambda motif: (motif.occurrences * len(motif.text), motif.motif_id))
            motifs.remove(victim)
            used_ids.discard(victim.motif_id)
        next_id = next((f"m{index}" for index in range(1, _MAX_MOTIFS_PER_SCOPE + 1) if f"m{index}" not in used_ids), "")
        if not next_id:
            break
        used_ids.add(next_id)
        motifs.append(LexiconMotif(motif_id=next_id, text=sentence, occurrences=count))
    return motifs


def _offer_ev_positive(motif: LexiconMotif) -> bool:
    """EV gate: offer token cost must be under the expected expansion saving —
    motif tokens x historical use-rate, weighted by the output:input price ratio."""
    motif_tokens = max(1, len(motif.text) // 4)
    offer_cost_tokens = motif_tokens + _OFFER_MARKER_OVERHEAD_TOKENS
    use_rate = max(0.0, min(1.0, motif.compliance_ewma))
    return offer_cost_tokens < motif_tokens * use_rate * _OUTPUT_INPUT_PRICE_WEIGHT


def offer_block(motifs: list[LexiconMotif], *, max_offered: int = _MAX_OFFERED) -> tuple[str, list[LexiconMotif]]:
    """The "[Byte macros]" offer for the BEST few listed motifs, EV-gated per motif.

    EV: offering a motif costs its text once (the offer line); it pays when the model
    uses it (saving ~the motif's tokens at output prices). A motif with a healthy
    compliance EWMA and real recurrence clears; a delisted, low-compliance, or
    EV-negative motif never offers. Returns (offer_text, offered_motifs).
    """
    eligible = [
        motif for motif in motifs
        if not motif.delisted
        and motif.compliance_ewma >= _DELIST_COMPLIANCE
        and motif.occurrences >= _MIN_OCCURRENCES
        and _offer_ev_positive(motif)
    ]
    if not eligible:
        return "", []
    ranked = sorted(eligible, key=lambda motif: (-motif.occurrences * len(motif.text), motif.motif_id))
    offered = ranked[:max_offered]
    lines = [f'[[byte:{motif.motif_id}]] = "{motif.text}"' for motif in offered]
    block = (
        "[Byte macros] Where your answer would contain exactly one of these sentences, "
        "write its marker instead of the sentence: " + " | ".join(lines)
    )
    return block, offered


def expand_macros(answer: str, offered: list[LexiconMotif]) -> tuple[str, int, list[str], list[str]]:
    """Expand [[byte:mN]] markers to their motif text.

    Returns (expanded_answer, expanded_tokens, unknown_markers, used_motif_ids).
    Expansion happens BEFORE verification/caching/billing so the verifier judges
    the full answer. ``expanded_tokens`` approximates the gateway-authored tokens
    (chars/4) for the divergence-guard stamp. ``used_motif_ids`` lists only the
    offered motifs whose markers actually appeared — compliance is credited per
    motif, never to the whole offer. Unknown markers are returned for the caller
    to treat as a verification failure — an answer never ships with a raw marker.
    """
    if not answer or "[[byte:" not in answer:
        return answer, 0, [], []
    by_id = {motif.motif_id: motif for motif in offered}
    unknown: list[str] = []
    used_ids: list[str] = []
    expanded_chars = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal expanded_chars
        motif = by_id.get(match.group(1))
        if motif is None:
            unknown.append(match.group(1))
            return match.group(0)
        expanded_chars += len(motif.text)
        used_ids.append(motif.motif_id)
        return motif.text

    expanded = _MARKER_RE.sub(replace, answer)
    return expanded, expanded_chars // 4, sorted(set(unknown)), sorted(set(used_ids))


def fold_compliance(motif: LexiconMotif, *, used: bool) -> LexiconMotif:
    """Fold one offer outcome; persistent ignorers delist (the offer tokens are waste)."""
    motif.offered += 1
    if used:
        motif.used += 1
    motif.compliance_ewma = (1 - _EWMA_ALPHA) * motif.compliance_ewma + _EWMA_ALPHA * (1.0 if used else 0.0)
    if motif.offered >= 5 and motif.compliance_ewma < _DELIST_COMPLIANCE:
        motif.delisted = True
    return motif


def serialize_motifs(motifs: list[LexiconMotif]) -> str:
    return json.dumps([motif.model_dump() for motif in motifs], sort_keys=True)


def deserialize_motifs(payload: str) -> list[LexiconMotif]:
    try:
        body = json.loads(payload or "[]")
    except (TypeError, ValueError, json.JSONDecodeError):
        return []
    return [LexiconMotif.from_dict(item) for item in body if isinstance(item, dict)]


__all__ = [
    "LexiconMotif",
    "LexiconPolicy",
    "deserialize_motifs",
    "expand_macros",
    "fold_compliance",
    "lexicon_scope",
    "mine_motifs",
    "offer_block",
    "serialize_motifs",
]
