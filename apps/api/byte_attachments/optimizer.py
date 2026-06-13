"""Question-conditioned distillation.

Send the model only the part of an attachment the question needs, plus a
map of the rest. BM25 ranks the document's sections against the user's
question; selection is budgeted and self-aware -- when the question does
not lexically anchor to the document it widens rather than guess.

The canonical model stays the source of truth; this module never mutates
it. The Direct compare lane still serializes it in full.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .engine import (
    DENSE_VERSION,
    CanonicalDocument,
    DocumentSection,
    approx_tokens,
    canonical_to_prompt,
    dense_to_prompt,
    section_text_to_prompt,
)

SMALL_DOC_TOKENS = 1200
MIN_BUDGET = 1200
SELECTED_RATIO = 0.5
BROAD_RATIO = 0.72
MINIMAL_RATIO = 0.12
_TIER_LADDER = ("T0_minimal", "T1_selected", "T2_broad", "T3_full")
RELEVANCE_FLOOR_RATIO = 0.15
TITLE_TERM_WEIGHT = 2.4
PHRASE_BONUS = 3.0
BM25_K1 = 1.5
BM25_B = 0.75
TABLE_DISTILL_TOKENS = 360
TABLE_HEAD_ROWS = 12
TABLE_TAIL_ROWS = 4
MAX_OMITTED_TITLES = 36

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_]+")
_QUOTED_RE = re.compile(r"[\"'`]([^\"'`]{2,80})[\"'`]")

_STOPWORDS: frozenset[str] = frozenset({
    "the", "and", "or", "but", "if", "then", "else", "of", "to", "in", "on", "at", "by", "for",
    "with", "from", "as", "is", "are", "was", "were", "be", "been", "being", "this", "that",
    "these", "those", "it", "its", "you", "he", "she", "we", "they", "me", "him", "her", "us",
    "them", "my", "your", "our", "their", "do", "does", "did", "done", "have", "has", "had",
    "will", "would", "can", "could", "should", "may", "might", "must", "shall", "not", "yes",
    "than", "too", "very", "just", "about", "into", "over", "under", "out", "what", "which",
    "who", "whom", "whose", "when", "where", "why", "how", "all", "any", "some", "each", "more",
    "most", "other", "such", "only", "own", "same", "get", "got", "please", "tell", "give",
    "show", "want", "need", "help", "there", "here", "like", "make", "made", "use", "using",
})


@dataclass
class DistillResult:
    prompt_text: str
    mode: str
    full_tokens: int
    distilled_tokens: int
    sections_total: int
    sections_selected: int
    coverage: float
    tier: str = "T1_selected"
    tier_index: int = 1


@dataclass
class DensePlan:
    """The cacheable dense prefix for one attachment, plus the raw sections
    a question needs escalated. An empty dense_prefix means use distill()."""

    dense_prefix: str
    escalation_text: str
    escalated_section_ids: list[str]
    level_used: str
    dense_tokens: int
    escalation_tokens: int


def _terms(text: str) -> list[str]:
    return [token for token in _TOKEN_RE.findall(text.lower()) if token not in _STOPWORDS]


def _query_signal(question: str) -> tuple[list[str], list[str]]:
    phrases = [match.group(1).strip().lower() for match in _QUOTED_RE.finditer(question)]
    return _terms(question), [phrase for phrase in phrases if phrase]


def _score_sections(sections: list[DocumentSection], query_terms: list[str], phrases: list[str]) -> list[float]:
    """BM25 over the document's own sections, with title and exact-phrase boosts."""
    section_terms = [_terms(section.text) for section in sections]
    count = len(sections)
    query_set = set(query_terms)
    if count == 0 or not query_set:
        return [0.0] * count
    lengths = [len(terms) for terms in section_terms]
    avgdl = (sum(lengths) / count) or 1.0
    document_freq: Counter[str] = Counter()
    for terms in section_terms:
        for term in set(terms):
            document_freq[term] += 1
    scores: list[float] = []
    for index, terms in enumerate(section_terms):
        frequency = Counter(terms)
        length = lengths[index] or 1
        score = 0.0
        for term in query_set:
            freq = frequency.get(term, 0)
            if not freq:
                continue
            seen_in = document_freq.get(term, 0)
            idf = math.log(1.0 + (count - seen_in + 0.5) / (seen_in + 0.5))
            norm = freq + BM25_K1 * (1.0 - BM25_B + BM25_B * length / avgdl)
            score += idf * (freq * (BM25_K1 + 1.0)) / norm
        score += TITLE_TERM_WEIGHT * len(query_set & set(_terms(sections[index].title)))
        lowered = sections[index].text.lower()
        score += PHRASE_BONUS * sum(1 for phrase in phrases if phrase in lowered)
        scores.append(score)
    return scores


def _select_by_score(sections: list[DocumentSection], scores: list[float], budget: int) -> list[DocumentSection]:
    order = sorted(range(len(sections)), key=lambda index: scores[index], reverse=True)
    floor = scores[order[0]] * RELEVANCE_FLOOR_RATIO
    chosen: set[int] = set()
    used = 0
    for index in order:
        if chosen and scores[index] < floor:
            break
        cost = sections[index].token_estimate
        if chosen and used + cost > budget:
            continue
        chosen.add(index)
        used += cost
        if used >= budget:
            break
    for index in sorted(chosen, key=lambda position: scores[position], reverse=True)[:2]:
        for neighbor in (index - 1, index + 1):
            if 0 <= neighbor < len(sections) and neighbor not in chosen:
                cost = sections[neighbor].token_estimate
                if used + cost <= budget:
                    chosen.add(neighbor)
                    used += cost
    return [sections[index] for index in sorted(chosen)]


def _select_in_order(sections: list[DocumentSection], budget: int) -> list[DocumentSection]:
    chosen: list[DocumentSection] = []
    used = 0
    for section in sections:
        if chosen and used + section.token_estimate > budget:
            break
        chosen.append(section)
        used += section.token_estimate
    return chosen


def _sniff_delimiter(header: str) -> str:
    """P2-3 (D15): tables in the wild are pipe/TSV as often as CSV — splitting a
    pipe table on commas produced one garbage 'column' whose aggregates were noise."""
    candidates = (("|", header.count("|")), ("\t", header.count("\t")), (",", header.count(",")))
    best = max(candidates, key=lambda item: item[1])
    return best[0] if best[1] > 0 else ","


def _split_row(line: str, delimiter: str) -> list[str]:
    if delimiter == "|":
        return [cell.strip() for cell in line.strip().strip("|").split("|")]
    return [cell.strip() for cell in line.split(delimiter)]


def _table_aggregates(header: str, body: list[str], delimiter: str) -> list[str]:
    columns = _split_row(header, delimiter)
    rows = [_split_row(line, delimiter) for line in body]
    summary: list[str] = []
    for position, name in enumerate(columns):
        values = [row[position].strip() for row in rows if position < len(row) and row[position].strip()]
        if not values:
            continue
        numbers: list[float] = []
        for value in values:
            try:
                numbers.append(float(value.replace(",", "")))
            except ValueError:
                numbers = []
                break
        if numbers:
            summary.append(
                f"- {name}: min {min(numbers):g}, max {max(numbers):g}, "
                f"mean {sum(numbers) / len(numbers):g}, sum {sum(numbers):g}"
            )
        else:
            distinct = sorted(set(values))
            if len(distinct) <= 8:
                summary.append(f"- {name}: {len(distinct)} distinct ({', '.join(distinct)})")
            else:
                summary.append(f"- {name}: {len(distinct)} distinct values")
    return summary


def _distill_table(section: DocumentSection, query_terms: list[str]) -> str:
    lines = [line for line in section.text.split("\n") if line.strip()]
    if len(lines) <= TABLE_HEAD_ROWS + TABLE_TAIL_ROWS + 2:
        return section.text.strip()
    header, body = lines[0], lines[1:]
    delimiter = _sniff_delimiter(header)
    # P2-3 (D15): rows MATCHING the question outrank blind head rows — the answer's
    # row used to vanish whenever it sat in the middle of the table.
    query_set = set(query_terms)
    matched = [index for index, line in enumerate(body) if query_set and query_set & set(_terms(line))]
    if matched:
        kept = sorted(set(matched[:TABLE_HEAD_ROWS]) | set(range(min(4, len(body)))))[: TABLE_HEAD_ROWS + 4]
        rendered = [header, *(body[index] for index in kept)]
        omitted_count = len(body) - len(kept)
        if omitted_count > 0:
            rendered.append(f"... {omitted_count} more rows omitted (rows matching the question are shown) ...")
    else:
        head = body[:TABLE_HEAD_ROWS]
        tail = body[-TABLE_TAIL_ROWS:]
        rendered = [header, *head, f"... {len(body) - len(head) - len(tail)} more rows ...", *tail]
    aggregates = _table_aggregates(header, body, delimiter)
    if aggregates:
        rendered.append("")
        # Marked as COMPUTED so the model cites the summary instead of fabricating
        # specifics from rows it cannot see.
        rendered.append("Column summary (computed from all rows; source rows omitted):")
        rendered.extend(aggregates)
    return "\n".join(rendered)


def _section_body(section: DocumentSection, query_terms: list[str]) -> str:
    if section.kind == "table" and section.token_estimate > TABLE_DISTILL_TOKENS:
        return _distill_table(section, query_terms)
    return section.text.strip()


def _render(doc: CanonicalDocument, selected: list[DocumentSection], mode: str, query_terms: list[str]) -> str:
    selected_ids = {section.section_id for section in selected}
    omitted = [section.title.strip() or section.kind for section in doc.sections if section.section_id not in selected_ids]
    header = (
        f"[Attached file: {doc.filename} ({doc.file_kind}) - "
        f"{len(selected)} of {len(doc.sections)} sections shown, selected for this question]"
    )
    parts = [header]
    for section in selected:
        heading = section.title.strip() or section.kind
        parts.append(f"\n### {heading}\n{_section_body(section, query_terms)}")
    if omitted:
        shown = omitted[:MAX_OMITTED_TITLES]
        more = f" (+{len(omitted) - len(shown)} more)" if len(omitted) > len(shown) else ""
        parts.append(f"\n[Other sections in {doc.filename} not shown: {', '.join(shown)}{more}]")
    return "\n".join(parts).strip()


def _coverage(selected: list[DocumentSection], query_terms: list[str]) -> float:
    query_set = set(query_terms)
    if not query_set:
        return 1.0
    covered: set[str] = set()
    for section in selected:
        covered |= query_set & (set(_terms(section.text)) | set(_terms(section.title)))
    return len(covered) / len(query_set)


def next_tier(tier: str) -> str | None:
    """The next-deeper tier on the T0..T3 ladder, or None past the bottom."""
    if tier not in _TIER_LADDER:
        return None
    index = _TIER_LADDER.index(tier)
    return _TIER_LADDER[index + 1] if index + 1 < len(_TIER_LADDER) else None


def distill_tier(doc: CanonicalDocument, question: str, tier: str, *, budget_ratio: float | None = None) -> DistillResult:
    """Distill one attachment at a named tier of the T0..T3 ladder. T0 is the
    minimal slice, T3 the full document; budget_ratio overrides the T0 budget."""
    full_tokens = doc.token_estimate or sum(section.token_estimate for section in doc.sections)
    if doc.status != "ready" or not doc.sections or tier == "T3_full" or (tier == "T1_selected" and full_tokens <= SMALL_DOC_TOKENS):
        text = canonical_to_prompt(doc)
        return DistillResult(text, "full", full_tokens, approx_tokens(text), len(doc.sections), len(doc.sections), 1.0, "T3_full", 3)
    query_terms, phrases = _query_signal(question)
    scores = _score_sections(doc.sections, query_terms, phrases)
    anchored = bool(scores) and max(scores) > 0.0
    if tier == "T0_minimal":
        if not anchored:
            return distill_tier(doc, question, "T2_broad")
        ratio = MINIMAL_RATIO if budget_ratio is None else max(0.02, min(0.5, budget_ratio))
        selected = _select_by_score(doc.sections, scores, max(MIN_BUDGET, int(full_tokens * ratio)))
        mode, tier_index = "minimal", 0
    elif tier == "T2_broad":
        selected = _select_in_order(doc.sections, max(MIN_BUDGET, int(full_tokens * BROAD_RATIO)))
        mode, tier_index = "broad", 2
    elif anchored:
        selected = _select_by_score(doc.sections, scores, max(MIN_BUDGET, int(full_tokens * SELECTED_RATIO)))
        mode, tier_index = "selected", 1
    else:
        selected = _select_in_order(doc.sections, max(MIN_BUDGET, int(full_tokens * BROAD_RATIO)))
        mode, tier_index = "broad", 1
    prompt_text = _render(doc, selected, mode, query_terms)
    return DistillResult(
        prompt_text=prompt_text,
        mode=mode,
        full_tokens=full_tokens,
        distilled_tokens=approx_tokens(prompt_text),
        sections_total=len(doc.sections),
        sections_selected=len(selected),
        coverage=_coverage(selected, query_terms),
        tier=tier,
        tier_index=tier_index,
    )


# P2-3 (D15): the escalation threshold. Below this share of covered query terms the
# answer-bearing section was probably dropped; 0.5 let half the question go dark.
COVERAGE_FLOOR = 0.7


def distill(doc: CanonicalDocument, question: str) -> DistillResult:
    """Question-conditioned distillation -- the default T1 tier.

    When the selected slice covers too few of the question's terms the
    answer-bearing section was probably dropped (common on multi-part
    questions). Escalate to the broader tier when that genuinely improves
    coverage, so compression never quietly costs accuracy vs a direct call."""
    result = distill_tier(doc, question, "T1_selected")
    if result.coverage < COVERAGE_FLOOR and result.tier_index < 2:
        broader = distill_tier(doc, question, "T2_broad")
        if broader.coverage > result.coverage:
            return broader
    return result


def _budget_text(text: str, budget_tokens: int) -> str:
    """Cut ``text`` to the token budget at a STRUCTURE boundary (P2-3/D15).

    The old cut sliced mid-sentence at a flat char offset, shipping a dangling
    half-sentence as "escalated context". Prefer a section break, then a paragraph,
    then a sentence end, then a word edge — never the middle of a number."""
    limit = budget_tokens * 4
    if len(text) <= limit:
        return text
    window = text[:limit]
    for boundary in ("\n### ", "\n\n"):
        cut = window.rfind(boundary)
        if cut > limit * 0.5:
            return window[:cut].rstrip()
    sentence_cut = max(window.rfind(". "), window.rfind(".\n"), window.rfind("! "), window.rfind("? "))
    if sentence_cut > limit * 0.5:
        return window[: sentence_cut + 1].rstrip()
    space_cut = window.rfind(" ")
    return (window[:space_cut] if space_cut > 0 else window).rstrip()


def plan_dense(doc: CanonicalDocument, question: str) -> DensePlan:
    """Plan the cacheable dense prefix for one attachment, plus the raw sections
    the question anchors to. An empty dense_prefix tells the caller to use distill()."""
    empty = DensePlan("", "", [], "none", 0, 0)
    full_tokens = doc.token_estimate or sum(section.token_estimate for section in doc.sections)
    if doc.status == "ready" and doc.sections and 0 < full_tokens <= SMALL_DOC_TOKENS:
        # A small attachment already fits the escalation budget; digest+escalation gains nothing
        # and the relevance-floored escalation can drop a low-scoring section a multi-part
        # question needs. Send the full content as the question-independent, cacheable prefix.
        full_text = canonical_to_prompt(doc)
        if full_text.strip():
            return DensePlan(full_text, "", [], "dense_full", approx_tokens(full_text), 0)
    dense = doc.dense
    if dense is None or dense.version != DENSE_VERSION or not dense.section_digests:
        return empty
    prefix = dense_to_prompt(doc)
    if not prefix.strip():
        return empty
    query_terms, phrases = _query_signal(question)
    digest_sections = [
        DocumentSection(
            section_id=digest.section_id,
            kind="digest",
            title=digest.title,
            text=" ".join([digest.gist, *digest.key_claims, *digest.entities, *digest.numbers]),
            token_estimate=digest.token_estimate,
        )
        for digest in dense.section_digests
    ]
    scores = _score_sections(digest_sections, query_terms, phrases)
    if not query_terms or not scores or max(scores) <= 0.0:
        # UNANCHORED question (pronoun-only / stopword-only -- the incident's "Tell me
        # about this in pointers."): the dense digest alone would starve the answer,
        # and escalating nothing is the INVERSE of the safe behaviour. Return the
        # empty plan with reason "unanchored" so the caller falls through to
        # distill(), which widens to the BROAD tier and rides ADJACENT to the
        # question instead of as a detached prefix.
        return DensePlan("", "", [], "unanchored", 0, 0)
    # P2-3 (D15): escalate by score until the escalated REAL sections cover enough of
    # the question's terms (never a blind top-2 — a multi-part question needs every
    # part's section), bounded by the selected-tier document budget.
    escalated_ids: list[str] = []
    floor = max(scores) * RELEVANCE_FLOOR_RATIO
    order = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
    full_tokens = doc.token_estimate or sum(section.token_estimate for section in doc.sections)
    escalation_budget = max(MIN_BUDGET, int(full_tokens * SELECTED_RATIO))
    sections_by_id = {section.section_id: section for section in doc.sections}
    chosen_sections: list[DocumentSection] = []
    used = 0
    for index in order:
        if scores[index] <= 0.0 or scores[index] < floor:
            break
        section_id = dense.section_digests[index].section_id
        real_section = sections_by_id.get(section_id)
        cost = real_section.token_estimate if real_section else dense.section_digests[index].token_estimate
        if escalated_ids and used + cost > escalation_budget:
            continue
        escalated_ids.append(section_id)
        used += cost
        if real_section is not None:
            chosen_sections.append(real_section)
        if _coverage(chosen_sections, query_terms) >= COVERAGE_FLOOR:
            break
    escalation_text = _budget_text(section_text_to_prompt(doc, escalated_ids), escalation_budget) if escalated_ids else ""
    return DensePlan(
        dense_prefix=prefix,
        escalation_text=escalation_text,
        escalated_section_ids=escalated_ids,
        level_used="dense+escalated" if escalation_text else "dense",
        dense_tokens=approx_tokens(prefix),
        escalation_tokens=approx_tokens(escalation_text),
    )
