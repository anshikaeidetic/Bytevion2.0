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

from .engine import CanonicalDocument, DocumentSection, approx_tokens, canonical_to_prompt

SMALL_DOC_TOKENS = 1200
MIN_BUDGET = 1200
SELECTED_RATIO = 0.5
BROAD_RATIO = 0.72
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


def _table_aggregates(header: str, body: list[str]) -> list[str]:
    columns = [cell.strip() for cell in header.split(",")]
    rows = [line.split(",") for line in body]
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


def _distill_table(section: DocumentSection) -> str:
    lines = [line for line in section.text.split("\n") if line.strip()]
    if len(lines) <= TABLE_HEAD_ROWS + TABLE_TAIL_ROWS + 2:
        return section.text.strip()
    header, body = lines[0], lines[1:]
    head = body[:TABLE_HEAD_ROWS]
    tail = body[-TABLE_TAIL_ROWS:]
    rendered = [header, *head, f"... {len(body) - len(head) - len(tail)} more rows ...", *tail]
    aggregates = _table_aggregates(header, body)
    if aggregates:
        rendered.append("")
        rendered.append("Column summary:")
        rendered.extend(aggregates)
    return "\n".join(rendered)


def _section_body(section: DocumentSection) -> str:
    if section.kind == "table" and section.token_estimate > TABLE_DISTILL_TOKENS:
        return _distill_table(section)
    return section.text.strip()


def _render(doc: CanonicalDocument, selected: list[DocumentSection], mode: str) -> str:
    selected_ids = {section.section_id for section in selected}
    omitted = [section.title.strip() or section.kind for section in doc.sections if section.section_id not in selected_ids]
    header = (
        f"[Attached file: {doc.filename} ({doc.file_kind}) - "
        f"{len(selected)} of {len(doc.sections)} sections shown, selected for this question]"
    )
    parts = [header]
    for section in selected:
        heading = section.title.strip() or section.kind
        parts.append(f"\n### {heading}\n{_section_body(section)}")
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


def distill(doc: CanonicalDocument, question: str) -> DistillResult:
    """Produce the question-conditioned prompt text for one attachment."""
    full_tokens = doc.token_estimate or sum(section.token_estimate for section in doc.sections)
    if doc.status != "ready" or not doc.sections or full_tokens <= SMALL_DOC_TOKENS:
        text = canonical_to_prompt(doc)
        return DistillResult(text, "full", full_tokens, approx_tokens(text), len(doc.sections), len(doc.sections), 1.0)
    query_terms, phrases = _query_signal(question)
    scores = _score_sections(doc.sections, query_terms, phrases)
    if max(scores) <= 0.0:
        selected = _select_in_order(doc.sections, max(MIN_BUDGET, int(full_tokens * BROAD_RATIO)))
        mode = "broad"
    else:
        selected = _select_by_score(doc.sections, scores, max(MIN_BUDGET, int(full_tokens * SELECTED_RATIO)))
        mode = "selected"
    prompt_text = _render(doc, selected, mode)
    return DistillResult(
        prompt_text=prompt_text,
        mode=mode,
        full_tokens=full_tokens,
        distilled_tokens=approx_tokens(prompt_text),
        sections_total=len(doc.sections),
        sections_selected=len(selected),
        coverage=_coverage(selected, query_terms),
    )
