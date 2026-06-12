"""Build the dense, multi-resolution representation of a canonical document.

Densification runs once per content hash, off the request path. It produces
a whole-document gist (L0), a compact question-independent digest of each
section (L1), and structured facts for tables (L2) -- together a small
fraction of the document's tokens. The raw sections (L3) are never touched:
the dense levels are purely additive, so nothing is ever lost.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable

from .engine import (
    DENSE_VERSION,
    CanonicalDocument,
    DenseRepresentation,
    DocumentSection,
    SectionDigest,
    SectionFacts,
    approx_tokens,
)
from .optimizer import _STOPWORDS, _sniff_delimiter, _table_aggregates, _terms

GIST_TOKENS = 26
DOC_GIST_TOKENS = 96
MAX_KEY_CLAIMS = 3
MAX_ENTITIES = 10
MAX_NUMBERS = 10
TABLE_SAMPLE_ROWS = 4

_SENTENCE_RE = re.compile(r"[^.!?\n]+(?:[.!?]+|\n|$)")
_NUMBER_RE = re.compile(r"[$£€]?\d[\d,]*(?:\.\d+)?\s?%?")
_ENTITY_RE = re.compile(r"[A-Z][A-Za-z0-9]+(?:[ -][A-Z][A-Za-z0-9]+){0,3}")
_IDENT_RE = re.compile(r"`([^`\n]{2,60})`")

_summarizer: Callable[[str], str] | None = None


def set_summarizer(summarizer: Callable[[str], str] | None) -> None:
    """Override the gist summarizer. The default is fully extractive (no model
    dependency); tests or an optional small model may plug in here."""
    global _summarizer
    _summarizer = summarizer


def _split_sentences(text: str) -> list[str]:
    out: list[str] = []
    for raw in _SENTENCE_RE.findall(text or ""):
        sentence = raw.strip()
        if len(sentence) >= 3:
            out.append(sentence)
    return out


def _truncate_tokens(text: str, budget: int) -> str:
    kept: list[str] = []
    used = 0
    for word in text.split():
        cost = approx_tokens(word + " ")
        if kept and used + cost > budget:
            break
        kept.append(word)
        used += cost
    truncated = " ".join(kept)
    return truncated + ("…" if truncated and len(truncated) < len(text.strip()) else "")


def _document_idf(sections: list[DocumentSection]) -> dict[str, float]:
    count = max(1, len(sections))
    document_freq: Counter[str] = Counter()
    for section in sections:
        for term in set(_terms(section.text)):
            document_freq[term] += 1
    return {term: math.log(1.0 + count / (1.0 + freq)) for term, freq in document_freq.items()}


def _rank_sentences(sentences: list[str], idf: dict[str, float]) -> list[int]:
    """Sentence indices ordered by descending IDF-weighted salience."""
    scored: list[tuple[float, int]] = []
    for index, sentence in enumerate(sentences):
        terms = _terms(sentence)
        if not terms:
            scored.append((0.0, index))
            continue
        mass = sum(idf.get(term, 0.0) for term in set(terms))
        boost = 1.0 + (0.4 if _NUMBER_RE.search(sentence) else 0.0) + (0.3 if _IDENT_RE.search(sentence) else 0.0)
        scored.append((mass * boost / math.sqrt(len(terms)), index))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [index for _, index in scored]


def _entities(text: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for match in _ENTITY_RE.finditer(text):
        value = match.group(0).strip()
        key = value.lower()
        if len(value) >= 3 and key not in seen:
            seen.add(key)
            found.append(value)
    for match in _IDENT_RE.finditer(text):
        value = match.group(1).strip()
        key = value.lower()
        if value and key not in seen:
            seen.add(key)
            found.append(value)
    return found[:MAX_ENTITIES]


# Separator (glued or one space) + up to two short unit/noun tokens after a figure.
_UNIT_TAIL_RE = re.compile(r"^( ?)([A-Za-z%/][A-Za-z%/-]{0,11})(?: ([A-Za-z%/][A-Za-z%/-]{0,11}))?")


def _trailing_unit(text: str, end: int) -> str:
    """The figure's suffix: up to two short word tokens immediately AFTER it — its
    unit/noun — including the separator ("" when glued, e.g. "$3M").

    The old capture kept only the 32 chars of label text BEFORE a number, so
    "Notice period of 1.5 weeks" rendered as "Notice period of 1.5" and the model
    verbalized a unitless duration ("one unit of time" — the incident corruption).
    Bounded: stops at sentence punctuation, a newline, or a stopword, so longer
    prose never rides along."""
    tail = text[end:end + 32].split("\n")[0]
    head = re.split(r"[.;:!?,()\[\]{}]", tail)[0]
    match = _UNIT_TAIL_RE.match(head)
    if not match:
        return ""
    words: list[str] = []
    for token in (match.group(2), match.group(3)):
        if not token or token.lower() in _STOPWORDS:
            break
        words.append(token)
    if not words:
        return ""
    return match.group(1) + " ".join(words)


def _numbers(text: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for match in _NUMBER_RE.finditer(text):
        label_words = text[max(0, match.start() - 32):match.start()].split("\n")[-1].split()
        # The figure ends where its digits/percent end; _NUMBER_RE's optional trailing
        # blank must not hide the unit token from the suffix capture.
        figure_token = match.group(0).strip()
        figure = figure_token + _trailing_unit(text, match.start() + len(match.group(0).rstrip()))
        rendered = f"{' '.join(label_words[-3:])} {figure}".strip()
        if rendered.lower() not in seen:
            seen.add(rendered.lower())
            found.append(rendered)
    return found[:MAX_NUMBERS]


def _summarize(text: str, fallback: str) -> tuple[str, bool]:
    if _summarizer is None:
        return fallback, False
    try:
        result = str(_summarizer(text) or "").strip()
    except Exception:
        return fallback, False
    return (result or fallback), bool(result)


def _build_section_digest(section: DocumentSection, idf: dict[str, float]) -> tuple[SectionDigest, bool]:
    sentences = _split_sentences(section.text)
    used_model = False
    if not sentences:
        gist = _truncate_tokens(section.title.strip() or section.text.strip(), GIST_TOKENS)
        digest = SectionDigest(section_id=section.section_id, title=section.title, gist=gist)
    else:
        order = _rank_sentences(sentences, idf)
        key_claims = [sentences[index] for index in sorted(order[:MAX_KEY_CLAIMS])]
        lead = sentences[order[0]]
        gist, used_model = _summarize(section.text, _truncate_tokens(lead, GIST_TOKENS))
        digest = SectionDigest(
            section_id=section.section_id,
            title=section.title,
            gist=gist,
            entities=_entities(section.text),
            numbers=_numbers(section.text),
            key_claims=key_claims,
        )
    rendered = " ".join([digest.gist, *digest.key_claims, *digest.entities, *digest.numbers])
    digest.token_estimate = approx_tokens(rendered)
    return digest, used_model


def _build_section_facts(section: DocumentSection) -> SectionFacts | None:
    if section.kind != "table":
        return None
    lines = [line for line in section.text.split("\n") if line.strip()]
    if len(lines) < 2:
        return None
    header, body = lines[0], lines[1:]
    columns = [str(column).strip() for column in (section.meta.get("columns") or header.split(","))]
    aggregates = _table_aggregates(header, body, _sniff_delimiter(header))
    sample_rows = body[:TABLE_SAMPLE_ROWS]
    rendered = "\n".join([*aggregates, *sample_rows])
    return SectionFacts(
        section_id=section.section_id,
        kind=section.kind,
        columns=columns,
        row_count=int(section.meta.get("row_count") or len(body)),
        aggregates=aggregates,
        sample_rows=sample_rows,
        token_estimate=approx_tokens(rendered),
    )


def _build_doc_gist(doc: CanonicalDocument, digests: list[SectionDigest]) -> str:
    head = f"{doc.filename} ({doc.file_kind}), {len(doc.sections)} section(s)."
    claims: list[str] = []
    used = approx_tokens(head)
    for digest in digests:
        claim = (digest.key_claims[0] if digest.key_claims else digest.gist).strip()
        if not claim:
            continue
        cost = approx_tokens(claim)
        if claims and used + cost > DOC_GIST_TOKENS:
            break
        claims.append(claim)
        used += cost
    return " ".join([head, *claims]).strip()


def _collapse_repeats(doc: CanonicalDocument, digests: list[SectionDigest]) -> list[SectionDigest]:
    """Drop a transcript or keyframe digest that repeats a recent one verbatim --
    common in media where a spoken phrase or on-screen line recurs."""
    kind_by_id = {section.section_id: section.kind for section in doc.sections}
    kept: list[SectionDigest] = []
    recent: list[str] = []
    for digest in digests:
        if kind_by_id.get(digest.section_id) in {"transcript", "keyframe"}:
            key = re.sub(r"\s+", " ", digest.gist.strip().lower())
            if key and key in recent[-4:]:
                continue
            if key:
                recent.append(key)
        kept.append(digest)
    return kept


def densify(doc: CanonicalDocument) -> DenseRepresentation:
    """Build the dense, multi-resolution representation of a canonical document.

    Deterministic and faithful: key claims are kept verbatim and the raw
    sections are never modified. Safe to call on any file kind.
    """
    if doc.status != "ready" or not doc.sections:
        return DenseRepresentation(version=DENSE_VERSION, method="empty")
    idf = _document_idf(doc.sections)
    digests: list[SectionDigest] = []
    facts: list[SectionFacts] = []
    used_model = False
    for section in doc.sections:
        digest, section_used_model = _build_section_digest(section, idf)
        digests.append(digest)
        used_model = used_model or section_used_model
        section_facts = _build_section_facts(section)
        if section_facts is not None:
            facts.append(section_facts)
    digests = _collapse_repeats(doc, digests)
    doc_gist = _build_doc_gist(doc, digests)
    dense_tokens = (
        approx_tokens(doc_gist)
        + sum(digest.token_estimate for digest in digests)
        + sum(item.token_estimate for item in facts)
    )
    return DenseRepresentation(
        version=DENSE_VERSION,
        doc_gist=doc_gist,
        section_digests=digests,
        section_facts=facts,
        dense_token_estimate=dense_tokens,
        method="extractive+model" if used_model else "extractive",
    )
