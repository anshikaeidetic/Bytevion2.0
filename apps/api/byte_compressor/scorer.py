"""Byte query-aware extractive scorer — compress a single prose span by keeping its highest-value
sentences. Generalizes the old single-document TF-IDF dropper: sentence-level TF-IDF, a
query-overlap bonus (keep what the question is about), positional bias (lead/closing sentences),
and always-keep ``force_terms``. Unicode-aware (``\\w`` not ``[a-z]``), so non-English prose is
scored on its own terms rather than by length alone.

Operates on ONE prose span at a time (the segmenter has already carved out code/JSON/tables), so
re-joining kept sentences with spaces only ever reflows prose — never structured content. Leading
and trailing whitespace of the span is preserved so recomposition keeps the document layout.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterable

_WORD_RE = re.compile(r"\w{2,}", re.UNICODE)
_SENT_RE = re.compile(r"(?<=[.!?])\s+")


def compress_prose(
    text: str,
    *,
    query_terms: Iterable[str] = (),
    force_terms: Iterable[str] = (),
    target_keep: float = 0.5,
    count_tokens: Callable[[str], int] = len,
) -> str:
    """Return ``text`` reduced toward ``target_keep`` of its tokens by dropping the lowest-value
    sentences. Query-relevant and forced sentences are retained; ≤2 sentences are left unchanged."""
    stripped = text.strip()
    if not stripped:
        return text
    sentences = _SENT_RE.split(stripped)
    if len(sentences) <= 2:
        return text

    lead = text[: len(text) - len(text.lstrip())]
    trail = text[len(text.rstrip()):]
    original_tokens = count_tokens(stripped)
    target_tokens = int(original_tokens * target_keep)

    sent_words = [[w.lower() for w in _WORD_RE.findall(s)] for s in sentences]
    n = len(sentences)
    doc_freq: Counter[str] = Counter()
    for words in sent_words:
        doc_freq.update(set(words))
    q_set = {q.lower() for q in query_terms}
    f_set = {f.lower() for f in force_terms if f}

    def score(i: int) -> float:
        words = sent_words[i]
        if not words:
            return 0.0
        unique = set(words)
        tfidf = sum((words.count(w) / len(words)) * (n / max(1, doc_freq[w])) for w in unique)
        if q_set:
            tfidf *= 1.0 + 0.5 * len(unique & q_set)  # query-aware: lift sentences on-topic
        if i <= 1:
            tfidf *= 1.5
        elif i == n - 1:
            tfidf *= 1.25
        return tfidf

    forced = {i for i, s in enumerate(sentences) if any(ft in s.lower() for ft in f_set)}
    kept: set[int] = set(forced)
    running = sum(count_tokens(sentences[i]) for i in kept)
    for i in sorted(range(n), key=score, reverse=True):
        if running >= target_tokens:
            break
        if i in kept:
            continue
        kept.add(i)
        running += count_tokens(sentences[i])

    if len(kept) >= n:
        return text
    core = " ".join(sentences[i] for i in sorted(kept))
    return f"{lead}{core}{trail}"


__all__ = ["compress_prose"]
