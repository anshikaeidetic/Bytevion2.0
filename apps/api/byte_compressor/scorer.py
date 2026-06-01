"""Byte query-aware extractive scorer — compress a single prose span by keeping its highest-value
sentences. Generalizes the old single-document TF-IDF dropper: sentence-level TF-IDF, a
query-overlap bonus (keep what the question is about), positional bias (lead/closing sentences),
and always-keep ``force_terms``. Unicode-aware (``\\w`` not ``[a-z]``), so non-English prose is
scored on its own terms rather than by length alone.

Operates on ONE prose span at a time (the segmenter has already carved out code/JSON/tables), so
re-joining kept sentences with spaces only ever reflows prose — never structured content. Leading
and trailing whitespace of the span is preserved so recomposition keeps the document layout.

Each sentence is projected onto the learned compressor's feature space (``_span_features``) so the
same primitives drive three paths identically: the heuristic keep-score, the optional learned
keep/drop model (passed in as ``score_fn``), and the training-telemetry recorder (``decisions``).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterable
from typing import Any

_WORD_RE = re.compile(r"\w{2,}", re.UNICODE)
_SENT_RE = re.compile(r"(?<=[.!?])\s+")
_NUM_RE = re.compile(r"\d")
_URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)
# A code-like identifier: snake_case, dotted.path, or camelCase — load-bearing, leans keep.
_IDENT_RE = re.compile(r"\w+_\w+|\w+\.\w+|[a-z]+[A-Z]\w*")


def _span_features(
    sentence: str,
    words: list[str],
    *,
    index: int,
    n: int,
    doc_freq: Counter[str],
    q_set: set[str],
    token_count: int,
) -> dict[str, float]:
    """Project one sentence onto ``byte_compressor.learned.FEATURE_ORDER``. Values are bounded to
    ~[0,1] (matching the cold-start model's identity standardization) and built from the same
    doc-level context the heuristic already computes, so the heuristic, the learned model, and the
    telemetry recorder all see byte-identical features for the same sentence."""
    unique = set(words)
    letters = [c for c in sentence if c.isalpha()]
    uppercase = sum(1 for c in letters if c.isupper())
    return {
        "char_len_norm": round(min(1.0, len(sentence) / 400.0), 6),
        "token_count_norm": round(min(1.0, token_count / 80.0), 6),
        "idf_mass": round(sum(1.0 / doc_freq[w] for w in unique) / len(unique), 6) if unique else 0.0,
        "query_overlap": round(len(unique & q_set) / len(q_set), 6) if q_set else 0.0,
        "position_index": round(index / (n - 1), 6) if n > 1 else 0.0,
        "is_lead": 1.0 if index == 0 else 0.0,
        "is_tail": 1.0 if index == n - 1 else 0.0,
        "has_number": 1.0 if _NUM_RE.search(sentence) else 0.0,
        "has_identifier": 1.0 if _IDENT_RE.search(sentence) else 0.0,
        "has_url": 1.0 if _URL_RE.search(sentence) else 0.0,
        "sentence_share": round(1.0 / n, 6) if n else 0.0,
        "uppercase_ratio": round(uppercase / len(letters), 6) if letters else 0.0,
    }


def compress_prose(
    text: str,
    *,
    query_terms: Iterable[str] = (),
    force_terms: Iterable[str] = (),
    target_keep: float = 0.5,
    count_tokens: Callable[[str], int] = len,
    score_fn: Callable[[dict[str, float]], float] | None = None,
    decisions: list[dict[str, Any]] | None = None,
) -> str:
    """Return ``text`` reduced toward ``target_keep`` of its tokens by dropping the lowest-value
    sentences. Query-relevant and forced sentences are retained; ≤2 sentences are left unchanged.
    When ``score_fn`` is given it ranks sentences by learned keep-value (1 - P(drop)) instead of the
    heuristic. When ``decisions`` is given, one ``{features, dropped}`` record per sentence is
    appended for learned-model training telemetry (no effect on the returned text)."""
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

    token_counts = [count_tokens(s) for s in sentences]
    features = [
        _span_features(sentences[i], sent_words[i], index=i, n=n, doc_freq=doc_freq, q_set=q_set, token_count=token_counts[i])
        for i in range(n)
    ]

    def heuristic(i: int) -> float:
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

    # Keep-value: higher means more worth keeping. A learned model returns 1 - P(drop) over the same
    # features; with no model we fall back to the heuristic TF-IDF/position/query score. Both rank
    # the most droppable sentences last, so the greedy keeps the highest-value ones first.
    keep_value: Callable[[int], float] = (lambda i: score_fn(features[i])) if score_fn is not None else heuristic

    forced = {i for i, s in enumerate(sentences) if any(ft in s.lower() for ft in f_set)}
    kept: set[int] = set(forced)
    running = sum(token_counts[i] for i in kept)
    for i in sorted(range(n), key=keep_value, reverse=True):
        if running >= target_tokens:
            break
        if i in kept:
            continue
        kept.add(i)
        running += token_counts[i]

    if decisions is not None:
        decisions.extend({"features": features[i], "dropped": 0 if i in kept else 1} for i in range(n))

    if len(kept) >= n:
        return text
    core = " ".join(sentences[i] for i in sorted(kept))
    return f"{lead}{core}{trail}"


__all__ = ["compress_prose"]
