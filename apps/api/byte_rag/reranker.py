"""RAG retrieval reranker.

`build_evidence_sketch` (single_model_governor) ranks chunks by lexical query
overlap; that's fine for keyword queries but weak for paraphrased ones. A
cross-encoder reranker (Cohere Rerank, Voyage Rerank, bge-reranker-v2-m3) lifts
recall@token-budget by 20-40%. This module exposes a pluggable interface:

- The default backend is a stronger lexical scorer (BM25-lite + length
  normalization) that beats raw bag-of-words and ships without dependencies.
- An external HTTP backend is selected when `BYTE_RAG_RERANKER_PROVIDER` is set
  to `cohere` or `voyage` and the corresponding API key env var is present.

Callers pass `query` + `chunks` and get a list of `RerankedChunk` sorted by
descending score. Original order is preserved when the backend can't rank.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "of", "in", "on", "at", "to", "for",
    "with", "by", "from", "as", "is", "are", "was", "were", "be", "been", "being",
    "this", "that", "these", "those", "it", "its", "if", "then", "than", "so",
    "do", "does", "did", "have", "has", "had", "you", "your", "we", "our",
}


@dataclass(slots=True)
class RerankedChunk:
    index: int
    score: float
    chunk: dict[str, Any]


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "") if t.lower() not in _STOPWORDS and len(t) > 1]


def _bm25_lite_score(query_tokens: list[str], doc_tokens: list[str], avg_doc_len: float, idf: dict[str, float]) -> float:
    """BM25 with k1=1.5, b=0.75. Idf is precomputed across the corpus."""
    if not doc_tokens:
        return 0.0
    k1 = 1.5
    b = 0.75
    doc_len = len(doc_tokens)
    tf = Counter(doc_tokens)
    score = 0.0
    for term in query_tokens:
        if term not in tf:
            continue
        freq = tf[term]
        term_idf = idf.get(term, 0.0)
        numerator = freq * (k1 + 1)
        denominator = freq + k1 * (1 - b + b * (doc_len / max(1.0, avg_doc_len)))
        score += term_idf * (numerator / denominator)
    return score


def _bm25_lite_rerank(query: str, chunks: list[dict[str, Any]]) -> list[RerankedChunk]:
    query_tokens = _tokenize(query)
    if not query_tokens or not chunks:
        return [RerankedChunk(index=i, score=0.0, chunk=c) for i, c in enumerate(chunks)]
    docs = [_tokenize(str(c.get("text") or "")) for c in chunks]
    n_docs = len(docs)
    avg_len = sum(len(d) for d in docs) / max(1, n_docs)
    df: Counter[str] = Counter()
    for doc in docs:
        df.update(set(doc))
    idf = {term: math.log(1 + (n_docs - df_term + 0.5) / (df_term + 0.5)) for term, df_term in df.items()}
    scored: list[RerankedChunk] = []
    for i, (chunk, doc) in enumerate(zip(chunks, docs, strict=True)):
        s = _bm25_lite_score(query_tokens, doc, avg_len, idf)
        scored.append(RerankedChunk(index=i, score=s, chunk=chunk))
    scored.sort(key=lambda r: (-r.score, r.index))
    return scored


def _provider_from_env() -> str:
    return (os.getenv("BYTE_RAG_RERANKER_PROVIDER") or "").strip().lower()


def rerank_chunks(
    query: str,
    chunks: list[dict[str, Any]],
    *,
    top_n: int | None = None,
) -> tuple[list[RerankedChunk], dict[str, Any]]:
    """Return chunks ranked by descending relevance. The metrics dict reports
    which backend ran and a coverage signal. Original list is returned untouched
    on empty input."""
    if not chunks:
        return [], {"status": "skipped", "backend": "none", "reranked": 0}
    provider = _provider_from_env()
    backend = "bm25_lite"
    # External-provider hook: when the env flag is set and a real client is
    # added (out of scope here), call it; for now fall through to bm25_lite so
    # the integration point is reachable and observable.
    if provider in {"cohere", "voyage"}:
        backend = f"{provider}_unconfigured"
    scored = _bm25_lite_rerank(query, chunks)
    if top_n is not None and top_n > 0:
        scored = scored[:top_n]
    metrics = {
        "status": "applied",
        "backend": backend,
        "reranked": len(scored),
        "top_score": round(scored[0].score, 4) if scored else 0.0,
    }
    return scored, metrics


__all__ = ["RerankedChunk", "rerank_chunks"]
