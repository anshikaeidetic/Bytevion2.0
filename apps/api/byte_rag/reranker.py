"""Byte RAG reranker — fuse lexical signals, diversify, and carry a trusted relevance order.

Pure-Python, no dependencies. Two lexical signals are computed over the candidate chunks — a
BM25-lite term score and a query/chunk semantic-term overlap — and combined with Reciprocal Rank
Fusion (rank-based, so the two scales never need calibrating). Maximal Marginal Relevance then
reorders the fused list, demoting near-duplicate chunks so the downstream token budget drops them
first. Each returned chunk carries an order-encoding score (``RERANK_SCORE_KEY``) so the evidence
assembly step reproduces this final order instead of re-deriving relevance from scratch.

Dense (embedding) and learned signals plug into the same fusion in later phases via ``mode``; an
empty or query-less input returns the original order untouched so the caller is never worse off.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from byte_api.byte_utils import semantic_terms, term_similarity

# Written onto each ranked chunk so build_evidence_sketch can order by the reranker's final
# (post-MMR) order without recomputing relevance — reconciles the formerly-redundant second ranker.
RERANK_SCORE_KEY = "_byte_rerank_score"

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "of", "in", "on", "at", "to", "for",
    "with", "by", "from", "as", "is", "are", "was", "were", "be", "been", "being",
    "this", "that", "these", "those", "it", "its", "if", "then", "than", "so",
    "do", "does", "did", "have", "has", "had", "you", "your", "we", "our",
}

# RRF damping (Cormack et al.): smooths any single ranker's contribution so no list dominates.
_RRF_K = 60
# MMR relevance/novelty trade-off and the similarity above which a chunk counts as a near-duplicate.
_MMR_LAMBDA = 0.7
_DEDUP_SIMILARITY = 0.92


@dataclass(slots=True)
class RerankedChunk:
    index: int                                   # original position in the input list
    score: float                                 # final order score in (0, 1], descending by rank
    chunk: dict[str, Any]
    signals: dict[str, float] = field(default_factory=dict)


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "") if t.lower() not in _STOPWORDS and len(t) > 1]


def _bm25_lite_score(query_tokens: list[str], doc_tokens: list[str], avg_doc_len: float, idf: dict[str, float]) -> float:
    """BM25 with k1=1.5, b=0.75. idf is precomputed across the candidate set."""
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


def _bm25_lite_ranks(query: str, doc_token_lists: list[list[str]]) -> list[float]:
    """Per-chunk BM25-lite score, index-aligned with the candidate list."""
    query_tokens = _tokenize(query)
    if not query_tokens:
        return [0.0] * len(doc_token_lists)
    n_docs = len(doc_token_lists)
    avg_len = sum(len(d) for d in doc_token_lists) / max(1, n_docs)
    df: Counter[str] = Counter()
    for doc in doc_token_lists:
        df.update(set(doc))
    idf = {term: math.log(1 + (n_docs - df_term + 0.5) / (df_term + 0.5)) for term, df_term in df.items()}
    return [_bm25_lite_score(query_tokens, doc, avg_len, idf) for doc in doc_token_lists]


def _rrf_fuse(score_lists: list[list[float]], *, k: int = _RRF_K) -> dict[int, float]:
    """Reciprocal Rank Fusion of any number of per-chunk score lists. Each list is ranked
    (descending, index tie-break) and contributes 1/(k + rank) to its chunk's fused score, so the
    absolute scales of the rankers never have to be reconciled."""
    fused: dict[int, float] = {}
    n = len(score_lists[0]) if score_lists else 0
    for scores in score_lists:
        ordered = sorted(range(n), key=lambda i: (-scores[i], i))
        for rank, idx in enumerate(ordered):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return fused


def _mmr_order(
    fused: dict[int, float],
    chunk_terms: list[list[str]],
    *,
    lambda_: float = _MMR_LAMBDA,
    dedup_similarity: float = _DEDUP_SIMILARITY,
) -> tuple[list[int], int]:
    """Greedy Maximal Marginal Relevance over the fused scores. Reorders ALL indices (never drops
    one) so a near-duplicate is demoted rather than lost, and the token budget downstream decides
    what actually fits. Returns the diversified order plus the count of chunks selected while
    near-duplicate (term similarity >= dedup_similarity) of an already-selected chunk. O(n^2) in
    chunk count, which is tiny for RAG candidate sets."""
    remaining = sorted(fused, key=lambda i: (-fused[i], i))
    if not remaining:
        return [], 0
    values = list(fused.values())
    lo, hi = min(values), max(values)

    def rel(i: int) -> float:
        return (fused[i] - lo) / (hi - lo) if hi > lo else 1.0

    selected: list[int] = [remaining.pop(0)]
    near_duplicates = 0
    while remaining:
        best_i: int | None = None
        best_mmr = -2.0
        best_sim = 0.0
        for i in remaining:
            max_sim = max(term_similarity(chunk_terms[i], chunk_terms[s]) for s in selected)
            mmr = lambda_ * rel(i) - (1.0 - lambda_) * max_sim
            if mmr > best_mmr:
                best_mmr, best_i, best_sim = mmr, i, max_sim
        selected.append(best_i)  # type: ignore[arg-type]
        remaining.remove(best_i)
        if best_sim >= dedup_similarity:
            near_duplicates += 1
    return selected, near_duplicates


def _dense_ranks(query: str, chunks: list[dict[str, Any]]) -> list[float] | None:
    """Per-chunk cosine similarity to the query from the local embedder, or None when no embedder
    is available (the caller then fuses lexical signals only). Lazy import so the embedder's
    optional onnxruntime dependency is never touched on the pure-lexical path."""
    from .embedder import available, cosine, embed_texts
    if not available():
        return None
    texts = [str(c.get("text") or "") for c in chunks]
    vectors = embed_texts([query, *texts])
    if not vectors or len(vectors) != len(texts) + 1:
        return None
    query_vec = vectors[0]
    return [cosine(query_vec, vec) for vec in vectors[1:]]


def _cross_encoder_ranks(query: str, chunks: list[dict[str, Any]]) -> list[float] | None:
    """Per-chunk relevance from a local cross-encoder, or None when none is available (the caller
    then fuses lexical/dense only). Lazy import so the optional onnxruntime dependency is never
    touched on the default path."""
    from .cross_encoder import available, score_pairs
    if not available():
        return None
    texts = [str(c.get("text") or "") for c in chunks]
    scores = score_pairs(query, texts)
    if scores is None or len(scores) != len(texts):
        return None
    return scores


def rerank_chunks(
    query: str,
    chunks: list[dict[str, Any]],
    *,
    top_n: int | None = None,
    mode: str = "lexical",
    settings: Any | None = None,
    model: Any | None = None,
) -> tuple[list[RerankedChunk], dict[str, Any]]:
    """Rank chunks by fused relevance (RRF over BM25-lite + semantic-term overlap), diversify with
    MMR, and write the final order onto each returned chunk (``RERANK_SCORE_KEY``, descending). The
    metrics dict reports the backend, top relevance, score gap, MMR near-duplicate count, and
    latency. Empty input returns an empty list; a query with no usable terms preserves input order."""
    started = time.perf_counter()
    empty_metrics = {"status": "skipped", "backend": "none", "reranked": 0, "mmr_dropped": 0, "top_relevance": 0.0, "score_gap": 0.0, "latency_us": 0}
    if not chunks:
        return [], empty_metrics

    doc_token_lists = [_tokenize(str(c.get("text") or "")) for c in chunks]
    query_terms = set(semantic_terms(query, limit=96))
    chunk_terms = [semantic_terms(f"{c.get('source', '')} {c.get('text', '')}", limit=128) for c in chunks]

    bm25 = _bm25_lite_ranks(query, doc_token_lists)
    chunk_term_sets = [set(terms) for terms in chunk_terms]
    semantic = [float(len(query_terms & terms)) for terms in chunk_term_sets]

    # Optional dense (embedding) signal — computed once here so it can feed BOTH the RRF fusion and
    # the per-chunk feature vectors below. None on the pure-lexical path (no embedder available).
    dense: list[float] | None = None
    if mode in {"hybrid", "learned", "cross_encoder"}:
        dense = _dense_ranks(query, chunks)

    # Per-chunk feature vector (FEATURE_ORDER in byte_rag.learned) — always computed so the finalize
    # path can record learned-model training telemetry regardless of mode, and so a learned model
    # (when supplied) scores from exactly these features. Cheap arithmetic over already-computed
    # signals; the one extra cost is a small semantic_terms() over each chunk's source field.
    n_chunks = len(chunks)
    bm25_rank_of = {idx: rank for rank, idx in enumerate(sorted(range(n_chunks), key=lambda i: (-bm25[i], i)))}
    q_len = max(1, len(query_terms))
    features_by_idx: list[dict[str, float]] = []
    for idx in range(n_chunks):
        terms = chunk_term_sets[idx]
        union = len(query_terms | terms) or 1
        source_terms = set(semantic_terms(str(chunks[idx].get("source") or ""), limit=48))
        features_by_idx.append({
            "bm25_rank_norm": round(1.0 - bm25_rank_of[idx] / n_chunks, 6),
            "bm25_score": round(bm25[idx], 6),
            "semantic_overlap": semantic[idx],
            "jaccard": round(len(query_terms & terms) / union, 6),
            "dense_cosine": round(dense[idx], 6) if dense is not None else 0.0,
            "chunk_len_norm": round(min(1.0, len(doc_token_lists[idx]) / 256.0), 6),
            "source_match": round(len(query_terms & source_terms) / q_len, 6),
            "salience_density": round(len(query_terms & terms) / (len(terms) or 1), 6),
            "query_len_norm": round(min(1.0, len(query_terms) / 32.0), 6),
            "position_norm": round(1.0 - idx / n_chunks, 6),
        })

    # Lexical signals always; dense joins when available; the per-org learned relevance model (R3)
    # and the local cross-encoder (R4) join as INDEPENDENT RRF inputs — in cross_encoder mode a
    # supplied learned model is fused alongside the cross-encoder rather than replaced by it (RRF
    # is rank-based, so each added signal can only refine the order — on-by-default stays safe).
    # Backends: rrf_learned (model only), rrf_cross_encoder (CE only),
    # rrf_cross_encoder_learned (both fused).
    score_lists = [bm25, semantic]
    backend = "rrf_lexical"
    if dense is not None:
        score_lists.append(dense)
        backend = "rrf_hybrid"
    learned_joined = False
    if mode in {"learned", "cross_encoder"} and model is not None:
        from .learned import relevance_probability
        score_lists.append([relevance_probability(model, features_by_idx[i]) for i in range(n_chunks)])
        learned_joined = True
        backend = "rrf_learned"
    if mode == "cross_encoder":
        ce = _cross_encoder_ranks(query, chunks)
        if ce is not None:
            score_lists.append(ce)
            backend = "rrf_cross_encoder_learned" if learned_joined else "rrf_cross_encoder"
    fused = _rrf_fuse(score_lists)

    order, mmr_dropped = _mmr_order(fused, chunk_terms)
    f_values = list(fused.values())
    f_max = max(f_values) if f_values else 1.0
    n = len(order)

    ranked: list[RerankedChunk] = []
    for position, idx in enumerate(order):
        order_score = round((n - position) / n, 6)
        carried = dict(chunks[idx])
        carried[RERANK_SCORE_KEY] = order_score
        ranked.append(RerankedChunk(
            index=idx,
            score=order_score,
            chunk=carried,
            signals={
                "bm25": round(bm25[idx], 4),
                "semantic": round(semantic[idx], 4),
                "rrf": round(fused[idx], 6),
                "relevance": round(fused[idx] / f_max, 6) if f_max > 0 else 0.0,
                "features": features_by_idx[idx],
            },
        ))

    if top_n is not None and top_n > 0:
        ranked = ranked[:top_n]

    relevance_sorted = sorted((fused[i] / f_max for i in fused), reverse=True) if f_max > 0 else [0.0]
    metrics = {
        "status": "applied",
        "backend": backend,
        "reranked": len(ranked),
        "mmr_dropped": mmr_dropped,
        "top_relevance": round(relevance_sorted[0], 6),
        "score_gap": round(relevance_sorted[0] - relevance_sorted[1], 6) if len(relevance_sorted) >= 2 else round(relevance_sorted[0], 6),
        "latency_us": int((time.perf_counter() - started) * 1_000_000),
    }
    return ranked, metrics


__all__ = ["RERANK_SCORE_KEY", "RerankedChunk", "rerank_chunks"]
