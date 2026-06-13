"""Byte reranker learned phase (R3) — a per-org relevance model that turns the reranker's lexical
fusion into `P(this chunk is RELEVANT | (query, chunk) features)`.

Phase R1/R2 fuse BM25-lite, semantic-term overlap, and Reciprocal Rank Fusion (see
``byte_rag.reranker``) into a rank-only order. This module is the optional learned layer on top:
trained on Byte's own verified-answer telemetry — a (query, chunk) pair is labelled 1 when the
chunk was cited as evidence in an answer that passed verification, 0 when it was retrieved but not
worth retaining — it is a small L2-regularized logistic regression over the named reranker signals.

Pure Python (no numpy, no extra dependency): training is offline/batch, inference is ~a dozen
multiplies on the hot path. Serialized to JSON (no pickle, no external artifact). A
``cold_start_model`` reproduces the lexical-fusion priors so a brand-new org's learned score never
ranks worse than the heuristic it replaces. This module deliberately imports nothing from
``byte_api`` so it stays unit-testable in isolation.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Any

# Fixed, APPEND-ONLY feature order so a serialized model stays weight-aligned across versions.
# NEVER reorder or insert above existing names, or every persisted model mis-maps its weight
# vector; new signals are appended to the end only. Keys mirror the per-chunk signals
# byte_rag.reranker already computes for each candidate (bm25 score + its rank, semantic-term
# overlap, RRF inputs); the remaining keys describe the chunk itself (length, source/query match,
# salience, position). A feature missing at inference defaults to 0.0 (see ``_vec``).
FEATURE_ORDER: tuple[str, ...] = (
    "bm25_rank_norm",      # 1 - rank/N of the chunk's BM25-lite score within the candidate set
    "bm25_score",          # raw BM25-lite term score (reranker._bm25_lite_ranks)
    "semantic_overlap",    # |query_terms & chunk_terms| (reranker's semantic signal)
    "jaccard",             # |query_terms & chunk_terms| / |union| — scale-free overlap
    "dense_cosine",        # embedding cosine similarity, 0.0 until the dense phase fills it in
    "chunk_len_norm",      # chunk token length / a soft cap, clamped to [0, 1]
    "source_match",        # query terms also present in the chunk's source/title field
    "salience_density",    # share of the chunk's terms that overlap the query (focus, not size)
    "query_len_norm",      # query token length / a soft cap, clamped to [0, 1]
    "position_norm",       # 1 - original_index/N — the retriever's own incoming order
)
_N = len(FEATURE_ORDER)


@dataclass
class ByteRerankerModel:
    org_id: int
    version: int
    weights: list[float]          # standardized-feature coefficients, len == _N
    bias: float
    feature_means: list[float]
    feature_scales: list[float]   # std-devs (>=1e-6), len == _N
    n_train: int
    auc: float
    source: str = "trained"       # "trained" | "cold_start"

    def model_dump(self) -> dict[str, Any]:
        return asdict(self)


def _vec(features: dict[str, float]) -> list[float]:
    """Project a feature dict onto FEATURE_ORDER, padding any missing/None key to 0.0."""
    return [float(features.get(name, 0.0) or 0.0) for name in FEATURE_ORDER]


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def relevance_probability(model: ByteRerankerModel, features: dict[str, float]) -> float:
    """P(chunk is relevant) in [0, 1] for one (query, chunk) pair. Standardizes each feature with
    the model's stored mean/scale, then a sigmoid. Missing features pad to 0.0 and the loop is
    bounded by ``min(_N, len(weights))`` so a shorter (older) weight vector still scores."""
    x = _vec(features)
    z = float(model.bias)
    weights = model.weights
    means = model.feature_means
    scales = model.feature_scales
    for i in range(min(_N, len(weights))):
        scale = scales[i] if i < len(scales) and scales[i] else 1.0
        mean = means[i] if i < len(means) else 0.0
        z += float(weights[i]) * ((x[i] - mean) / scale)
    return max(0.0, min(1.0, _sigmoid(z)))


def _standardize(rows: list[list[float]]) -> tuple[list[float], list[float]]:
    n = len(rows)
    means = [0.0] * _N
    for row in rows:
        for i in range(_N):
            means[i] += row[i]
    means = [m / n for m in means]
    scales = [0.0] * _N
    for row in rows:
        for i in range(_N):
            d = row[i] - means[i]
            scales[i] += d * d
    scales = [max(1e-6, math.sqrt(s / n)) for s in scales]
    return means, scales


def _auc(labels: list[int], scores: list[float]) -> float:
    """Mann-Whitney AUC: P(score(relevant) > score(irrelevant)), ties counted as 0.5. Returns 0.5
    when either class is absent (a single-class set has no ranking to measure)."""
    pos = [s for s, y in zip(scores, labels, strict=False) if y == 1]
    neg = [s for s, y in zip(scores, labels, strict=False) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for q in neg:
            wins += 1.0 if p > q else 0.5 if p == q else 0.0
    return wins / (len(pos) * len(neg))


def train_relevance_model(
    examples: list[dict[str, Any]],
    *,
    org_id: int,
    version: int,
    l2: float = 1.0,
    iters: int = 400,
    lr: float = 0.3,
) -> ByteRerankerModel:
    """Weighted logistic regression over the reranker signals. Each example is
    ``{"features": dict, "label": 1|0, "weight": float}`` where label 1 == the chunk was cited as
    evidence in a verified answer, 0 == retrieved but not retained. Falls back to the cold-start
    model when there are fewer than two rows or the labels are single-class (no gradient signal)."""
    rows = [_vec(ex.get("features") or {}) for ex in examples]
    labels = [1 if int(ex.get("label", 0)) == 1 else 0 for ex in examples]
    weights_in = [max(0.0, float(ex.get("weight", 1.0) or 0.0)) for ex in examples]
    if len(rows) < 2 or len(set(labels)) < 2:
        return cold_start_model(org_id=org_id, version=version)

    means, scales = _standardize(rows)
    std_rows = [[(row[i] - means[i]) / scales[i] for i in range(_N)] for row in rows]
    w = [0.0] * _N
    b = 0.0
    n = len(std_rows)
    total_w = sum(weights_in) or float(n)
    for _ in range(iters):
        grad_w = [0.0] * _N
        grad_b = 0.0
        for row, y, sample_w in zip(std_rows, labels, weights_in, strict=False):
            z = b + sum(w[i] * row[i] for i in range(_N))
            err = (_sigmoid(z) - y) * sample_w
            grad_b += err
            for i in range(_N):
                grad_w[i] += err * row[i]
        b -= lr * grad_b / total_w
        for i in range(_N):
            w[i] -= lr * (grad_w[i] / total_w + l2 * w[i] / total_w)

    scores = [_relevance_raw(w, b, row) for row in std_rows]
    return ByteRerankerModel(
        org_id=org_id, version=version, weights=w, bias=b,
        feature_means=means, feature_scales=scales, n_train=n,
        auc=round(_auc(labels, scores), 5), source="trained",
    )


def _relevance_raw(weights: list[float], bias: float, std_row: list[float]) -> float:
    return _sigmoid(bias + sum(weights[i] * std_row[i] for i in range(_N)))


# Generic priors mirroring the reranker's lexical fusion: a chunk is more likely relevant the
# higher its BM25 score (and BM25 rank), its semantic-term overlap, its Jaccard overlap, and its
# dense cosine. Length / position get small weights so size alone never dominates focus, and
# salience_density (overlap as a share of the chunk's own terms) gets a positive nudge. The bias is
# negative because, across a candidate set, most chunks are NOT the cited evidence. Standardization
# is identity (mean 0, scale 1) here so these coefficients act directly on the raw feature values.
_COLD_START_WEIGHTS: dict[str, float] = {
    "bm25_rank_norm": 1.2,
    "bm25_score": 0.8,
    "semantic_overlap": 0.35,
    "jaccard": 1.5,
    "dense_cosine": 1.4,
    "salience_density": 0.6,
    "source_match": 0.4,
    "chunk_len_norm": 0.1,
    "query_len_norm": 0.0,
    "position_norm": 0.3,
}


def cold_start_model(*, org_id: int, version: int = 0) -> ByteRerankerModel:
    """Priors-only model for an org with no training data yet: lexical-fusion direction baked into
    fixed weights so the learned score is never worse than the heuristic it shadows."""
    weights = [_COLD_START_WEIGHTS.get(name, 0.0) for name in FEATURE_ORDER]
    return ByteRerankerModel(
        org_id=org_id, version=version, weights=weights, bias=-0.8,
        feature_means=[0.0] * _N, feature_scales=[1.0] * _N, n_train=0,
        auc=0.5, source="cold_start",
    )


def serialize(model: ByteRerankerModel) -> str:
    return json.dumps(model.model_dump(), sort_keys=True)


def deserialize(payload: str | dict[str, Any] | None) -> ByteRerankerModel | None:
    if not payload:
        return None
    data = payload if isinstance(payload, dict) else _safe_load(payload)
    if not isinstance(data, dict) or "weights" not in data:
        return None
    try:
        return ByteRerankerModel(
            org_id=int(data.get("org_id", 0)),
            version=int(data.get("version", 0)),
            weights=[float(x) for x in data.get("weights", [])],
            bias=float(data.get("bias", 0.0)),
            feature_means=[float(x) for x in data.get("feature_means", [])],
            feature_scales=[float(x) for x in data.get("feature_scales", [])],
            n_train=int(data.get("n_train", 0)),
            auc=float(data.get("auc", 0.5)),
            source=str(data.get("source", "cold_start")),
        )
    except (TypeError, ValueError):
        return None


def _safe_load(payload: str) -> dict[str, Any]:
    try:
        loaded = json.loads(payload)
    except json.JSONDecodeError:
        return {}
    return loaded if isinstance(loaded, dict) else {}


__all__ = [
    "FEATURE_ORDER",
    "ByteRerankerModel",
    "cold_start_model",
    "deserialize",
    "relevance_probability",
    "serialize",
    "train_relevance_model",
]
