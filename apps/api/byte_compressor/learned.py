"""Byte learned compressor (C3) — a per-org model that predicts, for one prose span/sentence,
`P(the span is safe to drop | span features)`.

The query-aware extractive scorer (`byte_compressor.scorer`) keeps a span's highest-value
sentences with hand-tuned TF-IDF / position / query-overlap heuristics. This phase learns those
weights per org from compression telemetry: a small L2-regularized logistic regression over the
named span primitives, where label 1 means the span was safe to drop (the answer did not change
when it was removed). The engine keeps the spans with the *lowest* drop probability. Pure Python
(no numpy, no extra dependency): training is offline/batch, inference is ~a dozen multiplies on the
hot path. Serialized to JSON (no pickle, no external artifact). A `cold_start_model` reproduces the
scorer's heuristic priors so a brand-new org is never worse than the heuristic.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Any

# Fixed, append-only feature order so a serialized model stays stable across versions. Keys
# describe one prose span/sentence in context of its parent document and the user's query; a
# missing feature defaults to 0.0 at inference. APPEND-ONLY — never reorder or insert an entry
# above the end of this tuple, or every previously serialized model mis-aligns its weight vector.
FEATURE_ORDER: tuple[str, ...] = (
    "char_len_norm",      # span length in chars, scaled into ~[0,1]
    "token_count_norm",   # span length in tokens, scaled into ~[0,1]
    "idf_mass",           # summed inverse-document-frequency of the span's terms (rarity/value)
    "query_overlap",      # fraction of query terms present in the span
    "position_index",     # span position within its document, in [0,1] (0 = first, 1 = last)
    "is_lead",            # 1.0 if this is the document's lead span/sentence
    "is_tail",            # 1.0 if this is the document's closing span/sentence
    "has_number",         # 1.0 if the span contains a digit / numeric figure
    "has_identifier",     # 1.0 if the span contains a code-like identifier (snake/camel/dotted)
    "has_url",            # 1.0 if the span contains a URL
    "sentence_share",     # this span's share of the document's sentences, in [0,1]
    "uppercase_ratio",    # fraction of letters that are uppercase (acronyms / emphasis)
)
_N = len(FEATURE_ORDER)


@dataclass
class ByteCompressionModel:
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
    return [float(features.get(name, 0.0) or 0.0) for name in FEATURE_ORDER]


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def drop_probability(model: ByteCompressionModel, features: dict[str, float]) -> float:
    """P(span is safe to drop) in [0,1]. The engine keeps the spans with the lowest value."""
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
    pos = [s for s, y in zip(scores, labels, strict=False) if y == 1]
    neg = [s for s, y in zip(scores, labels, strict=False) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for q in neg:
            wins += 1.0 if p > q else 0.5 if p == q else 0.0
    return wins / (len(pos) * len(neg))


def train_drop_model(
    examples: list[dict[str, Any]],
    *,
    org_id: int,
    version: int,
    l2: float = 1.0,
    iters: int = 400,
    lr: float = 0.3,
) -> ByteCompressionModel:
    """Weighted logistic regression. Each example: {"features": dict, "label": 0|1, "weight": float},
    where label 1 == the span was safe to drop. Falls back to the cold-start model when the data is
    too small (<2 rows) or single-class (no contrast to learn from)."""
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

    scores = [_drop_probability_raw(w, b, row) for row in std_rows]
    return ByteCompressionModel(
        org_id=org_id, version=version, weights=w, bias=b,
        feature_means=means, feature_scales=scales, n_train=n,
        auc=round(_auc(labels, scores), 5), source="trained",
    )


def _drop_probability_raw(weights: list[float], bias: float, std_row: list[float]) -> float:
    return _sigmoid(bias + sum(weights[i] * std_row[i] for i in range(_N)))


# Generic priors mirroring the scorer's direction. Standardization is identity (mean 0, scale 1)
# so these coefficients act on the raw features. Positive weight => more droppable; negative =>
# lean keep. Longer spans, low query-overlap, and non-lead/non-tail positions are safer to drop;
# spans carrying numbers, identifiers, or URLs are load-bearing facts and lean keep.
_COLD_START_WEIGHTS: dict[str, float] = {
    "char_len_norm": 0.6, "token_count_norm": 0.6,
    "idf_mass": -0.4,            # rare/high-value terms => keep
    "query_overlap": -1.6,      # on-topic for the user's question => strongly keep
    "is_lead": -1.0, "is_tail": -0.6,   # lead/closing sentences carry framing => keep
    "has_number": -0.8, "has_identifier": -0.9, "has_url": -1.0,   # concrete facts => keep
    "uppercase_ratio": -0.2,    # acronyms / emphasis => mild keep
}


def cold_start_model(*, org_id: int, version: int = 0) -> ByteCompressionModel:
    weights = [_COLD_START_WEIGHTS.get(name, 0.0) for name in FEATURE_ORDER]
    return ByteCompressionModel(
        org_id=org_id, version=version, weights=weights, bias=-0.4,
        feature_means=[0.0] * _N, feature_scales=[1.0] * _N, n_train=0,
        auc=0.5, source="cold_start",
    )


def serialize(model: ByteCompressionModel) -> str:
    return json.dumps(model.model_dump(), sort_keys=True)


def deserialize(payload: str | dict[str, Any] | None) -> ByteCompressionModel | None:
    if not payload:
        return None
    data = payload if isinstance(payload, dict) else _safe_load(payload)
    if not isinstance(data, dict) or "weights" not in data:
        return None
    try:
        return ByteCompressionModel(
            org_id=int(data.get("org_id", 0)),
            version=int(data.get("version", 0)),
            weights=[float(x) for x in data.get("weights", [])],
            bias=float(data.get("bias", 0.0)),
            feature_means=[float(x) for x in data.get("feature_means", [])],
            feature_scales=[float(x) for x in data.get("feature_scales", [])],
            n_train=int(data.get("n_train", 0)),
            auc=float(data.get("auc", 0.5)),
            source=str(data.get("source", "trained")),
        )
    except (TypeError, ValueError):
        return None


def _safe_load(payload: str) -> dict[str, Any]:
    try:
        loaded = json.loads(payload)
    except json.JSONDecodeError:
        return {}
    return loaded if isinstance(loaded, dict) else {}
