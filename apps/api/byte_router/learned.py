"""Byte learned router — a per-org win-probability model that replaces the heuristic
decision_score with `P(the strong model is worth it | prompt features)`.

Trained on Byte's own outcome telemetry (compare pairs labelled by dominance_status), it is a
small L2-regularized logistic regression over the named `feature_vector` primitives. Pure
Python (no extra dependency): training is offline/batch, inference is ~two dozen multiplies on
the hot path. Serialized to JSON (no pickle, no external artifact). A `cold_start_model`
reproduces today's heuristic priors so a brand-new org is never worse than the heuristic.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Any

# Fixed, append-only feature order so a serialized model stays stable across versions. Keys
# mirror byte_router.engine.feature_vector(); a missing feature defaults to 0.0 at inference.
FEATURE_ORDER: tuple[str, ...] = (
    "char_len", "token_count", "word_count", "unique_ratio", "high_kw", "mid_kw", "signal_kw",
    "has_structure", "has_code_fence", "digit_count", "non_ascii", "question_marks",
    "unicode_math", "latex_math", "explanatory", "workflow", "line_count", "sentence_count",
    "anchor_overlap", "score_matrix", "score_classifier", "score_rank", "score_reason",
    # Phase 5 measured-capability features (APPEND-ONLY — never reorder or insert above this line,
    # or every serialized model mis-aligns its weight vector). These describe the candidate aliases,
    # not the prompt, so feature_vector() emits them as 0.0 and they are merged in at decision time
    # from ByteModelCapabilityObservation only when the capability flag is on and both aliases have
    # enough observed requests. win_probability bounds its loop to min(_N, len(weights)) and _vec
    # pads missing keys to 0.0, so a shorter (pre-Phase-5) weight vector keeps scoring identically.
    "cap_observed", "cap_eff_latency_norm", "cap_strong_latency_norm", "cap_latency_gap_norm",
    "cap_eff_pass_rate", "cap_strong_pass_rate", "cap_pass_rate_gap",
    "cap_eff_error_rate", "cap_strong_error_rate",
)
_N = len(FEATURE_ORDER)


@dataclass
class ByteLearnedModel:
    org_id: int
    kind: str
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


def win_probability(model: ByteLearnedModel, features: dict[str, float]) -> float:
    """P(route to strong) in [0,1]. Used as the drop-in decision_score."""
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


def train_win_model(
    examples: list[dict[str, Any]],
    *,
    org_id: int,
    kind: str,
    version: int,
    l2: float = 1.0,
    iters: int = 400,
    lr: float = 0.3,
) -> ByteLearnedModel:
    """Weighted logistic regression. Each example: {"features": dict, "label": 0|1, "weight": float}.
    Falls back to the cold-start model when the data is too small or single-class."""
    rows = [_vec(ex.get("features") or {}) for ex in examples]
    labels = [1 if int(ex.get("label", 0)) == 1 else 0 for ex in examples]
    weights_in = [max(0.0, float(ex.get("weight", 1.0) or 0.0)) for ex in examples]
    if len(rows) < 2 or len(set(labels)) < 2:
        return cold_start_model(org_id=org_id, kind=kind, version=version)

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

    scores = [win_probability_raw(w, b, row) for row in std_rows]
    return ByteLearnedModel(
        org_id=org_id, kind=kind, version=version, weights=w, bias=b,
        feature_means=means, feature_scales=scales, n_train=n,
        auc=round(_auc(labels, scores), 5), source="trained",
    )


def win_probability_raw(weights: list[float], bias: float, std_row: list[float]) -> float:
    return _sigmoid(bias + sum(weights[i] * std_row[i] for i in range(_N)))


# Generic priors mirroring the heuristic's direction (bigger/structured/keyword-heavy prompts
# lean strong). Standardization is identity (mean 0, scale 1) so these act on raw features.
_COLD_START_WEIGHTS: dict[str, float] = {
    "score_matrix": 1.4, "score_classifier": 1.6, "score_reason": 1.0, "score_rank": 0.6,
    "high_kw": 0.25, "signal_kw": 0.5, "has_structure": 0.2, "has_code_fence": 0.2,
    "unicode_math": 0.3, "latex_math": 0.25, "char_len": 0.0004,
    # Phase 5 measured-capability priors (small, so the cold-start model leans on the prompt
    # signals above; a trained model learns the real magnitudes). All zero when cap_observed==0
    # because feature_vector emits 0.0 for every capability key until the merge fills them in.
    # Direction: lean strong when efficiency is the slower / higher-error / lower-quality lane,
    # and pull back from strong when strong itself is the high-error lane.
    "cap_latency_gap_norm": 0.15, "cap_pass_rate_gap": 0.4, "cap_eff_error_rate": 0.3,
    "cap_strong_error_rate": -0.3,
}


def cold_start_model(*, org_id: int, kind: str, version: int = 0) -> ByteLearnedModel:
    weights = [_COLD_START_WEIGHTS.get(name, 0.0) for name in FEATURE_ORDER]
    return ByteLearnedModel(
        org_id=org_id, kind=kind, version=version, weights=weights, bias=-1.1,
        feature_means=[0.0] * _N, feature_scales=[1.0] * _N, n_train=0,
        auc=0.5, source="cold_start",
    )


def serialize(model: ByteLearnedModel) -> str:
    return json.dumps(model.model_dump(), sort_keys=True)


def deserialize(payload: str | dict[str, Any] | None) -> ByteLearnedModel | None:
    if not payload:
        return None
    data = payload if isinstance(payload, dict) else _safe_load(payload)
    if not isinstance(data, dict) or "weights" not in data:
        return None
    try:
        return ByteLearnedModel(
            org_id=int(data.get("org_id", 0)),
            kind=str(data.get("kind", "byte_matrix")),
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
