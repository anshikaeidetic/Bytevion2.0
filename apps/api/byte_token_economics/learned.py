"""Byte learned cost-ratio model: a per-org regressor that replaces the static prediction /
prefill acceptance ratios with `E[fraction of output tokens the strategy actually saves | features]`.

Token economics has two free numbers today: the Predicted-Outputs acceptance ratio (a predicted
token that the provider accepts is billed at ~0.0625x output, so the static model assumes the whole
prediction lands) and the assistant-prefill ratio (the opener tokens are billed at full output but
the strategy is assumed to recover ~0.2x of the input framing). Both are blunt. This module learns
the REAL acceptance from Byte's own realized-savings telemetry (each row labelled by the realized
prediction acceptance rate from provider usage), so a low-overlap edit no longer assumes a free win.

Small L2-regularized linear regression over named features, clamped to [0, 1]. Pure Python (no
numpy, no byte_api import at module top): training is offline/batch, inference is ~two dozen
multiplies on the hot path. Serialized to JSON (no pickle). A `cold_start_model` REPRODUCES today's
static 0.0625 prediction / 0.2 prefill ratios so a brand-new org is never worse than the heuristic.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Any

# Fixed, append-only feature order so a serialized model stays stable across versions. Keys mirror
# byte_token_economics.engine.economics_feature_vector(); a missing feature defaults to 0.0 at
# inference. NEVER reorder or insert above the trailing block, or every serialized model mis-aligns
# its weight vector. expected_acceptance bounds its loop to min(_N, len(weights)) and _vec pads
# missing keys to 0.0, so a shorter (older) weight vector keeps scoring identically.
FEATURE_ORDER: tuple[str, ...] = (
    # intent one-hot
    "intent_code_edit", "intent_code_example", "intent_refine", "intent_explanation",
    "intent_short_answer", "intent_full_generation", "intent_other",
    # provider family / capability flags
    "family_messages", "family_compatible", "family_other",
    "prefill_eligible", "prediction_eligible",
    # token-count magnitudes (log1p-scaled so a 10-token and a 10k-token prompt are comparable)
    "prompt_tokens_log", "predicted_tokens_log",
    # the kill-switch feature: token-set Jaccard overlap of the prediction source vs the latest
    # user instruction. Low overlap => the model is unlikely to accept the prediction.
    "overlap",
)
_N = len(FEATURE_ORDER)

# The static ratios the engine used before this model existed. The cold-start model reproduces
# these EXACTLY so a brand-new org (or any org whose model has not been promoted to active) keeps
# the legacy behaviour bit-for-bit. acceptance = 1 - output_cost_ratio for prediction (a token the
# provider accepts is billed at output_cost_ratio of full price, so the saved fraction is its
# complement); for prefill the saved fraction is 1 - input_cost_ratio of the framing.
STATIC_PREDICTION_OUTPUT_RATIO = 0.0625
STATIC_PREFILL_INPUT_RATIO = 0.2
STATIC_PREDICTION_ACCEPTANCE = 1.0 - STATIC_PREDICTION_OUTPUT_RATIO  # 0.9375
STATIC_PREFILL_ACCEPTANCE = 1.0 - STATIC_PREFILL_INPUT_RATIO          # 0.8


@dataclass
class ByteTokenEconomicsModel:
    org_id: int
    kind: str
    version: int
    weights: list[float]          # standardized-feature coefficients, len == _N
    bias: float
    feature_means: list[float]
    feature_scales: list[float]   # std-devs (>=1e-6), len == _N
    n_train: int
    r2: float
    source: str = "trained"       # "trained" | "cold_start"

    def model_dump(self) -> dict[str, Any]:
        return asdict(self)


def _vec(features: dict[str, float]) -> list[float]:
    return [float(features.get(name, 0.0) or 0.0) for name in FEATURE_ORDER]


def _clamp01(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def expected_acceptance(model: ByteTokenEconomicsModel, features: dict[str, float]) -> float:
    """E[saved output-token fraction] in [0,1]. Drop-in for the static acceptance ratio.

    A cold-start model returns the static prediction acceptance (0.9375) for a prediction-eligible
    request and the static prefill acceptance (0.8) for a prefill-only request, so the engine's
    expected-savings math is byte-identical to the pre-model behaviour. A trained model returns the
    learned, feature-conditioned acceptance instead.
    """
    x = _vec(features)
    z = float(model.bias)
    weights = model.weights
    means = model.feature_means
    scales = model.feature_scales
    for i in range(min(_N, len(weights))):
        scale = scales[i] if i < len(scales) and scales[i] else 1.0
        mean = means[i] if i < len(means) else 0.0
        z += float(weights[i]) * ((x[i] - mean) / scale)
    return _clamp01(z)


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


def _r2(targets: list[float], preds: list[float]) -> float:
    n = len(targets)
    if n == 0:
        return 0.0
    mean_t = sum(targets) / n
    ss_tot = sum((t - mean_t) ** 2 for t in targets)
    ss_res = sum((t - p) ** 2 for t, p in zip(targets, preds, strict=False))
    if ss_tot <= 1e-12:
        return 0.0
    return 1.0 - (ss_res / ss_tot)


def train_acceptance_model(
    examples: list[dict[str, Any]],
    *,
    org_id: int,
    kind: str,
    version: int,
    l2: float = 1.0,
    iters: int = 400,
    lr: float = 0.3,
    holdout_frac: float = 0.25,
) -> ByteTokenEconomicsModel:
    """L2-regularized linear regression on realized acceptance. Each example:
    {"features": dict, "label": float in [0,1], "weight": float}. The label is the REALIZED saved
    output-token fraction from provider usage (e.g. accepted_prediction_tokens / predicted_tokens).

    Held-out: the last ``holdout_frac`` of the (caller-shuffled) examples is reserved for the
    reported r2 so a parent can gate shadow->active promotion on out-of-sample fit. Falls back to
    the cold-start model when the data is too small or degenerate (zero target variance), so a
    sparse org is never worse than the static ratios.
    """
    rows_all = [_vec(ex.get("features") or {}) for ex in examples]
    labels_all = [_clamp01(float(ex.get("label", 0.0) or 0.0)) for ex in examples]
    weights_all = [max(0.0, float(ex.get("weight", 1.0) or 0.0)) for ex in examples]
    if len(rows_all) < 4:
        return cold_start_model(org_id=org_id, kind=kind, version=version)
    if max(labels_all) - min(labels_all) < 1e-9:
        return cold_start_model(org_id=org_id, kind=kind, version=version)

    n_hold = max(1, int(len(rows_all) * holdout_frac)) if holdout_frac > 0 else 0
    n_fit = len(rows_all) - n_hold
    if n_fit < 2:
        n_fit = len(rows_all)
        n_hold = 0
    rows = rows_all[:n_fit]
    labels = labels_all[:n_fit]
    weights_in = weights_all[:n_fit]

    means, scales = _standardize(rows)
    std_rows = [[(row[i] - means[i]) / scales[i] for i in range(_N)] for row in rows]
    w = [0.0] * _N
    b = sum(labels) / len(labels)  # start at the mean so a zero-signal fit returns the base rate
    n = len(std_rows)
    total_w = sum(weights_in) or float(n)
    for _ in range(iters):
        grad_w = [0.0] * _N
        grad_b = 0.0
        for row, y, sample_w in zip(std_rows, labels, weights_in, strict=False):
            pred = b + sum(w[i] * row[i] for i in range(_N))
            err = (pred - y) * sample_w
            grad_b += err
            for i in range(_N):
                grad_w[i] += err * row[i]
        b -= lr * grad_b / total_w
        for i in range(_N):
            w[i] -= lr * (grad_w[i] / total_w + l2 * w[i] / total_w)

    eval_rows = rows_all[n_fit:] if n_hold else rows_all
    eval_labels = labels_all[n_fit:] if n_hold else labels_all
    eval_preds = [
        _clamp01(b + sum(w[i] * ((row[i] - means[i]) / scales[i]) for i in range(_N)))
        for row in eval_rows
    ]
    return ByteTokenEconomicsModel(
        org_id=org_id, kind=kind, version=version, weights=w, bias=b,
        feature_means=means, feature_scales=scales, n_train=n,
        r2=round(_r2(eval_labels, eval_preds), 5), source="trained",
    )


def cold_start_model(*, org_id: int, kind: str, version: int = 0) -> ByteTokenEconomicsModel:
    """A model that REPRODUCES the static ratios. Standardization is identity (mean 0, scale 1) so
    the weights act on the raw 0/1 eligibility flags directly.

    bias = STATIC_PREFILL_ACCEPTANCE (0.8) is the baseline a prefill-only request gets. A
    prediction-eligible request additionally carries the ``prediction_eligible`` flag, whose weight
    lifts the output to STATIC_PREDICTION_ACCEPTANCE (0.9375). A request with neither flag (the
    strategy is ``none``) still returns 0.8, but the engine never reads acceptance for a ``none``
    plan, so that value is inert. This makes a new org byte-identical to the legacy behaviour.
    """
    weights = [0.0] * _N
    idx = {name: i for i, name in enumerate(FEATURE_ORDER)}
    weights[idx["prediction_eligible"]] = STATIC_PREDICTION_ACCEPTANCE - STATIC_PREFILL_ACCEPTANCE
    return ByteTokenEconomicsModel(
        org_id=org_id, kind=kind, version=version, weights=weights,
        bias=STATIC_PREFILL_ACCEPTANCE,
        feature_means=[0.0] * _N, feature_scales=[1.0] * _N, n_train=0,
        r2=0.0, source="cold_start",
    )


def serialize(model: ByteTokenEconomicsModel) -> str:
    return json.dumps(model.model_dump(), sort_keys=True)


def deserialize(payload: str | dict[str, Any] | None) -> ByteTokenEconomicsModel | None:
    if not payload:
        return None
    data = payload if isinstance(payload, dict) else _safe_load(payload)
    if not isinstance(data, dict) or "weights" not in data:
        return None
    try:
        return ByteTokenEconomicsModel(
            org_id=int(data.get("org_id", 0)),
            kind=str(data.get("kind", "byte_token_economics")),
            version=int(data.get("version", 0)),
            weights=[float(x) for x in data.get("weights", [])],
            bias=float(data.get("bias", 0.0)),
            feature_means=[float(x) for x in data.get("feature_means", [])],
            feature_scales=[float(x) for x in data.get("feature_scales", [])],
            n_train=int(data.get("n_train", 0)),
            r2=float(data.get("r2", 0.0)),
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
    "STATIC_PREDICTION_ACCEPTANCE",
    "STATIC_PREDICTION_OUTPUT_RATIO",
    "STATIC_PREFILL_ACCEPTANCE",
    "STATIC_PREFILL_INPUT_RATIO",
    "ByteTokenEconomicsModel",
    "cold_start_model",
    "deserialize",
    "expected_acceptance",
    "serialize",
    "train_acceptance_model",
]
