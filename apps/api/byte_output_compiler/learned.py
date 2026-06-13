"""Byte learned output-compiler model: a per-(org) model over per-(intent, model-family) features that
replaces the static per-intent savings band with two conditioned predictions.

The output compiler today carries a STATIC per-intent savings estimate (``_CONTRACT_SAVINGS_ESTIMATE``
in byte_output_compiler.engine, e.g. code_edit 0.40) and ALWAYS applies its compaction (prose strip +
JSON minify). Two numbers are blunt: (a) the realized output-token savings vary by intent AND by the
target model family, and (b) some (intent, family) pairs do not actually COMPLY with the injected
contract, so the post-hoc compaction is operating on output the model never shaped -- a net risk, not a
win. This module learns both from Byte's own realized telemetry:

  * predict_savings(features)    -> E[realized output-token saved fraction | features], in [0, 1].
  * predict_compliance(features) -> P(the output complies with the injected contract | features), [0,1].

The parent uses these to (1) refine the savings estimate AND (2) back OFF compaction on (intent, model)
pairs that historically do not comply. Backing off compaction is the SAFE direction: skipping the
prose-strip / JSON-minify leaves the model's raw bytes untouched, so a trained model can only ever make
the pipeline DO LESS than today, never more. That is the never-worse contract.

Two small pure-Python regressors share one standardized feature space: an L2-regularized linear head for
savings (clamped to [0, 1], like byte_token_economics) and an L2-regularized logistic head for compliance
(like byte_router). No numpy, no external artifact, JSON (de)serialize (no pickle). A
``cold_start_compiler_model`` REPRODUCES today's behaviour EXACTLY: predict_savings returns the static
per-intent estimate and predict_compliance returns 1.0 (so allow_compaction stays True == today), making a
brand-new org -- or any org whose model has not been promoted to active -- never worse than the heuristic.

NOTE: byte_api is intentionally NOT imported at module top. Training is offline/batch; inference is a
couple dozen multiplies on the hot path. This module stays decoupled from the engine -- the static savings
table is replicated locally (append-only) so importing the engine is never required to score.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Any

# ---------------------------------------------------------------------------
# Static per-intent savings band, replicated locally (append-only) so this module never imports
# byte_output_compiler.engine. This MUST mirror engine._CONTRACT_SAVINGS_ESTIMATE exactly: the
# cold-start model reproduces these numbers bit-for-bit so a new org keeps the legacy savings estimate.
# The engine also keys this table by the contract's *text* intent (``structured_output`` when a
# response_format is present); the parent passes the SAME key it used to look up the static estimate
# (via base_savings_pct in compiler_decision), so the model's intent one-hot and the static fallback stay
# aligned. If a future engine change edits the engine table, update this copy in the same change.
# ---------------------------------------------------------------------------
STATIC_CONTRACT_SAVINGS: dict[str, float] = {
    "code_edit": 0.40,
    "code_example": 0.30,
    "short_answer": 0.35,
    "explanation": 0.20,
    "analysis": 0.20,
    "conversation": 0.15,
    "structured_output": 0.25,
    "full_generation": 0.0,
    "other": 0.10,
}
# The engine's ``.get(text_intent, 0.10)`` fallback for an unknown intent. The cold-start savings bias is
# set to this so an out-of-table intent reproduces the engine's default exactly.
STATIC_SAVINGS_FALLBACK = 0.10

# Cold-start compliance is exactly 1.0 (today the compiler ALWAYS compacts, i.e. it implicitly assumes the
# output complies). Kept as a named constant so the never-worse intent is explicit and testable.
COLD_START_COMPLIANCE = 1.0

# Intents that get a one-hot feature. Append-only and ordered; this is the SAME set as the static table
# above (minus the implicit "other" bucket, which is the absence of every one-hot -> the savings bias).
_INTENT_ONEHOT: tuple[str, ...] = (
    "code_edit",
    "code_example",
    "short_answer",
    "explanation",
    "analysis",
    "conversation",
    "structured_output",
    "full_generation",
)

# Fixed, APPEND-ONLY feature order so a serialized model stays stable across versions. NEVER reorder or
# insert above the trailing block, or every serialized model mis-aligns its weight vectors. Both heads
# bound their loop to min(_N, len(weights)) and _vec pads missing keys to 0.0, so a shorter (older) weight
# vector keeps scoring identically. Keys:
#   intent_*            one-hot of the contract intent (absence of all == the "other"/fallback bucket)
#   family_*            provider family one-hot (compatible / messages / generative; absence == other)
#   has_schema          1.0 when the contract carries a JSON-Schema IR (a hard enforcement floor exists)
#   has_response_format 1.0 when the caller pinned a response_format (JSON shape requested)
#   preset_savings_bias the engine's preset multiplier effect, as a small bias term (0 balanced, >0 when
#                       max_savings/lowest_latency widened the band, <0 for reliability-first style)
#   prompt_len_bucket   log1p(prompt char length) bucket so a tiny and a huge prompt are comparable
#   json_compact        1.0 when the contract minifies JSON (the JSON round-trip path, not prose-strip)
FEATURE_ORDER: tuple[str, ...] = (
    "intent_code_edit",
    "intent_code_example",
    "intent_short_answer",
    "intent_explanation",
    "intent_analysis",
    "intent_conversation",
    "intent_structured_output",
    "intent_full_generation",
    "family_compatible",
    "family_messages",
    "family_generative",
    "has_schema",
    "has_response_format",
    "preset_savings_bias",
    "prompt_len_bucket",
    "json_compact",
)
_N = len(FEATURE_ORDER)
_INTENT_FEATURE_INDEX: dict[str, int] = {
    intent: FEATURE_ORDER.index(f"intent_{intent}") for intent in _INTENT_ONEHOT
}


@dataclass
class ByteCompilerModel:
    """Two-headed per-org output-compiler model.

    Both heads share one standardized feature space (``feature_means`` / ``feature_scales``). The savings
    head is a clamped linear regressor (E[saved fraction]); the compliance head is a logistic classifier
    (P(output complies with the contract)). ``metric`` is the promotion metric the parent gates on -- the
    held-out savings R2, since the savings head carries the value; ``compliance_auc`` and ``savings_r2``
    are persisted for telemetry. ``source`` is "trained" or "cold_start"."""

    org_id: int
    kind: str
    version: int
    # Compliance head (logistic). weights/bias act on standardized features.
    compliance_weights: list[float]
    compliance_bias: float
    # Savings head (linear, clamped to [0,1]).
    savings_weights: list[float]
    savings_bias: float
    # Shared standardization. For cold_start these are identity (mean 0, scale 1) so the weights act on
    # the raw one-hot / flag features directly and reproduce the static table exactly.
    feature_means: list[float]
    feature_scales: list[float]
    n_train: int
    # Promotion metric (held-out savings R2). Mirrors the single ``savings`` column on the DB row.
    metric: float
    # Per-head held-out fit, for telemetry / debugging.
    compliance_auc: float = 0.5
    savings_r2: float = 0.0
    source: str = "trained"  # "trained" | "cold_start"

    def model_dump(self) -> dict[str, Any]:
        return asdict(self)

    def predict_savings(self, features: dict[str, float]) -> float:
        """E[realized output-token saved fraction | features], clamped to [0, 1]."""
        return _clamp01(_linear_score(self.savings_weights, self.savings_bias, self.feature_means, self.feature_scales, features))

    def predict_compliance(self, features: dict[str, float]) -> float:
        """P(output complies with the injected contract | features), in [0, 1].

        A cold-start model returns COLD_START_COMPLIANCE (1.0) EXACTLY -- the legacy behaviour always
        compacts, i.e. implicitly assumes compliance -- so the decision keeps allow_compaction True. A
        trained model returns the learned logistic probability."""
        if self.source == "cold_start":
            return COLD_START_COMPLIANCE
        z = _linear_score(self.compliance_weights, self.compliance_bias, self.feature_means, self.feature_scales, features)
        return max(0.0, min(1.0, _sigmoid(z)))


def _vec(features: dict[str, float]) -> list[float]:
    return [float(features.get(name, 0.0) or 0.0) for name in FEATURE_ORDER]


def _clamp01(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _linear_score(
    weights: list[float],
    bias: float,
    means: list[float],
    scales: list[float],
    features: dict[str, float],
) -> float:
    """bias + sum_i w_i * standardize(x_i). Bounds the loop to min(_N, len(weights)) and pads any missing
    feature to 0.0 so a shorter (older) weight vector keeps scoring identically -- never a length crash."""
    x = _vec(features)
    z = float(bias)
    for i in range(min(_N, len(weights))):
        scale = scales[i] if i < len(scales) and scales[i] else 1.0
        mean = means[i] if i < len(means) else 0.0
        z += float(weights[i]) * ((x[i] - mean) / scale)
    return z


# Public functional aliases (mirror byte_router.win_probability / byte_token_economics.expected_acceptance
# so callers can use either the method or the free function).
def predict_savings(model: ByteCompilerModel, features: dict[str, float]) -> float:
    return model.predict_savings(features)


def predict_compliance(model: ByteCompilerModel, features: dict[str, float]) -> float:
    return model.predict_compliance(features)


# ---------------------------------------------------------------------------
# The decision the parent consumes on the hot path.
# ---------------------------------------------------------------------------
def compiler_decision(
    model: ByteCompilerModel | None,
    features: dict[str, float],
    *,
    base_savings_pct: float,
    compliance_floor: float = 0.5,
) -> dict[str, Any]:
    """Decide whether to APPLY compaction and what realized savings to record, for one request.

    Returns ``{"allow_compaction": bool, "savings_pct": float, "compliance": float}``.

    Never-worse contract:
      * No model, or a cold-start model -> ``{allow_compaction: True, savings_pct: base_savings_pct,
        compliance: 1.0}``. This is byte-identical to today: compaction always runs and the savings
        estimate is the engine's static band (passed in as ``base_savings_pct``). We deliberately return
        the caller's ``base_savings_pct`` (not the model's predict_savings) for the cold-start so the
        recorded estimate matches the engine's preset-adjusted band exactly.
      * A trained model -> ``allow_compaction = (predict_compliance >= compliance_floor)`` and
        ``savings_pct = predict_savings``. The ONLY behaviour change a trained model can cause is to set
        allow_compaction False (back off compaction) on a low-compliance (intent, family) pair. It can
        NEVER force MORE compaction than today, so correctness is never worse; the worst case is that we
        leave the model's raw output untouched (exactly what the compiler did before it existed for that
        pair). The refined savings_pct only adjusts the *recorded estimate*, never gates a transform.
    """
    if model is None or model.source == "cold_start":
        return {
            "allow_compaction": True,
            "savings_pct": _clamp01(float(base_savings_pct)),
            "compliance": COLD_START_COMPLIANCE,
        }
    compliance = model.predict_compliance(features)
    savings = model.predict_savings(features)
    return {
        "allow_compaction": bool(compliance >= float(compliance_floor)),
        "savings_pct": savings,
        "compliance": compliance,
    }


# ---------------------------------------------------------------------------
# Training (offline / batch). Two heads on a shared standardization.
# ---------------------------------------------------------------------------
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


def _fit_linear(
    std_rows: list[list[float]],
    targets: list[float],
    sample_w: list[float],
    *,
    l2: float,
    iters: int,
    lr: float,
) -> tuple[list[float], float]:
    """Weighted L2-regularized linear regression by full-batch gradient descent. Bias is initialized at
    the mean target so a zero-signal fit returns the base rate."""
    w = [0.0] * _N
    b = (sum(targets) / len(targets)) if targets else 0.0
    n = len(std_rows)
    total_w = sum(sample_w) or float(n)
    for _ in range(iters):
        grad_w = [0.0] * _N
        grad_b = 0.0
        for row, y, sw in zip(std_rows, targets, sample_w, strict=False):
            pred = b + sum(w[i] * row[i] for i in range(_N))
            err = (pred - y) * sw
            grad_b += err
            for i in range(_N):
                grad_w[i] += err * row[i]
        b -= lr * grad_b / total_w
        for i in range(_N):
            w[i] -= lr * (grad_w[i] / total_w + l2 * w[i] / total_w)
    return w, b


def _fit_logistic(
    std_rows: list[list[float]],
    labels: list[int],
    sample_w: list[float],
    *,
    l2: float,
    iters: int,
    lr: float,
) -> tuple[list[float], float]:
    """Weighted L2-regularized logistic regression by full-batch gradient descent."""
    w = [0.0] * _N
    b = 0.0
    n = len(std_rows)
    total_w = sum(sample_w) or float(n)
    for _ in range(iters):
        grad_w = [0.0] * _N
        grad_b = 0.0
        for row, y, sw in zip(std_rows, labels, sample_w, strict=False):
            z = b + sum(w[i] * row[i] for i in range(_N))
            err = (_sigmoid(z) - y) * sw
            grad_b += err
            for i in range(_N):
                grad_w[i] += err * row[i]
        b -= lr * grad_b / total_w
        for i in range(_N):
            w[i] -= lr * (grad_w[i] / total_w + l2 * w[i] / total_w)
    return w, b


def train_compliance_model(
    examples: list[dict[str, Any]],
    *,
    org_id: int,
    kind: str = "byte_output_compiler",
    version: int,
    l2: float = 1.0,
    iters: int = 400,
    lr: float = 0.3,
    holdout_frac: float = 0.25,
) -> ByteCompilerModel:
    """Train both heads from realized telemetry. Each example:
        {"features": dict, "compliant": 0|1, "savings": float in [0,1], "weight": float}

    ``compliant`` labels the compliance head (did the output satisfy the injected contract); ``savings``
    labels the savings head (realized saved output-token fraction). A held-out tail (the last
    ``holdout_frac`` of the caller-shuffled examples) is reserved for the reported savings R2 + compliance
    AUC so the parent can gate shadow->active promotion on out-of-sample fit.

    Falls back to the cold-start model (which reproduces the static band and compliance 1.0) when the data
    is too small or degenerate -- specifically: fewer than 4 rows, OR the savings target has no variance
    (a degenerate regression). A single-class compliance label is tolerated: the savings head can still be
    a real, useful refinement, and the compliance head simply learns the constant base rate (its AUC is
    reported as 0.5, which the promotion gate reads). Either way a sparse org is never worse than the
    static behaviour.
    """
    rows_all = [_vec(ex.get("features") or {}) for ex in examples]
    savings_all = [_clamp01(float(ex.get("savings", 0.0) or 0.0)) for ex in examples]
    compliant_all = [1 if int(ex.get("compliant", 0) or 0) == 1 else 0 for ex in examples]
    weights_all = [max(0.0, float(ex.get("weight", 1.0) or 0.0)) for ex in examples]

    if len(rows_all) < 4:
        return cold_start_compiler_model(org_id=org_id, kind=kind, version=version)
    if max(savings_all) - min(savings_all) < 1e-9:
        # No signal to learn for the value head; the static band is already the best constant estimate.
        return cold_start_compiler_model(org_id=org_id, kind=kind, version=version)

    n_hold = max(1, int(len(rows_all) * holdout_frac)) if holdout_frac > 0 else 0
    n_fit = len(rows_all) - n_hold
    if n_fit < 2:
        n_fit = len(rows_all)
        n_hold = 0
    rows = rows_all[:n_fit]
    savings = savings_all[:n_fit]
    compliant = compliant_all[:n_fit]
    sample_w = weights_all[:n_fit]

    means, scales = _standardize(rows)
    std_rows = [[(row[i] - means[i]) / scales[i] for i in range(_N)] for row in rows]

    sav_w, sav_b = _fit_linear(std_rows, savings, sample_w, l2=l2, iters=iters, lr=lr)

    # Compliance head: train only when both classes are present in the FIT split; otherwise keep a
    # constant head (zero weights) whose bias encodes the observed base rate via the logit, so a
    # single-class org still produces a sensible (and, on the held-out split, honest) probability.
    if len(set(compliant)) >= 2:
        comp_w, comp_b = _fit_logistic(std_rows, compliant, sample_w, l2=l2, iters=iters, lr=lr)
    else:
        comp_w = [0.0] * _N
        rate = (sum(compliant) / len(compliant)) if compliant else 1.0
        rate = min(1.0 - 1e-6, max(1e-6, rate))
        comp_b = math.log(rate / (1.0 - rate))

    eval_rows = rows_all[n_fit:] if n_hold else rows_all
    eval_savings = savings_all[n_fit:] if n_hold else savings_all
    eval_compliant = compliant_all[n_fit:] if n_hold else compliant_all
    eval_std = [[(row[i] - means[i]) / scales[i] for i in range(_N)] for row in eval_rows]
    sav_pred = [_clamp01(sav_b + sum(sav_w[i] * row[i] for i in range(_N))) for row in eval_std]
    comp_pred = [_sigmoid(comp_b + sum(comp_w[i] * row[i] for i in range(_N))) for row in eval_std]

    savings_r2 = round(_r2(eval_savings, sav_pred), 5)
    compliance_auc = round(_auc(eval_compliant, comp_pred), 5)
    return ByteCompilerModel(
        org_id=int(org_id),
        kind=str(kind),
        version=int(version),
        compliance_weights=comp_w,
        compliance_bias=comp_b,
        savings_weights=sav_w,
        savings_bias=sav_b,
        feature_means=means,
        feature_scales=scales,
        n_train=len(std_rows),
        metric=savings_r2,
        compliance_auc=compliance_auc,
        savings_r2=savings_r2,
        source="trained",
    )


def cold_start_compiler_model(*, org_id: int, kind: str = "byte_output_compiler", version: int = 0) -> ByteCompilerModel:
    """A model that REPRODUCES today's behaviour exactly.

    Savings head: identity standardization + one-hot intent weights set to the STATIC_CONTRACT_SAVINGS
    value for each intent, with the bias set to STATIC_SAVINGS_FALLBACK. So:
        predict_savings(intent one-hot=1) == static_estimate[intent] - fallback + fallback == static value
        predict_savings(no one-hot set)   == fallback == the engine's ``.get(intent, 0.10)`` default
    For ``full_generation`` (static value 0.0) the weight is ``0.0 - fallback`` so the one-hot pulls the
    bias back down to exactly 0.0. Every byte matches engine._CONTRACT_SAVINGS_ESTIMATE.

    Compliance head: zero weights; ``predict_compliance`` short-circuits on ``source == "cold_start"`` to
    return COLD_START_COMPLIANCE (1.0) EXACTLY, so allow_compaction stays True == today. (The bias is set
    to a large positive logit too, so even the raw logistic would round to ~1.0, but the short-circuit
    makes it exact and dependency-free of the weight values.)

    A new org -- or any org whose model has not been promoted to active -- is never worse than the
    heuristic, because compaction still always runs and the savings estimate is unchanged.
    """
    savings_weights = [0.0] * _N
    for intent, idx in _INTENT_FEATURE_INDEX.items():
        savings_weights[idx] = STATIC_CONTRACT_SAVINGS.get(intent, STATIC_SAVINGS_FALLBACK) - STATIC_SAVINGS_FALLBACK
    return ByteCompilerModel(
        org_id=int(org_id),
        kind=str(kind),
        version=int(version),
        compliance_weights=[0.0] * _N,
        compliance_bias=20.0,  # sigmoid(20) ~ 1.0; predict_compliance returns exactly 1.0 for cold_start.
        savings_weights=savings_weights,
        savings_bias=STATIC_SAVINGS_FALLBACK,
        feature_means=[0.0] * _N,
        feature_scales=[1.0] * _N,
        n_train=0,
        metric=0.0,
        compliance_auc=0.5,
        savings_r2=0.0,
        source="cold_start",
    )


# ---------------------------------------------------------------------------
# Feature builder. Pure: callers (the parent) can build this from a ByteOutputContract + capability
# without importing the engine. Kept here so the (intent, family) feature contract lives next to
# FEATURE_ORDER and stays append-only with it.
# ---------------------------------------------------------------------------
def compiler_feature_vector(
    *,
    intent_class: str,
    family: str,
    has_schema: bool,
    has_response_format: bool,
    json_compact: bool,
    preset_savings_bias: float = 0.0,
    prompt_chars: int = 0,
) -> dict[str, float]:
    """Build the named feature dict for ``compiler_decision`` / the model heads.

    ``intent_class`` is the contract's intent (``structured_output`` when a response_format is present, to
    match the engine's text-intent keying of the savings band). ``family`` is the provider family
    (``compatible`` / ``messages`` / ``generative``); anything else falls into the implicit "other" bucket
    (no family one-hot set). ``preset_savings_bias`` lets the parent encode the engine's preset multiplier
    (e.g. >0 for max_savings/lowest_latency, 0 for balanced) as a small linear term. ``prompt_chars`` is
    bucketed with log1p so a tiny and a huge prompt are comparable."""
    features: dict[str, float] = {}
    intent_key = str(intent_class or "")
    if intent_key in _INTENT_FEATURE_INDEX:
        features[f"intent_{intent_key}"] = 1.0
    fam = str(family or "")
    if fam in {"compatible", "messages", "generative"}:
        features[f"family_{fam}"] = 1.0
    features["has_schema"] = 1.0 if has_schema else 0.0
    features["has_response_format"] = 1.0 if has_response_format else 0.0
    features["json_compact"] = 1.0 if json_compact else 0.0
    features["preset_savings_bias"] = float(preset_savings_bias or 0.0)
    features["prompt_len_bucket"] = math.log1p(max(0, int(prompt_chars or 0)))
    return features


# ---------------------------------------------------------------------------
# JSON (de)serialization (no pickle, no external artifact).
# ---------------------------------------------------------------------------
def serialize(model: ByteCompilerModel) -> str:
    return json.dumps(model.model_dump(), sort_keys=True)


def deserialize(payload: str | dict[str, Any] | None) -> ByteCompilerModel | None:
    if not payload:
        return None
    data = payload if isinstance(payload, dict) else _safe_load(payload)
    if not isinstance(data, dict) or "savings_weights" not in data:
        return None
    try:
        return ByteCompilerModel(
            org_id=int(data.get("org_id", 0)),
            kind=str(data.get("kind", "byte_output_compiler")),
            version=int(data.get("version", 0)),
            compliance_weights=[float(x) for x in data.get("compliance_weights", [])],
            compliance_bias=float(data.get("compliance_bias", 0.0)),
            savings_weights=[float(x) for x in data.get("savings_weights", [])],
            savings_bias=float(data.get("savings_bias", 0.0)),
            feature_means=[float(x) for x in data.get("feature_means", [])],
            feature_scales=[float(x) for x in data.get("feature_scales", [])],
            n_train=int(data.get("n_train", 0)),
            metric=float(data.get("metric", 0.0)),
            compliance_auc=float(data.get("compliance_auc", 0.5)),
            savings_r2=float(data.get("savings_r2", 0.0)),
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
    "COLD_START_COMPLIANCE",
    "FEATURE_ORDER",
    "STATIC_CONTRACT_SAVINGS",
    "STATIC_SAVINGS_FALLBACK",
    "ByteCompilerModel",
    "cold_start_compiler_model",
    "compiler_decision",
    "compiler_feature_vector",
    "deserialize",
    "predict_compliance",
    "predict_savings",
    "serialize",
    "train_compliance_model",
]
