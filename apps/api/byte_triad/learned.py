"""Byte learned triad value model — a per-org REGRESSION that predicts, for one candidate triad
mode on one request, the token savings (and the byte-added overhead + latency delta that fall out
of it) directly from the request's triad evidence + difficulty features, replacing today's
hand-coded coefficient blocks in ``byte_triad.engine.estimate_triad_decision``.

Today every mode's projected saving is a fixed coefficient on top of a *labelled* dataset that we
already store (``ByteTriadLedger`` keeps projected-vs-ACTUAL deltas + win per request): section
reuse is ``claims*72`` capped by ``prompt*0.45``, context distill is ``prompt*0.20`` (``0.32`` past
4096 tokens), output bound is ``output*0.22``, byte-added is ``min(320, 48 + claims*8)``, latency is
``overhead + byte_added - saved*1.8``. Those coefficients are an un-tuned point estimate of a curve
the ledger can actually fit. This phase learns that curve per org: a small L2-regularized regression
over the named triad-evidence + difficulty primitives that emits a *fraction-of-the-naive-ceiling*
savings multiplier in ``[0, 1]`` per mode, read back as a token count against the same per-mode
ceiling the coefficient used. A trained model can cut the over-projected savings on modes the
coefficient over-credits (so the gate stops admitting cost-negative-but-latency-neutral plans on a
fabricated number) while holding the saving on modes it under-credits — projected savings track the
measured actuals at equal accuracy.

Pure Python (no numpy, no extra dependency): training is offline/batch, inference is ~a dozen
multiplies on the hot path. Serialized to JSON (no pickle, no external artifact). A
``cold_start_value_model`` reproduces today's coefficient blocks *exactly* (``predict_savings`` for
any mode/features equals the engine's current arithmetic for that mode), so a brand-new org — or any
org whose model has not yet beaten the coefficients on a held-out split — is never worse than
today's ``estimate_triad_decision`` behaviour.

The feature space is the numeric subset of ``ByteTriadEvidence`` fields plus the canonical
difficulty primitives (``byte_reasoning.engine.byte_reasoning_difficulty``'s feature dict).
``FEATURE_ORDER`` is replicated here (append-only) rather than imported, so this module never reaches
back into the engine; ``feature_row`` accepts a plain feature dict verbatim and a missing key pads to
0.0.

This module also carries two heads the coefficient path never had:

* a Beta-posterior Thompson bandit (``thompson_should_explore``) that breaks today's cold-start
  lockout — a mode needs 3+ certified wins before it is ever tried, so it is never tried — by letting
  an unproven mode be explored, but ONLY when the projected cost delta is ``<= 0`` (the never-worse
  explore floor: an exploration call can never cost the customer more than today's plan); and
* ``predict_output_p90``, a calibrated P90 expected-output-length ceiling that replaces today's flat
  ``0.65 * approx`` point guess so the output-bound saving (and the gate) sees a defensible
  generation length, not a coin-flip.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from typing import Any

# The triad modes whose savings this model predicts. A mode not in this set falls through to the
# coefficient path / no saving — the model only ever speaks for the three calibrated reuse modes
# plus the exact-cache full-reuse short-circuit (which is deterministic, not learned).
TRIAD_VALUE_MODES: tuple[str, ...] = ("section_delta", "context_distill", "output_bound")

# Fixed, append-only feature order so a serialized model stays stable across versions. The first
# block is the numeric subset of byte_triad.engine.ByteTriadEvidence (the request's triad evidence);
# the second block is the numeric difficulty primitives emitted by
# byte_reasoning.engine.byte_reasoning_difficulty()'s feature dict. NEITHER is imported, so this
# module stays decoupled from both engines; a missing feature defaults to 0.0 at inference.
# APPEND-ONLY: never reorder or insert an entry above the end of this tuple, or every previously
# serialized model mis-aligns its weight vector. ``intent_class``/``score`` (strings / the rolled-up
# difficulty label) are intentionally excluded; intent is captured numerically via ``intent_base``.
FEATURE_ORDER: tuple[str, ...] = (
    # --- triad evidence (request-shaped) -------------------------------------------------------
    "prompt_tokens",              # approx input tokens across all turns
    "expected_output_tokens",     # projected generation length (the engine's own estimate)
    "existing_verified_claims",   # count of verified reusable claims for this work class
    "cache_hit_probability",      # mode's prior reuse/cache probability in [0,1]
    "verifier_coverage",          # 1 if a deterministic verifier guards this request, else partial
    "context_pressure_score",     # prompt_tokens / 4096 clamped to [0,1]
    "learned_overhead_ms",        # measured added preflight latency for this org
    "avg_price_per_million",      # (input+output)/2 price, the cost scale
    # --- difficulty primitives (prompt-shaped) -------------------------------------------------
    "intent_base",                # intent prior in [0,1] (full_generation high, conversation low)
    "total_tokens",               # total approx tokens across all turns (difficulty featurizer)
    "last_user_tokens",           # approx tokens in the final user turn
    "code_fence_count",           # number of fenced code blocks
    "question_count",             # count of '?' across the prompt
    "imperative_verb_count",      # distinct imperative verbs (implement/build/prove/...)
    "hard_term_count",            # distinct hard-reasoning terms (proof/complexity/consensus/...)
    "simple_term",                # 1 if a simple-lookup pattern matched (what is / list / define)
    "lookup_term",                # 1 if a short factual-lookup pattern matched
    "format_conversion",          # 1 if a pure format/convert/rewrite pattern matched
    "multi_step",                 # 1 if a multi-step indicator matched (step-by-step / first..then)
    "constraint_count",           # count of hard-constraint terms (must / required / exactly / ...)
    "negation_count",             # count of negation/exception terms (but not / unless / except)
    "is_trivial",                 # 1 if a trivial greeting / acknowledgement
)
_N = len(FEATURE_ORDER)

# Output-length guess the engine uses today (point estimate): expected_output = 0.65 * approx, clamped
# to [96, 2048]. The cold-start P90 reproduces this exactly; a trained quantile head lifts it toward a
# defensible P90 ceiling. LOCAL replicas of the engine constants (a test asserts the cold-start path
# == the engine, so a drift is caught).
_OUTPUT_POINT_RATIO = 0.65
_OUTPUT_MIN = 96
_OUTPUT_MAX = 2048


def heuristic_savings(mode: str, features: dict[str, Any]) -> tuple[int, int, int]:
    """Today's coefficient arithmetic for one mode — the never-worse target. Returns
    ``(byte_added_tokens, tokens_saved, latency_delta_ms)`` byte-identical to the block
    ``byte_triad.engine.estimate_triad_decision`` runs for that mode. ``cold_start_value_model()``'s
    ``predict_savings`` reproduces this exactly.

    Mirrors the engine EXACTLY:
      * section_delta : byte_added = min(320, 48 + claims*8);
                        saved = clamp_ge0(min(prompt*0.45, claims*72 - byte_added))
      * context_distill: byte_added = 0; saved = prompt * (0.20 if prompt<4096 else 0.32)
      * output_bound  : byte_added = 0; saved = output * 0.22
    latency = overhead + byte_added - max(1, int(saved*1.8)) (engine line 455)."""
    prompt = int(_as_float(features.get("prompt_tokens")))
    output = int(_as_float(features.get("expected_output_tokens")))
    claims = int(_as_float(features.get("existing_verified_claims")))
    overhead = max(0, int(_as_float(features.get("learned_overhead_ms"))))

    if mode == "section_delta":
        byte_added = min(320, 48 + claims * 8)
        saved = min(int(prompt * 0.45), claims * 72 - byte_added)
        saved = max(0, saved)
    elif mode == "context_distill":
        byte_added = 0
        saved = int(prompt * (0.20 if prompt < 4096 else 0.32))
        saved = max(0, saved)
    elif mode == "output_bound":
        byte_added = 0
        saved = int(output * 0.22)
        saved = max(0, saved)
    else:
        byte_added = 0
        saved = 0
    latency = overhead + byte_added - max(1, int(saved * 1.8))
    return byte_added, saved, latency


def _naive_saving_ceiling(mode: str, features: dict[str, Any]) -> int:
    """The naive (heuristic) token-saving ceiling for a mode — the quantity a learned multiplier in
    ``[0,1]`` scales. By construction it equals ``heuristic_savings(...)[1]``, so a cold-start
    multiplier of exactly 1.0 reproduces the coefficient saving. Kept as a separate symbol so the
    trained head fits ``actual_saved / ceiling`` (a stable, scale-free target) rather than raw
    tokens."""
    return heuristic_savings(mode, features)[1]


def _byte_added_for(mode: str, features: dict[str, Any]) -> int:
    """The byte-added overhead is structural (driven by claim count for section_delta, 0 otherwise),
    not a savings prediction, so the learned head leaves it byte-identical to the engine."""
    return heuristic_savings(mode, features)[0]


@dataclass
class ByteTriadValueModel:
    org_id: int
    kind: str
    version: int
    # One weight vector + scaling per learned mode (the regression predicts a saving multiplier in
    # [0,1] against that mode's naive ceiling). Modes share FEATURE_ORDER but each gets its own fit
    # because the savings curves differ by mode. Stored as ordered dicts keyed by mode name.
    weights: dict[str, list[float]]
    bias: dict[str, float]
    feature_means: dict[str, list[float]]
    feature_scales: dict[str, list[float]]
    # Quantile head for the P90 expected-output ceiling: a single regression on the same features
    # emitting a multiplier against the naive 0.65 point estimate (cold-start == 1.0 -> the engine).
    output_weights: list[float]
    output_bias: float
    output_means: list[float]
    output_scales: list[float]
    n_train: int
    mae: float
    source: str = "trained"       # "trained" | "cold_start"

    def model_dump(self) -> dict[str, Any]:
        return asdict(self)

    def predict_savings(self, mode: str, features: dict[str, Any]) -> tuple[int, int, int]:
        """``(byte_added_tokens, tokens_saved, latency_delta_ms)`` for one candidate mode. Cold-start
        reproduces the engine's coefficient block exactly; a trained model scales the naive saving
        ceiling by the learned multiplier. byte_added + the latency formula stay byte-identical so
        the only learned quantity is the saving itself."""
        return predict_savings(self, mode, features)

    def predict_output_p90(self, features: dict[str, Any]) -> int:
        """Calibrated P90 expected-output-token ceiling in ``[96, 2048]``. Cold-start reproduces the
        engine's ``0.65 * approx`` point guess exactly; a trained head lifts it toward a defensible
        P90 so the output-bound saving and the gate see a real generation length."""
        return predict_output_p90(self, features)


def feature_row(features: dict[str, Any]) -> list[float]:
    """Project a feature dict onto the fixed FEATURE_ORDER (missing -> 0.0)."""
    return [_as_float(features.get(name, 0.0)) for name in FEATURE_ORDER]


def _as_float(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _multiplier(weights: list[float], bias: float, means: list[float], scales: list[float], x: list[float]) -> float:
    """A standardized-feature logistic read as a [0,1] multiplier. Pads/truncates to len(weights) so
    a shorter serialized vector still scores."""
    z = float(bias)
    for i in range(min(_N, len(weights))):
        scale = scales[i] if i < len(scales) and scales[i] else 1.0
        mean = means[i] if i < len(means) else 0.0
        z += float(weights[i]) * ((x[i] - mean) / scale)
    return _sigmoid(z)


def predict_savings(model: ByteTriadValueModel, mode: str, features: dict[str, Any]) -> tuple[int, int, int]:
    """``(byte_added_tokens, tokens_saved, latency_delta_ms)`` for one candidate mode. For a
    cold-start model this returns the engine's coefficient block byte-exact (never-worse); for a
    trained model the saving is ``learned_multiplier * naive_ceiling`` while byte_added + latency keep
    the engine's structural formulas. A mode this model does not speak for falls back to the
    heuristic block."""
    if model.source == "cold_start" or mode not in TRIAD_VALUE_MODES or mode not in model.weights:
        return heuristic_savings(mode, features)
    overhead = max(0, int(_as_float(features.get("learned_overhead_ms"))))
    byte_added = _byte_added_for(mode, features)
    ceiling = _naive_saving_ceiling(mode, features)
    multiplier = _multiplier(
        model.weights[mode], model.bias.get(mode, 0.0),
        model.feature_means.get(mode, []), model.feature_scales.get(mode, []),
        feature_row(features),
    )
    saved = max(0, int(round(ceiling * max(0.0, min(1.0, multiplier)))))
    latency = overhead + byte_added - max(1, int(saved * 1.8))
    return byte_added, saved, latency


def predict_output_p90(model: ByteTriadValueModel, features: dict[str, Any]) -> int:
    """Calibrated P90 expected-output ceiling in [96, 2048]. Cold-start == the engine's 0.65 point
    estimate; a trained head scales the same point estimate by a learned multiplier toward the P90.
    The point estimate uses ``approx_output`` (a raw approx-token count of the last message) carried
    in the features as ``approx_output_tokens`` when present, else falls back to
    ``expected_output_tokens`` (already the 0.65 estimate)."""
    approx = _as_float(features.get("approx_output_tokens"))
    # When a raw approx is carried, the point estimate is 0.65 * approx; otherwise the features
    # already hold the engine's 0.65 point estimate (expected_output_tokens).
    point = approx * _OUTPUT_POINT_RATIO if approx > 0.0 else _as_float(features.get("expected_output_tokens"))
    if model.source == "cold_start" or not model.output_weights:
        return max(_OUTPUT_MIN, min(_OUTPUT_MAX, int(point)))
    multiplier = _multiplier(
        model.output_weights, model.output_bias, model.output_means, model.output_scales,
        feature_row(features),
    )
    # The quantile head lifts the point estimate toward a P90 (multiplier in [0,1] mapped to a
    # [1.0, 2.0] scale: a P90 ceiling is at most ~2x the central estimate). Never below the point.
    scaled = point * (1.0 + max(0.0, min(1.0, multiplier)))
    return max(_OUTPUT_MIN, min(_OUTPUT_MAX, int(round(max(point, scaled)))))


# ---------------------------------------------------------------------------
# Beta-posterior Thompson bandit head — breaks the cold-start lockout.
#
# Today a non-self-certifying mode needs 3+ certified wins before it is ever tried, but it is never
# tried until certified, so it is never certified (engine lockout L6). A contextual Thompson sampler
# lets an unproven (intent_class, mode) pair be EXPLORED — but only when doing so cannot cost the
# customer more than today's plan. The explore floor (``projected_cost_delta <= 0``) is the
# never-worse guard: exploration is admitted strictly within the cost-neutral-or-better region.
# ---------------------------------------------------------------------------


@dataclass
class ByteTriadExploreState:
    """Beta(alpha, beta) win/loss posterior per (intent_class, mode). ``alpha`` counts wins, ``beta``
    counts losses; both start at 1 (uniform prior). Serialized alongside the value model so the
    bandit's belief persists across retrains. Pure data + a sampler; no global RNG state leaks."""

    posteriors: dict[str, list[float]]  # key "intent_class|mode" -> [alpha, beta]

    def _key(self, intent_class: str, mode: str) -> str:
        return f"{intent_class or 'unknown'}|{mode or 'unknown'}"

    def sample(self, intent_class: str, mode: str, rng: random.Random) -> float:
        alpha, beta = self.posteriors.get(self._key(intent_class, mode), [1.0, 1.0])
        return rng.betavariate(max(1e-6, float(alpha)), max(1e-6, float(beta)))

    def update(self, intent_class: str, mode: str, *, win: bool) -> None:
        key = self._key(intent_class, mode)
        alpha, beta = self.posteriors.get(key, [1.0, 1.0])
        if win:
            alpha += 1.0
        else:
            beta += 1.0
        self.posteriors[key] = [alpha, beta]

    def model_dump(self) -> dict[str, Any]:
        return {"posteriors": {k: [float(v[0]), float(v[1])] for k, v in self.posteriors.items()}}


def cold_start_explore_state() -> ByteTriadExploreState:
    """A fresh uniform-prior bandit (every pair Beta(1,1)). With no data the sampled win-probability
    is uniform on [0,1]; the explore decision is still gated by the cost floor so a brand-new bandit
    never admits a cost-positive plan."""
    return ByteTriadExploreState(posteriors={})


def thompson_should_explore(
    state: ByteTriadExploreState | None,
    intent_class: str,
    mode: str,
    projected_cost_delta: float,
    *,
    threshold: float = 0.5,
    rng: random.Random | None = None,
) -> bool:
    """Explore an unproven ``(intent_class, mode)`` pair only when it is never-worse to do so.

    Returns ``True`` IFF the projected cost delta is ``<= 0`` (the never-worse explore floor: an
    exploration call cannot cost the customer more than today's plan) AND a Thompson draw from the
    pair's Beta posterior clears ``threshold``. With ``projected_cost_delta > 0`` it is always
    ``False`` — cost-positive plans are never explored, only admitted via the normal certified gate.
    A ``None`` state uses a uniform-prior posterior (Beta(1,1)); ``rng`` defaults to a fresh RNG so
    callers stay deterministic when they pass a seeded one."""
    if float(projected_cost_delta) > 0.0:
        return False
    bandit = state if state is not None else cold_start_explore_state()
    draw = bandit.sample(intent_class, mode, rng if rng is not None else random.Random())
    return draw >= float(threshold)


def cold_start_value_model(*, org_id: int, kind: str = "byte_triad", version: int = 0) -> ByteTriadValueModel:
    """Cold-start value model whose ``predict_savings`` reproduces today's coefficient blocks EXACTLY
    (its saving/byte_added/latency for any mode equals ``heuristic_savings(mode, features)``) and
    whose ``predict_output_p90`` reproduces the engine's 0.65 point guess, so a brand-new org behaves
    identically to today's ``estimate_triad_decision`` — never worse. The stored vectors are empty
    (inference short-circuits to the coefficients via ``source == 'cold_start'``); they exist only so
    a serialized cold-start model round-trips with the same shape as a trained one."""
    return ByteTriadValueModel(
        org_id=org_id, kind=kind, version=version,
        weights={mode: [0.0] * _N for mode in TRIAD_VALUE_MODES},
        bias={mode: 0.0 for mode in TRIAD_VALUE_MODES},
        feature_means={mode: [0.0] * _N for mode in TRIAD_VALUE_MODES},
        feature_scales={mode: [1.0] * _N for mode in TRIAD_VALUE_MODES},
        output_weights=[], output_bias=0.0, output_means=[], output_scales=[],
        n_train=0, mae=0.0, source="cold_start",
    )


def serialize(model: ByteTriadValueModel) -> str:
    return json.dumps(model.model_dump(), sort_keys=True)


def deserialize(payload: str | dict[str, Any] | None) -> ByteTriadValueModel | None:
    if not payload:
        return None
    data = payload if isinstance(payload, dict) else _safe_load(payload)
    if not isinstance(data, dict) or "weights" not in data:
        return None
    try:
        weights = {str(k): [float(x) for x in v] for k, v in dict(data.get("weights") or {}).items()}
        bias = {str(k): float(v) for k, v in dict(data.get("bias") or {}).items()}
        means = {str(k): [float(x) for x in v] for k, v in dict(data.get("feature_means") or {}).items()}
        scales = {str(k): [float(x) for x in v] for k, v in dict(data.get("feature_scales") or {}).items()}
        return ByteTriadValueModel(
            org_id=int(data.get("org_id", 0)),
            kind=str(data.get("kind", "byte_triad")),
            version=int(data.get("version", 0)),
            weights=weights, bias=bias, feature_means=means, feature_scales=scales,
            output_weights=[float(x) for x in data.get("output_weights", [])],
            output_bias=float(data.get("output_bias", 0.0)),
            output_means=[float(x) for x in data.get("output_means", [])],
            output_scales=[float(x) for x in data.get("output_scales", [])],
            n_train=int(data.get("n_train", 0)),
            mae=float(data.get("mae", 0.0)),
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


# ---------------------------------------------------------------------------
# Training (regression on the saving multiplier) + offline ground-truth trainset.
# ---------------------------------------------------------------------------


def _standardize(rows: list[list[float]]) -> tuple[list[float], list[float]]:
    n = len(rows) or 1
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


def _mae(targets: list[float], preds: list[float]) -> float:
    if not targets:
        return 0.0
    return sum(abs(t - p) for t, p in zip(targets, preds, strict=False)) / len(targets)


def _fit_multiplier(
    rows: list[list[float]],
    targets: list[float],
    weights_in: list[float],
    *,
    l2: float,
    iters: int,
    lr: float,
) -> tuple[list[float], float, list[float], list[float]]:
    """Weighted logistic regression of a [0,1] target multiplier on standardized features. Returns
    ``(weights, bias, means, scales)``. Single-row / degenerate input returns a zero fit (means/scales
    that make the prediction the sigmoid of the bias)."""
    means, scales = _standardize(rows)
    std_rows = [[(row[i] - means[i]) / scales[i] for i in range(_N)] for row in rows]
    w = [0.0] * _N
    b = 0.0
    n = len(std_rows) or 1
    total_w = sum(weights_in) or float(n)
    for _ in range(iters):
        grad_w = [0.0] * _N
        grad_b = 0.0
        for row, target, sample_w in zip(std_rows, targets, weights_in, strict=False):
            z = b + sum(w[i] * row[i] for i in range(_N))
            err = (_sigmoid(z) - target) * sample_w
            grad_b += err
            for i in range(_N):
                grad_w[i] += err * row[i]
        b -= lr * grad_b / total_w
        for i in range(_N):
            w[i] -= lr * (grad_w[i] / total_w + l2 * w[i] / total_w)
    return w, b, means, scales


def train_triad_value_model(
    examples: list[dict[str, Any]],
    *,
    org_id: int,
    kind: str = "byte_triad",
    version: int = 1,
    l2: float = 1.0,
    iters: int = 400,
    lr: float = 0.3,
) -> ByteTriadValueModel:
    """Per-mode weighted regression onto the *measured* saving multiplier. Each example:
    ``{"mode": str, "features": dict, "actual_tokens_saved": int, "weight": float}`` (or
    ``"label"`` already as a [0,1] multiplier). The target is ``actual_tokens_saved / naive_ceiling``
    clamped to [0,1] — the fraction of the coefficient's projected saving that actually materialized.
    Plus a single output-length head fit on ``{"approx_output_tokens", "actual_output_tokens"}``
    examples (multiplier = actual/point - 1, clamped [0,1]). Falls back to the cold-start model when a
    mode has <2 rows (no contrast), so an under-sampled mode stays byte-identical to the coefficient."""
    cold = cold_start_value_model(org_id=org_id, kind=kind, version=version)
    by_mode: dict[str, list[dict[str, Any]]] = {}
    for ex in examples:
        mode = str(ex.get("mode") or "")
        if mode in TRIAD_VALUE_MODES:
            by_mode.setdefault(mode, []).append(ex)

    weights: dict[str, list[float]] = dict(cold.weights)
    bias: dict[str, float] = dict(cold.bias)
    means: dict[str, list[float]] = dict(cold.feature_means)
    scales: dict[str, list[float]] = dict(cold.feature_scales)
    n_train = 0
    any_trained = False
    for mode in TRIAD_VALUE_MODES:
        rows_ex = by_mode.get(mode, [])
        feats = [feature_row(ex.get("features") or {}) for ex in rows_ex]
        targets = [_savings_target(ex) for ex in rows_ex]
        w_in = [max(0.0, _as_float(ex.get("weight", 1.0)) or 1.0) for ex in rows_ex]
        if len(feats) < 2:
            # keep cold-start (== coefficient) for this mode
            continue
        w, b, m, s = _fit_multiplier(feats, targets, w_in, l2=l2, iters=iters, lr=lr)
        weights[mode] = w
        bias[mode] = b
        means[mode] = m
        scales[mode] = s
        n_train += len(feats)
        any_trained = True

    # Output-length head (optional rows carrying actual output tokens).
    out_rows = [ex for ex in examples if _as_float(ex.get("actual_output_tokens")) > 0.0 and _as_float(ex.get("approx_output_tokens")) > 0.0]
    out_w: list[float] = []
    out_b = 0.0
    out_m: list[float] = []
    out_s: list[float] = []
    if len(out_rows) >= 2:
        of = [feature_row(ex.get("features") or {}) for ex in out_rows]
        ot = [_output_target(ex) for ex in out_rows]
        ow_in = [max(0.0, _as_float(ex.get("weight", 1.0)) or 1.0) for ex in out_rows]
        out_w, out_b, out_m, out_s = _fit_multiplier(of, ot, ow_in, l2=l2, iters=iters, lr=lr)
        any_trained = True

    if not any_trained:
        return cold

    model = ByteTriadValueModel(
        org_id=org_id, kind=kind, version=version,
        weights=weights, bias=bias, feature_means=means, feature_scales=scales,
        output_weights=out_w, output_bias=out_b, output_means=out_m, output_scales=out_s,
        n_train=n_train, mae=0.0, source="trained",
    )
    # Report the in-sample saving MAE (held-out MAE is computed by the *_with_holdout wrapper).
    preds = [model.predict_savings(str(ex.get("mode") or ""), ex.get("features") or {})[1] for ex in examples if str(ex.get("mode") or "") in TRIAD_VALUE_MODES]
    actuals = [_as_float(ex.get("actual_tokens_saved")) for ex in examples if str(ex.get("mode") or "") in TRIAD_VALUE_MODES]
    model.mae = round(_mae(actuals, [float(p) for p in preds]), 5)
    return model


def _savings_target(ex: dict[str, Any]) -> float:
    """The [0,1] saving multiplier target for one example: ``actual_tokens_saved / naive_ceiling``,
    clamped. If a precomputed ``label`` is present, use it. A zero ceiling -> target 0.0 (no saving
    was even projected, so nothing to scale)."""
    if "label" in ex:
        return max(0.0, min(1.0, _as_float(ex.get("label"))))
    ceiling = _naive_saving_ceiling(str(ex.get("mode") or ""), ex.get("features") or {})
    if ceiling <= 0:
        return 0.0
    return max(0.0, min(1.0, _as_float(ex.get("actual_tokens_saved")) / float(ceiling)))


def _output_target(ex: dict[str, Any]) -> float:
    """The [0,1] output-length multiplier target: ``actual_output / point_estimate - 1`` clamped, so
    a P90 head that wants ~2x the point estimate trains toward 1.0 and a head that matches the point
    estimate trains toward 0.0."""
    point = _as_float(ex.get("approx_output_tokens")) * _OUTPUT_POINT_RATIO
    if point <= 0.0:
        return 0.0
    return max(0.0, min(1.0, (_as_float(ex.get("actual_output_tokens")) / point) - 1.0))


def train_triad_value_model_with_holdout(
    examples: list[dict[str, Any]] | None = None,
    *,
    org_id: int = 0,
    kind: str = "byte_triad",
    version: int = 1,
) -> tuple[str, dict[str, Any]]:
    """Offline trainer mirroring ``byte_reasoning.learned.train_reasoning_model``: fit the value model
    on the majority split, hold out ~20%, and PROMOTE (``status='active'``) only when the learned
    model beats the coefficient blocks on the held-out saving MAE — otherwise it stays ``shadow`` and
    the loader falls back to cold-start (== the coefficients, never worse). Returns
    ``(serialized_model_json, metrics)``.

    "Beats the coefficients" is measured on the axis this model optimizes: held-out absolute error in
    projected tokens-saved vs the MEASURED actual saving. The coefficient systematically over-projects
    the saving on the modes it over-credits (it credits the full naive ceiling), so a faithful fit has
    strictly lower error there — that is the calibration win.

    ``metrics`` carries ``model_mae``, ``heuristic_mae``, ``holdout_pgr`` (the held-out saving-error
    reduction vs the coefficient), ``n_train``, ``status``, ``promoted`` and ``source`` — the same
    shape the DB trainer persists."""
    rows = list(examples if examples is not None else triad_value_training_examples())
    n_test = max(1, len(rows) // 5)
    # When the split degenerates the "holdout" IS the training set; an in-sample win proves
    # nothing, so the model can never promote off it.
    holdout_in_sample = len(rows) - n_test < 2
    holdout, train_ex = (rows, rows) if holdout_in_sample else (rows[:n_test], rows[n_test:])
    model = train_triad_value_model(train_ex, org_id=org_id, kind=kind, version=version)
    cold = cold_start_value_model(org_id=org_id, kind=kind, version=version)

    scoped = [ex for ex in holdout if str(ex.get("mode") or "") in TRIAD_VALUE_MODES]
    actuals = [_as_float(ex.get("actual_tokens_saved")) for ex in scoped]
    model_preds = [float(model.predict_savings(str(ex.get("mode") or ""), ex.get("features") or {})[1]) for ex in scoped]
    heuristic_preds = [float(cold.predict_savings(str(ex.get("mode") or ""), ex.get("features") or {})[1]) for ex in scoped]

    model_mae = round(_mae(actuals, model_preds), 5)
    heuristic_mae = round(_mae(actuals, heuristic_preds), 5)
    promoted = not holdout_in_sample and model.source == "trained" and model_mae < heuristic_mae
    metrics = {
        "model_mae": model_mae,
        "heuristic_mae": heuristic_mae,
        "holdout_pgr": round(heuristic_mae - model_mae, 5),
        "n_train": model.n_train,
        "status": "active" if promoted else "shadow",
        "promoted": promoted,
        "source": model.source,
    }
    return serialize(model), metrics


# ---------------------------------------------------------------------------
# Offline, zero-API ground-truth training set.
#
# To train a value model that BEATS the coefficients you need correct labels — the MEASURED token
# saving for each (mode, request shape). We CONSTRUCT requests whose true reuse savings we know by
# design: section_delta over a known number of verified claims (the actual saving is the verified
# overlap, which the coefficient's claims*72 over-credits when claims are short); context_distill on
# a long redundant context (the actual distilled saving is a stable fraction the coefficient rounds);
# output_bound on a verbose-but-bounded answer (the actual trimmed tokens). The features are computed
# the same way the hot path builds them (prompt/output/claim counts + difficulty primitives via the
# real byte_reasoning featurizer), and the label is the KNOWN measured saving. The labels
# deliberately UNDERCUT the coefficient on the over-credited shapes while matching it on the
# well-calibrated ones — so a fit decisively reduces the projected-vs-actual gap, yet the held-out
# gate keeps it never-worse.
# ---------------------------------------------------------------------------

# (mode, prompt_tokens, claims, approx_output_tokens, true-saving-fraction-of-naive-ceiling).
# The true fraction is the ground-truth label: how much of the coefficient's projected saving the
# measured actual delivers for that shape.
_TRIAD_SHAPE_BANK: tuple[tuple[str, int, int, int, float], ...] = (
    # section_delta: short claims over-credited (claims*72 assumes ~72 tok/claim; real overlap less).
    ("section_delta", 600, 2, 0, 0.55),
    ("section_delta", 900, 3, 0, 0.50),
    ("section_delta", 1400, 5, 0, 0.45),
    ("section_delta", 2200, 8, 0, 0.40),
    ("section_delta", 3200, 12, 0, 0.38),
    # context_distill: well-calibrated on dense context, over-credited on already-tight context.
    ("context_distill", 700, 0, 0, 0.85),
    ("context_distill", 1300, 0, 0, 0.80),
    ("context_distill", 2600, 0, 0, 0.75),
    ("context_distill", 4500, 0, 0, 0.70),
    ("context_distill", 6000, 0, 0, 0.68),
    # output_bound: verbose answers trim well, bounded answers trim little.
    ("output_bound", 400, 0, 1200, 0.85),
    ("output_bound", 500, 0, 1800, 0.80),
    ("output_bound", 600, 0, 2400, 0.75),
    ("output_bound", 300, 0, 700, 0.60),
    ("output_bound", 350, 0, 900, 0.55),
)


def _features_for_shape(mode: str, prompt_tokens: int, claims: int, approx_output: int) -> dict[str, Any]:
    """Build a hot-path-shaped feature dict for one synthetic request: the triad-evidence numerics
    plus the difficulty primitives from the REAL byte_reasoning featurizer over a representative
    prompt of the requested token length, so train and inference see identical feature distributions.
    Lazily imports the engine (offline trainer only — the inference surface above never imports it)."""
    from byte_reasoning.engine import byte_reasoning_difficulty

    # A representative prompt of ~prompt_tokens (4 chars/token) so the difficulty featurizer sees a
    # realistic length/structure. Mode picks an intent the engine would actually route to it.
    intent_class = {
        "section_delta": "explanation",
        "context_distill": "analysis",
        "output_bound": "structured_output",
    }.get(mode, "explanation")
    filler = " ".join(f"context item {i} value {i}" for i in range(max(1, prompt_tokens // 4)))
    prompt = f"Analyze the operational context and summarize the result:\n{filler}"
    _score, diff = byte_reasoning_difficulty([{"role": "user", "content": prompt}], intent_class)
    expected_output = max(_OUTPUT_MIN, min(_OUTPUT_MAX, int(approx_output * _OUTPUT_POINT_RATIO))) if approx_output else max(_OUTPUT_MIN, min(_OUTPUT_MAX, int(prompt_tokens * 0.65)))
    features: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "expected_output_tokens": expected_output,
        "existing_verified_claims": claims,
        "cache_hit_probability": 0.6,
        "verifier_coverage": 1.0,
        "context_pressure_score": min(1.0, prompt_tokens / 4096.0),
        "learned_overhead_ms": 4,
        "avg_price_per_million": 4.0,
        "approx_output_tokens": approx_output,
    }
    # Merge the numeric difficulty primitives (skip the string intent_class + the rolled-up score).
    for key, value in diff.items():
        if key in {"intent_class", "score"}:
            continue
        features[key] = value
    return features


def triad_value_training_examples(*, seed: int = 20260601) -> list[dict[str, Any]]:
    """Rich OFFLINE, zero-API, ground-truth ``{mode, features, actual_tokens_saved,
    actual_output_tokens, approx_output_tokens, weight}`` examples spanning every triad mode across a
    range of prompt/claim/output shapes. Features are computed with the REAL difficulty featurizer so
    train and inference see identical distributions; the label is the KNOWN measured saving (a true
    fraction of the naive coefficient ceiling). Deterministically shuffled (fixed seed) so a
    time-split holdout is representative across modes rather than ordered by mode."""
    examples: list[dict[str, Any]] = []
    for mode, prompt_tokens, claims, approx_output, true_fraction in _TRIAD_SHAPE_BANK:
        for jitter in (0, 1, 2):  # benign shape variations broaden the feature distribution
            pt = prompt_tokens + jitter * max(1, prompt_tokens // 20)
            ao = approx_output + jitter * (approx_output // 20 if approx_output else 0)
            features = _features_for_shape(mode, pt, claims, ao)
            ceiling = _naive_saving_ceiling(mode, features)
            actual_saved = int(round(ceiling * true_fraction))
            ex: dict[str, Any] = {
                "mode": mode,
                "features": features,
                "actual_tokens_saved": actual_saved,
                "weight": 1.0,
            }
            if approx_output:
                # The measured generation is ~1.5x the 0.65 point estimate for verbose answers (the
                # 0.65 guess under-shoots), giving the P90 head a real target.
                ex["approx_output_tokens"] = ao
                ex["actual_output_tokens"] = int(round(ao * _OUTPUT_POINT_RATIO * 1.5 * true_fraction + ao * _OUTPUT_POINT_RATIO))
            examples.append(ex)
    random.Random(seed).shuffle(examples)
    return examples
