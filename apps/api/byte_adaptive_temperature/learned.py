"""Byte learned adaptive-temperature policy — a per-org model that predicts, for one
prompt, the sampling temperature to emit in ``[0, provider_max]`` from the prompt's
difficulty features plus a structured-output flag.

Today the temperature is a per-intent band lookup (``byte_adaptive_temperature.engine.
_INTENT_BANDS`` -> ``adaptive_temperature``): the caller's value wins inside the intent's
band, otherwise the band default is emitted, range-clamped DOWN to the provider's accepted
maximum. This phase learns that mapping per org from compare-pair outcomes: a small
L2-regularized regression over the named difficulty primitives that emits a temperature
*fraction* in ``[0, 1]`` read against the provider ceiling. A trained policy can pick a more
accurate temperature per (intent, difficulty, content) — lower on hard deterministic prompts,
higher on open-ended ones — while a brand-new org (or any org whose model has not yet beaten
the heuristic on a held-out split) is **never worse** than today's ``adaptive_temperature``.

Pure Python (no numpy, no extra dependency): training is offline/batch, inference is ~a dozen
multiplies on the hot path. Serialized to JSON (no pickle, no external artifact). The
``cold_start_temperature_model``'s ``predict`` is BYTE-IDENTICAL to
``adaptive_temperature(intent_class=..., caller_temperature=..., provider_max=...)`` so the
cold-start emission for any prompt equals the live band policy exactly. A deterministic,
in-band difficulty interpolation is available as an opt-in refinement of the cold-start
default (it never leaves ``[floor, min(ceiling, provider_max)]`` so it stays emission-safe).

The feature space is the numeric subset of the canonical difficulty feature dict plus a
``structured_json`` flag. ``FEATURE_ORDER`` is replicated here (append-only) rather than
imported, so this module never reaches back into the engine; ``feature_row`` accepts the
engine's feature dict verbatim and a missing key pads to 0.0.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from typing import Any

from .engine import adaptive_temperature, intent_temperature_floor_ceiling

# Fixed, append-only feature order so a serialized model stays stable across versions. The
# first 14 entries are the numeric primitives emitted by byte_reasoning.engine.
# byte_reasoning_difficulty()'s feature dict (NOT imported, so this module stays decoupled from
# the engine; a missing feature defaults to 0.0 at inference). The trailing ``structured_json``
# is this policy's own signal: structured / JSON-mode requests want a lower temperature for
# schema fidelity. APPEND-ONLY: never reorder or insert above the end of this tuple, or every
# previously serialized model mis-aligns its weight vector. ``intent_class`` (a string) and
# ``score`` (the rolled-up label the policy refines, consumed only by the cold-start band logic)
# are intentionally excluded from the learned feature row.
FEATURE_ORDER: tuple[str, ...] = (
    "intent_base",            # intent prior in [0,1] (full_generation high, conversation low)
    "total_tokens",           # total approx tokens across all turns
    "last_user_tokens",       # approx tokens in the final user turn
    "code_fence_count",       # number of fenced code blocks
    "question_count",         # count of '?' across the prompt
    "imperative_verb_count",  # distinct imperative verbs (implement/build/prove/...)
    "hard_term_count",        # distinct hard-reasoning terms (proof/complexity/consensus/...)
    "simple_term",            # 1 if a simple-lookup pattern matched (what is / list / define)
    "lookup_term",            # 1 if a short factual-lookup pattern matched
    "format_conversion",      # 1 if a pure format/convert/rewrite pattern matched
    "multi_step",             # 1 if a multi-step indicator matched (step-by-step / first..then..)
    "constraint_count",       # count of hard-constraint terms (must / required / exactly / ...)
    "negation_count",         # count of negation/exception terms (but not / unless / except / ...)
    "is_trivial",             # 1 if a trivial greeting / acknowledgement
    "structured_json",        # 1 if the request expects structured / JSON output (schema fidelity)
)
_N = len(FEATURE_ORDER)


def heuristic_temperature(
    intent_class: str,
    *,
    caller_temperature: float | None = None,
    provider_max: float | None = None,
) -> float:
    """Today's emitted temperature for a prompt — the live band policy
    (``adaptive_temperature``), range-clamped to the provider ceiling. This is the
    never-worse target: ``cold_start_temperature_model().predict`` reproduces this exactly."""
    value, _metrics = adaptive_temperature(
        intent_class=intent_class,
        caller_temperature=caller_temperature,
        provider_max=provider_max,
    )
    return value


def difficulty_interpolated_temperature(
    intent_class: str,
    difficulty: float,
    *,
    provider_max: float | None = None,
) -> float:
    """Deterministic in-band temperature for the *default* (no-caller) path, interpolated by the
    canonical difficulty score: a harder prompt is pulled toward the band FLOOR (more
    deterministic), an easier one toward the (provider-clamped) band CEILING. Bounded to
    ``[floor, min(ceiling, provider_max)]`` so it is always emission-safe and never below 0.

    This is the P1.5 difficulty-aware cold-start refinement. It is deterministic (a pure
    function of intent + difficulty + provider_max, no RNG) and stays strictly inside the same
    band ``adaptive_temperature`` enforces, so promoting it can never emit an out-of-range
    temperature — it only shifts WHERE inside the always-safe band the default lands."""
    floor, ceiling, _default = intent_temperature_floor_ceiling(intent_class)
    if provider_max is not None:
        ceiling = min(ceiling, float(provider_max))
    if ceiling < floor:
        # Degenerate band after clamping (provider_max below the floor): the floor is the only
        # in-range value — emit it rather than invert the band.
        return round(max(0.0, ceiling), 4)
    d = max(0.0, min(1.0, float(difficulty)))
    value = ceiling - (ceiling - floor) * d
    return round(max(floor, min(ceiling, value)), 4)


@dataclass
class ByteAdaptiveTempModel:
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

    def predict(
        self,
        features: dict[str, Any],
        *,
        intent_class: str | None = None,
        caller_temperature: float | None = None,
        provider_max: float | None = None,
        interpolate: bool = False,
    ) -> float:
        """Temperature to emit, in ``[0, provider_max]`` (defaults to ``[0, 2.0]`` when
        ``provider_max`` is None).

        Cold-start: BYTE-IDENTICAL to ``adaptive_temperature(intent_class, caller_temperature,
        provider_max)`` — the live band policy — so a new org matches today exactly. When
        ``interpolate`` is set AND no ``caller_temperature`` is supplied, the cold-start emits the
        deterministic difficulty-interpolated in-band default instead of the flat band default
        (still within the always-safe band). A trained model returns the learned regression scaled
        to the provider ceiling, but always honours a caller value inside the band and is hard-
        clamped to ``[0, provider_max]`` so it can never emit out of range."""
        return temperature_score(
            self,
            features,
            intent_class=intent_class if intent_class is not None else str(features.get("intent_class") or ""),
            caller_temperature=caller_temperature,
            provider_max=provider_max,
            interpolate=interpolate,
        )


def feature_row(features: dict[str, Any]) -> list[float]:
    """Project the engine's difficulty feature dict (+ structured_json) onto the fixed
    FEATURE_ORDER (missing -> 0.0)."""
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


def _provider_ceiling(provider_max: float | None) -> float:
    """The hard upper bound used to scale a learned fraction into a temperature and to clamp any
    emission. Defaults to the permissive OpenAI-compatible 2.0 when unknown."""
    return float(provider_max) if provider_max is not None else 2.0


def temperature_score(
    model: ByteAdaptiveTempModel,
    features: dict[str, Any],
    *,
    intent_class: str,
    caller_temperature: float | None = None,
    provider_max: float | None = None,
    interpolate: bool = False,
) -> float:
    """Emitted temperature in ``[0, provider_max]``.

    For a cold-start model this returns the live band policy's value for the prompt
    (byte-exact never-worse), optionally the deterministic difficulty-interpolated in-band
    default; for a trained model it returns the learned regression (a fraction in ``[0,1]``
    scaled by the provider ceiling), honouring a caller value inside the band and hard-clamped
    to ``[0, provider_max]``. Pads/truncates to len(weights) so a shorter serialized vector
    scores."""
    if model.source == "cold_start":
        if interpolate and caller_temperature is None:
            return difficulty_interpolated_temperature(
                intent_class, _as_float(features.get("score")), provider_max=provider_max
            )
        return heuristic_temperature(
            intent_class, caller_temperature=caller_temperature, provider_max=provider_max
        )
    ceiling = _provider_ceiling(provider_max)
    # A caller value inside the (provider-clamped) intent band still wins — the learned policy
    # only sets the DEFAULT, exactly like the band heuristic. This keeps the caller-wins-in-band
    # contract identical to adaptive_temperature for trained models too.
    floor, band_ceiling, _default = intent_temperature_floor_ceiling(intent_class)
    band_ceiling = min(band_ceiling, ceiling)
    if caller_temperature is not None:
        caller = float(caller_temperature)
        if caller < floor:
            caller = floor
        elif caller > band_ceiling:
            caller = band_ceiling
        return round(max(0.0, min(ceiling, caller)), 4)
    x = feature_row(features)
    z = float(model.bias)
    weights = model.weights
    means = model.feature_means
    scales = model.feature_scales
    for i in range(min(_N, len(weights))):
        scale = scales[i] if i < len(scales) and scales[i] else 1.0
        mean = means[i] if i < len(means) else 0.0
        z += float(weights[i]) * ((x[i] - mean) / scale)
    fraction = max(0.0, min(1.0, _sigmoid(z)))
    # The learned DEFAULT honours the same intent band the heuristic enforces on callers above;
    # provider ceiling still wins when it sits below the band floor.
    temperature = min(band_ceiling, max(floor, fraction * ceiling))
    return round(max(0.0, min(ceiling, temperature)), 4)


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


def _binarize(target: float) -> int:
    """A continuous temperature-fraction target in [0,1] becomes a 0/1 label for the logistic
    fit + AUC: a prompt that wants more than half the provider range is the high-temperature
    class. The regression still fits the full gradient (soft targets); the rank metric and
    promotion gate use this split."""
    return 1 if float(target) >= 0.5 else 0


def train_temperature_model(
    examples: list[dict[str, Any]],
    *,
    org_id: int,
    kind: str = "byte_adaptive_temperature",
    version: int = 1,
    l2: float = 1.0,
    iters: int = 400,
    lr: float = 0.3,
) -> ByteAdaptiveTempModel:
    """Weighted logistic regression onto the target temperature FRACTION in ``[0,1]`` (the
    emitted temperature divided by the provider ceiling). Each example:
    ``{"features": dict, "label": float-in-[0,1] or 0|1, "weight": float}`` where the label is
    the known target temperature fraction for that prompt. Fits a sigmoid against the soft
    target so ``predict`` reproduces the fraction; falls back to the cold-start model when the
    data is too small (<2 rows) or single-class (no contrast) — so a thin/degenerate org stays
    byte-identical to the band heuristic."""
    rows = [feature_row(ex.get("features") or {}) for ex in examples]
    targets = [max(0.0, min(1.0, _as_float(ex.get("label")))) for ex in examples]
    labels = [_binarize(t) for t in targets]
    weights_in = [max(0.0, _as_float(ex.get("weight", 1.0)) or 1.0) for ex in examples]
    if len(rows) < 2 or len(set(labels)) < 2:
        return cold_start_temperature_model(org_id=org_id, kind=kind, version=version)

    means, scales = _standardize(rows)
    std_rows = [[(row[i] - means[i]) / scales[i] for i in range(_N)] for row in rows]
    w = [0.0] * _N
    b = 0.0
    n = len(std_rows)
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

    scores = [_temperature_raw(w, b, row) for row in std_rows]
    return ByteAdaptiveTempModel(
        org_id=org_id, kind=kind, version=version, weights=w, bias=b,
        feature_means=means, feature_scales=scales, n_train=n,
        auc=round(_auc(labels, scores), 5), source="trained",
    )


def _temperature_raw(weights: list[float], bias: float, std_row: list[float]) -> float:
    return _sigmoid(bias + sum(weights[i] * std_row[i] for i in range(_N)))


def cold_start_temperature_model(
    *, org_id: int, kind: str = "byte_adaptive_temperature", version: int = 0
) -> ByteAdaptiveTempModel:
    """Cold-start policy whose ``predict`` reproduces today's live band policy EXACTLY (its
    emitted temperature for any prompt equals ``adaptive_temperature(intent_class,
    caller_temperature, provider_max)``), so a brand-new org behaves identically to today —
    never worse, and never out of range (the P0 clamp is inherited). The stored weights are zero
    (inference short-circuits to the band via ``source == 'cold_start'``); they exist only so a
    serialized cold-start model round-trips with the same shape as a trained one."""
    return ByteAdaptiveTempModel(
        org_id=org_id, kind=kind, version=version, weights=[0.0] * _N, bias=0.0,
        feature_means=[0.0] * _N, feature_scales=[1.0] * _N, n_train=0,
        auc=0.5, source="cold_start",
    )


def serialize(model: ByteAdaptiveTempModel) -> str:
    return json.dumps(model.model_dump(), sort_keys=True)


def deserialize(payload: str | dict[str, Any] | None) -> ByteAdaptiveTempModel | None:
    if not payload:
        return None
    data = payload if isinstance(payload, dict) else _safe_load(payload)
    if not isinstance(data, dict) or "weights" not in data:
        return None
    try:
        return ByteAdaptiveTempModel(
            org_id=int(data.get("org_id", 0)),
            kind=str(data.get("kind", "byte_adaptive_temperature")),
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


# ---------------------------------------------------------------------------
# Offline, zero-API ground-truth training set + the offline trainer.
#
# To train a policy that BEATS the band heuristic you need correct labels — the target
# temperature for each prompt. We CONSTRUCT prompts whose true intent/difficulty we know by
# design (trivial greetings; short factual lookups; structured/JSON; pure format conversions;
# math/code-edit; analysis; multi-step generation; creative/brainstorm) across every band,
# featurize them with the SAME runtime estimator the hot path uses (byte_reasoning.engine.
# byte_reasoning_difficulty), attach a structured_json flag, and attach the known target
# temperature FRACTION (emitted temperature / provider ceiling) as the soft label. The label is
# the band's difficulty-aware in-band target — lower than the flat band default on the easy/
# deterministic tiers, at the default on open-ended ones — so a fit refines the band, yet the
# held-out promotion gate keeps it never-worse.
#
# Importing the engine HERE (inside the function, lazily) is fine: this is the offline trainer,
# not the hot path, and the inference-time module surface above never touches the engine.
# ---------------------------------------------------------------------------

# (intent_class, prompt-builder bucket, structured_json flag). The known target temperature is
# derived per example from the band + difficulty so it tracks the engine's bands exactly.
_TEMPERATURE_PROMPT_BANK: tuple[tuple[str, str, int], ...] = (
    # Trivial / chat — band default.
    ("chat", "trivial", 0),
    ("chat", "explain", 0),
    # Structured / JSON — lowest band, schema fidelity.
    ("json_object", "structured", 1),
    ("structured_output", "structured", 1),
    ("classification", "structured", 1),
    # Math / reasoning — low band, deterministic.
    ("math_problem", "math", 0),
    ("reasoning", "hard", 0),
    # Code edit / generation — low band.
    ("code_edit", "code_small", 0),
    ("code_generation_long", "multistep", 0),
    ("code_example", "code_small", 0),
    # Short answer / analysis / explanation — mid band.
    ("short_answer", "lookup", 0),
    ("analysis", "analysis", 0),
    ("explanation", "explain", 0),
    # Creative / brainstorm — high band (the P0-clamped one).
    ("creative", "creative", 0),
    ("brainstorm", "creative", 0),
)

_BUCKET_TEXT: dict[str, tuple[str, ...]] = {
    "trivial": ("hi", "hello", "thanks", "ok", "good morning"),
    "explain": (
        "explain what a hash map is in a couple of sentences.",
        "describe how a for loop works for a beginner.",
        "summarize what this function does at a high level.",
    ),
    "structured": (
        "return the result strictly as a JSON object with keys name and id.",
        "classify this ticket into exactly one of: billing, bug, feature.",
        "output a JSON array of the extracted fields, no prose.",
    ),
    "math": (
        "what is 17 times 23, then divide by 4?",
        "solve for x: 3x + 7 = 22.",
        "compute the sum of the first 10 prime numbers.",
    ),
    "hard": (
        "prove by induction that the algorithm's time complexity is O(n log n), then derive the "
        "space complexity. It must be exactly tight, but not loose.",
        "derive the recurrence for this dynamic programming solution and prove its correctness; "
        "handle the deadlock and race condition edge cases precisely.",
    ),
    "code_small": (
        "fix this:\n```python\ndef add(a, b):\n    return a - b\n```",
        "add a docstring to this function:\n```python\ndef f(x):\n    return x*2\n```",
        "rename the variable n to count in:\n```python\nn = 0\nwhile n < 3:\n    n += 1\n```",
    ),
    "multistep": (
        "first design the schema, then implement the migration, and finally write tests for it.",
        "implement, test, and deploy a rate limiter for the public API. It must be thread safe.",
    ),
    "lookup": (
        "what is the capital of France?",
        "when was the protocol released?",
        "how many bytes in a kilobyte?",
    ),
    "analysis": (
        "compare and contrast REST and gRPC for an internal service, and recommend one.",
        "analyze the tradeoffs of this caching strategy and its edge cases.",
    ),
    "creative": (
        "write a short whimsical poem about a lighthouse that is afraid of the dark.",
        "brainstorm ten unexpected names for a coffee shop on the moon.",
        "invent a brief fairy tale where the dragon is the librarian.",
    ),
}


def _prompt_variants(text: str) -> tuple[str, ...]:
    """A few benign surface variations of one prompt that DO NOT change its true intent band,
    to broaden the feature distribution. Deterministic (no RNG) so the dataset is reproducible."""
    return (
        text,
        f"{text} Please answer.",
        f"Here is some context.\n\n{text}",
    )


def temperature_training_examples(
    *, seed: int = 20260601, provider_max: float = 2.0
) -> list[dict[str, Any]]:
    """Rich OFFLINE, zero-API, ground-truth ``{features, label, weight}`` examples spanning every
    intent band. Features are computed with the REAL runtime estimator (byte_reasoning.engine.
    byte_reasoning_difficulty) plus a ``structured_json`` flag so train and inference see identical
    feature distributions; the label is the KNOWN target temperature FRACTION for the prompt — the
    band's difficulty-aware in-band target divided by ``provider_max``. Deterministically shuffled
    (fixed seed) so a time-split holdout is representative across every band rather than ordered
    easy-first. Dependency-free apart from the engine featurizer."""
    from byte_reasoning.engine import byte_reasoning_difficulty

    examples: list[dict[str, Any]] = []
    for intent_class, bucket, structured in _TEMPERATURE_PROMPT_BANK:
        for base_text in _BUCKET_TEXT.get(bucket, ()):
            for variant in _prompt_variants(base_text):
                score, features = byte_reasoning_difficulty(
                    [{"role": "user", "content": variant}], intent_class
                )
                features = dict(features)
                features["structured_json"] = structured
                target_temp = difficulty_interpolated_temperature(
                    intent_class, score, provider_max=provider_max
                )
                fraction = target_temp / provider_max if provider_max else 0.0
                examples.append(
                    {"features": features, "label": float(max(0.0, min(1.0, fraction))), "weight": 1.0}
                )
    random.Random(seed).shuffle(examples)
    return examples


def _mae(targets: list[float], preds: list[float]) -> float:
    if not targets:
        return 0.0
    return sum(abs(t - p) for t, p in zip(targets, preds, strict=False)) / len(targets)


def train_adaptive_temperature_model(
    examples: list[dict[str, Any]] | None = None,
    *,
    org_id: int = 0,
    kind: str = "byte_adaptive_temperature",
    version: int = 1,
    min_auc: float = 0.60,
    provider_max: float = 2.0,
) -> tuple[str, dict[str, Any]]:
    """Offline trainer mirroring the reasoning/global-default flow (byte_reasoning.learned.
    train_reasoning_model): fit the temperature policy on the majority split, hold out ~20%, and
    PROMOTE (``status='active'``) only when the learned model clears the AUC floor AND beats the
    band heuristic on the holdout — otherwise it stays ``shadow`` and the loader falls back to
    cold-start (== the band policy, never worse). Returns ``(serialized_model_json, metrics)``.

    "Beats the heuristic" is measured on the axis this policy optimizes: held-out absolute error
    (in temperature units) to the KNOWN target temperature. The flat band default ignores
    difficulty, so a faithful fit that tracks the difficulty-aware in-band target has lower error
    on the easy/hard tails. AUC (rank of the high-temperature class) is reported alongside as a
    secondary floor.

    ``metrics`` carries ``model_auc``, ``model_mae``, ``heuristic_mae``, ``holdout_pgr`` (the
    held-out error reduction vs the band heuristic), ``n_train``, ``status`` and ``promoted`` —
    the same shape the DB trainer persists."""
    rows = list(
        examples if examples is not None else temperature_training_examples(provider_max=provider_max)
    )
    n_test = max(1, len(rows) // 5)
    # When the split degenerates the "holdout" IS the training set; an in-sample win proves
    # nothing, so the model can never promote off it.
    holdout_in_sample = len(rows) - n_test < 2
    holdout, train_ex = (rows, rows) if holdout_in_sample else (rows[:n_test], rows[n_test:])
    model = train_temperature_model(train_ex, org_id=org_id, kind=kind, version=version)

    ceiling = _provider_ceiling(provider_max)
    h_targets_frac = [_as_float(ex.get("label")) for ex in holdout]
    h_labels = [_binarize(t) for t in h_targets_frac]
    # Targets/predictions compared in absolute temperature units (fraction * ceiling).
    h_targets = [frac * ceiling for frac in h_targets_frac]
    model_preds = [
        temperature_score(
            model,
            ex.get("features") or {},
            intent_class=str((ex.get("features") or {}).get("intent_class") or ""),
            provider_max=provider_max,
        )
        for ex in holdout
    ]
    # The incumbent the learned model must beat: today's flat band default for each prompt's
    # intent (the never-worse baseline), provider-clamped.
    heuristic_preds = [
        heuristic_temperature(
            str((ex.get("features") or {}).get("intent_class") or ""), provider_max=provider_max
        )
        for ex in holdout
    ]
    model_score_fracs = [
        max(0.0, min(1.0, p / ceiling)) if ceiling else 0.0 for p in model_preds
    ]

    model_auc = round(_auc(h_labels, model_score_fracs), 5)
    model_mae = round(_mae(h_targets, model_preds), 5)
    heuristic_mae = round(_mae(h_targets, heuristic_preds), 5)
    promoted = (
        not holdout_in_sample
        and model.source == "trained"
        and model_auc >= float(min_auc)
        and model_mae < heuristic_mae
    )
    metrics = {
        "model_auc": model_auc,
        "model_mae": model_mae,
        "heuristic_mae": heuristic_mae,
        "holdout_pgr": round(heuristic_mae - model_mae, 5),
        "n_train": model.n_train,
        "status": "active" if promoted else "shadow",
        "promoted": promoted,
        "source": model.source,
    }
    return serialize(model), metrics


__all__ = [
    "FEATURE_ORDER",
    "ByteAdaptiveTempModel",
    "cold_start_temperature_model",
    "deserialize",
    "difficulty_interpolated_temperature",
    "feature_row",
    "heuristic_temperature",
    "serialize",
    "temperature_score",
    "temperature_training_examples",
    "train_adaptive_temperature_model",
    "train_temperature_model",
]
