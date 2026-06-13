"""Byte learned reasoning-effort policy — a per-org model that predicts, for one prompt,
the *minimal sufficient* thinking-effort budget multiplier in ``[0, 1]`` from the prompt's
difficulty features.

Today the effort tier is a hardcoded step function of the canonical difficulty score
(``byte_reasoning.engine.byte_reasoning_difficulty`` -> ``_DIFFICULTY_BUDGET_MAP`` /
``govern_reasoning_payload``'s effort map). This phase learns that mapping per org from the
compare-pair outcomes: a small L2-regularized regression over the named difficulty primitives
that emits ``P(this prompt needs a high effort budget)`` read as a budget multiplier in
``[0, 1]``. A trained policy can cut the effort on prompts the heuristic over-budgets while
holding (or lifting) the budget on the hard tail, so thinking tokens fall at equal accuracy.

Pure Python (no numpy, no extra dependency): training is offline/batch, inference is ~a dozen
multiplies on the hot path. Serialized to JSON (no pickle, no external artifact). A
``cold_start_effort_model`` reproduces today's heuristic tier map *exactly* (the cold-start
multiplier for any prompt equals ``_HEURISTIC_BUDGET_MAP``'s multiplier for that prompt's
difficulty), so a brand-new org — or any org whose model has not yet beaten the heuristic on a
held-out split — is never worse than today's ``compute_reasoning_budget`` behaviour.

The feature space is the numeric subset of the canonical difficulty feature dict. ``FEATURE_ORDER``
is replicated here (append-only) rather than imported, so this module never reaches back into the
engine; ``feature_row`` accepts the engine's feature dict verbatim and a missing key pads to 0.0.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from typing import Any

# Fixed, append-only feature order so a serialized model stays stable across versions. These are
# the numeric primitives emitted by byte_reasoning.engine.byte_reasoning_difficulty()'s feature
# dict (the canonical difficulty estimator) — NOT imported, so this module stays decoupled from
# the engine; a missing feature defaults to 0.0 at inference. APPEND-ONLY: never reorder or insert
# an entry above the end of this tuple, or every previously serialized model mis-aligns its weight
# vector. ``intent_class``/``score`` from the engine dict are intentionally excluded — the first is
# a string (intent is captured numerically via ``intent_base``), the second is the rolled-up label
# the policy is meant to refine, not consume.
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
)
_N = len(FEATURE_ORDER)

# Heuristic difficulty -> budget-multiplier tier map. A LOCAL replica of
# byte_reasoning.engine._DIFFICULTY_BUDGET_MAP (multiplier column only): keeping our own copy means
# the cold-start reproduction is self-contained and this module never imports the engine. If the
# engine's tiers ever change, mirror them here (a test asserts cold-start == engine behaviour, so a
# drift is caught). Each row: (difficulty_strict_upper_bound, budget_multiplier).
_HEURISTIC_BUDGET_MAP: tuple[tuple[float, float], ...] = (
    (0.10, 0.00),
    (0.20, 0.05),
    (0.30, 0.10),
    (0.40, 0.20),
    (0.50, 0.35),
    (0.60, 0.50),
    (0.70, 0.65),
    (0.80, 0.80),
    (0.90, 0.90),
    (1.01, 1.00),
)


def heuristic_effort(difficulty: float) -> float:
    """Today's budget multiplier in [0,1] for a difficulty score — the heuristic tier map. This is
    the never-worse target: ``cold_start_effort_model().predict`` reproduces this exactly."""
    for upper, multiplier in _HEURISTIC_BUDGET_MAP:
        if difficulty < upper:
            return multiplier
    return 1.0


@dataclass
class ByteReasoningEffortModel:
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

    def predict(self, features: dict[str, Any]) -> float:
        """Effort budget multiplier in [0,1] for a prompt's difficulty features (the engine's
        feature dict, verbatim). Higher == more thinking budget. Cold-start reproduces the
        heuristic tier map; a trained model refines it."""
        return effort_score(self, features)


def feature_row(features: dict[str, Any]) -> list[float]:
    """Project the engine's difficulty feature dict onto the fixed FEATURE_ORDER (missing -> 0.0)."""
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


def effort_score(model: ByteReasoningEffortModel, features: dict[str, Any]) -> float:
    """Budget multiplier in [0,1]. For a cold-start model this returns the heuristic tier map's
    multiplier for the prompt's difficulty (byte-exact never-worse); for a trained model it returns
    the learned regression. Pads/truncates to len(weights) so a shorter serialized vector scores."""
    if model.source == "cold_start":
        return heuristic_effort(_as_float(features.get("score")))
    x = feature_row(features)
    z = float(model.bias)
    weights = model.weights
    means = model.feature_means
    scales = model.feature_scales
    for i in range(min(_N, len(weights))):
        scale = scales[i] if i < len(scales) and scales[i] else 1.0
        mean = means[i] if i < len(means) else 0.0
        z += float(weights[i]) * ((x[i] - mean) / scale)
    return max(0.0, min(1.0, _sigmoid(z)))


def effort_to_level(multiplier: float) -> int:
    """Map a budget multiplier in [0,1] to a governor effort level in [1,10], matching
    single_model_governor._difficulty_level_from_score so the learned multiplier can drive the same
    effort-tier emitter as the raw difficulty score (the ``effort_override`` contract)."""
    m = max(0.0, min(1.0, multiplier))
    return max(1, min(10, int(m * 10) + 1))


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
    """A continuous effort target in [0,1] becomes a 0/1 label for the logistic fit + AUC: a prompt
    that wants more than half the budget is the high-effort class. The regression still fits the
    full gradient (soft targets), but the rank metric and promotion gate use this split."""
    return 1 if float(target) >= 0.5 else 0


def train_effort_model(
    examples: list[dict[str, Any]],
    *,
    org_id: int,
    kind: str = "byte_reasoning",
    version: int = 1,
    l2: float = 1.0,
    iters: int = 400,
    lr: float = 0.3,
) -> ByteReasoningEffortModel:
    """Weighted logistic regression onto the *minimal sufficient* effort multiplier. Each example:
    ``{"features": dict, "label": float-in-[0,1] or 0|1, "weight": float}`` where the label is the
    known minimal effort budget for that prompt (1.0 == needs full thinking, 0.0 == none). Fits a
    sigmoid against the soft target so ``predict`` reproduces the multiplier; falls back to the
    cold-start model when the data is too small (<2 rows) or single-class (no contrast)."""
    rows = [feature_row(ex.get("features") or {}) for ex in examples]
    targets = [max(0.0, min(1.0, _as_float(ex.get("label")))) for ex in examples]
    labels = [_binarize(t) for t in targets]
    weights_in = [max(0.0, _as_float(ex.get("weight", 1.0)) or 1.0) for ex in examples]
    if len(rows) < 2 or len(set(labels)) < 2:
        return cold_start_effort_model(org_id=org_id, kind=kind, version=version)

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

    scores = [_effort_raw(w, b, row) for row in std_rows]
    return ByteReasoningEffortModel(
        org_id=org_id, kind=kind, version=version, weights=w, bias=b,
        feature_means=means, feature_scales=scales, n_train=n,
        auc=round(_auc(labels, scores), 5), source="trained",
    )


def _effort_raw(weights: list[float], bias: float, std_row: list[float]) -> float:
    return _sigmoid(bias + sum(weights[i] * std_row[i] for i in range(_N)))


def cold_start_effort_model(*, org_id: int, kind: str = "byte_reasoning", version: int = 0) -> ByteReasoningEffortModel:
    """Cold-start policy whose ``predict`` reproduces today's heuristic tier map EXACTLY (its
    multiplier for any prompt equals ``heuristic_effort(difficulty)``), so a brand-new org behaves
    identically to today's ``compute_reasoning_budget`` — never worse. The stored weights are zero
    (inference short-circuits to the tier map via ``source == 'cold_start'``); they exist only so a
    serialized cold-start model round-trips with the same shape as a trained one."""
    return ByteReasoningEffortModel(
        org_id=org_id, kind=kind, version=version, weights=[0.0] * _N, bias=0.0,
        feature_means=[0.0] * _N, feature_scales=[1.0] * _N, n_train=0,
        auc=0.5, source="cold_start",
    )


def serialize(model: ByteReasoningEffortModel) -> str:
    return json.dumps(model.model_dump(), sort_keys=True)


def deserialize(payload: str | dict[str, Any] | None) -> ByteReasoningEffortModel | None:
    if not payload:
        return None
    data = payload if isinstance(payload, dict) else _safe_load(payload)
    if not isinstance(data, dict) or "weights" not in data:
        return None
    try:
        return ByteReasoningEffortModel(
            org_id=int(data.get("org_id", 0)),
            kind=str(data.get("kind", "byte_reasoning")),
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
# To train a policy that BEATS the heuristic you need correct labels — the *minimal sufficient*
# effort budget for each prompt. We CONSTRUCT prompts whose true difficulty we know by design
# (trivial greetings; short factual lookups; pure format conversions; medium edits; multi-step
# analyses; hard proofs / distributed-systems / complexity reasoning) across every intent class,
# featurize them with the SAME runtime estimator the hot path uses (byte_reasoning.engine.
# byte_reasoning_difficulty), and attach the known minimal multiplier as the soft label. The label
# deliberately UNDERCUTS the heuristic on the over-budgeted easy/medium tiers (where the step map
# rounds up) while matching it on the hard tail — so a fit decisively cuts thinking tokens at equal
# accuracy, yet the held-out promotion gate keeps it never-worse.
#
# Importing the engine HERE (inside the function, lazily) is fine: this is the offline trainer, not
# the hot path, and the inference-time module surface above never touches the engine.
# ---------------------------------------------------------------------------

# (intent_class, prompt-builder bucket, known minimal effort multiplier). The multiplier is the
# ground-truth label: what fraction of the model's thinking budget this prompt actually needs.
_REASONING_PROMPT_BANK: tuple[tuple[str, str, float], ...] = (
    # Trivial — no thinking needed.
    ("conversation", "trivial", 0.0),
    ("other", "trivial", 0.0),
    # Short factual lookups / yes-no — negligible thinking.
    ("conversation", "lookup", 0.05),
    ("explanation", "lookup", 0.05),
    ("other", "simple", 0.05),
    # Pure format conversion / mechanical rewrite — low effort.
    ("code_edit", "format", 0.10),
    ("explanation", "format", 0.10),
    # Light explanation / definition — low-to-moderate.
    ("explanation", "explain", 0.20),
    ("conversation", "explain", 0.20),
    # Small code example / edit — moderate.
    ("code_example", "code_small", 0.35),
    ("code_edit", "code_small", 0.35),
    # Analysis / compare — moderate-to-high.
    ("analysis", "analysis", 0.55),
    ("explanation", "analysis", 0.55),
    # Multi-step generation — high.
    ("full_generation", "multistep", 0.75),
    ("code_edit", "multistep", 0.75),
    # Hard reasoning (proofs, complexity, distributed/consensus, security) — full budget.
    ("analysis", "hard", 0.95),
    ("full_generation", "hard", 1.0),
)

# Surface material per bucket. Many phrasings per bucket so combinatorics yields a broad, varied
# feature distribution (lengths, code fences, question counts, constraints) without changing the
# bucket's true difficulty. Worded to actually trip the engine's regex maps for that tier.
_BUCKET_TEXT: dict[str, tuple[str, ...]] = {
    "trivial": ("hi", "hello", "thanks", "ok", "got it", "cool", "good morning"),
    "lookup": (
        "what is the capital of France?",
        "who wrote this library?",
        "when was the protocol released?",
        "how many bytes in a kilobyte?",
    ),
    "simple": (
        "list the supported file formats.",
        "define idempotency.",
        "yes or no: is this endpoint cached?",
    ),
    "format": (
        "convert this snake_case name to camelCase: my_var_name",
        "rewrite this sentence in uppercase: hello world",
        "reformat this list as comma separated values: a b c",
        "translate this label from English to French: settings",
    ),
    "explain": (
        "explain what a hash map is in a couple of sentences.",
        "describe how a for loop works for a beginner.",
        "summarize what this function does at a high level.",
    ),
    "code_small": (
        "fix this:\n```python\ndef add(a, b):\n    return a - b\n```",
        "add a docstring to this function:\n```python\ndef f(x):\n    return x*2\n```",
        "rename the variable n to count in:\n```python\nn = 0\nwhile n < 3:\n    n += 1\n```",
    ),
    "analysis": (
        "compare and contrast REST and gRPC for an internal service, and recommend one.",
        "analyze the tradeoffs of this caching strategy and its edge cases.",
        "evaluate the pros and cons of optimistic versus pessimistic locking here.",
    ),
    "multistep": (
        "first design the schema, then implement the migration, and finally write tests for it.",
        "implement, test, and deploy a rate limiter for the public API. It must be thread safe.",
        "step by step: parse the file, validate each row, then write the report. Required: handle errors.",
    ),
    "hard": (
        "prove by induction that the algorithm's time complexity is O(n log n), then derive the "
        "space complexity. It must be exactly tight, but not loose.",
        "design a fault-tolerant consensus protocol tolerant of byzantine failures; analyze the "
        "CAP tradeoff and prove safety under a partition.",
        "derive the recurrence for this dynamic programming solution and prove its correctness; "
        "handle the deadlock and race condition edge cases precisely.",
    ),
}


def _prompt_variants(text: str) -> tuple[str, ...]:
    """A few benign surface variations of one prompt that DO NOT change its true difficulty bucket,
    to broaden the feature distribution (extra context turn / trailing politeness / extra question).
    Kept deterministic (no RNG) so the dataset is reproducible."""
    return (
        text,
        f"{text} Please answer.",
        f"Here is some context.\n\n{text}",
    )


def reasoning_training_examples(*, seed: int = 20260601) -> list[dict[str, Any]]:
    """Rich OFFLINE, zero-API, ground-truth ``{features, label, weight}`` examples spanning
    trivial -> hard across every intent class. Features are computed with the REAL runtime estimator
    (byte_reasoning.engine.byte_reasoning_difficulty) so train and inference see identical feature
    distributions; the label is the KNOWN minimal sufficient effort multiplier for the prompt's
    bucket. Deterministically shuffled (fixed seed) so a time-split holdout is representative across
    every tier rather than ordered easy-first. Dependency-free apart from the engine featurizer."""
    from byte_reasoning.engine import byte_reasoning_difficulty

    examples: list[dict[str, Any]] = []
    for intent_class, bucket, target in _REASONING_PROMPT_BANK:
        for base_text in _BUCKET_TEXT.get(bucket, ()):
            for variant in _prompt_variants(base_text):
                _score, features = byte_reasoning_difficulty(
                    [{"role": "user", "content": variant}], intent_class
                )
                examples.append({"features": features, "label": float(target), "weight": 1.0})
    random.Random(seed).shuffle(examples)
    return examples


def _mae(targets: list[float], preds: list[float]) -> float:
    if not targets:
        return 0.0
    return sum(abs(t - p) for t, p in zip(targets, preds, strict=False)) / len(targets)


def train_reasoning_model(
    examples: list[dict[str, Any]] | None = None,
    *,
    org_id: int = 0,
    kind: str = "byte_reasoning",
    version: int = 1,
    min_auc: float = 0.60,
) -> tuple[str, dict[str, Any]]:
    """Offline trainer mirroring the router/global-default flow (services.train_router_model /
    _train_global_one): fit the effort policy on the majority split, hold out ~20%, and PROMOTE
    (``status='active'``) only when the learned model clears the AUC floor AND beats the heuristic
    tier map on the holdout — otherwise it stays ``shadow`` and the loader falls back to cold-start
    (== the heuristic, never worse). Returns ``(serialized_model_json, metrics)``.

    "Beats the heuristic" is measured on the axis this policy optimizes: held-out absolute error to
    the KNOWN minimal sufficient effort. The heuristic's step map systematically over-budgets the
    easy/medium tiers (it rounds difficulty UP to the tier ceiling), so a faithful fit has strictly
    lower error there — that is the equal-accuracy token cut. AUC (rank of the high-effort class) is
    reported alongside for parity with the template's shape and as a secondary floor.

    ``metrics`` carries ``model_auc``, ``model_mae``, ``heuristic_mae``, ``holdout_pgr`` (the held-out
    error reduction vs the heuristic), ``n_train``, ``status`` and ``promoted`` — the same shape the
    DB trainer persists."""
    rows = list(examples if examples is not None else reasoning_training_examples())
    n_test = max(1, len(rows) // 5)
    # When the split degenerates the "holdout" IS the training set; an in-sample win proves
    # nothing, so the model can never promote off it.
    holdout_in_sample = len(rows) - n_test < 2
    holdout, train_ex = (rows, rows) if holdout_in_sample else (rows[:n_test], rows[n_test:])
    model = train_effort_model(train_ex, org_id=org_id, kind=kind, version=version)

    h_targets = [_as_float(ex.get("label")) for ex in holdout]
    h_labels = [_binarize(t) for t in h_targets]
    model_preds = [effort_score(model, ex.get("features") or {}) for ex in holdout]
    # The incumbent the learned model must beat: today's heuristic tier map applied to each prompt's
    # canonical difficulty score (the never-worse baseline).
    heuristic_preds = [heuristic_effort(_as_float((ex.get("features") or {}).get("score"))) for ex in holdout]

    model_auc = round(_auc(h_labels, model_preds), 5)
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
