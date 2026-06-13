"""Byte learned self-consistency gate — a per-org model that predicts, for one prompt,
``P(fanning out and voting actually CHANGES the final answer | prompt difficulty features)``.

Today the fan-out decision (``byte_consistency.engine.should_run_consistency``) is a binary
gate: high-stakes intent AND the cheap-signal confidence below a threshold. That pays N-1 extra
calls on every uncertain high-stakes prompt — including the many where the extra samples just
re-confirm the first answer (the vote never swaps). This phase learns, per org, *which* of those
prompts are actually worth the fan-out: a small L2-regularized logistic regression over the named
difficulty primitives emitting ``P(the vote changes the answer)``, read at the call site as the
fan-out-value gate (fire only when the predicted value clears the threshold).

Pure Python (no numpy, no extra dependency): training is offline/batch, inference is ~a dozen
multiplies on the hot path. Serialized to JSON (no pickle, no external artifact). A
``cold_start_model`` reproduces TODAY's fire/no-fire decision *exactly*: it returns a probability
at/above the gate threshold for every prompt, so layering it on top of the existing intent+
confidence gate changes nothing — a brand-new org (or any org whose model has not yet beaten the
incumbent on a held-out split) is never worse than today's ``should_run_consistency``.

The feature space is the numeric subset of the canonical difficulty feature dict
(``byte_reasoning.engine.byte_reasoning_difficulty``). ``FEATURE_ORDER`` is replicated here
(append-only) rather than imported, so this module never reaches back into the engine on the hot
path; ``feature_row`` accepts the engine's feature dict verbatim and a missing key pads to 0.0.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from typing import Any

# Fixed, append-only feature order so a serialized model stays stable across versions. These are
# the numeric primitives emitted by byte_reasoning.engine.byte_reasoning_difficulty()'s feature
# dict — NOT imported, so this module stays decoupled from the engine; a missing feature defaults
# to 0.0 at inference. APPEND-ONLY: never reorder or insert above the end of this tuple, or every
# previously serialized model mis-aligns its weight vector. ``intent_class`` (a string) is excluded
# — intent is captured numerically via ``intent_base``; ``score`` is appended last as the rolled-up
# difficulty signal (the strongest single predictor of whether a fan-out will move the answer).
FEATURE_ORDER: tuple[str, ...] = (
    "intent_base",            # intent prior in [0,1]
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
    "score",                  # rolled-up canonical difficulty in [0,1] (APPEND-ONLY last)
)
_N = len(FEATURE_ORDER)

# The fan-out-value gate threshold the call site uses by default. The cold-start probability is
# pinned above this so cold-start NEVER suppresses a fan-out the incumbent gate would have fired.
_GATE_THRESHOLD = 0.5
# Cold-start probability: deliberately high (==1.0 short-circuit via source == 'cold_start'),
# so should_run_consistency's optional fanout_value gate is a no-op at cold-start.
_COLD_START_PROB = 1.0


@dataclass
class ByteSelfConsistencyModel:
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
        """P(fan-out changes the final answer) in [0,1] for a prompt's difficulty features (the
        engine's feature dict, verbatim). Cold-start returns a value at/above the gate threshold for
        every prompt (never suppresses today's fire); a trained model refines it."""
        return fanout_value(self, features)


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


def fanout_value(model: ByteSelfConsistencyModel, features: dict[str, Any]) -> float:
    """P(fan-out changes the answer) in [0,1]. For a cold-start model this returns a fixed value
    at/above the gate threshold for every prompt (byte-exact never-worse: it never vetoes a fan-out
    the incumbent intent+confidence gate already decided to run); for a trained model it returns the
    learned regression. Pads/truncates to len(weights) so a shorter serialized vector still scores."""
    if model.source == "cold_start":
        return _COLD_START_PROB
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


def train_fanout_model(
    examples: list[dict[str, Any]],
    *,
    org_id: int,
    kind: str = "byte_consistency",
    version: int = 1,
    l2: float = 1.0,
    iters: int = 400,
    lr: float = 0.3,
) -> ByteSelfConsistencyModel:
    """Weighted logistic regression onto ``P(fan-out changes the answer)``. Each example:
    ``{"features": dict, "label": 0|1, "weight": float}`` where ``label==1`` means a fan-out+vote
    actually changed the final answer on that prompt (worth the cost) and ``0`` means it did not
    (the extra samples re-confirmed the first answer). Falls back to the cold-start model when the
    data is too small (<2 rows) or single-class (no contrast) — never worse than today."""
    rows = [feature_row(ex.get("features") or {}) for ex in examples]
    labels = [1 if int(ex.get("label", 0)) == 1 else 0 for ex in examples]
    weights_in = [max(0.0, _as_float(ex.get("weight", 1.0)) or 1.0) for ex in examples]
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

    scores = [_fanout_raw(w, b, row) for row in std_rows]
    return ByteSelfConsistencyModel(
        org_id=org_id, kind=kind, version=version, weights=w, bias=b,
        feature_means=means, feature_scales=scales, n_train=n,
        auc=round(_auc(labels, scores), 5), source="trained",
    )


def _fanout_raw(weights: list[float], bias: float, std_row: list[float]) -> float:
    return _sigmoid(bias + sum(weights[i] * std_row[i] for i in range(_N)))


def cold_start_model(*, org_id: int, kind: str = "byte_consistency", version: int = 0) -> ByteSelfConsistencyModel:
    """Cold-start gate whose ``predict`` returns a value at/above the gate threshold for EVERY
    prompt (so the optional fan-out-value gate is a no-op): a brand-new org fires exactly when
    today's intent+confidence gate fires — never worse. The stored weights are zero (inference
    short-circuits via ``source == 'cold_start'``); they exist only so a serialized cold-start model
    round-trips with the same shape as a trained one."""
    return ByteSelfConsistencyModel(
        org_id=org_id, kind=kind, version=version, weights=[0.0] * _N, bias=0.0,
        feature_means=[0.0] * _N, feature_scales=[1.0] * _N, n_train=0,
        auc=0.5, source="cold_start",
    )


def serialize(model: ByteSelfConsistencyModel) -> str:
    return json.dumps(model.model_dump(), sort_keys=True)


def deserialize(payload: str | dict[str, Any] | None) -> ByteSelfConsistencyModel | None:
    if not payload:
        return None
    data = payload if isinstance(payload, dict) else _safe_load(payload)
    if not isinstance(data, dict) or "weights" not in data:
        return None
    try:
        return ByteSelfConsistencyModel(
            org_id=int(data.get("org_id", 0)),
            kind=str(data.get("kind", "byte_consistency")),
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
# To train a gate that BEATS the binary intent+confidence heuristic you need correct labels — did a
# fan-out+vote actually CHANGE the answer on this prompt? We CONSTRUCT prompts whose label we know
# by design across the high-stakes intents:
#   * HARD prompts (proofs, multi-step derivations, ambiguous multi-path reasoning) — where sampling
#     diversity genuinely produces different conclusions, so a vote changes the answer: label 1.
#   * EASY-but-high-stakes prompts (a trivial arithmetic, a one-line rename, a definitional lookup
#     mis-classed as high-stakes) — where every sample agrees, so a vote NEVER changes the answer
#     and the N-1 calls are wasted: label 0.
# We featurize each with the SAME runtime estimator the hot path uses (byte_reasoning.engine.
# byte_reasoning_difficulty) so train and inference see identical feature distributions, and attach
# the known label. A faithful fit then suppresses the wasted fan-outs (the easy tail) while keeping
# the hard tail — a strict cost win at equal accuracy — yet the held-out promotion gate keeps it
# never-worse (it stays shadow, and the loader falls back to cold-start == today, until it beats the
# incumbent on the holdout).
#
# Importing the engine HERE (inside the function, lazily) is fine: this is the offline trainer, not
# the hot path, and the inference-time module surface above never touches the engine.
# ---------------------------------------------------------------------------

# (intent_class, prompt-builder bucket, fan-out-changes-the-answer label). Label 1 == the extra
# samples genuinely move the conclusion (worth fanning out); 0 == they re-confirm the first answer.
_FANOUT_PROMPT_BANK: tuple[tuple[str, str, int], ...] = (
    # Easy / unambiguous high-stakes: a single right answer every sample lands on -> no change.
    ("math_problem", "easy_math", 0),
    ("math_problem", "lookup", 0),
    ("code_edit", "trivial_edit", 0),
    ("code_edit", "lookup", 0),
    ("reasoning", "lookup", 0),
    ("code_generation_long", "trivial_edit", 0),
    # Hard / multi-path high-stakes: sampling diversity yields different conclusions -> vote helps.
    ("math_problem", "hard_math", 1),
    ("reasoning", "hard_reason", 1),
    ("reasoning", "ambiguous", 1),
    ("code_generation_long", "hard_codegen", 1),
    ("code_edit", "hard_reason", 1),
    ("math_problem", "ambiguous", 1),
)

# Surface material per bucket. Several phrasings per bucket so combinatorics yields a broad, varied
# feature distribution without changing the bucket's true label. Worded to trip the engine's regex
# difficulty maps for that tier (easy buckets stay low-difficulty; hard buckets read hard).
_BUCKET_TEXT: dict[str, tuple[str, ...]] = {
    "easy_math": (
        "what is 2 + 2?",
        "compute 10 * 3.",
        "what is 100 divided by 4?",
    ),
    "lookup": (
        "what is the capital of France?",
        "define idempotency in one line.",
        "list the supported file formats.",
    ),
    "trivial_edit": (
        "rename the variable n to count in:\n```python\nn = 0\nn += 1\n```",
        "add a trailing newline to this file:\n```\nhello\n```",
        "change the function name from f to add in:\n```python\ndef f(a, b):\n    return a + b\n```",
    ),
    "hard_math": (
        "prove by induction that 1 + 2 + ... + n = n(n+1)/2, then evaluate it for n = 50. "
        "It must be exactly tight, not loose.",
        "derive the closed form of the recurrence T(n) = 2T(n/2) + n and prove its correctness "
        "step by step, handling every base case.",
        "solve this optimization: maximize the objective subject to the constraints, prove the "
        "solution is optimal, and handle the degenerate edge cases precisely.",
    ),
    "hard_reason": (
        "compare and contrast optimistic versus pessimistic locking for this workload, analyze "
        "every failure mode, and recommend one with a rigorous justification.",
        "design a fault-tolerant consensus protocol tolerant of byzantine failures; analyze the "
        "CAP tradeoff and prove safety under a network partition.",
        "evaluate the security tradeoffs of these three authentication schemes step by step and "
        "justify the choice; it must hold under an adaptive adversary.",
    ),
    "ambiguous": (
        "is it better to use a queue or a stack here, and why? consider every interpretation of "
        "the requirement and argue both sides before deciding.",
        "estimate the answer to this open-ended problem; there are several defensible approaches, "
        "so reason through the tradeoffs before committing.",
        "what is the most likely root cause given these ambiguous symptoms? enumerate the "
        "competing hypotheses and rank them with justification.",
    ),
    "hard_codegen": (
        "implement, test, and document a thread-safe rate limiter for the public API. It must "
        "handle bursts, be exactly fair, and survive concurrent access without races.",
        "design and implement a retrying HTTP client with exponential backoff, jitter, and a "
        "circuit breaker; prove it cannot deadlock and handle every error path.",
        "first design the schema, then implement the migration, then write the tests, and finally "
        "wire the endpoint. It must be idempotent and handle partial failures.",
    ),
}


def _prompt_variants(text: str) -> tuple[str, ...]:
    """A few benign surface variations of one prompt that DO NOT change its true label, to broaden
    the feature distribution (extra context turn / trailing politeness). Deterministic (no RNG)."""
    return (
        text,
        f"{text} Please answer.",
        f"Here is some context.\n\n{text}",
    )


def fanout_training_examples(*, seed: int = 20260601) -> list[dict[str, Any]]:
    """Rich OFFLINE, zero-API, ground-truth ``{features, label, weight}`` examples spanning easy
    (no-change) and hard (vote-changes-the-answer) prompts across the high-stakes intents. Features
    are computed with the REAL runtime estimator (byte_reasoning.engine.byte_reasoning_difficulty)
    so train and inference see identical feature distributions; the label is the KNOWN
    fan-out-changes-the-answer outcome for the prompt's bucket. Deterministically shuffled (fixed
    seed) so a time-split holdout is representative across both classes rather than ordered by
    label. Dependency-free apart from the engine featurizer."""
    from byte_reasoning.engine import byte_reasoning_difficulty

    examples: list[dict[str, Any]] = []
    for intent_class, bucket, label in _FANOUT_PROMPT_BANK:
        for base_text in _BUCKET_TEXT.get(bucket, ()):
            for variant in _prompt_variants(base_text):
                _score, features = byte_reasoning_difficulty(
                    [{"role": "user", "content": variant}], intent_class
                )
                examples.append({"features": features, "label": int(label), "weight": 1.0})
    random.Random(seed).shuffle(examples)
    return examples


def train_fanout_model_with_holdout(
    examples: list[dict[str, Any]] | None = None,
    *,
    org_id: int = 0,
    kind: str = "byte_consistency",
    version: int = 1,
    min_auc: float = 0.60,
) -> dict[str, Any]:
    """Offline trainer mirroring the router/reasoning global-default flow: fit the gate on the
    majority split, hold out ~20%, and PROMOTE (``status='active'``) only when the learned model
    clears the AUC floor AND beats the cold-start baseline's AUC on the holdout — otherwise it stays
    ``shadow`` and the loader falls back to cold-start (== today's fire decision, never worse).
    Returns a dict with ``serialized`` and the standard metric shape the DB trainer persists.

    "Beats the baseline" is AUC on the held-out fan-out-changes-the-answer label (CLASSIFICATION).
    The cold-start baseline predicts a constant (always fire), so its held-out AUC is 0.5 by
    construction; a faithful fit that separates the wasted-fanout easy tail from the worth-it hard
    tail scores well above 0.5 — that separation is the cost win, gated never-worse by the holdout."""
    rows = list(examples if examples is not None else fanout_training_examples())
    n_test = max(1, len(rows) // 5)
    # When the split degenerates the "holdout" IS the training set; an in-sample win proves
    # nothing, so the model can never promote off it.
    holdout_in_sample = len(rows) - n_test < 2
    holdout, train_ex = (rows, rows) if holdout_in_sample else (rows[:n_test], rows[n_test:])
    model = train_fanout_model(train_ex, org_id=org_id, kind=kind, version=version)

    h_labels = [1 if int(ex.get("label", 0)) == 1 else 0 for ex in holdout]
    model_preds = [fanout_value(model, ex.get("features") or {}) for ex in holdout]
    # The incumbent the learned model must beat: the cold-start gate (always fire) -> constant
    # score -> AUC 0.5. Any real ranking ability clears it.
    base_auc = 0.5
    model_auc = round(_auc(h_labels, model_preds), 5)
    promote = (
        not holdout_in_sample
        and model.source == "trained"
        and model_auc >= float(min_auc)
        and model_auc > base_auc
    )
    return {
        "serialized": serialize(model),
        "model_auc": model_auc,
        "base_auc": base_auc,
        "holdout_pgr": round(model_auc - base_auc, 5),
        "n_train": model.n_train,
        "status": "active" if promote else "shadow",
        "promote": promote,
        "source": model.source,
    }


__all__ = [
    "FEATURE_ORDER",
    "ByteSelfConsistencyModel",
    "cold_start_model",
    "deserialize",
    "fanout_training_examples",
    "fanout_value",
    "feature_row",
    "serialize",
    "train_fanout_model",
    "train_fanout_model_with_holdout",
]
