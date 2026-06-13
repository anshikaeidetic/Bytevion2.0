"""Byte Answer-Change learned reuse-validity model (detector rank 3) — a per-org model that turns
the equivalence signal set into ``P(reuse is valid | the cached answer would NOT change)``.

The digest-exact detector (:mod:`byte_answer_change.engine`) plus the hand-tuned semantic threshold
(``_learned_cache_threshold``) decide reuse from a fixed cosine/Jaccard floor and a hard polarity/
entity/number veto. That floor is one number for every prompt: it leaves cost on the table on a
paraphrase (low lexical overlap, identical answer) and risks FALSE REUSE on a near-duplicate whose
critical token flipped. This module is the optional learned layer on top: trained on Byte's own
compare-counterfactual outcomes — a (new, cached) prompt pair is labelled 1 when the reused answer
was equivalent to a fresh generation, 0 when reuse would have been WRONG — it is a small
L2-regularized logistic regression over the named ``equivalence_signals`` primitives.

The dominant risk is **false reuse**, so the model is **precision-first by construction**:

  * ``cold_start_reuse_model`` reproduces today's heuristic DIRECTION — high cosine / high lexical
    overlap with NO polarity/entity/number flip => high ``p``; ANY critical flip => ``~0`` — so a
    brand-new org behaves exactly like the current veto + threshold (never-worse).
  * The critical-flip features carry large negative cold-start weights, so the logistic itself drives
    a hard negative to ``~0`` (the same direction as the engine's hard veto) without any special path.
  * Promotion is gated not only on held-out AUC beating the cold-start but ALSO on the held-out
    FALSE-REUSE rate staying within a small ``delta`` bound — a model that wins AUC by reusing more
    aggressively but slips a hard negative through is NOT promoted.

Pure Python (no numpy, no extra dependency): training is offline/batch, inference is ~half a dozen
multiplies on the hot path. Serialized to JSON (no pickle, no external artifact). This module imports
nothing from ``byte_api`` at module top so it stays unit-testable in isolation; the offline trainset
builder lazily imports the real :func:`equivalence_signals` so train and inference share one feature
extractor (degrade-to-lexical is fine offline — cosine is ``None`` on a model-less box).
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from typing import Any

# Fixed, APPEND-ONLY feature order so a serialized model stays weight-aligned across versions. NEVER
# reorder or insert above existing names, or every persisted model mis-maps its weight vector; new
# signals are appended to the end only. Keys mirror byte_answer_change.equivalence.equivalence_signals
# exactly (its returned dict keys), coerced to floats for the linear model:
#   * ``cosine``            real-embedding cosine in [0, 1]; ``None`` (model-less box) -> 0.0.
#   * ``lexical_jaccard``   scale-free term overlap in [0, 1]; the always-present degrade signal.
#   * ``determinant_delta`` count of changed url/path/date/version/hash/number (a soft change signal).
#   * ``polarity_flip``     1.0 when a negation / polarity antonym differs (HARD negative).
#   * ``entity_delta``      count of changed quoted / capitalized entities (HARD negative).
#   * ``number_delta``      count of changed bare numbers (HARD negative).
#   * ``token_delta``       normalized |len_new - len_cached| token-count difference (coarse size).
#   * ``attribute_flip``    1.0 when an audience/tone/format/language/unit/temporal attribute
#                           differs (HARD negative; P2-4/D16 — APPENDED per the append-only rule,
#                           so a 7-weight pre-D16 model still scores via the bounded predict loop).
# A feature missing/None at inference defaults to 0.0 (see ``_vec``); a bool coerces to 1.0/0.0.
FEATURE_ORDER: tuple[str, ...] = (
    "cosine",
    "lexical_jaccard",
    "determinant_delta",
    "polarity_flip",
    "entity_delta",
    "number_delta",
    "token_delta",
    "attribute_flip",
)
_N = len(FEATURE_ORDER)

# The critical-flip features. Their presence (any > 0) is the hard-negative class the cosine/Jaccard
# floor can mask; the cold-start gives them large negative weights so the logistic itself drives a
# hard negative toward ~0 (mirroring the engine's ``critical_change`` veto direction). Surfaced as a
# named set so the trainset / tests reason about the veto class without re-deriving it.
_CRITICAL_FEATURES: tuple[str, ...] = ("polarity_flip", "entity_delta", "number_delta", "attribute_flip")


@dataclass
class ReuseValidityModel:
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

    def predict(self, signals_or_features: dict[str, Any]) -> float:
        """``P(reuse is valid)`` in [0, 1] for one (new, cached) prompt pair.

        Accepts either the raw ``equivalence_signals`` dict (``cosine`` may be ``None``,
        ``polarity_flip`` a bool) or an already-numeric feature dict — both project through the same
        ``_vec`` (None -> 0.0, bool -> 1.0/0.0). Standardizes each feature with the model's stored
        mean/scale, then a sigmoid. The loop is bounded by ``min(_N, len(weights))`` so a shorter
        (older) weight vector still scores; missing features pad to 0.0."""
        return _reuse_probability(self, signals_or_features)


def _feature_value(name: str, raw: Any) -> float:
    """Coerce one equivalence-signal value to a float feature. ``None`` (no embedder) -> 0.0, a bool
    (``polarity_flip``) -> 1.0/0.0, a number stays itself; anything uncoercible -> 0.0. Never raises."""
    if raw is None:
        return 0.0
    if isinstance(raw, bool):
        return 1.0 if raw else 0.0
    try:
        return float(raw)
    except (TypeError, ValueError):
        return 0.0


def _vec(features: dict[str, Any]) -> list[float]:
    """Project a signal/feature dict onto FEATURE_ORDER, coercing each value (None/bool/number)."""
    if not isinstance(features, dict):
        return [0.0] * _N
    return [_feature_value(name, features.get(name)) for name in FEATURE_ORDER]


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _reuse_probability(model: ReuseValidityModel, features: dict[str, Any]) -> float:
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


def reuse_probability(model: ReuseValidityModel, features: dict[str, Any]) -> float:
    """Module-level alias for :meth:`ReuseValidityModel.predict` (mirrors the template's free
    function so a caller can score without the method form)."""
    return _reuse_probability(model, features)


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
    """Mann-Whitney AUC: P(score(valid-reuse) > score(invalid-reuse)), ties counted as 0.5. Returns
    0.5 when either class is absent (a single-class set has no ranking to measure)."""
    pos = [s for s, y in zip(scores, labels, strict=False) if y == 1]
    neg = [s for s, y in zip(scores, labels, strict=False) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for q in neg:
            wins += 1.0 if p > q else 0.5 if p == q else 0.0
    return wins / (len(pos) * len(neg))


def false_reuse_rate(labels: list[int], scores: list[float], *, threshold: float) -> float:
    """Held-out FALSE-REUSE rate at a decision ``threshold``: the share of the hard-negative class
    (label 0 == reuse would be WRONG) the model would WRONGLY reuse (score >= threshold). This is the
    precision-first metric the promotion gate bounds: a model may not be promoted unless this stays
    within ``delta``. Zero negatives -> 0.0 (nothing to get wrong)."""
    negatives = [s for s, y in zip(scores, labels, strict=False) if y == 0]
    if not negatives:
        return 0.0
    wrong = sum(1 for s in negatives if s >= threshold)
    return wrong / len(negatives)


def train_reuse_model(
    examples: list[dict[str, Any]],
    *,
    org_id: int,
    kind: str = "byte_answer_change",
    version: int,
    l2: float = 1.0,
    iters: int = 400,
    lr: float = 0.3,
) -> ReuseValidityModel:
    """Weighted logistic regression over the equivalence signals. Each example is
    ``{"features": dict, "label": 1|0, "weight": float}`` where label 1 == the reused answer was
    EQUIVALENT to a fresh generation (safe reuse), 0 == reuse would have been wrong (a hard negative:
    number flip / entity swap / unit-or-version change / polarity flip). ``features`` may be the raw
    ``equivalence_signals`` dict (``cosine`` ``None``, ``polarity_flip`` bool) — ``_vec`` coerces it.
    Falls back to the cold-start model when there are fewer than two rows or the labels are
    single-class (no gradient signal)."""
    rows = [_vec(ex.get("features") or {}) for ex in examples]
    labels = [1 if int(ex.get("label", 0)) == 1 else 0 for ex in examples]
    weights_in = [max(0.0, float(ex.get("weight", 1.0) or 0.0)) for ex in examples]
    if len(rows) < 2 or len(set(labels)) < 2:
        return cold_start_reuse_model(org_id=org_id, kind=kind, version=version)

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

    scores = [_reuse_raw(w, b, row) for row in std_rows]
    return ReuseValidityModel(
        org_id=org_id, kind=kind, version=version, weights=w, bias=b,
        feature_means=means, feature_scales=scales, n_train=n,
        auc=round(_auc(labels, scores), 5), source="trained",
    )


def _reuse_raw(weights: list[float], bias: float, std_row: list[float]) -> float:
    return _sigmoid(bias + sum(weights[i] * std_row[i] for i in range(_N)))


# Generic priors mirroring the heuristic's DIRECTION (precision-first): a reuse is more likely VALID
# the higher the embedding cosine and the lexical Jaccard overlap. The critical-flip features
# (polarity / entity / number) get LARGE NEGATIVE weights so the logistic itself drives a hard
# negative toward ~0 — the same direction as the engine's ``critical_change`` hard veto — even when
# cosine is high (a high-cosine near-duplicate whose number flipped must still score ~0). The
# determinant delta is a softer change signal (a changed url alone may not invalidate every answer),
# and a larger token delta mildly lowers confidence. Standardization is identity (mean 0, scale 1)
# here so these coefficients act directly on the raw feature values. The bias is positive: with no
# change signal at all (a near-identical prompt) the prior leans toward valid reuse, matching the
# threshold heuristic that reuses a high-overlap hit.
_COLD_START_WEIGHTS: dict[str, float] = {
    "cosine": 6.0,
    "lexical_jaccard": 4.0,
    "determinant_delta": -1.5,
    # Critical-flip weights are large enough to DOMINATE even a forced-high cosine: a single polarity
    # flip (value 1.0) drives z below the cosine + Jaccard ceiling, so a high-cosine near-duplicate
    # whose critical token flipped still scores ~0 (the engine's hard-veto direction, precision-first).
    "polarity_flip": -16.0,
    "entity_delta": -12.0,
    "number_delta": -12.0,
    "token_delta": -1.0,
    "attribute_flip": -16.0,
}
_COLD_START_BIAS: float = 1.0


def cold_start_reuse_model(
    *, org_id: int, kind: str = "byte_answer_change", version: int = 0
) -> ReuseValidityModel:
    """Priors-only model for an org with no training data yet: the heuristic's reuse DIRECTION baked
    into fixed weights so the learned score is never worse than the veto + threshold it shadows.

    Reproduces today's behavior: high cosine + high lexical overlap and NO polarity/entity/number flip
    => high ``p`` (reuse); ANY critical flip => ``~0`` (regenerate). The large negative critical-flip
    weights make the pure logistic honor the hard veto without a special code path."""
    weights = [_COLD_START_WEIGHTS.get(name, 0.0) for name in FEATURE_ORDER]
    return ReuseValidityModel(
        org_id=org_id, kind=kind, version=version, weights=weights, bias=_COLD_START_BIAS,
        feature_means=[0.0] * _N, feature_scales=[1.0] * _N, n_train=0,
        auc=0.5, source="cold_start",
    )


def serialize(model: ReuseValidityModel) -> str:
    return json.dumps(model.model_dump(), sort_keys=True)


def deserialize(payload: str | dict[str, Any] | None) -> ReuseValidityModel | None:
    if not payload:
        return None
    data = payload if isinstance(payload, dict) else _safe_load(payload)
    if not isinstance(data, dict) or "weights" not in data:
        return None
    try:
        return ReuseValidityModel(
            org_id=int(data.get("org_id", 0)),
            kind=str(data.get("kind", "byte_answer_change")),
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


# --- Offline zero-API ground-truth trainset -------------------------------------------------------
# A rich, deterministic, synthetic dataset of (new, cached) prompt PAIRS with ground-truth equivalence
# labels — built so a trained model BEATS the cold-start decisively yet costs zero provider/API calls
# and no network. Why synthetic-with-ground-truth: to train a model that beats the heuristic you need
# correct labels (was the reuse actually valid?), which otherwise needs an LLM/human (= cost). By
# CONSTRUCTING the pairs we get labels for free and deliberately seed the HARD cases the heuristic
# gets wrong:
#   POSITIVES (label 1, reuse is valid): paraphrases of the same ask — reworded synonyms / an added
#       or dropped non-critical word — that keep enough surface overlap to be visible offline and do
#       NOT flip polarity, so the answer would NOT change.
#   HARD NEGATIVES (label 0, reuse would be WRONG): a near-duplicate of the cached prompt with ONE
#       DETECTABLE critical change — a flipped number, a swapped (capitalized/quoted) entity, a
#       version bump, or a polarity/negation flip — high surface overlap yet an inverted/changed answer.
# Each pair is turned into a feature vector by the REAL ``equivalence_signals`` so train and inference
# share one extractor. PRECISION-FIRST / honest-offline note: cosine is ``None`` on a model-less box,
# so the ONLY separating signals offline are lexical Jaccard + the critical-flip / determinant deltas.
# We therefore (a) make positives lexically-overlapping (not zero-overlap paraphrases — those are the
# cosine story, unlabittable offline, and teaching "low overlap == reusable" would INCREASE false
# reuse) and (b) keep only negatives whose change SURFACES a signal (a pure unit swap like "5 MB" ->
# "5 GB" leaves no lexical/critical trace offline, so seeding it would only corrupt the gate; it is
# the cross-encoder/cosine case the online layer owns). This keeps the dataset learnable AND keeps the
# trained model's false-reuse bounded.

# (cached_prompt, [lexically-overlapping paraphrases that keep the SAME answer]) — positives. Spread
# across many practical domains so the feature space is broad. Each paraphrase rewords one or two
# words or adds/drops a non-critical word, so lexical Jaccard stays moderate-to-high and no polarity
# group flips — the offline-visible shape of a valid reuse.
_EQUIVALENT_PAIRS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("explain how the deploy pipeline rolls back a release",
     ("describe how the deploy pipeline rolls back a release",
      "explain how the deploy pipeline rolls back a release safely")),
    ("how do clients authenticate to the api",
     ("how do clients authenticate against the api endpoint",
      "how do api clients authenticate to the service")),
    ("summarize how at least once message delivery works in a queue",
     ("summarize how at least once delivery works in a message queue",
      "summarize how at least once delivery works in a broker queue")),
    ("how should application secrets be stored and rotated",
     ("how should app secrets be stored and rotated regularly",
      "how should application secrets be stored and then rotated")),
    ("describe how the load balancer spreads traffic across instances",
     ("describe how the load balancer distributes traffic across instances",
      "describe how the balancer spreads traffic across the instances")),
    ("how does cursor pagination stay stable when rows are inserted",
     ("how does cursor pagination remain stable when rows are inserted",
      "how does cursor based pagination stay stable when rows are inserted")),
    ("what reduces tail latency for repeated prompt prefixes",
     ("what lowers tail latency for repeated prompt prefixes",
      "what reduces the tail latency for repeated prompt prefixes")),
    ("how does dns resolve a hostname to an address",
     ("how does dns resolve a host name to an address",
      "how does dns resolve a hostname into an address")),
    ("how does kubernetes schedule a pod onto a node",
     ("how does kubernetes place a pod onto a node",
      "how does kubernetes schedule a pod onto a worker node")),
    ("explain how an idempotent migration is safe to run twice",
     ("describe how an idempotent migration is safe to run twice",
      "explain how an idempotent database migration is safe to run twice")),
    ("how does reciprocal rank fusion combine two ranked lists",
     ("how does reciprocal rank fusion merge two ranked lists",
      "how does reciprocal rank fusion combine a pair of ranked lists")),
    ("describe how a webhook consumer handles a duplicate event",
     ("describe how a webhook consumer processes a duplicate event",
      "describe how a webhook consumer handles a repeated event")),
)

# (cached_prompt, [near-duplicates with ONE DETECTABLE critical change]) — hard negatives. Each
# variant shares most surface tokens with the cached prompt (high Jaccard) yet a flipped number /
# swapped capitalized-or-quoted entity / version bump / polarity-or-negation flip surfaces a signal
# the model can key on. Grouped by the class of change so the dataset balance is auditable. (Pure
# unit-only swaps that surface NO offline signal are deliberately omitted — see the module note.)
_HARD_NEGATIVE_PAIRS: tuple[tuple[str, tuple[str, ...]], ...] = (
    # number flips (number_delta)
    ("scale the cluster to 5 nodes",
     ("scale the cluster to 9 nodes", "scale the cluster to 50 nodes")),
    ("set the request timeout to 30 seconds",
     ("set the request timeout to 90 seconds", "set the request timeout to 5 seconds")),
    ("retry the failed delivery up to 3 times",
     ("retry the failed delivery up to 8 times",)),
    ("cache the prefix once it exceeds 1024 tokens",
     ("cache the prefix once it exceeds 4096 tokens",)),
    ("keep the last 7 backups on disk",
     ("keep the last 30 backups on disk",)),
    # entity swaps (entity_delta — capitalized / quoted)
    ('summarize the "Acme Q1 report"',
     ('summarize the "Globex Q1 report"', 'summarize the "Initech Q1 report"')),
    ("compare Postgres and Redis for this workload",
     ("compare Postgres and Cassandra for this workload",)),
    ("deploy the service to the London region",
     ("deploy the service to the Frankfurt region",)),
    # version bumps (determinant_delta)
    ("upgrade the client to v2.1.0",
     ("upgrade the client to v3.1.0", "upgrade the client to v2.4.0")),
    ("pin the library at v1.8.2",
     ("pin the library at v2.0.0",)),
    # polarity / negation flips (polarity_flip)
    ("what are the benefits of caching the prompt prefix",
     ("what are the risks of caching the prompt prefix",
      "what are the drawbacks of caching the prompt prefix")),
    ("list frameworks that support async io",
     ("list frameworks that do not support async io",)),
    ("enable verbose logging for the deploy step",
     ("disable verbose logging for the deploy step",)),
    ("include the deprecated endpoints in the docs",
     ("exclude the deprecated endpoints in the docs",)),
    ("explain how to allow traffic from this subnet",
     ("explain how to deny traffic from this subnet",)),
)


def reuse_validity_training_examples(*, weight: float = 1.0, seed: int = 20260601) -> list[dict[str, Any]]:
    """Ground-truth (equivalence-signal features, valid/invalid-reuse) examples for the GLOBAL default
    reuse-validity model.

    POSITIVES are lexically-overlapping paraphrase pairs (the answer would not change -> label 1);
    HARD NEGATIVES are near-duplicate pairs with one DETECTABLE flipped number / swapped entity /
    version bump / polarity flip (reuse would be wrong -> label 0). Every pair is featurized by the
    REAL :func:`byte_answer_change.equivalence.equivalence_signals` so train and inference share one
    extractor (cosine is ``None`` on a model-less box -> the lexical / critical signals carry the
    label, exactly the production model-less path).

    Deterministically SHUFFLED by a fixed seed (mirrors ``byte_api.optimizer_trainset``) so the label
    classes interleave: a downstream holdout split (first fifth) is class-balanced regardless of the
    caller, and the dataset (and trained model) stays reproducible. No network, no I/O, no API.
    """
    from byte_answer_change.equivalence import equivalence_signals  # lazy: keeps this module import-light

    examples: list[dict[str, Any]] = []
    for cached, variants in _EQUIVALENT_PAIRS:
        for new_prompt in variants:
            signals = equivalence_signals(new_prompt, cached, intent_class="explanation")
            examples.append({"features": signals, "label": 1, "weight": float(weight)})
    for cached, variants in _HARD_NEGATIVE_PAIRS:
        for new_prompt in variants:
            signals = equivalence_signals(new_prompt, cached, intent_class="full_generation")
            examples.append({"features": signals, "label": 0, "weight": float(weight)})
    random.Random(seed).shuffle(examples)
    return examples


# Promotion gate constants. ``DEFAULT_FALSE_REUSE_DELTA`` is the small bound the held-out false-reuse
# rate must stay within for a trained model to be promoted; ``DEFAULT_REUSE_THRESHOLD`` is the
# decision point at which that rate is measured (a reuse fires when ``predict >= threshold``). These
# mirror the heuristic's precision-first posture and are the offline analogue of the per-org vCache
# delta the calibrator will own online.
DEFAULT_FALSE_REUSE_DELTA: float = 0.05
DEFAULT_REUSE_THRESHOLD: float = 0.5


def train_reuse_model_with_holdout(
    examples: list[dict[str, Any]],
    *,
    org_id: int,
    kind: str = "byte_answer_change",
    version: int,
    false_reuse_delta: float = DEFAULT_FALSE_REUSE_DELTA,
    reuse_threshold: float = DEFAULT_REUSE_THRESHOLD,
) -> dict[str, Any]:
    """Train on a held-out split and report the promotion decision — the detector's never-worse gate.

    Mirrors the template's holdout AUC gate AND adds the precision-first ``false_reuse`` bound. Because
    false reuse is the DOMINANT risk for this detector, the gate is a dominance check rather than a
    bare AUC ``>``: the trained model is promotable ONLY when ALL hold:

      1. AUC does not regress vs the cold-start (``model_auc >= base_auc``) — never-worse on ranking.
      2. Its held-out false-reuse rate (at ``reuse_threshold``) is within the bound
         (``false_reuse <= false_reuse_delta``) — the precision-first cap the plan mandates.
      3. It STRICTLY beats the cold-start on at least one axis — a higher AUC, OR (at the AUC ceiling,
         where both rank the held-out split perfectly) a strictly lower false-reuse rate.

    So "beats cold-start AND false-reuse <= delta" holds, with the dominant false-reuse axis breaking
    the AUC tie that a small/saturated holdout produces. Returns the serialized model plus both
    held-out metrics and the ``promote`` flag so the caller (the global / per-org trainer in services)
    can persist a shadow vs active row without re-deriving the gate.

    Pure-function and offline: the split is the first fifth as holdout (``reuse_validity_training_examples``
    shuffles so it is class-balanced), and a too-small / single-class holdout degrades to scoring on
    the full set rather than crashing — but that in-sample score can never promote the model."""
    if len(examples) < 2:
        model = cold_start_reuse_model(org_id=org_id, kind=kind, version=version)
        return {
            "model": model,
            "serialized": serialize(model),
            "model_auc": 0.5,
            "base_auc": 0.5,
            "false_reuse": 0.0,
            "base_false_reuse": 0.0,
            "promote": False,
            "n_train": 0,
        }

    n_test = max(1, len(examples) // 5)
    # When the split degenerates the "holdout" IS the training set; an in-sample win proves
    # nothing, so the model can never promote off it.
    holdout_in_sample = len(examples) - n_test < 2
    holdout, train_ex = (
        (examples, examples) if holdout_in_sample else (examples[:n_test], examples[n_test:])
    )
    model = train_reuse_model(train_ex, org_id=org_id, kind=kind, version=version)
    cold = cold_start_reuse_model(org_id=org_id, kind=kind, version=version)

    h_labels = [int(ex.get("label", 0)) for ex in holdout]
    model_scores = [_reuse_probability(model, ex.get("features") or {}) for ex in holdout]
    base_scores = [_reuse_probability(cold, ex.get("features") or {}) for ex in holdout]

    model_auc = round(_auc(h_labels, model_scores), 5)
    base_auc = round(_auc(h_labels, base_scores), 5)
    fr = round(false_reuse_rate(h_labels, model_scores, threshold=reuse_threshold), 5)
    base_fr = round(false_reuse_rate(h_labels, base_scores, threshold=reuse_threshold), 5)

    beats_cold = model_auc > base_auc or fr < base_fr
    promote = (
        not holdout_in_sample and model_auc >= base_auc and fr <= false_reuse_delta and beats_cold
    )
    return {
        "model": model,
        "serialized": serialize(model),
        "model_auc": model_auc,
        "base_auc": base_auc,
        "false_reuse": fr,
        "base_false_reuse": base_fr,
        "promote": promote,
        "n_train": model.n_train,
    }


__all__ = [
    "DEFAULT_FALSE_REUSE_DELTA",
    "DEFAULT_REUSE_THRESHOLD",
    "FEATURE_ORDER",
    "ReuseValidityModel",
    "_auc",
    "cold_start_reuse_model",
    "deserialize",
    "false_reuse_rate",
    "reuse_probability",
    "reuse_validity_training_examples",
    "serialize",
    "train_reuse_model",
    "train_reuse_model_with_holdout",
]
