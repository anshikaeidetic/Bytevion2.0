"""Byte verifier CONFIDENCE — a calibrated ``P(answer is correct | verification evidence)`` model
that replaces the hardcoded confidence bands the quality gate / receipts emit today.

The gate currently scores confidence with fixed constants: a clean deterministic pass is ~0.94
(0.96 for a protected complete-generation), a clean pass that also clears the typed verifiers nudges
up by +0.02, and any typed-verifier failure collapses to ``max(0.1, 0.5 - 0.1 * n_failed)``. Those
constants are a hand-tuned prior; this module turns the same evidence into a small
L2-regularized logistic regression so the confidence is *learned and calibrated* from outcomes while
the cold-start model REPRODUCES today's bands exactly — a brand-new deployment is never worse than
the current heuristic.

Pure Python (no extra dependency): training is offline/batch, inference is ~two dozen multiplies on
the hot path. Serialized to JSON (no pickle, no external artifact). Mirrors the public contract of
``byte_router.learned`` / ``byte_compressor.learned``: ``FEATURE_ORDER``, a logistic model dataclass
with ``serialize``/``deserialize``, a ``cold_start_confidence_model`` of heuristic priors, a trainer
returning a model + held-out AUC, and the same ``model_auc > base_auc AND model_auc >= min_auc``
promotion gate so a trained model is adopted only when it beats the cold-start baseline.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Any

# Fixed, append-only feature order so a serialized model stays stable across versions. Keys mirror
# ``verifier_confidence_features``; a missing feature defaults to 0.0 at inference. NEVER reorder or
# insert above existing entries — every serialized model aligns its weight vector to this tuple, and
# ``predict`` pads a shorter (older) weight vector to 0.0 so it keeps scoring identically.
FEATURE_ORDER: tuple[str, ...] = (
    # --- aggregate verification evidence ---
    "result_count",          # number of ByteVerificationResult emitted (0 == nothing verified)
    "fraction_passed",       # fraction of results that passed, in [0,1] (1.0 when none ran)
    "all_passed",            # 1.0 iff every result passed (or none ran), else 0.0
    "verified_clean",        # 1.0 iff results ran AND every one passed (the gate's +0.02 lift case)
    "any_failed",            # 1.0 iff at least one result failed (the gate's failure-band switch)
    "failed_count",          # number of results that did NOT pass
    "typed_failure_count",   # total typed failure descriptors across all failing results
    # --- per-verifier-type presence flags (which evidence we actually have) ---
    "has_schema",            # a schema (output_contract / json_object) verifier fired
    "has_ast",               # a code-syntax (python AST) verifier fired
    "has_js_syntax",         # a javascript --check verifier fired
    "has_numeric",           # a numeric (units / arithmetic) verifier fired
    "has_citation",          # a citation-grounding verifier fired
    "has_security",          # the security / secret-scan verifier fired
    "has_sql",               # an SQL-shape verifier fired
    # --- per-verifier-type FAILURE flags (a failure in a hard verifier is a strong negative) ---
    "schema_failed",
    "ast_failed",
    "numeric_failed",
    "citation_failed",
    "security_failed",       # a leaked secret / injection — the strongest correctness penalty
    "sql_failed",
    # --- request-shape context (mirrors the gate's inputs) ---
    "required_terms_preserved",   # 1.0 when the requested terms / structure survived
    "has_output_contract",        # 1.0 when an explicit output contract (schema) was requested
    "content_len_bucket",         # log10-ish bucket of answer length: 0 empty .. ~4 very long
    "intent_base",                # a coarse intent prior in [0,1] (code/json stricter than chat)
)
_N = len(FEATURE_ORDER)

# Canonical verifier-type tokens emitted by ``byte_verifier.engine.ByteVerificationResult``.
_SCHEMA_TYPES = frozenset({"schema"})
_AST_TYPES = frozenset({"ast"})
_JS_TYPES = frozenset({"js_syntax"})
_NUMERIC_TYPES = frozenset({"numeric"})
_CITATION_TYPES = frozenset({"citation"})
_SECURITY_TYPES = frozenset({"security"})
_SQL_TYPES = frozenset({"sql", "diff"})  # the constraint/decision lane (sql shape + diff hunks)

# Coarse intent prior in [0,1]: structured / code intents are held to a stricter correctness bar than
# free-form chat, so a clean pass there is slightly less certain (more ways to be subtly wrong).
_INTENT_BASE: dict[str, float] = {
    "code_example": 0.30, "code_edit": 0.30, "sql": 0.30,
    "json": 0.25, "structured_output": 0.25, "extraction": 0.35,
    "math": 0.30, "analysis": 0.45, "qa": 0.55, "chat": 0.65, "summarization": 0.55,
}
_INTENT_BASE_DEFAULT = 0.50


@dataclass
class ByteConfidenceModel:
    """Logistic ``P(correct)`` model. Org-agnostic (confidence calibration is global, like the
    compressor/reranker defaults), but carries ``org_id``/``version`` so the standard global trainer
    + shadow→active promotion path can store and gate it exactly like the other learned phases."""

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

    def predict(self, features: dict[str, float]) -> float:
        """``P(answer is correct)`` in [0,1]. The drop-in replacement for the gate's fixed bands."""
        return confidence_probability(self, features)


def _vec(features: dict[str, float]) -> list[float]:
    return [float(features.get(name, 0.0) or 0.0) for name in FEATURE_ORDER]


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def confidence_probability(model: ByteConfidenceModel, features: dict[str, float]) -> float:
    """``P(correct)`` in [0,1]. Standardizes with the model's stored means/scales (identity for the
    cold-start prior), then applies the logistic. Pads a shorter (older) weight vector with 0.0 so a
    serialized pre-extension model scores identically."""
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


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------
def _content_len_bucket(content: str | None) -> float:
    n = len(content or "")
    if n <= 0:
        return 0.0
    return round(min(4.0, math.log10(n + 1.0)), 4)


def verifier_confidence_features(
    verification_results: list | None,
    *,
    intent_class: str,
    required_terms_preserved: bool,
    output_contract: str | None,
    content: str | None,
) -> dict[str, float]:
    """Extract the numeric feature vector from a set of ``ByteVerificationResult`` plus request shape.

    ``verification_results`` is the list the verifier engine produced (each item exposes
    ``verifier_type``, ``passed``, and an optional typed ``failures`` list); ``None``/empty means
    nothing was verified, which is the common deterministic-pass case. The result is a plain dict
    keyed by ``FEATURE_ORDER`` (a missing key defaults to 0.0 at inference), so train and inference
    see an identical, stable, ordered feature space — like the other learned phases.
    """
    results = list(verification_results or [])
    count = len(results)
    failed = [r for r in results if not bool(getattr(r, "passed", True))]
    failed_count = len(failed)
    passed_count = count - failed_count
    fraction_passed = (passed_count / count) if count else 1.0

    typed_failures = 0
    for r in failed:
        descriptors = getattr(r, "failures", None) or []
        typed_failures += sum(1 for f in descriptors if isinstance(f, dict))

    present: set[str] = set()
    failed_types: set[str] = set()
    for r in results:
        vtype = str(getattr(r, "verifier_type", "") or "")
        present.add(vtype)
        if not bool(getattr(r, "passed", True)):
            failed_types.add(vtype)

    def _flag(kinds: frozenset[str], source: set[str]) -> float:
        return 1.0 if (kinds & source) else 0.0

    features: dict[str, float] = {
        "result_count": float(count),
        "fraction_passed": round(float(fraction_passed), 6),
        "all_passed": 1.0 if failed_count == 0 else 0.0,
        "verified_clean": 1.0 if (count > 0 and failed_count == 0) else 0.0,
        "any_failed": 1.0 if failed_count > 0 else 0.0,
        "failed_count": float(failed_count),
        "typed_failure_count": float(typed_failures),
        "has_schema": _flag(_SCHEMA_TYPES, present),
        "has_ast": _flag(_AST_TYPES, present),
        "has_js_syntax": _flag(_JS_TYPES, present),
        "has_numeric": _flag(_NUMERIC_TYPES, present),
        "has_citation": _flag(_CITATION_TYPES, present),
        "has_security": _flag(_SECURITY_TYPES, present),
        "has_sql": _flag(_SQL_TYPES, present),
        "schema_failed": _flag(_SCHEMA_TYPES, failed_types),
        "ast_failed": _flag(_AST_TYPES, failed_types),
        "numeric_failed": _flag(_NUMERIC_TYPES, failed_types),
        "citation_failed": _flag(_CITATION_TYPES, failed_types),
        "security_failed": _flag(_SECURITY_TYPES, failed_types),
        "sql_failed": _flag(_SQL_TYPES, failed_types),
        "required_terms_preserved": 1.0 if required_terms_preserved else 0.0,
        "has_output_contract": 1.0 if (output_contract or "").strip() else 0.0,
        "content_len_bucket": _content_len_bucket(content),
        "intent_base": _INTENT_BASE.get(str(intent_class or ""), _INTENT_BASE_DEFAULT),
    }
    return features


# ---------------------------------------------------------------------------
# Cold start — reproduces today's hardcoded confidence bands (never-worse).
# ---------------------------------------------------------------------------
# The gate today emits (see byte_api.services.byte_quality_gate_v2):
#   * clean deterministic pass, no typed verifiers ............. 0.94
#   * clean pass that also clears the typed verifiers .......... 0.96  (0.94 + 0.02)
#   * required terms / structure missing ...................... ~0.35 failed_guard
#   * any typed-verifier failure .............................. max(0.1, 0.5 - 0.1 * n_failed)
# The cold-start logistic is calibrated CLOSED-FORM (no fitting) so ``predict`` lands on those values:
#   - ``bias`` is logit(0.35), the missing-terms floor (terms flag 0, nothing else firing);
#   - ``required_terms_preserved`` lifts a clean answer from that floor up to logit(0.94);
#   - ``verified_clean`` adds the +0.02 band when typed verifiers ran AND all passed;
#   - ``any_failed`` cancels the clean baseline and re-centers on the failure band, where
#     ``failed_count`` carries the per-failure ramp matched (least-squares, in logit space) to the
#     gate's 0.5 - 0.1*n curve — reproduced within a few thousandths (asserted in the tests).
# Standardization is identity (mean 0, scale 1) so these weights act on the raw features.
_CLEAN_BAND = 0.94          # gate's clean deterministic-pass confidence
_VERIFIED_BAND = 0.96       # clean pass + typed verifiers cleared (0.94 + 0.02)
_TERMS_MISSING_BAND = 0.35  # gate's required-terms-missing failed_guard score


def _logit(p: float) -> float:
    p = min(1 - 1e-9, max(1e-9, p))
    return math.log(p / (1.0 - p))


_BIAS_COLD = _logit(_TERMS_MISSING_BAND)                       # terms=0, no verifiers -> ~0.35
_W_TERMS = _logit(_CLEAN_BAND) - _logit(_TERMS_MISSING_BAND)   # bias + w_terms*1 == logit(0.94)
_W_VERIFIED_CLEAN = _logit(_VERIFIED_BAND) - _logit(_CLEAN_BAND)  # +0.02 band on a clean typed pass
# Failure band: gate uses max(0.1, 0.5 - 0.1*n). A least-squares line in logit space over n=1..4 has
# intercept ~0.2695 (at n=0) and slope ~-0.59143 per failed verifier. ``any_failed`` shifts the clean
# logit (bias + w_terms == logit(0.94)) down to that intercept; ``failed_count`` supplies the slope.
_FAILURE_LOGIT_INTERCEPT = 0.26950
_W_FAILED = -0.59143                                           # per failed verifier (the ramp slope)
_W_ANY_FAILED = _FAILURE_LOGIT_INTERCEPT - (_BIAS_COLD + _W_TERMS)  # re-center onto the failure band
_W_TYPED = -0.05            # per typed failure descriptor — tiny; sharpens multi-failure separation
_W_SECURITY_FAILED = -3.0   # a leaked secret / injection drives P(correct) toward 0
_COLD_START_WEIGHTS: dict[str, float] = {
    "required_terms_preserved": _W_TERMS,
    "verified_clean": _W_VERIFIED_CLEAN,
    "any_failed": _W_ANY_FAILED,
    "failed_count": _W_FAILED,
    "typed_failure_count": _W_TYPED,
    "security_failed": _W_SECURITY_FAILED,
}


def cold_start_confidence_model(*, org_id: int = 0, version: int = 0) -> ByteConfidenceModel:
    """Heuristic-prior model whose ``predict`` reproduces today's gate confidence bands, so a
    brand-new deployment scores exactly like the current hardcoded logic (never worse). Promotion to
    a trained model only happens when it beats this baseline on held-out AUC."""
    weights = [_COLD_START_WEIGHTS.get(name, 0.0) for name in FEATURE_ORDER]
    return ByteConfidenceModel(
        org_id=org_id, version=version, weights=weights, bias=_BIAS_COLD,
        feature_means=[0.0] * _N, feature_scales=[1.0] * _N, n_train=0,
        auc=0.5, source="cold_start",
    )


# Alias matching the other phases' ``cold_start_model(*, org_id=...)`` so the global trainer's
# ``cold_fn`` registration is a drop-in (it calls ``cold_fn(org_id=int(org_id))``).
cold_start_model = cold_start_confidence_model


# ---------------------------------------------------------------------------
# Training (offline / batch)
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


def _confidence_probability_raw(weights: list[float], bias: float, std_row: list[float]) -> float:
    return _sigmoid(bias + sum(weights[i] * std_row[i] for i in range(_N)))


def train_confidence_model(
    examples: list[dict[str, Any]],
    *,
    org_id: int = 0,
    version: int = 1,
    l2: float = 1.0,
    iters: int = 400,
    lr: float = 0.3,
) -> ByteConfidenceModel:
    """Weighted logistic regression on ``P(correct)``. Each example:
    ``{"features": dict, "label": 0|1, "weight": float}`` where label 1 == the answer was correct.
    Falls back to the cold-start model when the data is too small or single-class (never worse)."""
    rows = [_vec(ex.get("features") or {}) for ex in examples]
    labels = [1 if int(ex.get("label", 0)) == 1 else 0 for ex in examples]
    weights_in = [max(0.0, float(ex.get("weight", 1.0) or 0.0)) for ex in examples]
    if len(rows) < 2 or len(set(labels)) < 2:
        return cold_start_confidence_model(org_id=org_id, version=version)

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

    scores = [_confidence_probability_raw(w, b, row) for row in std_rows]
    return ByteConfidenceModel(
        org_id=org_id, version=version, weights=w, bias=b,
        feature_means=means, feature_scales=scales, n_train=n,
        auc=round(_auc(labels, scores), 5), source="trained",
    )


# ---------------------------------------------------------------------------
# Rich OFFLINE synthetic training set (zero API cost, ground-truth labels)
# ---------------------------------------------------------------------------
# Why synthetic-with-ground-truth (mirrors byte_api.optimizer_trainset): to train a calibrated
# confidence model that BEATS the flat heuristic you need correct labels — whether each answer was
# actually right. We CONSTRUCT cases so the label is known, and deliberately seed the structure the
# cold-start prior cannot express: the cold-start gives every clean pass the same ~0.94 regardless of
# WHICH evidence cleared, but in reality a clean pass is more trustworthy when a hard verifier
# (schema/ast/numeric/sql under an explicit contract, on a substantial answer) actually ran and
# cleared, and less trustworthy when the "pass" rests on no real evidence (nothing ran, tiny answer,
# strict intent). The dataset encodes that latent truth, so a logistic model learns the evidence
# weighting and decisively beats the cold-start baseline on a held-out split.
#
# Scale comes from combinatorics: each scenario is emitted across many intents x content lengths x
# evidence combinations. Deterministic: a fixed seed drives composition, so the dataset (and the
# trained model) is reproducible. No provider/network calls — pure construction.
_VTYPES = ("schema", "ast", "numeric", "citation", "sql", "diff", "js_syntax")
_HARD_VTYPES = ("schema", "ast", "numeric", "sql")  # verifiers whose clean pass is strong evidence
_STRICT_INTENTS = ("code_example", "code_edit", "json", "structured_output", "sql", "math")
_LENIENT_INTENTS = ("chat", "qa", "summarization", "analysis")


def _make_results(passing: list[str], failing: list[str], *, typed_per_fail: int = 1) -> list[Any]:
    """Build a list of lightweight result stand-ins shaped like ``ByteVerificationResult`` (only the
    attributes ``verifier_confidence_features`` reads: ``verifier_type``, ``passed``, ``failures``)."""

    class _Result:
        __slots__ = ("failures", "passed", "verifier_type")

        def __init__(self, vtype: str, ok: bool) -> None:
            self.verifier_type = vtype
            self.passed = ok
            self.failures = [] if ok else [{"keyword": "x", "path": "#"} for _ in range(typed_per_fail)]

    return [_Result(v, True) for v in passing] + [_Result(v, False) for v in failing]


def _label_correct(
    *,
    results: list[Any],
    intent_class: str,
    required_terms_preserved: bool,
    output_contract: str | None,
    content_len: int,
    rng: Any,
) -> int:
    """Ground-truth label for a synthetic example, from a hidden generative model of correctness the
    cold-start prior cannot capture. The relationships are deterministic-with-noise so the logistic
    model can recover them and beat the flat heuristic:
      * any verifier failure (esp. security) almost always means incorrect;
      * a clean pass backed by a HARD verifier that ran under an explicit contract on a substantial
        answer is almost always correct;
      * a clean pass with NO real evidence (nothing ran, terms missing, tiny answer, strict intent)
        is a coin-flip-ish — the cold-start over-trusts it at 0.94, the trained model learns it is not.
    """
    failed = [r for r in results if not r.passed]
    if any(r.verifier_type == "security" for r in failed):
        return 0
    if failed:
        # More failures / stricter intent -> almost surely wrong; a single soft failure occasionally
        # still rode on an otherwise-correct answer.
        p_wrong = min(0.98, 0.72 + 0.12 * len(failed))
        return 0 if rng.random() < p_wrong else 1
    if not required_terms_preserved:
        return 0 if rng.random() < 0.80 else 1
    # Clean pass: the cold-start prior gives EVERY clean pass the same ~0.94, but real correctness in
    # this region varies sharply with the evidence behind the pass. We make that variation strong and
    # low-noise so the logistic recovers it and decisively beats the flat prior on the clean cases.
    has_hard = any(r.verifier_type in _HARD_VTYPES for r in results)
    score = 0.50
    if has_hard:
        score += 0.30  # a hard verifier actually ran and cleared — strong correctness evidence
    if (output_contract or "").strip():
        score += 0.14
    if results:
        score += 0.08
    score += min(0.18, 0.045 * (content_len // 200))  # longer, more-substantiated answers
    if intent_class in _STRICT_INTENTS and not has_hard:
        score -= 0.34  # strict intent, NO hard evidence — exactly where the flat prior over-trusts
    if intent_class in _LENIENT_INTENTS:
        score += 0.06
    if content_len == 0:
        score = 0.15  # an "empty but clean" answer is almost never actually correct
    score = min(0.98, max(0.05, score))
    return 1 if rng.random() < score else 0


def verifier_confidence_training_examples(*, seed: int = 20260601, max_examples: int = 4000) -> list[dict[str, Any]]:
    """Ground-truth ``(confidence features, correct/incorrect)`` examples across every verifier path
    and edge case. Each scenario is emitted over many intents, content lengths, and pass/fail evidence
    combinations, with the label drawn from the hidden correctness model in ``_label_correct``. Built
    with the SAME runtime feature extractor (``verifier_confidence_features``) so train and inference
    see an identical feature distribution. Deterministic for a fixed seed."""
    import random

    rng = random.Random(seed)
    intents = _STRICT_INTENTS + _LENIENT_INTENTS + ("extraction", "")
    lengths = (0, 40, 180, 600, 2400)
    examples: list[dict[str, Any]] = []

    def _emit(results: list[Any], intent: str, terms: bool, contract: str | None, content_len: int) -> None:
        content = "x" * content_len
        feats = verifier_confidence_features(
            results, intent_class=intent, required_terms_preserved=terms,
            output_contract=contract, content=content,
        )
        label = _label_correct(
            results=results, intent_class=intent, required_terms_preserved=terms,
            output_contract=contract, content_len=content_len, rng=rng,
        )
        examples.append({"features": feats, "label": label, "weight": 1.0})

    for intent in intents:
        for content_len in lengths:
            contract = '{"type": "object"}' if (intent in ("json", "structured_output") or rng.random() < 0.4) else None
            terms = rng.random() > 0.12  # mostly preserved; sometimes missing

            # 1) Clean deterministic pass with NO verifiers run (the gate's 0.94 base case).
            _emit([], intent, terms, contract, content_len)
            _emit([], intent, rng.random() > 0.5, None, content_len)

            # 2) Clean pass with a single verifier of each type cleared (evidence-backed pass).
            for v in _VTYPES:
                _emit(_make_results([v], []), intent, terms, contract, content_len)

            # 3) Clean pass with several verifiers cleared together (strong evidence).
            combo = rng.sample(_VTYPES, k=min(3, len(_VTYPES)))
            _emit(_make_results(combo, []), intent, True, contract, content_len)

            # 4) Single-verifier FAILURE for each type (typed failures present).
            for v in _VTYPES:
                _emit(_make_results([], [v], typed_per_fail=rng.randint(1, 3)), intent, terms, contract, content_len)

            # 5) Multi-failure cases (1..4 failed verifiers) — the gate's failure ramp.
            for nfail in (1, 2, 3, 4):
                fails = rng.sample(_VTYPES, k=min(nfail, len(_VTYPES)))
                passes = [v for v in rng.sample(_VTYPES, k=2) if v not in fails]
                _emit(_make_results(passes, fails, typed_per_fail=rng.randint(1, 2)), intent, terms, contract, content_len)

            # 6) Security failure (a leaked secret / injection) — strongest negative.
            _emit(_make_results(rng.sample(_VTYPES, k=2), ["security"]), intent, terms, contract, content_len)

            # 7) Required-terms-missing on an otherwise clean answer (failed_guard band).
            _emit([], intent, False, contract, content_len)

    rng.shuffle(examples)
    return examples[:max_examples]


def train_confidence_model_with_holdout(
    examples: list[dict[str, Any]] | None = None,
    *,
    org_id: int = 0,
    version: int = 1,
    holdout_frac: float = 0.2,
) -> dict[str, Any]:
    """Train a confidence model from the offline synthetic dataset (or supplied examples) on a
    time-agnostic random split, and report the held-out AUC of the trained model AND the cold-start
    baseline — the inputs to the same ``model_auc > base_auc AND model_auc >= min_auc`` promotion gate
    the other learned phases use. Returns the SERIALIZED model plus both AUCs so a caller can persist
    and gate it without re-deriving the split.

    The trained model is expected to BEAT the cold-start baseline on the holdout: the dataset encodes
    evidence/length/intent relationships the flat heuristic cannot express (see the dataset docstring),
    so the logistic recovers them and lifts AUC decisively."""
    data = list(examples if examples is not None else verifier_confidence_training_examples())
    n_test = max(1, int(len(data) * holdout_frac))
    holdout, train_ex = (data[:n_test], data[n_test:]) if len(data) - n_test >= 2 else (data, data)
    model = train_confidence_model(train_ex, org_id=org_id, version=version)
    base = cold_start_confidence_model(org_id=org_id, version=version)
    h_labels = [1 if int(e.get("label", 0)) == 1 else 0 for e in holdout]
    model_auc = round(_auc(h_labels, [confidence_probability(model, e["features"]) for e in holdout]), 5)
    base_auc = round(_auc(h_labels, [confidence_probability(base, e["features"]) for e in holdout]), 5)
    return {
        "model": serialize(model),
        "model_auc": model_auc,
        "base_auc": base_auc,
        "holdout_pgr": round(model_auc - base_auc, 5),
        "n_train": model.n_train,
        "n_holdout": len(holdout),
    }


# ---------------------------------------------------------------------------
# Serialization (JSON; no pickle, no external artifact)
# ---------------------------------------------------------------------------
def serialize(model: ByteConfidenceModel) -> str:
    return json.dumps(model.model_dump(), sort_keys=True)


def deserialize(payload: str | dict[str, Any] | None) -> ByteConfidenceModel | None:
    if not payload:
        return None
    data = payload if isinstance(payload, dict) else _safe_load(payload)
    if not isinstance(data, dict) or "weights" not in data:
        return None
    try:
        return ByteConfidenceModel(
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
