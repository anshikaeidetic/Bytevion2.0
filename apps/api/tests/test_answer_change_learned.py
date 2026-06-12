"""Unit tests for the Byte Answer-Change learned reuse-validity model (detector rank 3).

Dependency-free: exercises ``byte_answer_change.learned`` directly. The learned module is pure
stdlib + math, and the offline trainset is featurized by the REAL
``byte_answer_change.equivalence.equivalence_signals`` (degrade-to-lexical: cosine is ``None`` with no
local embedder), so these tests stay fast and isolated from the DB / byte_api / numpy / onnxruntime.

The dominant risk for this detector is FALSE REUSE, so the suite is precision-first: it asserts the
cold-start reproduces the heuristic DIRECTION + vetoes the hard-negative classes to ~0, that a JSON
round-trip preserves scores exactly, and that a trained model beats the cold-start while keeping the
held-out false-reuse rate within the delta bound.
"""

from __future__ import annotations

import math

from byte_answer_change.equivalence import equivalence_signals
from byte_answer_change.learned import (
    DEFAULT_FALSE_REUSE_DELTA,
    DEFAULT_REUSE_THRESHOLD,
    FEATURE_ORDER,
    ReuseValidityModel,
    _auc,
    cold_start_reuse_model,
    deserialize,
    false_reuse_rate,
    reuse_probability,
    reuse_validity_training_examples,
    serialize,
    train_reuse_model,
    train_reuse_model_with_holdout,
)

# --- shared signal fixtures (built from the REAL equivalence extractor) ---------------------------


def _equivalent_signals() -> dict[str, object]:
    """A near-identical cached prompt (a trailing-word paraphrase): high lexical overlap, NO critical
    flip — the offline-visible shape of a VALID reuse."""
    return equivalence_signals(
        "explain how the deploy pipeline rolls back a release",
        "explain how the deploy pipeline rolls back a release safely",
        intent_class="explanation",
    )


def _polarity_flip_signals() -> dict[str, object]:
    """benefits -> risks: high surface overlap but an inverted ask (polarity_flip == True)."""
    return equivalence_signals(
        "what are the risks of caching the prompt prefix",
        "what are the benefits of caching the prompt prefix",
    )


def _number_flip_signals() -> dict[str, object]:
    """5 nodes -> 9 nodes: a changed quantity (number_delta > 0)."""
    return equivalence_signals("scale the cluster to 9 nodes", "scale the cluster to 5 nodes")


def _entity_swap_signals() -> dict[str, object]:
    """A swapped quoted entity (entity_delta > 0)."""
    return equivalence_signals('summarize the "Globex Q1 report"', 'summarize the "Acme Q1 report"')


def _negation_flip_signals() -> dict[str, object]:
    """A negation cue present on one side only (polarity_flip == True)."""
    return equivalence_signals(
        "list frameworks that do not support async io",
        "list frameworks that support async io",
    )


# --- FEATURE_ORDER is exactly the equivalence_signals key set -------------------------------------


def test_feature_order_matches_equivalence_signals_keys() -> None:
    # The serialized weight-vector contract: FEATURE_ORDER must equal the keys equivalence_signals
    # emits (order is the append-only convention; a future signal is appended, never inserted).
    assert FEATURE_ORDER == (
        "cosine",
        "lexical_jaccard",
        "determinant_delta",
        "polarity_flip",
        "entity_delta",
        "number_delta",
        "token_delta",
        "attribute_flip",
    )
    assert len(FEATURE_ORDER) == len(set(FEATURE_ORDER))  # no duplicate names
    # Every FEATURE_ORDER key is a real key produced by equivalence_signals (no drift).
    produced = set(equivalence_signals("a b c", "a b c").keys())
    assert set(FEATURE_ORDER) == produced


# --- cold-start reproduces the heuristic DIRECTION + vetoes hard negatives ------------------------


def test_cold_start_is_priors_only_and_bounded() -> None:
    model = cold_start_reuse_model(org_id=42)
    assert model.source == "cold_start"
    assert model.version == 0
    assert model.n_train == 0
    assert model.auc == 0.5
    assert len(model.weights) == len(FEATURE_ORDER)
    for signals in (_equivalent_signals(), _polarity_flip_signals(), {}):
        p = model.predict(signals)
        assert p is not None
        assert 0.0 <= p <= 1.0


def test_cold_start_reuses_an_equivalent_prompt() -> None:
    # Heuristic direction: high overlap + NO critical flip => high p (reuse), matching the threshold.
    model = cold_start_reuse_model(org_id=1)
    sig = _equivalent_signals()
    assert sig["polarity_flip"] is False
    assert sig["entity_delta"] == 0
    assert sig["number_delta"] == 0
    assert model.predict(sig) > 0.8


def test_cold_start_cosine_lifts_reuse_probability() -> None:
    # The cosine prior leans toward reuse: with a real embedder present (cosine high) a same-intent
    # pair scores higher than the cosine-less (None -> 0.0) degrade path on the same lexical overlap.
    model = cold_start_reuse_model(org_id=1)
    base = dict(_equivalent_signals())
    base["cosine"] = None
    with_cos = dict(base)
    with_cos["cosine"] = 0.95
    assert model.predict(with_cos) > model.predict(base)


def test_cold_start_vetoes_every_critical_flip_to_near_zero() -> None:
    # The hard-negative class the cosine/Jaccard floor masks: a polarity / entity / number flip must
    # score ~0 (the engine's hard-veto direction, baked into the cold-start weights). Even a forced
    # HIGH cosine must not rescue a critical flip — precision-first.
    model = cold_start_reuse_model(org_id=1)
    for signals in (
        _polarity_flip_signals(),
        _negation_flip_signals(),
        _number_flip_signals(),
        _entity_swap_signals(),
    ):
        assert model.predict(signals) < 0.05
        forced = dict(signals)
        forced["cosine"] = 0.99  # a high-cosine near-duplicate whose critical token still flipped
        assert model.predict(forced) < 0.05


def test_cold_start_critical_flip_scores_below_equivalent() -> None:
    model = cold_start_reuse_model(org_id=1)
    p_ok = model.predict(_equivalent_signals())
    for signals in (_polarity_flip_signals(), _number_flip_signals(), _entity_swap_signals()):
        assert model.predict(signals) < p_ok


# --- predict() input flexibility + bounded scoring ------------------------------------------------


def test_predict_coerces_raw_signals_none_and_bool() -> None:
    # predict() accepts the raw equivalence_signals dict directly: cosine None -> 0.0, polarity_flip
    # bool -> 1.0/0.0, missing keys pad to 0.0 — all without raising.
    model = cold_start_reuse_model(org_id=1)
    raw = {"cosine": None, "lexical_jaccard": 0.9, "polarity_flip": False}
    assert 0.0 <= model.predict(raw) <= 1.0
    assert 0.0 <= model.predict({}) <= 1.0
    # The module-level alias scores identically to the method form.
    assert math.isclose(reuse_probability(model, raw), model.predict(raw), rel_tol=0.0, abs_tol=1e-12)


def test_predict_tolerates_shorter_weight_vector() -> None:
    # An older serialized model whose weight/mean/scale vectors predate appended features: the loop is
    # bounded by min(_N, len(weights)) so it must not index past the end.
    short = ReuseValidityModel(
        org_id=1, kind="byte_answer_change", version=1,
        weights=[0.5, 0.5], bias=0.0, feature_means=[0.0, 0.0], feature_scales=[1.0, 1.0],
        n_train=10, auc=0.7, source="trained",
    )
    assert 0.0 <= short.predict(_equivalent_signals()) <= 1.0


# --- the offline ground-truth trainset ------------------------------------------------------------


def test_training_examples_are_clean_and_deterministic() -> None:
    examples = reuse_validity_training_examples()
    assert len(examples) >= 30
    positives = [e for e in examples if e["label"] == 1]
    negatives = [e for e in examples if e["label"] == 0]
    assert positives and negatives

    # Positives are lexically-overlapping paraphrases with NO critical flip (offline-visible reuse).
    for e in positives:
        f = e["features"]
        assert f["polarity_flip"] is False
        assert f["entity_delta"] == 0
        assert f["number_delta"] == 0

    # Every hard negative surfaces a detectable change signal (else no model could separate it
    # offline, and seeding an invisible negative would corrupt the precision gate).
    for e in negatives:
        f = e["features"]
        surfaced = (
            bool(f["polarity_flip"])
            or int(f["entity_delta"]) > 0
            or int(f["number_delta"]) > 0
            or int(f["determinant_delta"]) > 0
        )
        assert surfaced, f"hard negative has no offline signal: {f}"

    # Deterministic: same seed -> same dataset (label order + feature values).
    again = reuse_validity_training_examples()
    assert [e["label"] for e in examples] == [e["label"] for e in again]
    assert [e["features"] for e in examples] == [e["features"] for e in again]


# --- trained model: separates positives from hard negatives, beats cold-start, bounds false-reuse -


def test_trained_model_scores_positives_high_and_hard_negatives_low() -> None:
    examples = reuse_validity_training_examples()
    model = train_reuse_model(examples, org_id=7, version=1)
    assert model.source == "trained"
    assert len(model.weights) == len(FEATURE_ORDER)

    positives = [e for e in examples if e["label"] == 1]
    negatives = [e for e in examples if e["label"] == 0]
    # Paraphrase positives reuse with high confidence; hard negatives are pushed well below.
    assert min(model.predict(e["features"]) for e in positives) > 0.6
    assert max(model.predict(e["features"]) for e in negatives) < 0.5
    # A concrete polarity / number / entity flip scores low under the trained model too.
    for signals in (_polarity_flip_signals(), _number_flip_signals(), _entity_swap_signals()):
        assert model.predict(signals) < 0.5


def test_trained_model_beats_cold_start_auc_and_bounds_false_reuse() -> None:
    # The promotion gate: held-out AUC does not regress, the trained false-reuse rate is within delta,
    # and the model strictly beats the cold-start (here, on the dominant false-reuse axis). This is
    # the never-worse + precision-first promotion the plan requires.
    examples = reuse_validity_training_examples()
    result = train_reuse_model_with_holdout(examples, org_id=3, version=1)

    assert result["model_auc"] >= result["base_auc"]            # ranking never regresses
    assert result["false_reuse"] <= DEFAULT_FALSE_REUSE_DELTA    # precision-first bound holds
    assert result["false_reuse"] <= result["base_false_reuse"]  # no worse than cold-start on the risk
    assert result["promote"] is True
    assert isinstance(result["serialized"], str) and result["serialized"]


def test_promotion_blocked_when_false_reuse_exceeds_delta() -> None:
    # With delta forced to a negative bound, NO model can clear the false-reuse cap -> never promoted,
    # even though the AUC is strong. The precision-first cap is a hard gate, not advisory.
    examples = reuse_validity_training_examples()
    blocked = train_reuse_model_with_holdout(
        examples, org_id=3, version=1, false_reuse_delta=-1.0
    )
    assert blocked["promote"] is False


def test_false_reuse_rate_counts_only_wrongly_reused_negatives() -> None:
    # label 0 == reuse would be WRONG. false_reuse = share of negatives scored >= threshold.
    labels = [0, 0, 1, 1]
    scores = [0.9, 0.1, 0.8, 0.95]  # one of two negatives is over the threshold
    assert false_reuse_rate(labels, scores, threshold=DEFAULT_REUSE_THRESHOLD) == 0.5
    # No negatives -> nothing to get wrong -> 0.0.
    assert false_reuse_rate([1, 1], [0.9, 0.9], threshold=0.5) == 0.0


def test_train_falls_back_to_cold_start_on_too_little_or_single_class_data() -> None:
    sig = _equivalent_signals()
    one = train_reuse_model([{"features": sig, "label": 1, "weight": 1.0}], org_id=3, version=2)
    assert one.source == "cold_start"
    assert one.org_id == 3 and one.version == 2

    single_class = train_reuse_model(
        [{"features": sig, "label": 1, "weight": 1.0} for _ in range(8)], org_id=3, version=2
    )
    assert single_class.source == "cold_start"
    assert train_reuse_model([], org_id=3, version=2).source == "cold_start"


# --- serialize / deserialize round-trip -----------------------------------------------------------


def test_serialize_deserialize_roundtrip_preserves_scores() -> None:
    model = train_reuse_model(reuse_validity_training_examples(), org_id=99, version=5)
    payload = serialize(model)
    assert isinstance(payload, str)

    restored = deserialize(payload)
    assert restored is not None
    assert restored.org_id == 99
    assert restored.version == 5
    assert restored.kind == "byte_answer_change"
    assert restored.source == "trained"
    assert restored.n_train == model.n_train
    assert restored.weights == model.weights
    assert restored.feature_means == model.feature_means
    assert restored.feature_scales == model.feature_scales

    for signals in (_equivalent_signals(), _polarity_flip_signals(), _number_flip_signals(), {}):
        assert math.isclose(
            model.predict(signals), restored.predict(signals), rel_tol=0.0, abs_tol=1e-12
        )

    # A dict payload (already-parsed JSON) is accepted as well.
    from_dict = deserialize(model.model_dump())
    assert from_dict is not None
    assert from_dict.weights == model.weights


def test_cold_start_serialize_roundtrip() -> None:
    model = cold_start_reuse_model(org_id=11)
    restored = deserialize(serialize(model))
    assert restored is not None
    assert restored.source == "cold_start"
    assert restored.weights == model.weights
    assert math.isclose(
        model.predict(_equivalent_signals()),
        restored.predict(_equivalent_signals()),
        rel_tol=0.0, abs_tol=1e-12,
    )


def test_deserialize_rejects_garbage_and_empty() -> None:
    assert deserialize(None) is None
    assert deserialize("") is None
    assert deserialize("not json at all") is None
    assert deserialize("[1, 2, 3]") is None              # valid JSON, but a list, not a model dict
    assert deserialize('{"org_id": 1}') is None           # no "weights" key -> not a model
    assert deserialize({"weights": ["not-a-float"]}) is None  # coercion fails -> None, not a crash


# --- AUC edge cases (mirror the template's contract) ----------------------------------------------


def test_auc_edge_cases() -> None:
    assert _auc([1, 1, 1], [0.9, 0.8, 0.7]) == 0.5     # single class -> undefined ranking
    assert _auc([0, 0], [0.1, 0.2]) == 0.5
    assert _auc([], []) == 0.5
    assert _auc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0   # perfect separation
    assert _auc([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]) == 0.0   # inverted
    assert _auc([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]) == 0.5   # all-tied -> half-wins


def test_degenerate_in_sample_holdout_never_promotes() -> None:
    # Two distinct-label rows force the (examples, examples) split: the "holdout" IS the training
    # set, so even a perfect in-sample fit must not promote.
    bank = reuse_validity_training_examples()
    low = next(ex for ex in bank if int(ex["label"]) == 0)
    high = next(ex for ex in bank if int(ex["label"]) == 1)
    result = train_reuse_model_with_holdout([low, high], org_id=1, version=1)
    assert result["promote"] is False
