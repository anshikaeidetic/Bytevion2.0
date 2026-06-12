from __future__ import annotations

from byte_reasoning.engine import _budget_for_difficulty, byte_reasoning_difficulty
from byte_reasoning.learned import (
    FEATURE_ORDER,
    ByteReasoningEffortModel,
    _auc,
    cold_start_effort_model,
    deserialize,
    effort_score,
    effort_to_level,
    heuristic_effort,
    reasoning_training_examples,
    serialize,
    train_effort_model,
    train_reasoning_model,
)


def _features(content: str, intent_class: str) -> dict[str, object]:
    _score, features = byte_reasoning_difficulty([{"role": "user", "content": content}], intent_class)
    return features


def _TRIVIAL() -> dict[str, object]:
    return _features("hi", "conversation")


def _LOOKUP() -> dict[str, object]:
    return _features("what is the capital of France?", "explanation")


def _MEDIUM() -> dict[str, object]:
    return _features("explain what a hash map is in a couple of sentences.", "explanation")


def _HARD() -> dict[str, object]:
    return _features(
        "prove by induction that the time complexity is O(n log n), then derive the space "
        "complexity. It must be exactly tight, but not loose.",
        "full_generation",
    )


# --- Never-worse: cold-start reproduces today's heuristic tier map exactly ---------------------


def test_cold_start_reproduces_heuristic_budget_map_for_all_difficulties() -> None:
    model = cold_start_effort_model(org_id=1)
    assert model.source == "cold_start"
    assert len(model.weights) == len(FEATURE_ORDER)
    # For every difficulty in [0,1], the cold-start multiplier must equal the engine's own
    # _budget_for_difficulty multiplier — i.e. cold-start == current compute_reasoning_budget.
    for i in range(0, 101):
        d = i / 100.0
        engine_multiplier, _convergence = _budget_for_difficulty(d)
        assert effort_score(model, {"score": d}) == engine_multiplier
        # heuristic_effort (our local replica) must also match the engine, guarding against drift.
        assert heuristic_effort(d) == engine_multiplier


def test_cold_start_predict_matches_effort_score() -> None:
    model = cold_start_effort_model(org_id=2)
    feats = _HARD()
    assert model.predict(feats) == effort_score(model, feats)
    # An empty / unknown feature dict still scores in range (difficulty defaults to 0.0 -> tier 0).
    assert effort_score(model, {}) == heuristic_effort(0.0)
    assert 0.0 <= effort_score(model, {"not_a_feature": 9.0}) <= 1.0


# --- Serialize round-trip -----------------------------------------------------------------------


def test_serialize_deserialize_roundtrip_preserves_model() -> None:
    blob, _metrics = train_reasoning_model(reasoning_training_examples(), org_id=21, version=3)
    assert isinstance(blob, str)
    restored = deserialize(blob)
    assert restored is not None
    assert restored.org_id == 21
    assert restored.version == 3
    assert restored.source == "trained"
    # Same inputs must score identically after a round-trip.
    feats = _HARD()
    again = deserialize(serialize(restored))
    assert again is not None
    assert again.predict(feats) == restored.predict(feats)
    # A dict payload (already-parsed JSON column) deserializes the same way.
    assert deserialize(restored.model_dump()) is not None


def test_cold_start_roundtrip_stays_cold_start_and_scores_identically() -> None:
    model = cold_start_effort_model(org_id=5)
    restored = deserialize(serialize(model))
    assert restored is not None
    assert restored.source == "cold_start"
    for feats in (_TRIVIAL(), _MEDIUM(), _HARD()):
        assert restored.predict(feats) == model.predict(feats)


def test_deserialize_rejects_empty_and_malformed() -> None:
    assert deserialize(None) is None
    assert deserialize("") is None
    assert deserialize("not json") is None
    assert deserialize("[1, 2, 3]") is None      # valid JSON, wrong shape
    assert deserialize({"org_id": 1}) is None     # missing "weights"


# --- Trained model beats cold-start on the holdout ----------------------------------------------


def test_trained_model_promotes_and_beats_heuristic_on_holdout() -> None:
    _blob, metrics = train_reasoning_model(reasoning_training_examples())
    assert metrics["source"] == "trained"
    # The learned policy must beat the heuristic tier map on the held-out split (lower error to the
    # known minimal effort) and clear the AUC floor — i.e. promote to active.
    assert metrics["model_mae"] < metrics["heuristic_mae"]
    assert metrics["holdout_pgr"] > 0.0
    assert metrics["model_auc"] >= 0.60
    assert metrics["status"] == "active"
    assert metrics["promoted"] is True


def test_train_falls_back_to_cold_start_when_too_small() -> None:
    one = [{"features": _HARD(), "label": 1.0, "weight": 1.0}]
    model = train_effort_model(one, org_id=3, version=2)
    assert model.source == "cold_start"
    assert model.n_train == 0


def test_train_falls_back_to_cold_start_when_single_class() -> None:
    # Two rows, but both high-effort => no contrast to learn from (binarized label single-class).
    rows = [
        {"features": _HARD(), "label": 1.0, "weight": 1.0},
        {"features": _MEDIUM(), "label": 0.9, "weight": 1.0},
    ]
    model = train_effort_model(rows, org_id=4, version=1)
    assert model.source == "cold_start"


# --- Lower effort for trivial, higher for hard --------------------------------------------------


def test_trained_model_predicts_lower_effort_for_trivial_than_hard() -> None:
    blob, _metrics = train_reasoning_model(reasoning_training_examples())
    model = deserialize(blob)
    assert model is not None
    trivial_effort = model.predict(_TRIVIAL())
    lookup_effort = model.predict(_LOOKUP())
    hard_effort = model.predict(_HARD())
    assert 0.0 <= trivial_effort <= 1.0
    assert 0.0 <= hard_effort <= 1.0
    # Trivial / lookup must want far less thinking budget than a hard proof.
    assert trivial_effort < hard_effort
    assert lookup_effort < hard_effort
    assert trivial_effort < 0.2
    assert hard_effort > 0.7
    # And the learned multiplier maps to the expected governor effort tiers (1 == minimal).
    assert effort_to_level(trivial_effort) < effort_to_level(hard_effort)
    assert effort_to_level(trivial_effort) == 1


def test_trained_model_cuts_budget_below_heuristic_on_overbudgeted_medium() -> None:
    # The token-cut claim: on a medium prompt the heuristic over-budgets (rounds up to the tier),
    # while the learned policy predicts a strictly smaller multiplier at the same difficulty.
    blob, _metrics = train_reasoning_model(reasoning_training_examples())
    model = deserialize(blob)
    assert model is not None
    feats = _MEDIUM()
    assert model.predict(feats) < heuristic_effort(float(feats["score"]))


# --- AUC helper parity with the template --------------------------------------------------------


def test_auc_single_class_and_separating() -> None:
    assert _auc([1, 1, 1], [0.2, 0.7, 0.9]) == 0.5
    assert _auc([0, 0, 0], [0.2, 0.7, 0.9]) == 0.5
    assert _auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0


def test_effort_model_shape_is_stable() -> None:
    model = cold_start_effort_model(org_id=9)
    assert isinstance(model, ByteReasoningEffortModel)
    assert len(model.weights) == len(FEATURE_ORDER) == len(model.feature_means) == len(model.feature_scales)


def test_degenerate_in_sample_holdout_never_promotes() -> None:
    # Two distinct-label rows force the (rows, rows) split: the "holdout" IS the training set,
    # so even a perfect in-sample fit must stay shadow.
    bank = reasoning_training_examples()
    low = min(bank, key=lambda ex: float(ex["label"]))
    high = max(bank, key=lambda ex: float(ex["label"]))
    _payload, metrics = train_reasoning_model([low, high])
    assert metrics["promoted"] is False
    assert metrics["status"] == "shadow"
