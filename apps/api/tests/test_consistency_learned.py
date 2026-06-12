"""Tests for the learned self-consistency fan-out gate (byte_consistency.learned).

Mirrors the byte_reasoning.learned / byte_router.learned test shape:
  * cold-start NEVER suppresses today's fire decision (P >= the gate threshold for
    every prompt) — the never-worse contract,
  * serialize/deserialize round-trips (JSON, no pickle),
  * the offline trainset is rich, ground-truth-labelled, and separable,
  * a trained model beats the cold-start baseline AUC on a held-out split and
    actually learns to down-rank the wasted-fanout easy tail.
"""

from __future__ import annotations

from byte_consistency.learned import (
    FEATURE_ORDER,
    ByteSelfConsistencyModel,
    cold_start_model,
    deserialize,
    fanout_training_examples,
    fanout_value,
    feature_row,
    serialize,
    train_fanout_model,
    train_fanout_model_with_holdout,
)


# --------------------------------------------------------------------------- #
# Cold-start never-worse contract.
# --------------------------------------------------------------------------- #
def test_cold_start_predicts_above_gate_for_every_prompt() -> None:
    model = cold_start_model(org_id=7)
    assert model.source == "cold_start"
    # Across wildly different difficulty feature dicts, cold-start always returns a
    # value at/above the 0.5 gate threshold -> it can never veto today's fan-out.
    for features in (
        {"score": 0.0, "intent_base": 0.1},
        {"score": 0.5, "intent_base": 0.4, "hard_term_count": 2},
        {"score": 0.99, "intent_base": 0.9, "multi_step": 1, "constraint_count": 3},
        {},
    ):
        assert model.predict(features) >= 0.5


def test_cold_start_constant_regardless_of_features() -> None:
    model = cold_start_model(org_id=1)
    a = model.predict({"score": 0.05})
    b = model.predict({"score": 0.95, "hard_term_count": 5})
    assert a == b  # short-circuits on source == cold_start


def test_cold_start_weights_zero_and_shape() -> None:
    model = cold_start_model(org_id=2)
    assert model.weights == [0.0] * len(FEATURE_ORDER)
    assert model.feature_scales == [1.0] * len(FEATURE_ORDER)
    assert model.n_train == 0


# --------------------------------------------------------------------------- #
# feature_row projection.
# --------------------------------------------------------------------------- #
def test_feature_row_orders_and_pads() -> None:
    row = feature_row({"score": 0.4, "intent_base": 0.2, "unknown_key": 99})
    assert len(row) == len(FEATURE_ORDER)
    assert row[FEATURE_ORDER.index("score")] == 0.4
    assert row[FEATURE_ORDER.index("intent_base")] == 0.2
    # A missing feature pads to 0.0.
    assert row[FEATURE_ORDER.index("multi_step")] == 0.0


def test_feature_row_handles_bad_values() -> None:
    row = feature_row({"score": None, "intent_base": "not a number"})
    assert row[FEATURE_ORDER.index("score")] == 0.0
    assert row[FEATURE_ORDER.index("intent_base")] == 0.0


# --------------------------------------------------------------------------- #
# Serialize / deserialize round-trip.
# --------------------------------------------------------------------------- #
def test_serialize_deserialize_round_trip_cold_start() -> None:
    model = cold_start_model(org_id=5, version=3)
    blob = serialize(model)
    back = deserialize(blob)
    assert back is not None
    assert back.org_id == 5
    assert back.version == 3
    assert back.source == "cold_start"
    assert back.weights == model.weights


def test_deserialize_from_dict() -> None:
    model = cold_start_model(org_id=9)
    back = deserialize(model.model_dump())
    assert isinstance(back, ByteSelfConsistencyModel)
    assert back.org_id == 9


def test_deserialize_rejects_garbage() -> None:
    assert deserialize(None) is None
    assert deserialize("") is None
    assert deserialize("not json") is None
    assert deserialize({"no_weights": True}) is None
    assert deserialize("{}") is None


def test_serialize_is_stable_json() -> None:
    model = cold_start_model(org_id=1)
    assert serialize(model) == serialize(model)  # sorted keys -> deterministic


# --------------------------------------------------------------------------- #
# Offline trainset quality.
# --------------------------------------------------------------------------- #
def test_offline_examples_are_rich_and_two_class() -> None:
    examples = fanout_training_examples()
    assert len(examples) >= 20
    labels = {int(ex["label"]) for ex in examples}
    assert labels == {0, 1}  # both classes present (separable)
    # Every example carries the engine feature dict with a rolled-up score.
    for ex in examples[:5]:
        assert "features" in ex
        assert "score" in ex["features"]


def test_offline_examples_deterministic() -> None:
    a = fanout_training_examples(seed=123)
    b = fanout_training_examples(seed=123)
    assert [ex["label"] for ex in a] == [ex["label"] for ex in b]


def test_offline_label_correlates_with_difficulty() -> None:
    # Sanity: the mean canonical difficulty of the label-1 (worth-it) prompts should
    # be meaningfully higher than the label-0 (wasted-fanout) prompts — that gap is
    # what a faithful fit exploits.
    examples = fanout_training_examples()
    pos = [ex["features"]["score"] for ex in examples if ex["label"] == 1]
    neg = [ex["features"]["score"] for ex in examples if ex["label"] == 0]
    assert sum(pos) / len(pos) > sum(neg) / len(neg)


# --------------------------------------------------------------------------- #
# Training: too-small / single-class falls back to cold-start.
# --------------------------------------------------------------------------- #
def test_train_falls_back_on_too_few_rows() -> None:
    model = train_fanout_model([{"features": {"score": 0.5}, "label": 1}], org_id=1)
    assert model.source == "cold_start"


def test_train_falls_back_on_single_class() -> None:
    examples = [
        {"features": {"score": 0.5}, "label": 1, "weight": 1.0},
        {"features": {"score": 0.6}, "label": 1, "weight": 1.0},
    ]
    model = train_fanout_model(examples, org_id=1)
    assert model.source == "cold_start"


# --------------------------------------------------------------------------- #
# Training: a real fit learns to separate the classes and beats the baseline.
# --------------------------------------------------------------------------- #
def test_trained_model_beats_baseline_on_holdout() -> None:
    result = train_fanout_model_with_holdout(org_id=1)
    assert result["source"] == "trained"
    # The cold-start baseline (always-fire constant) scores AUC 0.5 by construction;
    # a faithful fit on the separable offline set clears the floor and beats it.
    assert result["model_auc"] >= 0.60
    assert result["model_auc"] > result["base_auc"]
    assert result["promote"] is True
    assert result["status"] == "active"


def test_trained_model_down_ranks_easy_tail() -> None:
    # Train on the offline set, then check the learned gate predicts a LOWER fan-out
    # value for an easy high-stakes prompt than for a hard one — i.e. it has learned
    # to suppress the wasted fan-outs (the cost win), while cold-start could not.
    from byte_reasoning.engine import byte_reasoning_difficulty

    result = train_fanout_model_with_holdout(org_id=1)
    model = deserialize(result["serialized"])
    assert model is not None and model.source == "trained"

    _easy_score, easy_feats = byte_reasoning_difficulty(
        [{"role": "user", "content": "what is 2 + 2?"}], "math_problem"
    )
    _hard_score, hard_feats = byte_reasoning_difficulty(
        [{"role": "user", "content": "prove by induction that the algorithm is O(n log n), "
          "then derive the tight space complexity and handle every edge case."}],
        "math_problem",
    )
    easy_value = fanout_value(model, easy_feats)
    hard_value = fanout_value(model, hard_feats)
    assert hard_value > easy_value


def test_train_with_holdout_metrics_shape() -> None:
    result = train_fanout_model_with_holdout(org_id=3)
    for key in ("serialized", "model_auc", "base_auc", "holdout_pgr", "n_train", "status", "promote", "source"):
        assert key in result
    assert isinstance(result["serialized"], str)
    # Round-trips back into a model.
    assert deserialize(result["serialized"]) is not None


def test_degenerate_in_sample_holdout_never_promotes() -> None:
    # Two distinct-label rows force the (rows, rows) split: the "holdout" IS the training set,
    # so even a perfect in-sample fit must stay shadow.
    bank = fanout_training_examples()
    low = next(ex for ex in bank if int(ex["label"]) == 0)
    high = next(ex for ex in bank if int(ex["label"]) == 1)
    result = train_fanout_model_with_holdout([low, high], org_id=1)
    assert result["promote"] is False
    assert result["status"] == "shadow"
