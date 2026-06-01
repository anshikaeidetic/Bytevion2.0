from __future__ import annotations

from byte_compressor.learned import (
    FEATURE_ORDER,
    ByteCompressionModel,
    _auc,
    cold_start_model,
    deserialize,
    drop_probability,
    serialize,
    train_drop_model,
)

# A clearly-droppable span: long, generic filler, off-topic, mid-document, no facts.
_DROPPABLE = {
    "char_len_norm": 0.9,
    "token_count_norm": 0.9,
    "idf_mass": 0.1,
    "query_overlap": 0.0,
    "position_index": 0.5,
    "is_lead": 0.0,
    "is_tail": 0.0,
    "has_number": 0.0,
    "has_identifier": 0.0,
    "has_url": 0.0,
    "sentence_share": 0.2,
    "uppercase_ratio": 0.02,
}
# A clearly-keep span: short, on-topic, the lead sentence, carries a number/identifier/URL.
_KEEP = {
    "char_len_norm": 0.15,
    "token_count_norm": 0.15,
    "idf_mass": 0.9,
    "query_overlap": 1.0,
    "position_index": 0.0,
    "is_lead": 1.0,
    "is_tail": 0.0,
    "has_number": 1.0,
    "has_identifier": 1.0,
    "has_url": 1.0,
    "sentence_share": 0.05,
    "uppercase_ratio": 0.2,
}


def _separable_examples() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for _ in range(12):
        rows.append({"features": dict(_DROPPABLE), "label": 1, "weight": 1.0})
        rows.append({"features": dict(_KEEP), "label": 0, "weight": 1.0})
    return rows


def test_trained_model_ranks_droppable_above_keep() -> None:
    model = train_drop_model(_separable_examples(), org_id=7, version=1)
    assert model.source == "trained"
    assert model.n_train == 24
    assert len(model.weights) == len(FEATURE_ORDER)
    drop_p = drop_probability(model, _DROPPABLE)
    keep_p = drop_probability(model, _KEEP)
    # The droppable span must carry a higher P(safe to drop) than the keep span.
    assert drop_p > keep_p
    assert drop_p > 0.5 > keep_p
    assert 0.0 <= keep_p <= drop_p <= 1.0


def test_train_falls_back_to_cold_start_when_too_small() -> None:
    one = [{"features": dict(_DROPPABLE), "label": 1, "weight": 1.0}]
    model = train_drop_model(one, org_id=3, version=2)
    assert model.source == "cold_start"
    assert model.n_train == 0


def test_train_falls_back_to_cold_start_when_single_class() -> None:
    # Two rows, but both label 1 => no contrast to learn from.
    rows = [
        {"features": dict(_DROPPABLE), "label": 1, "weight": 1.0},
        {"features": dict(_KEEP), "label": 1, "weight": 1.0},
    ]
    model = train_drop_model(rows, org_id=4, version=1)
    assert model.source == "cold_start"


def test_cold_start_model_never_none_and_scores_in_range() -> None:
    model = cold_start_model(org_id=11)
    assert isinstance(model, ByteCompressionModel)
    assert model.source == "cold_start"
    assert len(model.weights) == len(FEATURE_ORDER)
    # The heuristic priors must still order a droppable span above a keep span...
    drop_p = drop_probability(model, _DROPPABLE)
    keep_p = drop_probability(model, _KEEP)
    assert 0.0 <= drop_p <= 1.0
    assert 0.0 <= keep_p <= 1.0
    assert drop_p > keep_p
    # ...and an empty / unknown feature dict is handled (missing keys pad to 0.0).
    assert 0.0 <= drop_probability(model, {}) <= 1.0
    assert 0.0 <= drop_probability(model, {"not_a_feature": 5.0}) <= 1.0


def test_serialize_deserialize_roundtrip_preserves_weights() -> None:
    model = train_drop_model(_separable_examples(), org_id=21, version=3)
    blob = serialize(model)
    assert isinstance(blob, str)
    restored = deserialize(blob)
    assert restored is not None
    assert restored.org_id == model.org_id
    assert restored.version == model.version
    assert restored.source == model.source
    assert restored.n_train == model.n_train
    assert restored.weights == model.weights
    assert restored.bias == model.bias
    assert restored.feature_means == model.feature_means
    assert restored.feature_scales == model.feature_scales
    # Same inputs must score identically after a roundtrip.
    assert drop_probability(restored, _DROPPABLE) == drop_probability(model, _DROPPABLE)
    # A dict payload (already-parsed JSON column) deserializes the same way.
    assert deserialize(model.model_dump()) is not None


def test_deserialize_rejects_empty_and_malformed() -> None:
    assert deserialize(None) is None
    assert deserialize("") is None
    assert deserialize("not json") is None
    assert deserialize("[1, 2, 3]") is None          # valid JSON, wrong shape
    assert deserialize({"org_id": 1}) is None         # missing "weights"


def test_auc_single_class_returns_half() -> None:
    assert _auc([1, 1, 1], [0.2, 0.7, 0.9]) == 0.5
    assert _auc([0, 0, 0], [0.2, 0.7, 0.9]) == 0.5
    # A perfectly separating ranking scores 1.0.
    assert _auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
