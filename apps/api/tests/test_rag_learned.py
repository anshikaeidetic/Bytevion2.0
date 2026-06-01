"""Unit tests for the Byte reranker learned phase (R3).

Dependency-free: exercises ``byte_rag.learned`` directly with synthetic (query, chunk) feature
dicts — no DB, no byte_api, no numpy. The learned module is pure stdlib + math, so these tests
stay fast and isolated from the rest of the API surface.
"""

from __future__ import annotations

import math

from byte_rag.learned import (
    FEATURE_ORDER,
    ByteRerankerModel,
    _auc,
    cold_start_model,
    deserialize,
    relevance_probability,
    serialize,
    train_relevance_model,
)


def _relevant_chunk() -> dict[str, float]:
    """A chunk the query lexically + semantically lands on hard."""
    return {
        "bm25_rank_norm": 1.0,
        "bm25_score": 8.4,
        "semantic_overlap": 7.0,
        "jaccard": 0.62,
        "dense_cosine": 0.81,
        "chunk_len_norm": 0.45,
        "source_match": 1.0,
        "salience_density": 0.7,
        "query_len_norm": 0.3,
        "position_norm": 0.9,
    }


def _irrelevant_chunk() -> dict[str, float]:
    """A retrieved-but-off-topic chunk: almost no overlap with the query."""
    return {
        "bm25_rank_norm": 0.1,
        "bm25_score": 0.4,
        "semantic_overlap": 0.0,
        "jaccard": 0.02,
        "dense_cosine": 0.11,
        "chunk_len_norm": 0.5,
        "source_match": 0.0,
        "salience_density": 0.03,
        "query_len_norm": 0.3,
        "position_norm": 0.2,
    }


def _jitter(base: dict[str, float], i: int, sign: float) -> dict[str, float]:
    """Small deterministic per-row jitter so training sees variance, not identical rows."""
    step = sign * (i % 3) * 0.01
    return {k: max(0.0, v + step) for k, v in base.items()}


def _separable_examples() -> list[dict[str, object]]:
    """High-overlap chunks are cited evidence (label 1), off-topic chunks are not (label 0)."""
    examples: list[dict[str, object]] = []
    for i in range(12):
        examples.append({"features": _jitter(_relevant_chunk(), i, 1.0), "label": 1, "weight": 1.0})
        examples.append({"features": _jitter(_irrelevant_chunk(), i, -1.0), "label": 0, "weight": 1.0})
    return examples


def test_feature_order_is_the_documented_append_only_set() -> None:
    # Guards the serialized weight-vector contract: the order must not drift. If a future phase
    # appends a feature, update this expectation by APPENDING — never reorder or insert.
    assert FEATURE_ORDER == (
        "bm25_rank_norm",
        "bm25_score",
        "semantic_overlap",
        "jaccard",
        "dense_cosine",
        "chunk_len_norm",
        "source_match",
        "salience_density",
        "query_len_norm",
        "position_norm",
    )
    assert len(FEATURE_ORDER) == len(set(FEATURE_ORDER))  # no duplicate names


def test_trained_model_ranks_high_overlap_chunk_above_low_overlap() -> None:
    model = train_relevance_model(_separable_examples(), org_id=7, version=1)
    assert model.source == "trained"
    assert model.n_train == 24
    assert len(model.weights) == len(FEATURE_ORDER)
    assert model.auc >= 0.99  # the data is linearly separable, so ranking is essentially perfect

    p_rel = relevance_probability(model, _relevant_chunk())
    p_irrel = relevance_probability(model, _irrelevant_chunk())
    assert 0.0 <= p_irrel <= 1.0
    assert 0.0 <= p_rel <= 1.0
    assert p_rel > p_irrel
    # On clearly separable data the gap should be decisive, not marginal.
    assert p_rel - p_irrel > 0.5


def test_relevance_probability_pads_missing_features_and_stays_bounded() -> None:
    model = train_relevance_model(_separable_examples(), org_id=7, version=1)
    # Only a couple of features present; the rest must pad to 0.0 without raising.
    sparse = {"bm25_score": 5.0, "jaccard": 0.5}
    p = relevance_probability(model, sparse)
    assert 0.0 <= p <= 1.0
    # An empty feature dict is still a valid, bounded score.
    assert 0.0 <= relevance_probability(model, {}) <= 1.0


def test_relevance_probability_tolerates_shorter_weight_vector() -> None:
    # Simulate an older serialized model whose weight/mean/scale vectors predate appended features:
    # the inference loop is bounded by min(_N, len(weights)) so it must not index past the end.
    short = ByteRerankerModel(
        org_id=1, version=1,
        weights=[0.5, 0.5],
        bias=0.0,
        feature_means=[0.0, 0.0],
        feature_scales=[1.0, 1.0],
        n_train=10, auc=0.7, source="trained",
    )
    p = relevance_probability(short, _relevant_chunk())
    assert 0.0 <= p <= 1.0


def test_cold_start_scores_in_unit_interval_and_never_none() -> None:
    model = cold_start_model(org_id=42)
    assert model is not None
    assert model.source == "cold_start"
    assert model.version == 0
    assert model.n_train == 0
    assert len(model.weights) == len(FEATURE_ORDER)

    for features in (_relevant_chunk(), _irrelevant_chunk(), {}):
        p = relevance_probability(model, features)
        assert p is not None
        assert 0.0 <= p <= 1.0

    # Priors must lean the right way: a high-overlap chunk outranks an off-topic one even cold.
    assert relevance_probability(model, _relevant_chunk()) > relevance_probability(model, _irrelevant_chunk())


def test_train_falls_back_to_cold_start_on_too_little_or_single_class_data() -> None:
    # Fewer than two rows -> cold start.
    one_row = train_relevance_model(
        [{"features": _relevant_chunk(), "label": 1, "weight": 1.0}],
        org_id=3, version=2,
    )
    assert one_row.source == "cold_start"
    assert one_row.org_id == 3
    assert one_row.version == 2

    # Plenty of rows but a single class (all relevant) -> no gradient signal -> cold start.
    single_class = train_relevance_model(
        [{"features": _relevant_chunk(), "label": 1, "weight": 1.0} for _ in range(10)],
        org_id=3, version=2,
    )
    assert single_class.source == "cold_start"

    # Empty examples -> cold start, not a crash.
    assert train_relevance_model([], org_id=3, version=2).source == "cold_start"


def test_serialize_deserialize_roundtrip_preserves_scores() -> None:
    model = train_relevance_model(_separable_examples(), org_id=99, version=5)
    payload = serialize(model)
    assert isinstance(payload, str)

    restored = deserialize(payload)
    assert restored is not None
    assert restored.org_id == 99
    assert restored.version == 5
    assert restored.source == "trained"
    assert restored.n_train == model.n_train
    assert restored.weights == model.weights
    assert restored.feature_means == model.feature_means
    assert restored.feature_scales == model.feature_scales

    # Scores must be identical after a JSON round-trip.
    for features in (_relevant_chunk(), _irrelevant_chunk(), {"bm25_score": 3.0}):
        assert math.isclose(
            relevance_probability(model, features),
            relevance_probability(restored, features),
            rel_tol=0.0, abs_tol=1e-12,
        )

    # A dict payload (already-parsed JSON) is accepted as well.
    from_dict = deserialize(model.model_dump())
    assert from_dict is not None
    assert from_dict.weights == model.weights


def test_deserialize_rejects_garbage_and_empty() -> None:
    assert deserialize(None) is None
    assert deserialize("") is None
    assert deserialize("not json at all") is None
    assert deserialize("[1, 2, 3]") is None          # valid JSON, but a list, not a model dict
    assert deserialize('{"org_id": 1}') is None       # no "weights" key -> not a model
    assert deserialize({"weights": ["not-a-float"]}) is None  # coercion fails -> None, not a crash


def test_auc_edge_cases() -> None:
    # Single class (no negatives, or no positives) -> undefined ranking -> 0.5.
    assert _auc([1, 1, 1], [0.9, 0.8, 0.7]) == 0.5
    assert _auc([0, 0], [0.1, 0.2]) == 0.5
    assert _auc([], []) == 0.5

    # Perfect separation: every positive scores above every negative -> 1.0.
    assert _auc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0
    # Perfectly inverted ranking -> 0.0.
    assert _auc([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]) == 0.0
    # All-tied scores -> 0.5 (every pair contributes a half-win).
    assert _auc([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]) == 0.5
    # One clean swap among four pairs: 3 wins + 0 -> 0.75.
    assert math.isclose(_auc([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]), 0.75, rel_tol=0.0, abs_tol=1e-12)
