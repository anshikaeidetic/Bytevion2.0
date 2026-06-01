from __future__ import annotations

from byte_api.optimizer_trainset import compressor_training_examples, reranker_training_examples


def _assert_well_formed_two_class(examples: list[dict]) -> None:
    assert examples
    for e in examples:
        assert isinstance(e["features"], dict) and e["features"]
        assert e["label"] in (0, 1)
        assert e["weight"] > 0
    assert {e["label"] for e in examples} == {0, 1}  # both classes present -> trainable


def test_compressor_examples_well_formed_two_class_and_above_floor() -> None:
    from byte_compressor.learned import FEATURE_ORDER

    ex = compressor_training_examples()
    _assert_well_formed_two_class(ex)
    assert len(ex) >= 50  # clears the aggressive min_train floor with margin
    assert set(ex[0]["features"]) == set(FEATURE_ORDER)  # exact runtime feature space


def test_reranker_examples_well_formed_two_class_and_above_floor() -> None:
    from byte_rag.learned import FEATURE_ORDER

    ex = reranker_training_examples()
    _assert_well_formed_two_class(ex)
    assert len(ex) >= 50
    assert set(ex[0]["features"]) == set(FEATURE_ORDER)


def test_examples_are_deterministic_for_a_fixed_seed() -> None:
    assert compressor_training_examples(seed=7) == compressor_training_examples(seed=7)
    assert reranker_training_examples(seed=7) == reranker_training_examples(seed=7)


def test_max_examples_caps_dataset_size() -> None:
    assert len(compressor_training_examples(max_examples=40)) == 40
    assert len(reranker_training_examples(max_examples=30)) == 30


def test_trained_model_beats_the_cold_start_heuristic_on_holdout() -> None:
    # The whole point: ground-truth synthetic labels yield a model that BEATS the heuristic, so the
    # promotion gate (model_auc > base_auc) fires. Guards against the dataset degenerating into the
    # heuristic itself (which would never promote).
    from byte_compressor.learned import _auc, cold_start_model, drop_probability, train_drop_model

    ex = compressor_training_examples()
    n_test = max(1, len(ex) // 5)
    hold, train = ex[:n_test], ex[n_test:]
    model = train_drop_model(train, org_id=1, version=1)
    labels = [e["label"] for e in hold]
    model_auc = _auc(labels, [drop_probability(model, e["features"]) for e in hold])
    base_auc = _auc(labels, [drop_probability(cold_start_model(org_id=1), e["features"]) for e in hold])
    assert model.source == "trained"
    assert model_auc > base_auc and model_auc >= 0.55
