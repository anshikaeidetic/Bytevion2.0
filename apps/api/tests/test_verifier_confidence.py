"""Tests for the Byte verifier CONFIDENCE model (byte_verifier.confidence).

Mirrors the learned-router/compressor model tests: the cold-start prior must reproduce today's
hardcoded gate confidence bands (never-worse), serialization must round-trip exactly, the offline
synthetic dataset must train a model that decisively beats the cold-start baseline on a held-out
split, and the feature vector must be stable and ordered.
"""

from __future__ import annotations

from byte_verifier.confidence import (
    FEATURE_ORDER,
    ByteConfidenceModel,
    cold_start_confidence_model,
    cold_start_model,
    confidence_probability,
    deserialize,
    serialize,
    train_confidence_model,
    train_confidence_model_with_holdout,
    verifier_confidence_features,
    verifier_confidence_training_examples,
)
from byte_verifier.engine import ByteVerificationResult


def _result(vtype: str, passed: bool, *, typed: int = 0) -> ByteVerificationResult:
    failures = [{"keyword": "x", "path": "#"} for _ in range(typed)]
    return ByteVerificationResult(
        verifier_type=vtype, claim_id="c", passed=passed, score=1.0 if passed else 0.0, failures=failures
    )


def _feats(results, *, intent="qa", terms=True, contract=None, content="x" * 200):
    return verifier_confidence_features(
        results, intent_class=intent, required_terms_preserved=terms,
        output_contract=contract, content=content,
    )


# ---------------------------------------------------------------------------
# Feature extraction is stable + ordered
# ---------------------------------------------------------------------------
def test_features_are_stable_and_ordered() -> None:
    feats = _feats([_result("schema", True), _result("numeric", False, typed=1)])
    # Keys come out in exactly FEATURE_ORDER, every value numeric — the train/inference contract.
    assert list(feats.keys()) == list(FEATURE_ORDER)
    assert all(isinstance(v, int | float) for v in feats.values())
    # A missing-feature default is 0.0 at inference (vector padding), proven via predict not raising.
    assert 0.0 <= confidence_probability(cold_start_confidence_model(), {}) <= 1.0


def test_features_reflect_verifier_evidence() -> None:
    feats = _feats(
        [_result("schema", True), _result("ast", True), _result("numeric", False, typed=2)],
        intent="code_example", contract='{"type": "object"}', content="x" * 500,
    )
    assert feats["result_count"] == 3.0
    assert feats["failed_count"] == 1.0
    assert feats["typed_failure_count"] == 2.0
    assert feats["any_failed"] == 1.0
    assert feats["verified_clean"] == 0.0
    assert feats["has_schema"] == 1.0 and feats["has_ast"] == 1.0 and feats["has_numeric"] == 1.0
    assert feats["numeric_failed"] == 1.0 and feats["schema_failed"] == 0.0
    assert feats["has_output_contract"] == 1.0
    assert feats["content_len_bucket"] > 0.0

    clean = _feats([_result("schema", True)])
    assert clean["all_passed"] == 1.0 and clean["verified_clean"] == 1.0 and clean["any_failed"] == 0.0

    none_ran = _feats(None)
    assert none_ran["result_count"] == 0.0
    assert none_ran["all_passed"] == 1.0       # vacuously
    assert none_ran["verified_clean"] == 0.0   # nothing actually ran
    assert none_ran["fraction_passed"] == 1.0


# ---------------------------------------------------------------------------
# Cold start reproduces today's hardcoded gate confidence bands (never-worse)
# ---------------------------------------------------------------------------
def test_cold_start_reproduces_clean_band() -> None:
    model = cold_start_confidence_model()
    # Clean deterministic pass, no typed verifiers run -> the gate's 0.94 base.
    clean = _feats(None, intent="chat", terms=True)
    assert abs(model.predict(clean) - 0.94) < 0.005


def test_cold_start_reproduces_verified_pass_band() -> None:
    model = cold_start_confidence_model()
    # Clean pass that also cleared typed verifiers -> the gate's 0.96 (0.94 + 0.02).
    verified = _feats([_result("schema", True), _result("ast", True)], intent="code_example", contract="{}")
    assert abs(model.predict(verified) - 0.96) < 0.01


def test_cold_start_reproduces_missing_terms_band() -> None:
    model = cold_start_confidence_model()
    # Required terms / structure missing -> the gate's ~0.35 failed_guard score.
    missing = _feats(None, intent="chat", terms=False)
    assert abs(model.predict(missing) - 0.35) < 0.01


def test_cold_start_reproduces_failure_ramp() -> None:
    model = cold_start_confidence_model()
    # The gate's failure band is max(0.1, 0.5 - 0.1 * n_failed). The cold-start logistic reproduces it
    # within a small tolerance (least-squares fit in logit space) AND stays monotonically decreasing.
    last = 1.0
    for nfail in (1, 2, 3, 4):
        results = [_result("schema", False, typed=1)] + [_result("numeric", False, typed=1) for _ in range(nfail - 1)]
        p = model.predict(_feats(results, terms=True))
        target = max(0.1, 0.5 - 0.1 * nfail)
        assert abs(p - target) < 0.06, (nfail, p, target)
        assert p < last
        last = p


def test_cold_start_security_failure_is_near_zero() -> None:
    model = cold_start_confidence_model()
    sec = _feats([_result("security", False, typed=1)], terms=True)
    # A leaked secret / injection drives P(correct) toward 0 — far below any clean band.
    assert model.predict(sec) < 0.1


def test_cold_start_alias_matches() -> None:
    # The generic alias the global trainer registers as cold_fn(org_id=...) is the same model.
    assert serialize(cold_start_model(org_id=7)) == serialize(cold_start_confidence_model(org_id=7))
    assert cold_start_confidence_model().source == "cold_start"


# ---------------------------------------------------------------------------
# Serialization round-trips
# ---------------------------------------------------------------------------
def test_serialize_round_trips_cold_start() -> None:
    model = cold_start_confidence_model(org_id=3, version=2)
    restored = deserialize(serialize(model))
    assert isinstance(restored, ByteConfidenceModel)
    assert restored.org_id == 3 and restored.version == 2 and restored.source == "cold_start"
    assert restored.weights == model.weights and restored.bias == model.bias
    # Predictions are identical after a round-trip across a spread of evidence shapes.
    for feats in (
        _feats(None),
        _feats([_result("schema", True)]),
        _feats([_result("numeric", False, typed=2)]),
        _feats([_result("security", False, typed=1)]),
    ):
        assert confidence_probability(restored, feats) == confidence_probability(model, feats)


def test_serialize_round_trips_trained() -> None:
    model = train_confidence_model(verifier_confidence_training_examples(), version=5)
    assert model.source == "trained"
    restored = deserialize(serialize(model))
    assert isinstance(restored, ByteConfidenceModel)
    assert restored.version == 5 and restored.n_train == model.n_train
    feats = _feats([_result("schema", True)], intent="code_example", contract="{}", content="x" * 600)
    assert abs(confidence_probability(restored, feats) - confidence_probability(model, feats)) < 1e-9


def test_deserialize_rejects_garbage() -> None:
    assert deserialize(None) is None
    assert deserialize("") is None
    assert deserialize("not json") is None
    assert deserialize("{}") is None  # no "weights" key
    assert deserialize({"weights": "nonsense"}) is None


# ---------------------------------------------------------------------------
# Training: dataset is rich + ground-truth, trained model beats cold-start on a holdout
# ---------------------------------------------------------------------------
def test_dataset_is_rich_and_two_class() -> None:
    examples = verifier_confidence_training_examples()
    assert len(examples) >= 500
    labels = {int(e["label"]) for e in examples}
    assert labels == {0, 1}
    # Every example carries a full, ordered feature vector.
    assert all(set(e["features"]).issuperset(FEATURE_ORDER) for e in examples[:50])
    # Deterministic for a fixed seed.
    assert verifier_confidence_training_examples() == examples


def test_trained_model_beats_cold_start_on_holdout() -> None:
    result = train_confidence_model_with_holdout()
    # The same promotion gate the other learned phases use: model must clear a floor AND strictly beat
    # the cold-start baseline on the held-out split. The dataset encodes evidence/length/intent
    # structure the flat prior cannot express, so the lift is decisive.
    assert result["model_auc"] > result["base_auc"]
    assert result["holdout_pgr"] >= 0.02
    assert result["model_auc"] >= 0.60
    assert result["n_holdout"] >= 1
    # The serialized model deserializes back to a trained model.
    restored = deserialize(result["model"])
    assert isinstance(restored, ByteConfidenceModel) and restored.source == "trained"


def test_train_falls_back_to_cold_start_when_single_class() -> None:
    # Single-class / too-small data -> cold-start (never worse), exactly like the template trainer.
    one = [{"features": _feats([_result("schema", True)]), "label": 1, "weight": 1.0}]
    model = train_confidence_model(one, version=9)
    assert model.source == "cold_start"
    empty = train_confidence_model([], version=9)
    assert empty.source == "cold_start"
