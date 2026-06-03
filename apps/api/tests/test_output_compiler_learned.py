"""Unit tests for byte_output_compiler.learned -- the learned per-(intent, model-family) output-compiler
model (realized-savings regressor + contract-compliance classifier).

The spine of every test is the NEVER-WORSE contract:
  * cold-start predict_savings == the engine's static per-intent estimates, EXACTLY;
  * cold-start predict_compliance == 1.0 -> compiler_decision keeps allow_compaction True (today);
  * a trained low-compliance model can ONLY flip allow_compaction to False (back off compaction == safer);
    it can never force MORE compaction than today;
  * serialize/deserialize round-trips; a shorter (older) weight vector still scores without crashing.
"""

from __future__ import annotations

import math
import random

import pytest

# Import the engine's static table directly so the test fails loudly if the two ever drift apart.
from byte_output_compiler.engine import _CONTRACT_SAVINGS_ESTIMATE
from byte_output_compiler.learned import (
    COLD_START_COMPLIANCE,
    FEATURE_ORDER,
    STATIC_CONTRACT_SAVINGS,
    STATIC_SAVINGS_FALLBACK,
    ByteCompilerModel,
    cold_start_compiler_model,
    compiler_decision,
    compiler_feature_vector,
    deserialize,
    predict_compliance,
    predict_savings,
    serialize,
    train_compliance_model,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _feats(intent: str, family: str = "compatible", **kw) -> dict[str, float]:
    return compiler_feature_vector(
        intent_class=intent,
        family=family,
        has_schema=kw.get("has_schema", False),
        has_response_format=kw.get("has_response_format", False),
        json_compact=kw.get("json_compact", False),
        preset_savings_bias=kw.get("preset_savings_bias", 0.0),
        prompt_chars=kw.get("prompt_chars", 0),
    )


# ---------------------------------------------------------------------------
# FEATURE_ORDER / module shape
# ---------------------------------------------------------------------------
def test_feature_order_unique_and_nonempty():
    assert len(FEATURE_ORDER) == len(set(FEATURE_ORDER))
    assert len(FEATURE_ORDER) >= 12
    # The spec'd features all exist.
    for name in (
        "has_schema",
        "has_response_format",
        "preset_savings_bias",
        "prompt_len_bucket",
        "json_compact",
        "family_compatible",
        "family_messages",
        "family_generative",
    ):
        assert name in FEATURE_ORDER


def test_local_static_table_matches_engine_exactly():
    # The replicated table MUST mirror the engine's _CONTRACT_SAVINGS_ESTIMATE bit-for-bit.
    assert STATIC_CONTRACT_SAVINGS == _CONTRACT_SAVINGS_ESTIMATE
    # And the engine's documented fallback default is the one we reproduce.
    assert STATIC_SAVINGS_FALLBACK == 0.10


# ---------------------------------------------------------------------------
# Cold-start savings == static estimates, EXACTLY (the headline never-worse property)
# ---------------------------------------------------------------------------
def test_cold_start_savings_matches_static_estimate_for_every_intent():
    model = cold_start_compiler_model(org_id=1)
    assert model.source == "cold_start"
    for intent, expected in STATIC_CONTRACT_SAVINGS.items():
        got = model.predict_savings(_feats(intent))
        assert got == pytest.approx(expected, abs=1e-12), (intent, got, expected)


def test_cold_start_savings_full_generation_is_exactly_zero():
    # full_generation has a static estimate of 0.0; the one-hot must pull the bias to exactly 0.0.
    model = cold_start_compiler_model(org_id=1)
    assert model.predict_savings(_feats("full_generation")) == pytest.approx(0.0, abs=1e-12)


def test_cold_start_unknown_intent_returns_static_fallback():
    model = cold_start_compiler_model(org_id=1)
    # An intent with no one-hot reproduces the engine's .get(intent, 0.10) default.
    assert model.predict_savings(_feats("totally_unknown_intent")) == pytest.approx(
        STATIC_SAVINGS_FALLBACK, abs=1e-12
    )


def test_cold_start_savings_independent_of_family_and_flags():
    # Cold-start savings depends ONLY on intent (matching the static table), not on family/flags/length.
    model = cold_start_compiler_model(org_id=1)
    base = model.predict_savings(_feats("code_edit", family="compatible"))
    for fam in ("messages", "generative", "weird_family"):
        alt = model.predict_savings(
            _feats("code_edit", family=fam, has_schema=True, has_response_format=True, json_compact=True, prompt_chars=9999)
        )
        assert alt == pytest.approx(base, abs=1e-12)
    assert base == pytest.approx(STATIC_CONTRACT_SAVINGS["code_edit"], abs=1e-12)


# ---------------------------------------------------------------------------
# Cold-start compliance == 1.0 -> allow_compaction True (today's behaviour)
# ---------------------------------------------------------------------------
def test_cold_start_compliance_is_exactly_one():
    model = cold_start_compiler_model(org_id=1)
    for intent in [*STATIC_CONTRACT_SAVINGS, "unknown"]:
        assert model.predict_compliance(_feats(intent)) == COLD_START_COMPLIANCE == 1.0


def test_cold_start_compliance_unaffected_by_features():
    model = cold_start_compiler_model(org_id=1)
    assert model.predict_compliance({}) == 1.0
    assert model.predict_compliance({"intent_analysis": 1.0, "family_messages": 1.0}) == 1.0


def test_functional_aliases_match_methods():
    model = cold_start_compiler_model(org_id=3)
    f = _feats("analysis")
    assert predict_savings(model, f) == model.predict_savings(f)
    assert predict_compliance(model, f) == model.predict_compliance(f)


# ---------------------------------------------------------------------------
# compiler_decision: None / cold-start -> today's behaviour
# ---------------------------------------------------------------------------
def test_decision_none_model_keeps_base_savings_and_allows_compaction():
    d = compiler_decision(None, _feats("code_edit"), base_savings_pct=0.37)
    assert d["allow_compaction"] is True
    assert d["savings_pct"] == pytest.approx(0.37)
    assert d["compliance"] == 1.0


def test_decision_cold_start_uses_base_savings_not_model_savings():
    # Even though the cold-start model's predict_savings == the static band, the decision deliberately
    # echoes base_savings_pct so the RECORDED estimate matches the engine's preset-adjusted band exactly.
    model = cold_start_compiler_model(org_id=2)
    d = compiler_decision(model, _feats("analysis"), base_savings_pct=0.26)
    assert d["allow_compaction"] is True
    assert d["savings_pct"] == pytest.approx(0.26)
    assert d["compliance"] == 1.0


def test_decision_clamps_base_savings_into_unit_interval():
    assert compiler_decision(None, {}, base_savings_pct=1.7)["savings_pct"] == pytest.approx(1.0)
    assert compiler_decision(None, {}, base_savings_pct=-0.5)["savings_pct"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Training: fallbacks to cold-start on sparse / degenerate data (never-worse)
# ---------------------------------------------------------------------------
def test_train_falls_back_to_cold_start_on_too_few_rows():
    ex = [{"features": _feats("code_edit"), "compliant": 1, "savings": 0.4}] * 3
    model = train_compliance_model(ex, org_id=5, version=1)
    assert model.source == "cold_start"
    # Cold-start still reproduces the static estimate.
    assert model.predict_savings(_feats("code_edit")) == pytest.approx(STATIC_CONTRACT_SAVINGS["code_edit"], abs=1e-12)


def test_train_falls_back_to_cold_start_on_degenerate_savings_target():
    # All savings identical -> no value-head signal -> cold-start (the static band is the best constant).
    ex = [
        {"features": _feats("code_edit"), "compliant": (i % 2), "savings": 0.25}
        for i in range(40)
    ]
    model = train_compliance_model(ex, org_id=5, version=1)
    assert model.source == "cold_start"


def test_train_empty_examples_falls_back():
    assert train_compliance_model([], org_id=9, version=1).source == "cold_start"


# ---------------------------------------------------------------------------
# Training: a genuine fit learns savings + compliance
# ---------------------------------------------------------------------------
def _trainset_low_compliance_for_analysis(n: int = 600) -> list[dict]:
    """Synthetic, deterministic, ground-truth examples:
      * compliance: code_edit complies ~always; analysis complies ~rarely.
      * savings:    code_edit saves ~0.45; analysis saves ~0.15 (varies so the regressor has signal).
    Shuffled so the held-out tail is representative.
    """
    rng = random.Random(20260603)
    rows: list[dict] = []
    for _ in range(n):
        if rng.random() < 0.5:
            intent, comply_p, sav = "code_edit", 0.97, 0.45
        else:
            intent, comply_p, sav = "analysis", 0.05, 0.15
        compliant = 1 if rng.random() < comply_p else 0
        savings = max(0.0, min(1.0, sav + rng.uniform(-0.03, 0.03)))
        rows.append(
            {
                "features": _feats(intent, family="compatible"),
                "compliant": compliant,
                "savings": savings,
                "weight": 1.0,
            }
        )
    rng.shuffle(rows)
    return rows


def test_trained_model_is_trained_and_learns_separation():
    model = train_compliance_model(_trainset_low_compliance_for_analysis(), org_id=11, version=2)
    assert model.source == "trained"
    assert model.n_train > 0
    # Compliance head separates the two intents in the expected direction.
    comply_edit = model.predict_compliance(_feats("code_edit"))
    comply_analysis = model.predict_compliance(_feats("analysis"))
    assert comply_edit > comply_analysis
    assert comply_edit > 0.5 > comply_analysis
    # Savings head tracks the ground-truth magnitudes (edit saves more than analysis).
    assert model.predict_savings(_feats("code_edit")) > model.predict_savings(_feats("analysis"))
    # Predictions are valid probabilities / fractions.
    for f in (_feats("code_edit"), _feats("analysis")):
        assert 0.0 <= model.predict_compliance(f) <= 1.0
        assert 0.0 <= model.predict_savings(f) <= 1.0
    # Held-out metrics are populated and the promotion metric is the savings R2.
    assert model.metric == model.savings_r2
    assert 0.0 <= model.compliance_auc <= 1.0


def test_trained_low_compliance_only_flips_allow_compaction_false():
    """A trained model's ONLY correctness-affecting power is to set allow_compaction False. It must never
    REQUIRE compaction where today's pipeline would have skipped it -- backing off is strictly safer."""
    model = train_compliance_model(_trainset_low_compliance_for_analysis(), org_id=12, version=2)
    assert model.source == "trained"

    # Low-compliance intent (analysis): allow_compaction backs OFF to False.
    d_analysis = compiler_decision(model, _feats("analysis"), base_savings_pct=0.20, compliance_floor=0.5)
    assert d_analysis["allow_compaction"] is False
    assert d_analysis["compliance"] < 0.5

    # High-compliance intent (code_edit): compaction still allowed (== today).
    d_edit = compiler_decision(model, _feats("code_edit"), base_savings_pct=0.40, compliance_floor=0.5)
    assert d_edit["allow_compaction"] is True
    assert d_edit["compliance"] >= 0.5


def test_allow_compaction_is_monotonic_in_compliance_floor():
    # Raising the floor can only REMOVE compaction (back off), never add it -> never-worse under tightening.
    model = train_compliance_model(_trainset_low_compliance_for_analysis(), org_id=13, version=2)
    f = _feats("code_edit")
    prev = True
    for floor in (0.0, 0.25, 0.5, 0.75, 0.9, 0.999, 1.0):
        allow = compiler_decision(model, f, base_savings_pct=0.4, compliance_floor=floor)["allow_compaction"]
        # Once it goes False it can never come back True as the floor rises.
        if prev is False:
            assert allow is False
        prev = allow
    # At floor 0.0 everything is allowed (>= 0.0 always true).
    assert compiler_decision(model, f, base_savings_pct=0.4, compliance_floor=0.0)["allow_compaction"] is True


def test_floor_zero_always_allows_even_low_compliance():
    model = train_compliance_model(_trainset_low_compliance_for_analysis(), org_id=14, version=2)
    d = compiler_decision(model, _feats("analysis"), base_savings_pct=0.2, compliance_floor=0.0)
    assert d["allow_compaction"] is True  # compliance >= 0.0 is always true


def test_trained_savings_used_as_refined_estimate_not_base():
    # For a trained model the decision returns the MODEL's savings (refined), not base_savings_pct.
    model = train_compliance_model(_trainset_low_compliance_for_analysis(), org_id=15, version=2)
    d = compiler_decision(model, _feats("code_edit"), base_savings_pct=0.01, compliance_floor=0.5)
    # base was 0.01 but the model learned edit saves ~0.45.
    assert d["savings_pct"] > 0.2
    assert d["savings_pct"] == pytest.approx(model.predict_savings(_feats("code_edit")))


def test_trained_single_class_compliance_still_trains_savings():
    # Every example complies (single-class compliance) but savings varies -> still a trained model whose
    # compliance head is a constant base rate (~1.0) and whose savings head is a real refinement.
    rng = random.Random(7)
    rows = []
    for _ in range(80):
        intent = "code_edit" if rng.random() < 0.5 else "short_answer"
        sav = 0.45 if intent == "code_edit" else 0.30
        rows.append(
            {
                "features": _feats(intent),
                "compliant": 1,
                "savings": max(0.0, min(1.0, sav + rng.uniform(-0.04, 0.04))),
            }
        )
    rng.shuffle(rows)
    model = train_compliance_model(rows, org_id=16, version=3)
    assert model.source == "trained"
    # Constant-compliance head: high probability, and the decision never backs off for an all-comply org.
    assert model.predict_compliance(_feats("code_edit")) > 0.5
    assert compiler_decision(model, _feats("code_edit"), base_savings_pct=0.4)["allow_compaction"] is True
    # AUC is the no-information 0.5 when the held-out set is single-class.
    assert model.compliance_auc == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Serialize / deserialize round-trip
# ---------------------------------------------------------------------------
def test_serialize_deserialize_round_trip_cold_start():
    model = cold_start_compiler_model(org_id=21, version=4)
    back = deserialize(serialize(model))
    assert back is not None
    assert back.source == "cold_start"
    assert back.org_id == 21
    assert back.version == 4
    # Behaviour is identical after a round-trip.
    for intent in STATIC_CONTRACT_SAVINGS:
        assert back.predict_savings(_feats(intent)) == pytest.approx(model.predict_savings(_feats(intent)), abs=1e-12)
    assert back.predict_compliance(_feats("code_edit")) == 1.0


def test_serialize_deserialize_round_trip_trained():
    model = train_compliance_model(_trainset_low_compliance_for_analysis(), org_id=22, version=5)
    back = deserialize(serialize(model))
    assert back is not None
    assert back.source == "trained"
    for f in (_feats("code_edit"), _feats("analysis")):
        assert back.predict_savings(f) == pytest.approx(model.predict_savings(f), abs=1e-9)
        assert back.predict_compliance(f) == pytest.approx(model.predict_compliance(f), abs=1e-9)
    assert back.metric == pytest.approx(model.metric)
    assert back.compliance_auc == pytest.approx(model.compliance_auc)
    assert back.savings_r2 == pytest.approx(model.savings_r2)


def test_deserialize_accepts_dict_payload():
    model = cold_start_compiler_model(org_id=23)
    back = deserialize(model.model_dump())
    assert back is not None and back.source == "cold_start"


def test_deserialize_rejects_garbage():
    assert deserialize(None) is None
    assert deserialize("") is None
    assert deserialize("not json {{{") is None
    assert deserialize("[1, 2, 3]") is None  # not a dict
    assert deserialize('{"org_id": 1}') is None  # missing savings_weights
    assert deserialize({"foo": "bar"}) is None


def test_serialize_is_sorted_and_stable():
    model = cold_start_compiler_model(org_id=24)
    s1 = serialize(model)
    s2 = serialize(model)
    assert s1 == s2
    # sort_keys=True => deterministic ordering.
    import json

    assert list(json.loads(s1).keys()) == sorted(json.loads(s1).keys())


# ---------------------------------------------------------------------------
# Forward/backward compatibility: a SHORTER (older) weight vector still scores
# ---------------------------------------------------------------------------
def test_shorter_weight_vector_still_scores_without_crashing():
    # Simulate a model serialized before the FEATURE_ORDER grew: truncate both heads + standardization.
    full = train_compliance_model(_trainset_low_compliance_for_analysis(), org_id=31, version=6)
    short_len = len(FEATURE_ORDER) - 3
    truncated = ByteCompilerModel(
        org_id=full.org_id,
        kind=full.kind,
        version=full.version,
        compliance_weights=full.compliance_weights[:short_len],
        compliance_bias=full.compliance_bias,
        savings_weights=full.savings_weights[:short_len],
        savings_bias=full.savings_bias,
        feature_means=full.feature_means[:short_len],
        feature_scales=full.feature_scales[:short_len],
        n_train=full.n_train,
        metric=full.metric,
        source="trained",
    )
    # Scoring with the SHORTER vector must not raise and must stay in range.
    for f in (_feats("code_edit"), _feats("analysis"), {}):
        c = truncated.predict_compliance(f)
        s = truncated.predict_savings(f)
        assert 0.0 <= c <= 1.0
        assert 0.0 <= s <= 1.0
    # The decision still works.
    d = compiler_decision(truncated, _feats("code_edit"), base_savings_pct=0.4)
    assert isinstance(d["allow_compaction"], bool)


def test_empty_weight_vectors_score_via_bias_only():
    # Degenerate but valid: zero-length weights -> the loop runs zero times, score == bias term.
    model = ByteCompilerModel(
        org_id=1,
        kind="byte_output_compiler",
        version=1,
        compliance_weights=[],
        compliance_bias=0.0,
        savings_weights=[],
        savings_bias=0.3,
        feature_means=[],
        feature_scales=[],
        n_train=10,
        metric=0.0,
        source="trained",
    )
    assert model.predict_savings(_feats("code_edit")) == pytest.approx(0.3)
    assert model.predict_compliance(_feats("code_edit")) == pytest.approx(0.5)  # sigmoid(0) == 0.5


def test_longer_feature_dict_is_tolerated():
    # Extra/unknown feature keys are simply ignored by _vec.
    model = cold_start_compiler_model(org_id=1)
    f = _feats("code_edit")
    f["some_future_feature"] = 5.0
    assert model.predict_savings(f) == pytest.approx(STATIC_CONTRACT_SAVINGS["code_edit"], abs=1e-12)


# ---------------------------------------------------------------------------
# Feature builder
# ---------------------------------------------------------------------------
def test_feature_vector_sets_expected_one_hots_and_flags():
    f = compiler_feature_vector(
        intent_class="analysis",
        family="messages",
        has_schema=True,
        has_response_format=True,
        json_compact=True,
        preset_savings_bias=0.05,
        prompt_chars=100,
    )
    assert f["intent_analysis"] == 1.0
    assert f["family_messages"] == 1.0
    assert f["has_schema"] == 1.0
    assert f["has_response_format"] == 1.0
    assert f["json_compact"] == 1.0
    assert f["preset_savings_bias"] == pytest.approx(0.05)
    assert f["prompt_len_bucket"] == pytest.approx(math.log1p(100))
    # Only ONE intent one-hot is set.
    intent_keys = [k for k in f if k.startswith("intent_")]
    assert intent_keys == ["intent_analysis"]


def test_feature_vector_unknown_intent_and_family_set_no_one_hot():
    f = compiler_feature_vector(
        intent_class="mystery",
        family="weird",
        has_schema=False,
        has_response_format=False,
        json_compact=False,
    )
    assert not any(k.startswith("intent_") for k in f)
    assert not any(k.startswith("family_") for k in f)


def test_feature_vector_all_known_intents_map_to_a_one_hot():
    # Every intent that has a one-hot must produce exactly that key (guards the index map).
    for intent in (
        "code_edit",
        "code_example",
        "short_answer",
        "explanation",
        "analysis",
        "conversation",
        "structured_output",
        "full_generation",
    ):
        f = compiler_feature_vector(
            intent_class=intent, family="compatible",
            has_schema=False, has_response_format=False, json_compact=False,
        )
        assert f[f"intent_{intent}"] == 1.0


# ---------------------------------------------------------------------------
# Determinism + weighting sanity in training
# ---------------------------------------------------------------------------
def test_training_is_deterministic():
    ex = _trainset_low_compliance_for_analysis(200)
    a = train_compliance_model(ex, org_id=41, version=1)
    b = train_compliance_model(ex, org_id=41, version=1)
    assert a.compliance_weights == b.compliance_weights
    assert a.savings_weights == b.savings_weights
    assert a.metric == b.metric


def test_zero_holdout_uses_full_set_for_metric():
    ex = _trainset_low_compliance_for_analysis(120)
    model = train_compliance_model(ex, org_id=42, version=1, holdout_frac=0.0)
    assert model.source == "trained"
    assert model.n_train == len(ex)  # nothing held out -> all rows used for the fit
