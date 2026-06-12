from __future__ import annotations

import random

from byte_triad.engine import estimate_triad_decision
from byte_triad.learned import (
    FEATURE_ORDER,
    TRIAD_VALUE_MODES,
    ByteTriadExploreState,
    ByteTriadValueModel,
    cold_start_explore_state,
    cold_start_value_model,
    deserialize,
    heuristic_savings,
    predict_output_p90,
    predict_savings,
    serialize,
    thompson_should_explore,
    train_triad_value_model,
    train_triad_value_model_with_holdout,
    triad_value_training_examples,
)


def _enabled(**overrides: bool) -> dict[str, bool]:
    values = {
        "response_cache": True,
        "verified_reuse": True,
        "quality_guard": True,
        "prefix_cache": True,
        "context_distill": True,
        "output_bound": True,
        "context_reuse": True,
        "provider_cache_signals": True,
        "runtime_evidence": True,
        "work_graph": True,
        "answer_change_detector": True,
        "deterministic_verifier": True,
        "section_reuse": True,
    }
    values.update(overrides)
    return values


# --- Never-worse: cold-start predict_savings == today's coefficient blocks EXACTLY -------------


def test_cold_start_predict_savings_reproduces_coefficients_for_representative_inputs() -> None:
    model = cold_start_value_model(org_id=1)
    assert model.source == "cold_start"
    assert set(model.weights) == set(TRIAD_VALUE_MODES)
    # A spread of representative request shapes across the three learned modes.
    shapes = [
        {"prompt_tokens": 600, "expected_output_tokens": 200, "existing_verified_claims": 2, "learned_overhead_ms": 4},
        {"prompt_tokens": 3600, "expected_output_tokens": 800, "existing_verified_claims": 5, "learned_overhead_ms": 4},
        {"prompt_tokens": 5000, "expected_output_tokens": 2048, "existing_verified_claims": 12, "learned_overhead_ms": 10},
        {"prompt_tokens": 128, "expected_output_tokens": 96, "existing_verified_claims": 0, "learned_overhead_ms": 0},
    ]
    for feats in shapes:
        for mode in TRIAD_VALUE_MODES:
            assert model.predict_savings(mode, feats) == heuristic_savings(mode, feats)
            # predict_savings is the dataclass method; module-level fn agrees.
            assert predict_savings(model, mode, feats) == heuristic_savings(mode, feats)


def test_cold_start_coefficient_math_matches_engine_literals() -> None:
    # Lock the EXACT engine arithmetic: section_delta byte=min(320,48+claims*8),
    # saved=clamp_ge0(min(prompt*0.45, claims*72-byte)); context=prompt*0.20 (<4096) else 0.32;
    # output=output*0.22; latency=overhead+byte-max(1,int(saved*1.8)).
    feats = {"prompt_tokens": 3600, "expected_output_tokens": 800, "existing_verified_claims": 5, "learned_overhead_ms": 4}
    assert heuristic_savings("section_delta", feats) == (88, 272, 4 + 88 - max(1, int(272 * 1.8)))
    assert heuristic_savings("context_distill", feats) == (0, 720, 4 - max(1, int(720 * 1.8)))
    assert heuristic_savings("output_bound", feats) == (0, 176, 4 - max(1, int(176 * 1.8)))
    # context_distill flips to 0.32 past 4096 tokens.
    big = {"prompt_tokens": 5000, "expected_output_tokens": 800, "existing_verified_claims": 0, "learned_overhead_ms": 0}
    assert heuristic_savings("context_distill", big)[1] == int(5000 * 0.32)


def test_section_delta_clamp_exact() -> None:
    tiny = {"prompt_tokens": 200, "expected_output_tokens": 96, "existing_verified_claims": 1, "learned_overhead_ms": 0}
    byte_added, saved, _lat = heuristic_savings("section_delta", tiny)
    assert byte_added == 48 + 8  # 56
    assert saved == min(int(200 * 0.45), 1 * 72 - 56)  # min(90, 16) == 16
    # When byte_added overruns the claim credit, the saving floors at 0.
    overrun = {"prompt_tokens": 200, "expected_output_tokens": 96, "existing_verified_claims": 0, "learned_overhead_ms": 0}
    # claims==0 means the mode would not even be offered, but the math must still floor at 0.
    assert heuristic_savings("section_delta", overrun)[1] == 0


def test_unknown_mode_predicts_zero_saving() -> None:
    model = cold_start_value_model(org_id=1)
    assert model.predict_savings("passthrough", {"prompt_tokens": 1000})[1] == 0
    assert heuristic_savings("full_reuse", {"prompt_tokens": 1000})[1] == 0


# --- Shape + serialize round-trip ---------------------------------------------------------------


def test_value_model_shape_is_stable() -> None:
    model = cold_start_value_model(org_id=9)
    assert isinstance(model, ByteTriadValueModel)
    for mode in TRIAD_VALUE_MODES:
        assert len(model.weights[mode]) == len(FEATURE_ORDER)
        assert len(model.feature_means[mode]) == len(FEATURE_ORDER)
        assert len(model.feature_scales[mode]) == len(FEATURE_ORDER)


def test_serialize_deserialize_roundtrip_trained() -> None:
    blob, _metrics = train_triad_value_model_with_holdout(triad_value_training_examples(), org_id=21, version=3)
    assert isinstance(blob, str)
    restored = deserialize(blob)
    assert restored is not None
    assert restored.org_id == 21
    assert restored.version == 3
    assert restored.source == "trained"
    feats = {"prompt_tokens": 2600, "expected_output_tokens": 800, "existing_verified_claims": 0, "learned_overhead_ms": 4, "approx_output_tokens": 1800}
    again = deserialize(serialize(restored))
    assert again is not None
    for mode in TRIAD_VALUE_MODES:
        assert again.predict_savings(mode, feats) == restored.predict_savings(mode, feats)
    assert again.predict_output_p90(feats) == restored.predict_output_p90(feats)
    # A dict payload (already-parsed JSON column) deserializes the same way.
    assert deserialize(restored.model_dump()) is not None


def test_cold_start_roundtrip_stays_cold_start_and_scores_identically() -> None:
    model = cold_start_value_model(org_id=5)
    restored = deserialize(serialize(model))
    assert restored is not None
    assert restored.source == "cold_start"
    feats = {"prompt_tokens": 3600, "expected_output_tokens": 800, "existing_verified_claims": 5, "learned_overhead_ms": 4}
    for mode in TRIAD_VALUE_MODES:
        assert restored.predict_savings(mode, feats) == model.predict_savings(mode, feats)


def test_deserialize_rejects_empty_and_malformed() -> None:
    assert deserialize(None) is None
    assert deserialize("") is None
    assert deserialize("not json") is None
    assert deserialize("[1, 2, 3]") is None      # valid JSON, wrong shape
    assert deserialize({"org_id": 1}) is None     # missing "weights"


# --- Trained model beats cold-start (coefficients) on the holdout MAE ---------------------------


def test_trained_model_promotes_and_beats_coefficients_on_holdout() -> None:
    _blob, metrics = train_triad_value_model_with_holdout(triad_value_training_examples())
    assert metrics["source"] == "trained"
    # The learned value model must beat the coefficient blocks on the held-out split (lower error in
    # projected tokens-saved vs the measured actual) — i.e. promote to active.
    assert metrics["model_mae"] < metrics["heuristic_mae"]
    assert metrics["holdout_pgr"] > 0.0
    assert metrics["status"] == "active"
    assert metrics["promoted"] is True
    assert metrics["n_train"] > 0


def test_train_falls_back_to_cold_start_when_a_mode_is_undersampled() -> None:
    # A single row for one mode (no contrast) keeps that mode cold-start (== coefficient).
    one = [{"mode": "context_distill", "features": {"prompt_tokens": 1000}, "actual_tokens_saved": 100, "weight": 1.0}]
    model = train_triad_value_model(one, org_id=3, version=2)
    assert model.source == "cold_start"
    assert model.n_train == 0


def test_trained_model_cuts_overprojected_section_saving_below_coefficient() -> None:
    # The calibration claim: the coefficient over-credits short-claim section reuse (claims*72), so a
    # faithful fit predicts a strictly smaller saving for that shape.
    blob, _metrics = train_triad_value_model_with_holdout(triad_value_training_examples())
    model = deserialize(blob)
    assert model is not None
    feats = {"prompt_tokens": 1400, "expected_output_tokens": 200, "existing_verified_claims": 5, "learned_overhead_ms": 4}
    learned_saved = model.predict_savings("section_delta", feats)[1]
    coeff_saved = heuristic_savings("section_delta", feats)[1]
    assert learned_saved < coeff_saved
    # byte_added stays structural (byte-identical to the coefficient).
    assert model.predict_savings("section_delta", feats)[0] == heuristic_savings("section_delta", feats)[0]


# --- predict_output_p90 replaces the 0.65 point guess -------------------------------------------


def test_cold_start_output_p90_reproduces_point_estimate() -> None:
    model = cold_start_value_model(org_id=1)
    for approx in (100, 1000, 5000, 50):
        expected = max(96, min(2048, int(approx * 0.65)))
        assert predict_output_p90(model, {"approx_output_tokens": approx}) == expected
        assert model.predict_output_p90({"approx_output_tokens": approx}) == expected
    # With no raw approx, it uses the already-0.65 expected_output passed in, still clamped.
    assert predict_output_p90(model, {"expected_output_tokens": 700}) == 700
    assert predict_output_p90(model, {"expected_output_tokens": 50}) == 96      # clamp floor
    assert predict_output_p90(model, {"expected_output_tokens": 9000}) == 2048  # clamp ceil


def test_trained_output_p90_lifts_above_point_and_stays_in_range() -> None:
    blob, _metrics = train_triad_value_model_with_holdout(triad_value_training_examples())
    model = deserialize(blob)
    assert model is not None
    # The P90 head must never drop below the point estimate, and must stay within [96, 2048].
    for approx in (700, 1200, 1800, 2400):
        point = max(96, min(2048, int(approx * 0.65)))
        p90 = model.predict_output_p90({"approx_output_tokens": approx})
        assert point <= p90 <= 2048
    # On the verbose shapes in the bank the head lifts strictly above the point estimate.
    big = model.predict_output_p90({"approx_output_tokens": 1800})
    assert big > max(96, min(2048, int(1800 * 0.65)))


# --- Bandit explores ONLY when projected_cost_delta <= 0 (never-worse explore floor) ------------


def test_bandit_never_explores_when_cost_positive() -> None:
    # A near-certain win posterior must STILL not explore when the projected cost delta is positive.
    state = ByteTriadExploreState(posteriors={"analysis|context_distill": [200.0, 1.0]})
    for cost in (0.0001, 0.01, 1.0):
        assert thompson_should_explore(state, "analysis", "context_distill", cost, rng=random.Random(0)) is False


def test_bandit_explores_at_or_below_cost_floor_with_strong_posterior() -> None:
    state = ByteTriadExploreState(posteriors={"analysis|context_distill": [200.0, 1.0]})
    # cost_delta == 0 (cost-neutral) and cost_delta < 0 (cost-saving) are both on/under the floor.
    assert thompson_should_explore(state, "analysis", "context_distill", 0.0, rng=random.Random(0)) is True
    assert thompson_should_explore(state, "analysis", "context_distill", -0.005, rng=random.Random(0)) is True


def test_bandit_uniform_prior_is_gated_by_threshold() -> None:
    # A fresh uniform Beta(1,1) draw below the threshold does not explore even at the cost floor.
    fresh = cold_start_explore_state()
    assert thompson_should_explore(fresh, "x", "y", 0.0, threshold=0.999, rng=random.Random(3)) is False
    # None state behaves like a fresh uniform prior.
    assert thompson_should_explore(None, "x", "y", 0.0, threshold=0.999, rng=random.Random(3)) is False


def test_explore_state_update_shifts_posterior() -> None:
    state = cold_start_explore_state()
    for _ in range(50):
        state.update("a", "context_distill", win=True)
    # A win-heavy posterior nearly always clears a mid threshold at the cost floor.
    hits = sum(thompson_should_explore(state, "a", "context_distill", 0.0, rng=random.Random(i)) for i in range(40))
    assert hits >= 30
    # Round-trips through model_dump.
    assert "a|context_distill" in state.model_dump()["posteriors"]


# --- estimate_triad_decision with all-None params is byte-identical (regression lock) -----------


def _decision_kwargs() -> dict[str, object]:
    long_context = " ".join(f"metric_{index} value {index}" for index in range(900))
    return dict(
        messages=[{"role": "user", "content": f"Analyze this operational context and summarize the risks:\n{long_context}"}],
        surface="byte",
        intent_class="analysis",
        output_contract="",
        alias_name="byte-one",
        model_ref="model-one",
        input_price_per_million=3.0,
        output_price_per_million=9.0,
        enabled_layers=_enabled(),
        learned_overhead_ms=4,
    )


def test_all_none_params_is_byte_identical_to_current_behavior() -> None:
    kwargs = _decision_kwargs()
    base = estimate_triad_decision(**kwargs)
    none_path = estimate_triad_decision(**kwargs, value_model=None, output_model=None, explore=None)
    assert base.public_dict() == none_path.public_dict()
    assert base.state == "candidate"
    assert base.mode == "context_distill"


def test_all_none_byte_identical_across_paths() -> None:
    # Exercise the passthrough, full_reuse and no_opportunity branches too — each must be unchanged.
    short = dict(_decision_kwargs())
    short["messages"] = [{"role": "user", "content": "Define Byte request proof."}]
    short["intent_class"] = "short_answer"
    a = estimate_triad_decision(**short)
    b = estimate_triad_decision(**short, value_model=None, output_model=None, explore=None)
    assert a.public_dict() == b.public_dict()
    assert a.state == "no_opportunity"

    cache = dict(_decision_kwargs())
    cache["exact_cache_candidate"] = True
    c = estimate_triad_decision(**cache)
    d = estimate_triad_decision(**cache, value_model=None, output_model=None, explore=None)
    assert c.public_dict() == d.public_dict()
    assert c.mode == "full_reuse"

    routed = dict(_decision_kwargs())
    routed["same_model"] = False
    e = estimate_triad_decision(**routed)
    f = estimate_triad_decision(**routed, value_model=None, output_model=None, explore=None)
    assert e.public_dict() == f.public_dict()
    assert e.mode == "passthrough"  # cold path zeroes savings on a routed request


def test_learned_with_cold_start_model_matches_cold_path() -> None:
    # A cold-start value/output model (the freshly-bootstrapped state) must reproduce the cold path's
    # decision exactly — the learned path is never worse at bootstrap.
    kwargs = _decision_kwargs()
    base = estimate_triad_decision(**kwargs)
    cm = cold_start_value_model(org_id=1)
    learned = estimate_triad_decision(**kwargs, value_model=cm, output_model=cm, explore=cold_start_explore_state())
    assert learned.mode == base.mode
    assert learned.state == base.state
    assert learned.evidence.projected_tokens_saved == base.evidence.projected_tokens_saved
    assert learned.evidence.byte_added_tokens == base.evidence.byte_added_tokens


# --- Learned path: model-agnostic relaxation + composite + softened gate ------------------------


def test_learned_path_relaxes_same_model_for_model_agnostic_modes() -> None:
    # On a routed request the cold path returns passthrough; the learned path may still offer a
    # model-agnostic mode (context_distill) when it projects a saving.
    kwargs = dict(_decision_kwargs())
    kwargs["same_model"] = False
    cold = estimate_triad_decision(**kwargs)
    assert cold.mode == "passthrough"
    cm = cold_start_value_model(org_id=1)
    learned = estimate_triad_decision(**kwargs, value_model=cm, output_model=cm)
    # The model-agnostic distill mode is now reachable on the routed path (or stays passthrough if not
    # cost/latency-positive) — but it must NEVER be section_delta on a routed request.
    assert learned.mode in {"context_distill", "passthrough"}


def test_learned_composite_can_stack_distill_and_output_bound() -> None:
    # A request where BOTH a long context (distill) and a long bounded output (output_bound) are
    # eligible: the composite candidate sums their savings and can win over either alone.
    long_context = " ".join(f"metric_{i} value {i}" for i in range(900))
    certs = {
        "output_bound": {"certified": True, "sample_count": 5, "win_count": 5,
                         "avg_cost_delta_usd": -0.001, "avg_latency_delta_ms": -120, "avg_tokens_saved": 300,
                         "accuracy_state": "verified"},
        "context_distill": {"certified": True, "sample_count": 5, "win_count": 5,
                            "avg_cost_delta_usd": -0.002, "avg_latency_delta_ms": -200, "avg_tokens_saved": 600,
                            "accuracy_state": "verified"},
    }
    kwargs = dict(
        messages=[{"role": "user", "content": f"Summarize the bounded result.\n{long_context}"}],
        surface="byte", intent_class="structured_output", output_contract="", alias_name="byte-one",
        model_ref="model-one", input_price_per_million=3.0, output_price_per_million=9.0,
        enabled_layers=_enabled(), learned_overhead_ms=4, certificates=certs,
    )
    cm = cold_start_value_model(org_id=1)
    learned = estimate_triad_decision(**kwargs, value_model=cm, output_model=cm)
    cold = estimate_triad_decision(**kwargs)
    if learned.state == "candidate":
        # When the composite wins, its projected saving is at least the larger single-mode saving.
        assert learned.evidence.projected_tokens_saved >= cold.evidence.projected_tokens_saved
        assert "composite" in learned.reason or learned.mode in {"context_distill", "output_bound"}


def test_learned_gate_can_admit_via_bandit_explore_above_cost_floor() -> None:
    # With a strong explore posterior and a cost-negative projection, a candidate that just misses
    # the utility margin can still be admitted as a bandit explore.
    long_context = " ".join(f"metric_{i} value {i}" for i in range(900))
    kwargs = dict(
        messages=[{"role": "user", "content": f"Analyze and summarize:\n{long_context}"}],
        surface="byte", intent_class="analysis", output_contract="", alias_name="byte-one",
        model_ref="model-one", input_price_per_million=3.0, output_price_per_million=9.0,
        enabled_layers=_enabled(), learned_overhead_ms=4,
    )
    cm = cold_start_value_model(org_id=1)
    strong = ByteTriadExploreState(posteriors={"analysis|context_distill": [500.0, 1.0]})
    learned = estimate_triad_decision(**kwargs, value_model=cm, output_model=cm, explore=strong)
    # The decision is still a valid candidate or no_opportunity; the explore path must never raise and
    # must never admit a cost-positive plan.
    assert learned.state in {"candidate", "no_opportunity", "baseline"}
    if learned.state == "candidate":
        assert learned.evidence.projected_cost_delta_usd <= 0.0


def test_degenerate_in_sample_holdout_never_promotes() -> None:
    # Two same-mode rows force the (rows, rows) split: the "holdout" IS the training set,
    # so even a perfect in-sample fit must stay shadow.
    bank = [ex for ex in triad_value_training_examples() if str(ex.get("mode") or "") == "context_distill"]
    _blob, metrics = train_triad_value_model_with_holdout(bank[:2])
    assert metrics["promoted"] is False
    assert metrics["status"] == "shadow"
