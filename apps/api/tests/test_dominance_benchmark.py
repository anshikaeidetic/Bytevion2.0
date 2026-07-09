from __future__ import annotations

from types import SimpleNamespace

from byte_api.byte_utils import OPTIMIZATION_FIELDS, PROOF_OPTIMIZATION_FIELDS, RETIRED_OPTIMIZATION_KEYS
from byte_api.dominance_benchmark import (
    _aggregate_quality,
    _benchmark_accuracy_lift_pct,
    _benchmark_attribution,
    _benchmark_gate_status,
    _direct_overrides,
    _dominance_benchmark_prompts,
    _measured_sample,
    _optimized_overrides,
    _sample_tokens_saved,
    _scenario_matrix,
    evaluate_answer_quality,
)
from byte_api.schemas import ChatRequest

_JSON_STATUS_SCHEMA = '{"type":"object","properties":{"status":{"enum":["ok","error"]}},"required":["status"]}'


def _cheaper_faster_byte_metrics(**overrides):
    metrics = {
        "cost_usd": 0.001,
        "latency_ms": 20,
        "tokens_in": 10,
        "tokens_out": 8,
        "ttft_ms": 5,
        "provider_call_skipped": True,
        "verifier_receipt_status": "held",
        "output_contract_status": "prepared",
    }
    metrics.update(overrides)
    return metrics


def _pricier_slower_direct_metrics(**overrides):
    metrics = {"cost_usd": 0.01, "latency_ms": 200, "tokens_in": 50, "tokens_out": 40, "ttft_ms": 50}
    metrics.update(overrides)
    return metrics


def test_accuracy_lift_uses_verifier_confidence_when_direct_is_already_high_quality() -> None:
    result = _benchmark_accuracy_lift_pct(
        prompt="Return JSON with keys summary and risks.",
        direct_content='{"summary":"Byte cache reduces latency","risks":[]}',
        byte_content='{"summary":"Byte cache reduces latency","risks":[]}',
        byte_metrics={"verifier_receipt_status": "held", "output_contract_status": "prepared"},
    )

    assert result["method"] == "parity_no_regression"
    assert result["accuracy_lift_pct"] == 0.0
    assert result["no_regression"] is True


def test_dominance_gate_requires_cost_latency_accuracy_and_measured_opportunity() -> None:
    failed = _benchmark_gate_status(
        {
            "cost_reduction_pct": 24.9,
            "latency_reduction_pct": 20.0,
            "accuracy_lift_pct": 20.0,
            "dominance_pass_rate": 0.95,
            "quality_pass_rate": 0.95,
            "eligible_sample_count": 1,
        }
    )
    passed = _benchmark_gate_status(
        {
            "cost_reduction_pct": 25.0,
            "latency_reduction_pct": 20.0,
            "accuracy_lift_pct": 20.0,
            "dominance_pass_rate": 0.95,
            "quality_pass_rate": 0.95,
            "eligible_sample_count": 1,
        }
    )

    assert failed["passed"] is False
    assert "cost" in failed["failed"]
    assert passed["passed"] is True

    no_opportunity = _benchmark_gate_status({"cost_reduction_pct": 30.0, "latency_reduction_pct": 25.0, "accuracy_lift_pct": 0.0, "eligible_sample_count": 0})
    assert "optimization_opportunity" in no_opportunity["failed"]


def test_dominance_gate_rejects_measured_verifier_regression() -> None:
    result = _benchmark_gate_status(
        {
            "cost_reduction_pct": 30.0,
            "latency_reduction_pct": 25.0,
            "measured_accuracy_lift_pct": -1.0,
            "verifier_regression_count": 1,
        }
    )

    assert result["passed"] is False
    assert {"accuracy", "verifier_regression"} <= set(result["failed"])


def test_client_smoke_is_bounded_and_respects_selected_scenario() -> None:
    payload = SimpleNamespace(suite="client_smoke", sample_prompts=[], workload_family=None, same_model=False, preset="lowest_latency", mode=None)

    assert len(_dominance_benchmark_prompts(payload)) <= 8
    assert _scenario_matrix(payload, "balanced") == [(False, "lowest_latency")]

    custom = SimpleNamespace(suite="client_smoke", sample_prompts=["first", "second", "first"], workload_family=None)
    custom_rows = _dominance_benchmark_prompts(custom)
    assert [row["prompt"] for row in custom_rows] == ["first", "second", "first"]
    assert [row["family"] for row in custom_rows] == ["custom_1", "custom_2", "custom_1"]


def test_direct_baseline_disables_every_request_optimization() -> None:
    overrides = _direct_overrides("hybrid")
    for key in set(OPTIMIZATION_FIELDS) | set(PROOF_OPTIMIZATION_FIELDS):
        assert getattr(overrides, key) is False


def test_benchmark_overrides_match_preset_runtime_behavior() -> None:
    reliability = _optimized_overrides(True, "reliability_first", "normal")
    assert reliability.context_distill is False
    assert reliability.output_bound is False
    assert reliability.semantic_reuse is False
    assert reliability.claim_level_cascade is False

    lowest_latency = _optimized_overrides(False, "lowest_latency", "hybrid")
    assert lowest_latency.context_distill is False
    assert lowest_latency.output_bound is True
    assert lowest_latency.code_delta is True
    assert lowest_latency.claim_level_cascade is False

    maximum = _optimized_overrides(False, "maximum", "hybrid")
    for key in set(OPTIMIZATION_FIELDS) - RETIRED_OPTIMIZATION_KEYS:
        if key not in {"routing", "multi_model_routing", "provider_fallback"}:
            assert getattr(maximum, key) is True


def test_aggregate_quality_never_masks_a_non_pass_state() -> None:
    assert _aggregate_quality(["quality_held", "failed_verification"]) == "failed_verification"
    assert _aggregate_quality(["quality_held", "provider_not_reported"]) == "review"


def test_benchmark_attribution_carries_byte_methods_fields() -> None:
    attribution = _benchmark_attribution(
        {
            "provider_call_skipped": True,
            "method_ids": ["method:verified_output_prediction_response_reuse"],
            "method_family": "Verified output prediction and response reuse",
            "opportunity_state": "won",
            "quality_gate_state": "quality_held",
        },
        12,
    )
    assert attribution["cache_hit"] is True
    assert attribution["method_ids"] == ["method:verified_output_prediction_response_reuse"]
    assert attribution["method_family"] == "Verified output prediction and response reuse"
    assert attribution["opportunity_state"] == "won"


def test_measured_sample_accepts_runtime_same_model_savings_alias() -> None:
    sample = _measured_sample(
        "Return JSON with keys summary and risks for Byte cache savings.",
        '{"summary":"Byte cache saves cost","risks":[]}',
        {"cost_usd": 0.004, "latency_ms": 120, "tokens_in": 80, "tokens_out": 20, "ttft_ms": 40},
        '{"summary":"Byte cache saves cost","risks":[]}',
        {
            "cost_usd": 0.0,
            "latency_ms": 20,
            "tokens_in": 0,
            "tokens_out": 0,
            "ttft_ms": 5,
            "single_model_savings_usd": 0.004,
            "provider_call_skipped": True,
            "verifier_receipt_status": "held",
            "output_contract_status": "prepared",
        },
    )

    assert sample["same_model_savings_usd"] == 0.004
    assert sample["multi_model_savings_usd"] == 0.0


def test_evaluate_answer_quality_fails_wrong_arithmetic_with_real_verifier() -> None:
    request = ChatRequest(model="m", messages=[{"role": "user", "content": "What is 2+2? Give the equation."}])

    good = evaluate_answer_quality(request=request, content="The answer is 2+2=4.")
    bad = evaluate_answer_quality(request=request, content="The answer is 2+2=5.")

    assert good["passed"] is True
    assert good["verifier_failed"] is False
    assert bad["passed"] is False
    assert bad["verifier_failed"] is True
    assert bad["state"] == "failed_verification"
    assert any(f.get("keyword") == "arithmetic" for f in bad["failures"])


def test_evaluate_answer_quality_fails_bad_enum_json_against_contract() -> None:
    request = ChatRequest(
        model="m",
        messages=[{"role": "user", "content": "Return JSON with status."}],
        metadata={"output_contract": _JSON_STATUS_SCHEMA},
    )

    bad = evaluate_answer_quality(request=request, content='{"status": "banana"}', output_contract=_JSON_STATUS_SCHEMA)
    good = evaluate_answer_quality(request=request, content='{"status": "ok"}', output_contract=_JSON_STATUS_SCHEMA)

    assert bad["passed"] is False
    assert bad["verifier_failed"] is True
    assert any(f.get("keyword") == "enum" for f in bad["failures"])
    assert good["passed"] is True


def test_real_verifier_failure_is_not_scored_dominant_even_when_cheaper_and_faster() -> None:
    # Byte lane is strictly cheaper AND faster, but the answer is arithmetically wrong: the real
    # verifier must veto dominance and the quality state must be non-passing.
    sample = _measured_sample(
        "What is 2+2? Give the equation.",
        "The answer is 2+2=4.",
        _pricier_slower_direct_metrics(),
        "The answer is 2+2=5.",
        _cheaper_faster_byte_metrics(),
        metadata={"benchmark_family": "numeric_reasoning"},
    )

    assert sample["accuracy"]["byte_verifier_failed"] is True
    assert sample["quality"] not in {"quality_held", "quality_improved", "passed_verification"}
    assert sample["dominance"] != "dominant"
    # The measured lift reflects the real-verifier regression and stays non-positive.
    assert sample["accuracy"]["measured_accuracy_lift_pct"] <= 0.0
    assert sample["accuracy"]["accuracy_lift_pct"] <= 0.0
    assert sample["accuracy"]["method"] == "measured_verifier_fail"


def test_proxy_cannot_mask_a_real_verifier_failure() -> None:
    # Direct returns valid JSON and Byte returns structurally-JSON-shaped output with a "held"
    # receipt + "prepared" contract: the term/shape PROXY rewards this to +20% (its risk-confidence
    # lift). But Byte's JSON violates the schema enum, so the real verifier fails the byte lane. The
    # proxy must NOT be allowed to push the lift positive or restore dominance.
    direct_json = '{"status": "ok"}'
    byte_json = '{"status": "banana"}'
    proxy = _benchmark_accuracy_lift_pct(
        prompt="Return JSON with status.",
        direct_content=direct_json,
        byte_content=byte_json,
        byte_metrics={"verifier_receipt_status": "held", "output_contract_status": "prepared"},
    )
    sample = _measured_sample(
        "Return JSON with status.",
        direct_json,
        _pricier_slower_direct_metrics(),
        byte_json,
        _cheaper_faster_byte_metrics(),
        metadata={"benchmark_family": "structured_output", "output_contract": _JSON_STATUS_SCHEMA},
    )

    assert proxy["accuracy_lift_pct"] == 0.0  # the honest proxy no longer invents a lift on this already-ceiling lane
    assert sample["accuracy"]["proxy_accuracy_lift_pct"] == proxy["accuracy_lift_pct"]
    assert sample["accuracy"]["byte_verifier_failed"] is True
    assert sample["accuracy"]["accuracy_lift_pct"] <= 0.0  # but the real fail wins
    assert sample["accuracy"]["method"] == "measured_verifier_fail"
    assert sample["dominance"] != "dominant"


def test_clean_cheaper_faster_byte_lane_is_dominant() -> None:
    sample = _measured_sample(
        "What is 2+2? Give the equation.",
        "The answer is 2+2=4.",
        _pricier_slower_direct_metrics(),
        "The answer is 2+2=4.",
        _cheaper_faster_byte_metrics(),
        metadata={"benchmark_family": "numeric_reasoning"},
    )

    assert sample["accuracy"]["byte_verifier_passed"] is True
    assert sample["quality"] == "quality_held"
    assert sample["dominance"] == "dominant"


def test_measured_sample_labels_provider_and_family() -> None:
    sample = _measured_sample(
        "Say hello in one sentence.",
        "Hello there, great to meet you.",
        _pricier_slower_direct_metrics(provider="byte_messages", selected_alias="anthropic:opus"),
        "Hello there, great to meet you.",
        _cheaper_faster_byte_metrics(provider="byte_compatible", selected_alias="openai:gpt"),
        metadata={"benchmark_family": "client_smoke"},
    )

    provider = sample["provider"]
    assert provider["family"] == "client_smoke"
    assert provider["byte_provider"] == "byte_compatible"
    assert provider["direct_provider"] == "byte_messages"
    assert provider["byte_alias"] == "openai:gpt"


def test_reasoning_token_delta_is_credited_additively_and_never_negative() -> None:
    direct = _pricier_slower_direct_metrics(tokens_in=50, reasoning_tokens=400)
    byte = _cheaper_faster_byte_metrics(tokens_in=10, reasoning_tokens=120)

    saved = _sample_tokens_saved(direct, byte)

    # input floor (50 - 10 = 40) PLUS measured reasoning delta (400 - 120 = 280).
    assert saved == 40 + 280

    # When Byte spends MORE reasoning tokens the delta floors at 0 and never erodes the input floor.
    byte_heavy = _cheaper_faster_byte_metrics(tokens_in=10, reasoning_tokens=900)
    assert _sample_tokens_saved(direct, byte_heavy) == 40

    # With no reasoning telemetry the value equals today's input-only figure (never-worse floor).
    assert (
        _sample_tokens_saved(
            _pricier_slower_direct_metrics(tokens_in=50),
            _cheaper_faster_byte_metrics(tokens_in=10),
        )
        == 40
    )
