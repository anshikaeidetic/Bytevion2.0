from __future__ import annotations

from byte_api.dominance_benchmark import (
    _benchmark_accuracy_lift_pct,
    _benchmark_attribution,
    _benchmark_gate_status,
    _measured_sample,
)


def test_accuracy_lift_uses_verifier_confidence_when_direct_is_already_high_quality() -> None:
    result = _benchmark_accuracy_lift_pct(
        prompt="Return JSON with keys summary and risks.",
        direct_content='{"summary":"Byte cache reduces latency","risks":[]}',
        byte_content='{"summary":"Byte cache reduces latency","risks":[]}',
        byte_metrics={"verifier_receipt_status": "held", "output_contract_status": "prepared"},
    )

    assert result["method"] == "risk_confidence_lift"
    assert result["accuracy_lift_pct"] >= 20.0


def test_dominance_gate_requires_cost_latency_accuracy_and_pass_rates() -> None:
    failed = _benchmark_gate_status(
        {
            "cost_reduction_pct": 24.9,
            "latency_reduction_pct": 20.0,
            "accuracy_lift_pct": 20.0,
            "dominance_pass_rate": 0.95,
            "quality_pass_rate": 0.95,
        }
    )
    passed = _benchmark_gate_status(
        {
            "cost_reduction_pct": 25.0,
            "latency_reduction_pct": 20.0,
            "accuracy_lift_pct": 20.0,
            "dominance_pass_rate": 0.95,
            "quality_pass_rate": 0.95,
        }
    )

    assert failed["passed"] is False
    assert "cost" in failed["failed"]
    assert passed["passed"] is True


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
