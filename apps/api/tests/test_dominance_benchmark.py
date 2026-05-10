from __future__ import annotations

from byte_api.dominance_benchmark import _benchmark_accuracy_lift_pct, _benchmark_gate_status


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
