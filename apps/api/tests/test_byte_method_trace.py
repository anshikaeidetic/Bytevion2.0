from __future__ import annotations

import pytest
from byte_api.byte_method_trace import (
    METHOD_FAMILY_DEFS,
    build_byte_method_trace,
    byte_method_catalog,
    byte_method_summary,
)


def test_byte_method_catalog_is_byte_native() -> None:
    catalog = byte_method_catalog()
    summary = byte_method_summary()
    assert summary["total_methods"] == 10
    assert summary["implemented_methods"] == 10
    assert len(catalog) == 10
    assert {item["id"] for item in catalog} == {item["id"] for item in METHOD_FAMILY_DEFS}
    assert all(item["runtime_policy"].startswith("Byte ") for item in catalog)


@pytest.mark.parametrize(
    ("values", "family", "active_key"),
    [
        ({"context_tokens_saved": 64}, "Budget-aware prompt and context planning", "prompt_distill"),
        ({"response_reuse": {"kind": "semantic"}, "semantic_hit_tokens": 64}, "Adaptive semantic cache admission", "semantic_reuse"),
        ({"router_profile": "auto", "routing_savings_usd": 0.01}, "Accuracy-preserving cascades and lookahead routing", "route_decision"),
        ({"verifier_receipt_status": "held", "repair_attempts": 1}, "Verifier-gated shortcut execution", "verifier_receipt"),
        ({"output_tokens_avoided": 128, "output_contract_status": "shaped"}, "Output budget and structure control", "output_cap"),
        ({"cacheable_prefix_tokens": 256, "provider_cached_tokens": 256}, "Provider-cache and prefix alignment", "provider_prefix_cache"),
        ({"rag_budget_status": "optimized", "retrieval_tokens_saved": 400}, "Tool/RAG spend elimination", "rag_budget"),
        ({"provider_call_skipped": True, "exact_hit_tokens": 120}, "Verified output prediction and response reuse", "cache_hit"),
        ({"coalesced_requests": 3, "slo_class": "interactive"}, "Request batching and scheduling", "request_coalescing"),
        ({"optimizations": {"salvage_state": "accepted_patched"}}, "Verified draft salvage", "draft_salvage"),
    ],
)
def test_every_byte_method_family_has_executable_trace_path(values: dict[str, object], family: str, active_key: str) -> None:
    trace = build_byte_method_trace(
        {
            "latency_ms": 700,
            "actual_latency_delta_ms": -100,
            "raw_cost_usd": 0.01,
            "byte_cost_usd": 0.006,
            "quality_gate_state": "quality_held",
            **values,
        }
    )
    assert family in trace["attribution"]["method_families"]
    assert active_key in trace["attribution"]["active"]
    assert trace["opportunity_state"] == "won"
    assert trace["method_ids"]


def test_no_opportunity_is_honest_and_does_not_create_fake_savings() -> None:
    trace = build_byte_method_trace(
        {
            "latency_ms": 300,
            "actual_latency_delta_ms": 0,
            "raw_cost_usd": 0.01,
            "byte_cost_usd": 0.01,
            "quality_gate_state": "quality_held",
            "triad_state": "no_opportunity",
            "triad_reason": "short unique prompt had no safe reuse or reduction",
        }
    )
    assert trace["opportunity_state"] == "no_opportunity"
    assert trace["method_ids"] == []
    assert trace["cost_reduction_pct"] == 0.0
    assert trace["latency_reduction_pct"] == 0.0
    assert trace["discard_reason"] == "short unique prompt had no safe reuse or reduction"


def test_signed_savings_split_is_preserved_for_same_and_multi_model() -> None:
    trace = build_byte_method_trace(
        {
            "provider_call_skipped": True,
            "latency_ms": 100,
            "actual_latency_delta_ms": -200,
            "raw_cost_usd": 0.02,
            "byte_cost_usd": 0.01,
            "single_model_savings_usd": 0.01,
            "routing_savings_usd": 0.004,
            "quality_gate_state": "quality_held",
        }
    )
    assert trace["cost_reduction_pct"] == 50.0
    assert trace["latency_reduction_pct"] == pytest.approx(66.67, abs=0.01)
    assert trace["same_model_savings_usd"] == 0.01
    assert trace["multi_model_savings_usd"] == 0.004
    assert "method:verified_output_prediction_response_reuse" in trace["method_ids"]


def test_trace_accepts_public_same_model_savings_field() -> None:
    trace = build_byte_method_trace(
        {
            "same_model_savings_usd": 0.007,
            "raw_cost_usd": 0.02,
            "byte_cost_usd": 0.013,
            "quality_gate_state": "quality_held",
        }
    )
    assert trace["same_model_savings_usd"] == 0.007


def test_method_family_catalog_has_unique_ids() -> None:
    ids = [item["id"] for item in METHOD_FAMILY_DEFS]
    assert len(ids) == len(set(ids))
