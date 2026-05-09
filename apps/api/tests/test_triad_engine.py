from __future__ import annotations

from byte_triad.engine import build_work_identity, estimate_triad_decision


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


def test_work_class_hash_ignores_determinants_but_tracks_them() -> None:
    first = build_work_identity(
        messages=[{"role": "user", "content": "Summarize revenue for 2026-05-01 from /tmp/a.csv with 42 failures."}],
        intent_class="explanation",
        output_contract="",
        alias_name="byte-one",
        model_ref="model-one",
    )
    second = build_work_identity(
        messages=[{"role": "user", "content": "Summarize revenue for 2026-05-08 from /tmp/b.csv with 53 failures."}],
        intent_class="explanation",
        output_contract="",
        alias_name="byte-one",
        model_ref="model-one",
    )
    assert first["work_class_hash"] == second["work_class_hash"]
    assert first["determinant_hashes"] != second["determinant_hashes"]


def test_triad_gate_passthrough_for_short_novel_prompt() -> None:
    decision = estimate_triad_decision(
        messages=[{"role": "user", "content": "Define Byte request proof."}],
        surface="byte",
        intent_class="short_answer",
        output_contract="",
        alias_name="byte-one",
        model_ref="model-one",
        input_price_per_million=1.0,
        output_price_per_million=2.0,
        enabled_layers=_enabled(),
    )
    assert decision.state == "no_opportunity"
    assert decision.mode == "passthrough"
    assert decision.evidence.byte_added_tokens == 0
    assert decision.layer_plan["response_cache"] is True


def test_triad_gate_full_reuse_candidate() -> None:
    decision = estimate_triad_decision(
        messages=[{"role": "user", "content": "Summarize the stable customer billing policy and refund controls."}],
        surface="byte",
        intent_class="explanation",
        output_contract="",
        alias_name="byte-one",
        model_ref="model-one",
        input_price_per_million=1.0,
        output_price_per_million=2.0,
        enabled_layers=_enabled(),
        exact_cache_candidate=True,
    )
    assert decision.state == "candidate"
    assert decision.mode == "full_reuse"
    assert decision.evidence.projected_cost_delta_usd < 0
    assert decision.evidence.projected_latency_delta_ms < 0


def test_triad_gate_context_distill_uses_request_local_proof_for_long_prompt() -> None:
    long_context = " ".join(f"metric_{index} value {index}" for index in range(900))
    decision = estimate_triad_decision(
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
    assert decision.state == "candidate"
    assert decision.mode == "context_distill"
    assert decision.evidence.certificate_reason == "deterministic request proof"

    certified = estimate_triad_decision(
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
        certificates={
            "context_distill": {
                "certified": True,
                "sample_count": 4,
                "win_count": 4,
                "avg_cost_delta_usd": -0.001,
                "avg_latency_delta_ms": -120,
                "avg_tokens_saved": 500,
                "accuracy_state": "verified",
            }
        },
    )
    assert certified.state == "candidate"
    assert certified.mode == "context_distill"
    assert certified.evidence.projected_tokens_saved > certified.evidence.byte_added_tokens
