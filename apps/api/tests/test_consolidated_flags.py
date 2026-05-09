from __future__ import annotations

from byte_api.byte_utils import (
    OPTIMIZATION_FIELDS,
    OPTIMIZATION_LEGACY_MAP,
    PROOF_OPTIMIZATION_FIELDS,
    translate_legacy_flags,
)


def test_all_legacy_flags_map_to_canonical() -> None:
    for legacy_key, canonical_key in OPTIMIZATION_LEGACY_MAP.items():
        assert canonical_key in OPTIMIZATION_FIELDS or canonical_key in PROOF_OPTIMIZATION_FIELDS, f"Legacy {legacy_key} maps to missing canonical {canonical_key}"


def test_translate_legacy_flags_noop_on_canonical() -> None:
    flags = {"routing": True, "compression": False, "context_distill": True}
    result = translate_legacy_flags(flags)
    assert result["routing"] is True
    assert result["compression"] is False
    assert result["context_distill"] is True


def test_translate_legacy_flags_remapping() -> None:
    flags = {
        "recursive_context": True,
        "context_graph": True,
        "dependency_context": True,
        "edit_delta": False,
        "tool_gate": True,
        "quality_gate": True,
    }
    result = translate_legacy_flags(flags)
    assert result["context_distill"] is True
    assert result["prediction_prepared_tokens"] is False
    assert result["tool_contract_gate"] is True
    assert result["quality_guard"] is True
    assert "recursive_context" not in result
    assert "context_graph" not in result
    assert "dependency_context" not in result
    assert "edit_delta" not in result
    assert "tool_gate" not in result
    assert "quality_gate" not in result


def test_translate_legacy_flags_mixed_legacy_and_canonical() -> None:
    flags = {"context_distill": False, "recursive_context": True}
    result = translate_legacy_flags(flags)
    assert result["context_distill"] is True


def test_translate_legacy_flags_preserves_unknown() -> None:
    flags = {"routing": True, "unknown_flag": "value"}
    result = translate_legacy_flags(flags)
    assert result["unknown_flag"] == "value"


def test_optimization_fields_has_all_new_flags() -> None:
    new_flags = [
        "context_distill",
        "rag_budget_controller",
        "tool_contract_gate",
        "output_bound",
        "repair_not_retry",
        "savings_ledger",
        "gateway_slo_scheduler",
        "batch_offline",
        "work_graph",
        "answer_change_detector",
        "claim_level_cascade",
        "deterministic_verifier",
        "reasoning_budget_gate",
        "prediction_prepared_tokens",
    ]
    for flag in new_flags:
        assert flag in OPTIMIZATION_FIELDS or flag in PROOF_OPTIMIZATION_FIELDS, f"Missing flag: {flag}"
