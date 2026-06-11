from __future__ import annotations

from byte_api.byte_utils import (
    OPTIMIZATION_FIELDS,
    OPTIMIZATION_LEGACY_MAP,
    approx_tokens,
    byte_dominance_status,
    normalize_quality_gate_state,
    prompt_hash,
    semantic_terms,
    term_similarity,
    translate_legacy_flags,
    usage_count,
)


def test_approx_tokens_empty() -> None:
    assert approx_tokens("") == 0


def test_approx_tokens_basic() -> None:
    assert approx_tokens("hello world") >= 2


def test_prompt_hash_deterministic() -> None:
    assert prompt_hash("abc") == prompt_hash("abc")


def test_prompt_hash_different_inputs() -> None:
    assert prompt_hash("abc") != prompt_hash("xyz")


def test_prompt_hash_length() -> None:
    assert len(prompt_hash("test")) == 16
    assert len(prompt_hash("test", length=32)) == 32


def test_semantic_terms_basic() -> None:
    terms = semantic_terms("Implement a sorting algorithm")
    assert "implement" in terms
    assert "sorting" in terms
    assert "algorithm" in terms


def test_semantic_terms_stops_removed() -> None:
    terms = semantic_terms("This is just a test about the thing")
    assert "this" not in terms
    assert "about" not in terms


def test_semantic_terms_limit() -> None:
    long_text = " ".join(f"word{i}" for i in range(200))
    terms = semantic_terms(long_text, limit=10)
    assert len(terms) <= 10


def test_term_similarity_identical() -> None:
    terms = ["hello", "world"]
    assert term_similarity(terms, terms) == 1.0


def test_term_similarity_disjoint() -> None:
    assert term_similarity(["a", "b"], ["c", "d"]) == 0.0


def test_term_similarity_partial() -> None:
    left = ["a", "b", "c"]
    right = ["b", "c", "d"]
    result = term_similarity(left, right)
    assert 0.0 < result < 1.0


def test_term_similarity_empty() -> None:
    assert term_similarity([], ["a"]) == 0.0
    assert term_similarity(["a"], []) == 0.0


def test_usage_count_basic() -> None:
    assert usage_count({"prompt_tokens": 100}, "prompt_tokens") == 100


def test_usage_count_fallback_keys() -> None:
    assert usage_count({"input_tokens": 50}, "prompt_tokens", "input_tokens") == 50


def test_usage_count_none_source() -> None:
    assert usage_count(None, "prompt_tokens") == 0


def test_usage_count_string_value() -> None:
    assert usage_count({"prompt_tokens": "42"}, "prompt_tokens") == 42


def test_usage_count_negative() -> None:
    assert usage_count({"prompt_tokens": -5}, "prompt_tokens") == 0


def test_normalize_quality_gate_state_pass() -> None:
    assert normalize_quality_gate_state("quality_held") == "quality_held"


def test_normalize_quality_gate_state_passed_basic() -> None:
    assert normalize_quality_gate_state("passed_basic") == "quality_held"


def test_normalize_quality_gate_state_review() -> None:
    assert normalize_quality_gate_state("needs_review") == "review"
    assert normalize_quality_gate_state("review_required") == "review"


def test_normalize_quality_gate_state_unknown() -> None:
    assert normalize_quality_gate_state("something_else") == "not_measured"


def test_normalize_quality_gate_state_none() -> None:
    assert normalize_quality_gate_state(None) == "not_measured"


def test_byte_dominance_status_dominant() -> None:
    assert byte_dominance_status(-0.01, -100, "quality_held") == "dominant"


def test_byte_dominance_status_regressed() -> None:
    assert byte_dominance_status(0.01, 100, "failed_guard") == "regressed"


def test_byte_dominance_status_partial() -> None:
    assert byte_dominance_status(-0.005, 50, "quality_held") == "partial"


def test_byte_dominance_status_neutral() -> None:
    assert byte_dominance_status(0.0, 0, "quality_held") == "neutral"


def test_byte_dominance_status_soft_miss_is_not_regressed() -> None:
    # A soft verification miss (or needs-review) on a cheaper+faster, usable answer is a
    # partial win -- "regressed" is reserved for unusable output (failed_guard) or a true
    # cost+latency loss. This is what stops a clear cost/latency win from being mislabeled.
    assert byte_dominance_status(-0.01, -100, "failed_verification") == "partial"
    assert byte_dominance_status(-0.01, -100, "review") == "partial"
    assert byte_dominance_status(0.01, 100, "failed_verification") == "regressed"
    assert byte_dominance_status(0.0, 0, "failed_verification") == "neutral"


def test_translate_legacy_flags_recursive_context() -> None:
    result = translate_legacy_flags({"recursive_context": True, "compression": True})
    assert "context_distill" in result
    assert result["context_distill"] is True
    assert "recursive_context" not in result


def test_translate_legacy_flags_edit_delta() -> None:
    result = translate_legacy_flags({"edit_delta": True})
    assert result.get("prediction_prepared_tokens") is True
    assert "edit_delta" not in result


def test_translate_legacy_flags_tool_gate() -> None:
    result = translate_legacy_flags({"tool_gate": False})
    assert result.get("tool_contract_gate") is False
    assert "tool_gate" not in result


def test_translate_legacy_flags_quality_gate() -> None:
    result = translate_legacy_flags({"quality_gate": True})
    assert result.get("quality_guard") is True
    assert "quality_gate" not in result


def test_translate_legacy_flags_preserves_canonical() -> None:
    result = translate_legacy_flags({"context_distill": True, "recursive_context": False})
    assert result["context_distill"] is False


def test_optimization_fields_contains_new_flags() -> None:
    assert "work_graph" in OPTIMIZATION_FIELDS
    assert "answer_change_detector" in OPTIMIZATION_FIELDS
    assert "deterministic_verifier" in OPTIMIZATION_FIELDS
    assert "reasoning_governor" in OPTIMIZATION_FIELDS
    assert "typed_context" in OPTIMIZATION_FIELDS


def test_optimization_legacy_map_covers_all_legacy() -> None:
    expected_legacy = {
        "recursive_context",
        "context_graph",
        "dependency_context",
        "deep_context",
        "edit_delta",
        "code_delta",
        "tool_gate",
        "tool_contract",
        "output_contract",
        "reasoning_governor",
        "quality_gate",
        "reasoning_intelligence",
    }
    assert set(OPTIMIZATION_LEGACY_MAP.keys()) == expected_legacy


def test_canonical_text_shared_key_semantics() -> None:
    # Shared canonical key for the governor claim canonicalizer and session replay:
    # byte-identical to the locals it replaced, so derived hashes are unchanged.
    from byte_api.byte_utils import canonical_text

    assert canonical_text("  Hello   WORLD \n\t twice  ") == "hello world twice"
    assert canonical_text("") == ""
    assert canonical_text(None) == ""  # type: ignore[arg-type]
    assert canonical_text("already canonical") == "already canonical"
