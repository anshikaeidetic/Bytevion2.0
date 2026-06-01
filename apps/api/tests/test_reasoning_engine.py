from __future__ import annotations

from byte_answer_change.engine import ByteChangeReport
from byte_reasoning.engine import (
    _score_difficulty,
    byte_reasoning_difficulty,
    compute_reasoning_budget,
)
from byte_work_graph.engine import ByteClaim, build_claim


def _make_claim(claim_type: str, content: str = "test") -> ByteClaim:
    return build_claim(
        content=content,
        claim_type=claim_type,
        source_hashes=["h1"],
        output_contract=None,
        created_at="2025-01-01T00:00:00Z",
    )


def test_compute_reasoning_budget_easy_intent() -> None:
    messages = [{"role": "user", "content": "What is 2+2?"}]
    budget = compute_reasoning_budget(
        messages=messages,
        intent_class="conversation",
        model_max_tokens=4096,
    )
    assert budget.intent_class == "conversation"
    assert budget.difficulty_score < 0.5
    assert budget.max_reasoning_tokens < 4096


def test_compute_reasoning_budget_hard_intent() -> None:
    messages = [{"role": "user", "content": "Implement a distributed cache system with replication"}]
    budget = compute_reasoning_budget(
        messages=messages,
        intent_class="full_generation",
        model_max_tokens=8192,
    )
    assert budget.intent_class == "full_generation"
    assert budget.difficulty_score >= 0.7
    assert budget.max_reasoning_tokens > 2048


def test_compute_reasoning_budget_with_code_blocks() -> None:
    messages = [{"role": "user", "content": "Fix this:\n```python\ndef broken():\n    pass\n```"}]
    budget = compute_reasoning_budget(
        messages=messages,
        intent_class="code_edit",
        model_max_tokens=4096,
    )
    assert budget.difficulty_score > 0.3


def test_compute_reasoning_budget_with_claims() -> None:
    claims = [
        _make_claim("decision", "implement the feature"),
        _make_claim("constraint", "must be fast"),
        _make_claim("fact", "42.5"),
    ]
    budget = compute_reasoning_budget(
        messages=[{"role": "user", "content": "Implement the feature"}],
        intent_class="full_generation",
        claims=claims,
        model_max_tokens=4096,
    )
    assert len(budget.claim_budgets) == 3


def test_compute_reasoning_budget_with_change_report() -> None:
    claims = [
        _make_claim("decision", "implement feature"),
        _make_claim("constraint", "must be fast"),
    ]
    change_report = ByteChangeReport(
        same_work_class=True,
        changed_variables=[],
        invalidated_claims=[],
        safe_to_reuse=[claims[0].claim_id],
        required_model_work=[claims[1].claim_id],
        reuse_savings_estimate=50.0,
        fingerprint_match_score=0.8,
    )
    budget_with_reuse = compute_reasoning_budget(
        messages=[{"role": "user", "content": "Implement feature v2"}],
        intent_class="full_generation",
        claims=claims,
        change_report=change_report,
        model_max_tokens=8192,
    )
    budget_no_reuse = compute_reasoning_budget(
        messages=[{"role": "user", "content": "Implement feature v2"}],
        intent_class="full_generation",
        claims=claims,
        change_report=None,
        model_max_tokens=8192,
    )
    assert budget_with_reuse.max_reasoning_tokens <= budget_no_reuse.max_reasoning_tokens


def test_claim_budget_prioritizes_required_work() -> None:
    claims = [
        _make_claim("decision", "implement feature"),
        _make_claim("constraint", "must be fast"),
    ]
    change_report = ByteChangeReport(
        same_work_class=True,
        changed_variables=[],
        invalidated_claims=[],
        safe_to_reuse=[],
        required_model_work=[claims[0].claim_id],
        reuse_savings_estimate=0.0,
        fingerprint_match_score=0.5,
    )
    budget = compute_reasoning_budget(
        messages=[{"role": "user", "content": "Implement feature"}],
        intent_class="full_generation",
        claims=claims,
        change_report=change_report,
        model_max_tokens=4096,
    )
    required_budget = next(b for b in budget.claim_budgets if b["claim_id"] == claims[0].claim_id)
    other_budget = next(b for b in budget.claim_budgets if b["claim_id"] == claims[1].claim_id)
    assert required_budget["priority"] > other_budget["priority"]


def test_convergence_threshold_increases_with_difficulty() -> None:
    easy = compute_reasoning_budget(
        messages=[{"role": "user", "content": "Hello"}],
        intent_class="conversation",
        model_max_tokens=4096,
    )
    hard = compute_reasoning_budget(
        messages=[{"role": "user", "content": "Implement a full distributed system with redundancy"}],
        intent_class="full_generation",
        model_max_tokens=4096,
    )
    assert hard.convergence_threshold >= easy.convergence_threshold


def test_canonical_difficulty_returns_score_and_feature_vector() -> None:
    messages = [
        {
            "role": "user",
            "content": "Prove the theorem using induction.\n```python\nx=1\n```\nIt must be exactly right. Why? How?",
        }
    ]
    score, features = byte_reasoning_difficulty(messages, "analysis")
    assert 0.0 <= score <= 1.0
    # The feature vector is the extensible superset suitable for a future learned policy.
    expected_keys = {
        "intent_class",
        "intent_base",
        "total_tokens",
        "last_user_tokens",
        "code_fence_count",
        "question_count",
        "imperative_verb_count",
        "hard_term_count",
        "simple_term",
        "lookup_term",
        "format_conversion",
        "multi_step",
        "constraint_count",
        "negation_count",
        "is_trivial",
        "score",
    }
    assert expected_keys <= set(features)
    assert features["intent_class"] == "analysis"
    assert features["code_fence_count"] == 1
    assert features["question_count"] == 2
    assert features["hard_term_count"] >= 1
    assert features["constraint_count"] >= 1
    assert abs(features["score"] - score) < 1e-6


def test_score_difficulty_delegates_to_canonical_estimator() -> None:
    messages = [{"role": "user", "content": "Design a fault-tolerant consensus protocol"}]
    assert _score_difficulty(messages, "full_generation") == byte_reasoning_difficulty(messages, "full_generation")[0]


def test_budget_exposes_difficulty_features_from_same_estimator() -> None:
    messages = [{"role": "user", "content": "Implement a distributed cache with replication"}]
    budget = compute_reasoning_budget(
        messages=messages,
        intent_class="full_generation",
        model_max_tokens=8192,
    )
    score, features = byte_reasoning_difficulty(messages, "full_generation")
    assert budget.difficulty_score == score
    assert budget.difficulty_features == features


def test_trivial_prompt_has_trivial_feature_flag() -> None:
    score, features = byte_reasoning_difficulty([{"role": "user", "content": "hi"}], "conversation")
    assert features["is_trivial"] == 1
    assert score < 0.15