from __future__ import annotations

from byte_work_graph.engine import ByteClaim, build_claim
from byte_answer_change.engine import ByteChangeReport
from byte_reasoning.engine import ByteReasoningBudget, compute_reasoning_budget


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