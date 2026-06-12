from __future__ import annotations

from byte_api.request_metrics import build_layer_deltas
from byte_reasoning.engine import (
    _score_difficulty,
    compute_reasoning_budget,
    difficulty_level,
)


def _messages(user_text: str, role: str = "user") -> list[dict]:
    return [{"role": role, "content": user_text}]


def _multi_messages(*pairs: tuple[str, str]) -> list[dict]:
    return [{"role": role, "content": text} for role, text in pairs]


def test_trivial_greeting_very_low_difficulty() -> None:
    score = _score_difficulty(_messages("hi"), "conversation")
    assert score < 0.15
    assert difficulty_level(score) <= 2


def test_trivial_thank_you() -> None:
    score = _score_difficulty(_messages("thanks!"), "conversation")
    assert score < 0.15


def test_greeting_pattern() -> None:
    score = _score_difficulty(_messages("good morning"), "conversation")
    assert score < 0.15


def test_simple_lookup_low_difficulty() -> None:
    score = _score_difficulty(_messages("What is Python?"), "short_answer")
    assert score < 0.4
    assert difficulty_level(score) <= 4


def test_yes_no_question() -> None:
    score = _score_difficulty(_messages("Is Python compiled? yes or no"), "short_answer")
    assert score < 0.3


def test_format_conversion_moderate() -> None:
    score = _score_difficulty(_messages("Convert this JSON to YAML"), "code_edit")
    assert score < 0.6
    assert difficulty_level(score) <= 6


def test_code_edit_with_block_medium_difficulty() -> None:
    score = _score_difficulty(
        _messages("Fix this:\n```python\ndef broken():\n    return None\n```"),
        "code_edit",
    )
    assert 0.3 < score < 0.8


def test_hard_reasoning_high_difficulty() -> None:
    score = _score_difficulty(
        _messages("Prove that this algorithm has O(n log n) time complexity using induction"),
        "analysis",
    )
    assert score > 0.6
    assert difficulty_level(score) >= 7


def test_multiple_hard_terms_boost() -> None:
    score_single = _score_difficulty(
        _messages("Discuss the theorem"),
        "analysis",
    )
    score_multi = _score_difficulty(
        _messages("Prove the theorem using induction and analyze algorithm complexity with dynamic programming"),
        "analysis",
    )
    assert score_multi > score_single


def test_multi_step_indicators_boost() -> None:
    score = _score_difficulty(
        _messages("First analyze the problem, then implement the solution, finally write tests"),
        "full_generation",
    )
    assert score > 0.6


def test_constraint_terms_boost() -> None:
    score_without = _score_difficulty(
        _messages("Write a function"),
        "code_edit",
    )
    score_with = _score_difficulty(
        _messages("Write a function that must be exactly 10 lines, strictly typed, required to handle all edge cases precisely"),
        "code_edit",
    )
    assert score_with > score_without


def test_negation_complexity_boost() -> None:
    score = _score_difficulty(
        _messages("Implement this but not with recursion, except when the depth is limited, unless the data is sorted"),
        "code_edit",
    )
    assert score > 0.5


def test_large_token_count_high_difficulty() -> None:
    long_text = "Implement a complex system. " * 500
    score = _score_difficulty(_messages(long_text), "full_generation")
    assert score > 0.6


def test_short_token_count_reduces_difficulty() -> None:
    score = _score_difficulty(_messages("Fix"), "code_edit")
    assert score < 0.6


def test_multiple_questions_boost() -> None:
    score_few = _score_difficulty(
        _messages("Explain how to implement a cache system?"),
        "explanation",
    )
    score_many = _score_difficulty(
        _messages("How should we implement the cache system? What eviction policy should we use? How do we handle concurrent access? What about persistence to disk?"),
        "explanation",
    )
    assert score_many > score_few


def test_imperative_verbs_boost() -> None:
    score_few = _score_difficulty(
        _messages("Write a function"),
        "code_edit",
    )
    score_many = _score_difficulty(
        _messages("Implement, optimize, refactor, test, and validate the function"),
        "code_edit",
    )
    assert score_many > score_few


def test_difficulty_level_mapping() -> None:
    assert difficulty_level(0.0) == 1
    assert difficulty_level(0.05) == 1
    assert difficulty_level(0.15) == 2
    assert difficulty_level(0.5) == 6
    assert difficulty_level(0.9) == 10
    assert difficulty_level(1.0) == 10


def test_difficulty_level_clamped() -> None:
    assert difficulty_level(-0.5) == 1
    assert difficulty_level(1.5) == 10


def test_budget_scales_with_difficulty() -> None:
    easy = compute_reasoning_budget(
        messages=_messages("ok"),
        intent_class="conversation",
        model_max_tokens=8192,
    )
    hard = compute_reasoning_budget(
        messages=_messages("Implement a concurrent distributed consensus protocol with byzantine fault tolerance"),
        intent_class="full_generation",
        model_max_tokens=8192,
    )
    assert hard.max_reasoning_tokens > easy.max_reasoning_tokens
    assert hard.difficulty_score > easy.difficulty_score


def test_budget_minimum_tokens() -> None:
    budget = compute_reasoning_budget(
        messages=_messages("hi"),
        intent_class="conversation",
        model_max_tokens=128,
    )
    assert budget.max_reasoning_tokens >= 64


def test_convergence_threshold_range() -> None:
    easy = compute_reasoning_budget(
        messages=_messages("hello"),
        intent_class="conversation",
        model_max_tokens=4096,
    )
    hard = compute_reasoning_budget(
        messages=_messages("Prove the correctness of Paxos consensus under network partitions using formal verification"),
        intent_class="full_generation",
        model_max_tokens=4096,
    )
    assert 0.5 <= easy.convergence_threshold <= 1.0
    assert 0.5 <= hard.convergence_threshold <= 1.0
    assert hard.convergence_threshold >= easy.convergence_threshold


def test_full_generation_high_base_score() -> None:
    score_gen = _score_difficulty(_messages("Generate a web server"), "full_generation")
    score_conv = _score_difficulty(_messages("Generate a web server"), "conversation")
    assert score_gen > score_conv


def test_code_blocks_counted() -> None:
    one_block = _score_difficulty(
        _messages("Fix:\n```python\npass\n```"),
        "code_edit",
    )
    two_blocks = _score_difficulty(
        _messages("Compare:\n```python\nold\n```\nwith:\n```python\nnew\n```"),
        "code_edit",
    )
    assert two_blocks >= one_block


def test_distributed_system_patterns() -> None:
    score = _score_difficulty(
        _messages("Design a system with deadlock prevention, race condition handling, and CAP theorem tradeoffs"),
        "analysis",
    )
    assert score > 0.7
    assert difficulty_level(score) >= 8


def test_security_patterns_high_difficulty() -> None:
    score = _score_difficulty(
        _messages("Analyze security vulnerability in this encryption scheme for buffer overflow and injection attack vectors"),
        "analysis",
    )
    assert score > 0.7


def test_reasoning_attribution_uses_emitted_governor_budget_when_no_measured_tokens() -> None:
    # With no measured reasoning tokens, attribution falls back to the governor's EMITTED thinking
    # budget — a parameter actually sent to the provider, unlike the advisory budget-gate figure.
    # B10: the spend is emitted ONCE, on the reasoning_intelligence row; the budget-gate row is a
    # calibration state, never a second copy of the same figure.
    deltas = build_layer_deltas(
        {
            "optimizations": {"reasoning_budget_tokens": 2048},
            "reasoning_governor": {"budget_tokens": 1500},
        }
    )
    assert deltas["reasoning_budget_gate"] == 0
    assert deltas["reasoning_intelligence"] == 1500


def test_reasoning_attribution_prefers_measured_tokens_from_usage() -> None:
    # When the provider reported measured reasoning tokens, attribution uses the real axis.
    deltas = build_layer_deltas(
        {
            "optimizations": {"reasoning_budget_tokens": 2048},
            "reasoning_governor": {"budget_tokens": 1500},
            "usage": {"reasoning_tokens": 777},
        }
    )
    assert deltas["reasoning_budget_gate"] == 0
    assert deltas["reasoning_intelligence"] == 777


def test_reasoning_attribution_measured_gemini_thoughts_token_count() -> None:
    # Gemini's thoughtsTokenCount (normalized to reasoning_tokens by the usage parser, but
    # also accepted by its native key) counts as a measured value.
    deltas = build_layer_deltas(
        {
            "optimizations": {},
            "reasoning_governor": {},
            "native_outcome": {"thoughtsTokenCount": 512},
        }
    )
    assert deltas["reasoning_intelligence"] == 512


def test_reasoning_attribution_never_reports_the_advisory_budget_as_spend() -> None:
    # B16 regression: the computed reasoning_budget_tokens is ADVISORY — nothing enforces it on the
    # payload — so with no measured tokens AND no emitted governor budget, attribution must report
    # 0 rather than dress the advisory figure up as realized reasoning spend.
    deltas = build_layer_deltas(
        {
            "optimizations": {"reasoning_budget_tokens": 99},
            "reasoning_governor": {},
            "usage": {"reasoning_tokens": 0},
        }
    )
    assert deltas["reasoning_budget_gate"] == 0
    assert deltas["reasoning_intelligence"] == 0
