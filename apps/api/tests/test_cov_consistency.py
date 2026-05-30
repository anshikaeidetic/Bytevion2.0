from __future__ import annotations

from byte_consistency.engine import (
    HIGH_STAKES_INTENTS,
    ConsistencyPolicy,
    ConsistencyResult,
    _normalize_for_vote,
    majority_vote,
    should_run_consistency,
)


def _policy(
    *,
    enabled: bool = True,
    samples: int = 5,
    temperature: float = 0.7,
    confidence_threshold: float = 0.8,
) -> ConsistencyPolicy:
    return ConsistencyPolicy(
        enabled=enabled,
        samples=samples,
        temperature=temperature,
        confidence_threshold=confidence_threshold,
    )


# --------------------------------------------------------------------------- #
# HIGH_STAKES_INTENTS
# --------------------------------------------------------------------------- #
def test_high_stakes_intents_contents() -> None:
    assert frozenset(
        {"reasoning", "math_problem", "code_generation_long", "code_edit"}
    ) == HIGH_STAKES_INTENTS


def test_high_stakes_intents_is_frozenset() -> None:
    assert isinstance(HIGH_STAKES_INTENTS, frozenset)


# --------------------------------------------------------------------------- #
# ConsistencyPolicy
# --------------------------------------------------------------------------- #
def test_consistency_policy_as_dict_roundtrip() -> None:
    policy = _policy(enabled=True, samples=7, temperature=0.9, confidence_threshold=0.65)
    assert policy.as_dict() == {
        "enabled": True,
        "samples": 7,
        "temperature": 0.9,
        "confidence_threshold": 0.65,
    }


def test_consistency_policy_fields() -> None:
    policy = _policy(enabled=False, samples=3, temperature=0.5, confidence_threshold=0.4)
    assert policy.enabled is False
    assert policy.samples == 3
    assert policy.temperature == 0.5
    assert policy.confidence_threshold == 0.4


# --------------------------------------------------------------------------- #
# ConsistencyResult
# --------------------------------------------------------------------------- #
def test_consistency_result_defaults() -> None:
    result = ConsistencyResult(winning_content="hi")
    assert result.winning_content == "hi"
    assert result.samples == []
    assert result.vote_count == 0
    assert result.total_samples == 0
    assert result.vote_key == ""


def test_consistency_result_as_dict() -> None:
    result = ConsistencyResult(
        winning_content="ans",
        samples=["a", "b", "c"],
        vote_count=2,
        total_samples=3,
        vote_key="some-key",
    )
    assert result.as_dict() == {
        "samples": 3,
        "vote_count": 2,
        "total_samples": 3,
        "vote_key": "some-key",
    }


def test_consistency_result_as_dict_truncates_vote_key() -> None:
    long_key = "x" * 300
    result = ConsistencyResult(winning_content="w", vote_key=long_key)
    payload = result.as_dict()
    assert payload["vote_key"] == "x" * 120
    assert len(payload["vote_key"]) == 120


# --------------------------------------------------------------------------- #
# should_run_consistency
# --------------------------------------------------------------------------- #
def test_should_run_disabled() -> None:
    assert (
        should_run_consistency(
            policy=_policy(enabled=False),
            intent_class="reasoning",
            existing_confidence=0.1,
        )
        is False
    )


def test_should_run_too_few_samples() -> None:
    assert (
        should_run_consistency(
            policy=_policy(samples=1),
            intent_class="reasoning",
            existing_confidence=None,
        )
        is False
    )


def test_should_run_low_stakes_intent() -> None:
    assert (
        should_run_consistency(
            policy=_policy(),
            intent_class="chitchat",
            existing_confidence=None,
        )
        is False
    )


def test_should_run_confidence_above_threshold() -> None:
    assert (
        should_run_consistency(
            policy=_policy(confidence_threshold=0.8),
            intent_class="math_problem",
            existing_confidence=0.95,
        )
        is False
    )


def test_should_run_confidence_equal_threshold() -> None:
    # >= threshold short-circuits to not running.
    assert (
        should_run_consistency(
            policy=_policy(confidence_threshold=0.8),
            intent_class="math_problem",
            existing_confidence=0.8,
        )
        is False
    )


def test_should_run_confidence_below_threshold() -> None:
    assert (
        should_run_consistency(
            policy=_policy(confidence_threshold=0.8),
            intent_class="math_problem",
            existing_confidence=0.5,
        )
        is True
    )


def test_should_run_confidence_none_runs() -> None:
    assert (
        should_run_consistency(
            policy=_policy(),
            intent_class="code_edit",
            existing_confidence=None,
        )
        is True
    )


def test_should_run_all_high_stakes_intents() -> None:
    for intent in HIGH_STAKES_INTENTS:
        assert (
            should_run_consistency(
                policy=_policy(),
                intent_class=intent,
                existing_confidence=None,
            )
            is True
        )


# --------------------------------------------------------------------------- #
# _normalize_for_vote
# --------------------------------------------------------------------------- #
def test_normalize_empty_string() -> None:
    assert _normalize_for_vote("", "reasoning") == ""


def test_normalize_none_content() -> None:
    assert _normalize_for_vote(None, "reasoning") == ""  # type: ignore[arg-type]


def test_normalize_whitespace_only() -> None:
    assert _normalize_for_vote("   \n\t  ", "reasoning") == ""


def test_normalize_math_trailing_number() -> None:
    assert _normalize_for_vote("The answer is = 42", "math_problem") == "42"


def test_normalize_math_decimal() -> None:
    assert _normalize_for_vote("Result: 3.14 is pi", "math_problem") == "3.14"


def test_normalize_math_fraction() -> None:
    assert _normalize_for_vote("So x = 1/2 exactly", "math_problem") == "1/2"


def test_normalize_math_negative() -> None:
    assert _normalize_for_vote("It equals -7", "math_problem") == "-7"


def test_normalize_math_no_number_falls_through() -> None:
    # No numeric candidate -> falls through to generic lowercase normalize.
    assert _normalize_for_vote("No digits here", "math_problem") == "no digits here"


def test_normalize_code_fenced_block() -> None:
    content = "Here is code:\n```python\ndef f():\n    return 1\n```\nDone."
    out = _normalize_for_vote(content, "code_edit")
    assert out == "def f(): return 1"


def test_normalize_code_fenced_no_lang() -> None:
    content = "```\nx = 1\n```"
    out = _normalize_for_vote(content, "code_generation_long")
    assert out == "x = 1"


def test_normalize_code_unfenced_whole_text() -> None:
    out = _normalize_for_vote("just   some    code", "code_edit")
    assert out == "just some code"


def test_normalize_generic_lowercases_and_collapses() -> None:
    out = _normalize_for_vote("  Hello    WORLD  ", "reasoning")
    assert out == "hello world"


def test_normalize_generic_unknown_intent() -> None:
    out = _normalize_for_vote("Some  Text", "totally_unknown_intent")
    assert out == "some text"


# --------------------------------------------------------------------------- #
# majority_vote
# --------------------------------------------------------------------------- #
def test_majority_vote_empty_list() -> None:
    result = majority_vote([], "reasoning")
    assert result.winning_content == ""
    assert result.total_samples == 0
    assert result.vote_count == 0


def test_majority_vote_all_falsy_samples() -> None:
    result = majority_vote(["", "", ""], "reasoning")
    assert result.winning_content == ""
    assert result.total_samples == 3
    assert result.samples == []


def test_majority_vote_clear_winner() -> None:
    samples = ["yes", "yes", "no"]
    result = majority_vote(samples, "reasoning")
    assert result.winning_content == "yes"
    assert result.vote_count == 2
    assert result.total_samples == 3
    assert result.vote_key == "yes"
    assert result.samples == ["yes", "yes", "no"]


def test_majority_vote_math_normalization_groups() -> None:
    # Different formats that normalize to the same trailing number.
    samples = ["The answer is 42", "I get 42 here", "Maybe 7"]
    result = majority_vote(samples, "math_problem")
    assert result.vote_key == "42"
    assert result.vote_count == 2
    assert result.winning_content == "The answer is 42"


def test_majority_vote_tie_prefers_first_arrival() -> None:
    # Two distinct keys each appearing once -> first keyed sample wins.
    samples = ["alpha", "beta"]
    result = majority_vote(samples, "reasoning")
    assert result.winning_content == "alpha"
    assert result.vote_count == 1
    assert result.total_samples == 2


def test_majority_vote_skips_falsy_keeps_truthy() -> None:
    samples = ["", "real answer", ""]
    result = majority_vote(samples, "reasoning")
    assert result.winning_content == "real answer"
    assert result.samples == ["real answer"]
    assert result.total_samples == 3


def test_majority_vote_case_insensitive_grouping() -> None:
    samples = ["Paris", "paris", "London"]
    result = majority_vote(samples, "reasoning")
    assert result.vote_count == 2
    assert result.vote_key == "paris"
    # Winning content is the first sample matching the top key.
    assert result.winning_content == "Paris"


def test_majority_vote_code_grouping() -> None:
    samples = [
        "```py\nreturn 1\n```",
        "```py\nreturn 1\n```",
        "```py\nreturn 2\n```",
    ]
    result = majority_vote(samples, "code_generation_long")
    assert result.vote_count == 2
    assert result.vote_key == "return 1"
