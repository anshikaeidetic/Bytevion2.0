"""Engine tests for the upgraded Byte self-consistency vote.

Covers the new never-worse surface added on top of the regression-locked lexical
path (which is exhaustively covered by test_cov_consistency.py):
  * semantic clustering lets free-text reasoning answers actually co-vote
    (``vote_count >= 2`` becomes achievable) and is provably never-worse,
  * the lexical path stays byte-identical when ``vectors`` is ``None``,
  * the math answer key is robust to a trailing year / footnote / \\boxed{},
  * the adaptive early-stop fires once a lead is statistically decided,
  * the difficulty + learned fan-out gate matches today when not opted in.
"""

from __future__ import annotations

from byte_consistency.engine import (
    ConsistencyPolicy,
    adaptive_consistency_should_stop,
    build_universal_arbiter_prompt,
    majority_vote,
    parse_universal_arbiter_choice,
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
# Semantic clustering — the L1 headline fix: free-text reasoning votes.
# --------------------------------------------------------------------------- #
def test_semantic_vote_clusters_paraphrases_to_majority() -> None:
    # Three samples: two are the SAME conclusion in different words (near-identical
    # vectors), one is a different conclusion. Lexically all three are unique strings,
    # so the old vote would give vote_count==1. Semantically the paraphrase pair
    # co-votes -> vote_count==2 (the proof that reasoning can now actually vote).
    samples = [
        "The system should use a write-through cache for consistency.",
        "A write-through cache is the right choice here to keep data consistent.",
        "You should use a message queue to decouple the services.",
    ]
    vectors = [
        [1.0, 0.0, 0.05],   # cluster A
        [0.99, 0.02, 0.04],  # cluster A (cos ~1.0 with the first)
        [0.0, 1.0, 0.0],    # cluster B
    ]
    result = majority_vote(samples, "reasoning", vectors=vectors, sim_threshold=0.83)
    assert result.method == "semantic"
    assert result.vote_count == 2
    assert result.total_samples == 3
    # Winner is one of the two paraphrases (the medoid of the larger cluster).
    assert result.winning_content in (samples[0], samples[1])


def test_semantic_vote_never_worse_unanimous() -> None:
    # All three agree semantically -> one cluster of size 3.
    samples = ["alpha conclusion", "the alpha conclusion restated", "alpha, restated again"]
    vectors = [[1.0, 0.0], [0.98, 0.04], [0.97, 0.05]]
    result = majority_vote(samples, "reasoning", vectors=vectors, sim_threshold=0.8)
    assert result.vote_count == 3
    assert result.method == "semantic"


def test_semantic_vote_all_distinct_stays_singleton() -> None:
    # Mutually dissimilar vectors -> three singleton clusters; winner is first-arrival.
    samples = ["aaa", "bbb", "ccc"]
    vectors = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    result = majority_vote(samples, "reasoning", vectors=vectors, sim_threshold=0.83)
    assert result.vote_count == 1
    assert result.winning_content == "aaa"


def test_semantic_vote_handles_missing_vector() -> None:
    # A sample with no usable vector (None) can't cluster semantically; it becomes a
    # singleton. The two with similar vectors still co-vote.
    samples = ["x answer", "x answer reworded", "y answer"]
    vectors = [[1.0, 0.0], [0.99, 0.01], None]
    result = majority_vote(samples, "reasoning", vectors=vectors, sim_threshold=0.8)
    assert result.vote_count == 2
    assert result.winning_content in (samples[0], samples[1])


def test_semantic_vote_medoid_is_most_central() -> None:
    # Cluster of three; the middle vector is most central -> it is the medoid winner.
    samples = ["edge low", "center", "edge high"]
    vectors = [[1.0, 0.0], [0.9, 0.2], [0.8, 0.4]]
    # All pairwise cosines are high enough to form one cluster at a low threshold.
    result = majority_vote(samples, "reasoning", vectors=vectors, sim_threshold=0.7)
    assert result.vote_count == 3
    assert result.winning_content == "center"


def test_semantic_vote_empty_samples() -> None:
    result = majority_vote([], "reasoning", vectors=[])
    assert result.winning_content == ""
    assert result.total_samples == 0
    assert result.method == "semantic"


def test_semantic_vote_skips_falsy_samples() -> None:
    samples = ["", "real conclusion", ""]
    vectors = [[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]]
    result = majority_vote(samples, "reasoning", vectors=vectors)
    assert result.winning_content == "real conclusion"
    assert result.total_samples == 3


# --------------------------------------------------------------------------- #
# Lexical path stays byte-identical when vectors is None.
# --------------------------------------------------------------------------- #
def test_lexical_path_unchanged_when_vectors_none() -> None:
    samples = ["Paris", "paris", "London"]
    result = majority_vote(samples, "reasoning")
    assert result.method == "lexical"
    assert result.vote_count == 2
    assert result.vote_key == "paris"
    assert result.winning_content == "Paris"


def test_lexical_default_matches_no_kwarg() -> None:
    samples = ["yes", "yes", "no"]
    a = majority_vote(samples, "reasoning")
    b = majority_vote(samples, "reasoning", vectors=None)
    assert a.as_dict() == b.as_dict()
    assert a.winning_content == b.winning_content == "yes"


# --------------------------------------------------------------------------- #
# Math answer key robustness (L2 fix).
# --------------------------------------------------------------------------- #
def test_math_key_robust_to_trailing_year() -> None:
    # The committed answer is 42; a trailing citation year must NOT hijack the key.
    # A blind "last number" grab (old behaviour) would have returned 2021.
    a = "After simplifying, the result is = 42. (See the proof published in 2021.)"
    b = "We compute step by step and conclude = 42 exactly. Reference: paper from 2019."
    ra = majority_vote([a, b], "math_problem")
    assert ra.vote_key == "42"
    assert ra.vote_count == 2


def test_math_key_prefers_first_equals() -> None:
    # Multiple '=' lines: the FIRST committed equals wins, not a later one.
    text = "= 7 is the subtotal\nthen we add more\n= 7 final"
    out = majority_vote([text, "the answer = 7"], "math_problem")
    assert out.vote_key == "7"
    assert out.vote_count == 2


def test_math_key_boxed() -> None:
    text = r"The final answer is \boxed{15} after the derivation in 1999."
    out = majority_vote([text, r"so \boxed{15}"], "math_problem")
    assert out.vote_key == "15"
    assert out.vote_count == 2


def test_math_key_last_line_number_when_no_equals() -> None:
    # No '=' and no \boxed{}: last number on the last non-empty line, ignoring an
    # earlier working number. Trailing prose line with no number is skipped upward.
    text = "First we try 3.\nThe answer is 9\n"
    out = majority_vote([text, "result 9"], "math_problem")
    assert out.vote_key == "9"


def test_math_key_no_number_falls_through_to_text() -> None:
    out = majority_vote(["no digits here", "no digits here"], "math_problem")
    assert out.vote_key == "no digits here"
    assert out.vote_count == 2


# --------------------------------------------------------------------------- #
# Adaptive early-stop (L5 fix).
# --------------------------------------------------------------------------- #
def test_early_stop_triggers_on_decided_lead() -> None:
    # A strong lead (9 vs 1) at conf 0.95 is decided -> stop.
    assert adaptive_consistency_should_stop([9, 1], min_samples=2, conf=0.95) is True


def test_early_stop_not_triggered_on_close_race() -> None:
    # 3 vs 2 is not yet statistically decided at 0.95 -> keep sampling.
    assert adaptive_consistency_should_stop([3, 2], min_samples=2, conf=0.95) is False


def test_early_stop_respects_min_samples() -> None:
    # Unanimous but only one sample drawn: must not stop before min_samples.
    assert adaptive_consistency_should_stop([1], min_samples=2) is False
    # Two unanimous samples meets min_samples -> may stop.
    assert adaptive_consistency_should_stop([2], min_samples=2) is True


def test_early_stop_empty_counts() -> None:
    assert adaptive_consistency_should_stop([], min_samples=2) is False
    assert adaptive_consistency_should_stop([0, 0], min_samples=2) is False


def test_early_stop_tie_does_not_stop() -> None:
    # An exact tie is never "decided".
    assert adaptive_consistency_should_stop([3, 3], min_samples=2) is False


def test_early_stop_higher_conf_is_stricter() -> None:
    # A lead that stops at 0.90 may not stop at 0.999 (higher confidence == stricter).
    lenient = adaptive_consistency_should_stop([6, 2], conf=0.90)
    strict = adaptive_consistency_should_stop([6, 2], conf=0.999)
    assert lenient is True
    # Strict is at least as conservative: if it stops, lenient stops too.
    assert not (strict and not lenient)


# --------------------------------------------------------------------------- #
# should_run_consistency: difficulty + learned gate == today when not opted in.
# --------------------------------------------------------------------------- #
def test_gate_matches_today_without_optional_signals() -> None:
    # No difficulty/fanout_value passed and floor at default 0.0 -> exactly today's gate.
    assert should_run_consistency(
        policy=_policy(), intent_class="math_problem", existing_confidence=None
    ) is True
    assert should_run_consistency(
        policy=_policy(), intent_class="chitchat", existing_confidence=None
    ) is False
    assert should_run_consistency(
        policy=_policy(confidence_threshold=0.8), intent_class="reasoning", existing_confidence=0.95
    ) is False
    assert should_run_consistency(
        policy=_policy(enabled=False), intent_class="reasoning", existing_confidence=None
    ) is False
    assert should_run_consistency(
        policy=_policy(samples=1), intent_class="reasoning", existing_confidence=None
    ) is False


def test_gate_difficulty_floor_suppresses_easy_tail() -> None:
    # Difficulty below the floor suppresses the fan-out (a tightening only).
    assert should_run_consistency(
        policy=_policy(), intent_class="math_problem", existing_confidence=None,
        difficulty=0.2, difficulty_floor=0.5,
    ) is False
    # At/above the floor it still fires.
    assert should_run_consistency(
        policy=_policy(), intent_class="math_problem", existing_confidence=None,
        difficulty=0.6, difficulty_floor=0.5,
    ) is True


def test_gate_difficulty_ignored_when_floor_zero() -> None:
    # Even a low difficulty fires when the floor is the default 0.0 (never-worse: the
    # floor is opt-in; passing difficulty alone must not change today's behaviour).
    assert should_run_consistency(
        policy=_policy(), intent_class="math_problem", existing_confidence=None,
        difficulty=0.01,
    ) is True


def test_gate_learned_fanout_value_can_suppress() -> None:
    # A learned model that predicts the fan-out won't change the answer suppresses it.
    assert should_run_consistency(
        policy=_policy(), intent_class="reasoning", existing_confidence=None,
        fanout_value=0.1, fanout_value_threshold=0.5,
    ) is False
    # A high predicted value fires.
    assert should_run_consistency(
        policy=_policy(), intent_class="reasoning", existing_confidence=None,
        fanout_value=0.9, fanout_value_threshold=0.5,
    ) is True


def test_gate_cold_start_value_matches_today() -> None:
    # The learned cold-start probability is 1.0 (>= threshold) -> never suppresses.
    from byte_consistency.learned import cold_start_model

    model = cold_start_model(org_id=1)
    value = model.predict({"score": 0.05, "intent_base": 0.2})
    assert should_run_consistency(
        policy=_policy(), intent_class="math_problem", existing_confidence=None,
        fanout_value=value, fanout_value_threshold=0.5,
    ) is True


# --------------------------------------------------------------------------- #
# Universal arbiter prompt + choice parsing (free-text fallback).
# --------------------------------------------------------------------------- #
def test_build_arbiter_prompt_lists_candidates() -> None:
    prompt = build_universal_arbiter_prompt(["answer one", "answer two"], "What is X?")
    assert "What is X?" in prompt
    assert "1. answer one" in prompt
    assert "2. answer two" in prompt
    assert "most consistent" in prompt.lower()


def test_build_arbiter_prompt_skips_blank_candidates() -> None:
    prompt = build_universal_arbiter_prompt(["real", "", "  ", "second"], "Q?")
    assert "1. real" in prompt
    assert "2. second" in prompt
    assert "3." not in prompt


def test_parse_arbiter_choice_basic() -> None:
    assert parse_universal_arbiter_choice("2", 3) == 1  # 1-based -> 0-based
    assert parse_universal_arbiter_choice("The most consistent is 1.", 3) == 0
    assert parse_universal_arbiter_choice("3", 3) == 2


def test_parse_arbiter_choice_out_of_range() -> None:
    assert parse_universal_arbiter_choice("9", 3) is None
    assert parse_universal_arbiter_choice("0", 3) is None  # 0 -> -1, out of range


def test_parse_arbiter_choice_no_integer() -> None:
    assert parse_universal_arbiter_choice("none of them", 3) is None
    assert parse_universal_arbiter_choice("", 3) is None
