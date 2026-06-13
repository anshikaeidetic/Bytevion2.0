"""byte_session_state engine purity tests: fact pinning, summary rolling, tiering, state planning, determinism."""

from __future__ import annotations

import copy

from byte_session_state import (
    FACT_MARKER_RE,
    SALIENCE_RE,
    StatePlan,
    pin_facts,
    plan_state,
    roll_summary,
    tier_for_turn,
)


def _user(text: str) -> dict:
    return {"role": "user", "content": text}


def _assistant(text: str) -> dict:
    return {"role": "assistant", "content": text}


def _transcript(salient_at: int = -1, length: int = 20) -> list[dict]:
    messages = []
    for index in range(length):
        if index == salient_at:
            messages.append(_assistant(f"turn {index}: the build failed with an exception at module x"))
        else:
            messages.append(_user(f"turn {index} routine chatter about topic number {index}"))
    return messages


def test_compiled_patterns_are_exposed() -> None:
    assert FACT_MARKER_RE.search("you must keep version 2")
    assert SALIENCE_RE.search("the request timeout")
    assert not FACT_MARKER_RE.search("just some friendly small talk")


def test_pin_facts_captures_constraints_with_numbers() -> None:
    facts = pin_facts([_assistant("You must keep the retry count at 5 always.")])
    assert any("must" in fact.lower() and "5" in fact for fact in facts)


def test_pin_facts_captures_urls_and_endpoints() -> None:
    facts = pin_facts([_user("The endpoint is https://api.byte.example/v2/run for all calls.")])
    assert any("https://api.byte.example/v2/run" in fact for fact in facts)


def test_pin_facts_captures_identifiers_and_paths() -> None:
    facts = pin_facts(
        [
            _assistant("We decided the config path=services/core/settings.yaml is canonical."),
            _user("The chosen version is v1.4.2 for the release."),
        ]
    )
    assert any("services/core/settings.yaml" in fact for fact in facts)
    assert any("v1.4.2" in fact for fact in facts)


def test_pin_facts_requires_both_marker_and_token() -> None:
    assert pin_facts([_user("You must remain calm and carry on.")]) == ()
    assert pin_facts([_user("Random note mentioning 42 with no marker word.")]) == ()


def test_pin_facts_dedupes_and_preserves_first_seen_order() -> None:
    line = "The endpoint is https://h.example/v1 always."
    facts = pin_facts([_user("First the requirement: version 9 is mandatory."), _assistant(line), _assistant(line)])
    assert len(facts) == len(set(facts))
    assert facts[0].lower().startswith("first the requirement")
    assert facts.count(next(f for f in facts if "https://h.example/v1" in f)) == 1


def test_pin_facts_caps_at_32() -> None:
    messages = [_assistant(f"Requirement number {index}: keep value {index} always.") for index in range(80)]
    facts = pin_facts(messages)
    assert len(facts) == 32


def test_pin_facts_handles_non_list_and_block_content() -> None:
    assert pin_facts("not a list") == ()  # type: ignore[arg-type]
    blocky = [{"role": "user", "content": [{"type": "text", "text": "The version must be 3 always."}]}]
    assert any("3" in fact for fact in pin_facts(blocky))


def test_roll_summary_keeps_prior_head_and_appends() -> None:
    prior = "PRIOR STATE HEAD"
    turns = [_assistant("decided to use endpoint https://x.example always")]
    summary = roll_summary(prior_summary=prior, turns=turns)
    assert summary.startswith(prior)
    assert "assistant:" in summary


def test_roll_summary_empty_turns_unchanged() -> None:
    assert roll_summary(prior_summary="HEAD", turns=[]) == "HEAD"
    assert roll_summary(prior_summary="HEAD", turns=[_user("plain chatter with no salience")]) == "HEAD"


def test_roll_summary_bounds_to_max_chars_dropping_oldest() -> None:
    prior = "HEAD"
    turns = [_assistant(f"error number {index} the build failed badly with code {index}") for index in range(40)]
    summary = roll_summary(prior_summary=prior, turns=turns, max_chars=200)
    assert summary.startswith(prior)
    assert len(summary) <= 200
    assert "error number 0 " not in summary
    assert "39" in summary


def test_roll_summary_is_deterministic() -> None:
    prior = "HEAD"
    turns = [_assistant(f"constraint {index} must hold for value {index}") for index in range(10)]
    assert roll_summary(prior_summary=prior, turns=turns, max_chars=300) == roll_summary(
        prior_summary=prior, turns=turns, max_chars=300
    )


def test_tier_for_turn_hot_recent() -> None:
    assert tier_for_turn(index=19, total=20, recent_keep=6, is_salient=False) == "hot"
    assert tier_for_turn(index=14, total=20, recent_keep=6, is_salient=False) == "hot"


def test_tier_for_turn_salient_old_turn_is_hot() -> None:
    assert tier_for_turn(index=0, total=20, recent_keep=6, is_salient=True) == "hot"


def test_tier_for_turn_warm_middle() -> None:
    assert tier_for_turn(index=10, total=20, recent_keep=6, is_salient=False) == "warm"


def test_tier_for_turn_recall_oldest_nonsalient() -> None:
    assert tier_for_turn(index=2, total=20, recent_keep=6, is_salient=False) == "recall"


def test_plan_state_passthrough_on_short_transcript() -> None:
    plan = plan_state(_transcript(length=8), recent_keep=6)
    assert isinstance(plan, StatePlan)
    assert plan.status == "passthrough"
    assert plan.pinned == ()
    assert plan.hot_indexes == ()
    assert plan.recall_indexes == ()


def test_plan_state_passthrough_preserves_prior_summary() -> None:
    plan = plan_state(_transcript(length=4), prior_summary="KEEP ME", recent_keep=6)
    assert plan.summary == "KEEP ME"


def test_plan_state_planned_on_long_transcript() -> None:
    messages = _transcript(length=20)
    messages[3] = _assistant("We decided the version is v2.0 and the path=core/app.py must stay.")
    plan = plan_state(messages, recent_keep=6)
    assert plan.status == "planned"
    assert tuple(sorted(plan.hot_indexes)) == plan.hot_indexes
    assert set(range(14, 20)).issubset(set(plan.hot_indexes))
    assert any("v2.0" in fact for fact in plan.pinned)
    assert plan.recall_indexes
    assert not set(plan.hot_indexes) & set(plan.recall_indexes)


def test_plan_state_salient_old_turn_stays_hot_not_recall() -> None:
    plan = plan_state(_transcript(salient_at=1, length=20), recent_keep=6)
    assert 1 in plan.hot_indexes
    assert 1 not in plan.recall_indexes


def test_plan_state_summary_keeps_prior_head() -> None:
    plan = plan_state(_transcript(salient_at=2, length=20), prior_summary="HEAD STATE", recent_keep=6)
    assert plan.summary.startswith("HEAD STATE")


def test_plan_state_is_deterministic() -> None:
    messages = _transcript(salient_at=4, length=22)
    assert plan_state(messages, recent_keep=6) == plan_state(messages, recent_keep=6)


def test_plan_state_never_mutates_input() -> None:
    messages = _transcript(salient_at=5, length=20)
    snapshot = copy.deepcopy(messages)
    plan_state(messages, recent_keep=6)
    assert messages == snapshot


def test_pin_facts_never_mutates_input() -> None:
    messages = [_assistant("The version must be 7 always."), _user("note 3")]
    snapshot = copy.deepcopy(messages)
    pin_facts(messages)
    assert messages == snapshot
