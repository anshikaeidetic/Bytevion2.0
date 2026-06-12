from __future__ import annotations

import asyncio

from byte_api.byte_cascade import (
    CascadePolicy,
    run_sufficiency_oracle,
    score_context_sufficiency,
    should_escalate,
)


def test_score_context_sufficiency_flags_abstention() -> None:
    score, signals = score_context_sufficiency(
        "What is the rollback window?",
        "I cannot determine the rollback window from the provided document.",
        intent_class="conversation",
        finish_reason="stop",
    )
    assert score == 0.0
    assert signals.get("abstention") == 0.0


def test_score_context_sufficiency_rewards_a_direct_answer() -> None:
    score, _ = score_context_sufficiency(
        "What is the rollback window?",
        "The rollback window is thirty minutes, applied immediately after the deploy completes.",
        intent_class="conversation",
        finish_reason="stop",
    )
    assert score > 0.6


def test_score_context_sufficiency_penalises_heavy_hedging() -> None:
    score, _ = score_context_sufficiency(
        "What is the rollback window?",
        "It might be around thirty minutes. It seems possibly longer. Perhaps it is unclear.",
        intent_class="conversation",
        finish_reason="stop",
    )
    assert score < 0.6


def _verdict(reply: str):
    async def ask(_prompt: str) -> str:
        return reply

    return asyncio.run(
        run_sufficiency_oracle(
            ask_fn=ask,
            question="What is the rollback window?",
            minimal_answer="Thirty minutes.",
            doc_digest="A summary of the deploy runbook.",
            intent_class="conversation",
        )
    )


def test_run_sufficiency_oracle_parses_sufficient() -> None:
    assert _verdict("SUFFICIENT").verdict == "sufficient"


def test_run_sufficiency_oracle_parses_insufficient_with_hint() -> None:
    verdict = _verdict("INSUFFICIENT: Rollback procedure")
    assert verdict.verdict == "insufficient"
    assert verdict.missing_hint == "Rollback procedure"


def test_run_sufficiency_oracle_fails_safe_on_garbage() -> None:
    assert _verdict("banana pancakes").verdict == "uncertain"


def test_run_sufficiency_oracle_handles_ask_failure() -> None:
    async def ask(_prompt: str) -> str:
        raise RuntimeError("oracle call failed")

    verdict = asyncio.run(
        run_sufficiency_oracle(
            ask_fn=ask,
            question="q",
            minimal_answer="a",
            doc_digest="d",
            intent_class="conversation",
        )
    )
    assert verdict.verdict == "uncertain"


def _accuracy_policy(preset: str = "balanced") -> CascadePolicy:
    return CascadePolicy.for_escalation(
        preset=preset, routing_status="active", is_stream=False,
        selected_lane="", intent_class="conversation", mode="accuracy",
    )


def test_should_escalate_cost_mode_never_escalates() -> None:
    # cost mode == today: escalate_allowed is False, so even a zero-confidence,
    # verifier-failed probe is never escalated (the strong path runs implicitly).
    policy = CascadePolicy.for_escalation(
        preset="balanced", routing_status="active", is_stream=False,
        selected_lane="", intent_class="conversation", mode="cost",
    )
    escalate, reason = should_escalate(confidence=0.0, quality_pass=False, verifier_failed=True, policy=policy)
    assert escalate is False
    assert reason == "cost_mode"


def test_should_escalate_on_low_confidence() -> None:
    policy = _accuracy_policy()
    escalate, reason = should_escalate(confidence=0.10, quality_pass=True, verifier_failed=False, policy=policy)
    assert escalate is True
    assert reason == "low_confidence"


def test_should_escalate_on_verifier_failed() -> None:
    policy = _accuracy_policy()
    escalate, reason = should_escalate(confidence=0.99, quality_pass=True, verifier_failed=True, policy=policy)
    assert escalate is True
    assert reason == "verifier_failed"


def test_should_escalate_keeps_when_pass_and_confident() -> None:
    policy = _accuracy_policy()
    escalate, reason = should_escalate(confidence=0.95, quality_pass=True, verifier_failed=False, policy=policy)
    assert escalate is False
    assert reason == "accept"


def test_for_escalation_enables_reliability_first_only_in_accuracy_mode() -> None:
    # cost mode matches for_request: reliability_first is disabled.
    cost = CascadePolicy.for_escalation(
        preset="reliability_first", routing_status="active", is_stream=False,
        selected_lane="", intent_class="conversation", mode="cost",
    )
    base = CascadePolicy.for_request(
        preset="reliability_first", routing_status="active", is_stream=False,
        selected_lane="", intent_class="conversation",
    )
    assert cost.enabled is base.enabled is False
    assert cost.escalate_allowed is False
    # accuracy mode turns reliability_first into an escalate-allowed verified cascade.
    accuracy = _accuracy_policy("reliability_first")
    assert accuracy.enabled is True
    assert accuracy.escalate_allowed is True


def test_for_escalation_still_disables_streaming_and_full_generation() -> None:
    streaming = CascadePolicy.for_escalation(
        preset="balanced", routing_status="active", is_stream=True,
        selected_lane="", intent_class="conversation", mode="accuracy",
    )
    assert streaming.enabled is False and streaming.escalate_allowed is False
    creative = CascadePolicy.for_escalation(
        preset="balanced", routing_status="active", is_stream=False,
        selected_lane="", intent_class="creative", mode="accuracy",
    )
    assert creative.enabled is False and creative.escalate_allowed is False
    already_efficiency = CascadePolicy.for_escalation(
        preset="balanced", routing_status="active", is_stream=False,
        selected_lane="efficiency", intent_class="conversation", mode="accuracy",
    )
    assert already_efficiency.enabled is False and already_efficiency.escalate_allowed is False


def test_cascade_accept_requires_the_gate_in_every_mode() -> None:
    # P2-4 (D13): cost mode used to accept on confidence alone — shipping answers its
    # own computed quality gate had just failed. The verdict is mode-independent.
    from byte_api.services import cascade_accept_verdict

    assert cascade_accept_verdict(confident=True, quality_pass=True, verifier_failed=False) is True
    assert cascade_accept_verdict(confident=True, quality_pass=False, verifier_failed=False) is False
    assert cascade_accept_verdict(confident=True, quality_pass=True, verifier_failed=True) is False
    assert cascade_accept_verdict(confident=False, quality_pass=True, verifier_failed=False) is False
