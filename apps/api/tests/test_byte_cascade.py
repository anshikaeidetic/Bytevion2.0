from __future__ import annotations

import asyncio

from byte_api.byte_cascade import run_sufficiency_oracle, score_context_sufficiency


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
