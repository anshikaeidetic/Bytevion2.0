from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

import hashlib as _hashlib


def approx_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)
from byte_work_graph.engine import ByteClaim
from byte_answer_change.engine import ByteChangeReport

_INTENT_BASE_SCORES: dict[str, float] = {
    "full_generation": 0.8,
    "analysis": 0.7,
    "code_edit": 0.6,
    "code_example": 0.5,
    "explanation": 0.4,
    "conversation": 0.3,
    "other": 0.4,
}

_IMPERATIVE_VERBS: re.Pattern[str] = re.compile(
    r"\b(implement|create|build|write|generate|solve|optimize|refactor|debug|fix|convert|extract|design|compose|draft|modify|extend|replace|remove|add|delete|insert|update|merge|split|validate|verify|test|compare|classify|summarize|translate|transform|refactor)\b",
    re.IGNORECASE,
)

_SIMPLE_PATTERNS: re.Pattern[str] = re.compile(
    r"\byes or no\b|\bwhat is\b|\blist\b|\bdefine\b",
    re.IGNORECASE,
)

_CODE_BLOCK_RE: re.Pattern[str] = re.compile(r"```", re.MULTILINE)

_CLAIM_TYPE_WEIGHTS: dict[str, tuple[float, float]] = {
    "signature": (0.25, 0.9),
    "decision": (0.30, 1.0),
    "output_section": (0.20, 0.8),
    "constraint": (0.15, 0.7),
    "fact": (0.05, 0.5),
    "evidence": (0.05, 0.4),
}


def _score_difficulty(messages: list[dict[str, Any]], intent_class: str) -> float:
    base = _INTENT_BASE_SCORES.get(intent_class, 0.4)
    combined_text = " ".join(m.get("content", "") for m in messages if isinstance(m.get("content"), str))

    if _CODE_BLOCK_RE.search(combined_text):
        base += 0.1

    total_tokens = sum(approx_tokens(m.get("content", "")) for m in messages if isinstance(m.get("content"), str))
    if total_tokens > 2000:
        base += 0.1

    imperative_matches = _IMPERATIVE_VERBS.findall(combined_text)
    unique_verbs = set(v.lower() for v in imperative_matches)
    base += min(0.2, 0.05 * len(unique_verbs))

    if _SIMPLE_PATTERNS.search(combined_text):
        base -= 0.1

    return max(0.0, min(1.0, base))


@dataclass(frozen=True)
class ByteReasoningBudget:
    intent_class: str
    difficulty_score: float
    max_reasoning_tokens: int
    convergence_threshold: float
    claim_budgets: list[dict[str, Any]] = field(default_factory=list)


def compute_reasoning_budget(
    *,
    messages: list[dict[str, Any]],
    intent_class: str,
    claims: list[ByteClaim] | None = None,
    change_report: ByteChangeReport | None = None,
    model_max_tokens: int = 8192,
) -> ByteReasoningBudget:
    difficulty = _score_difficulty(messages, intent_class)

    if difficulty < 0.3:
        multiplier = 0.25
        convergence_threshold = 0.8
    elif difficulty <= 0.7:
        multiplier = 0.6
        convergence_threshold = 0.9
    else:
        multiplier = 0.9
        convergence_threshold = 0.95

    max_reasoning_tokens = int(model_max_tokens * multiplier)

    if change_report is not None and change_report.same_work_class:
        reuse_ratio = len(change_report.safe_to_reuse) / max(
            1, len(change_report.safe_to_reuse) + len(change_report.required_model_work)
        )
        max_reasoning_tokens = max(512, int(max_reasoning_tokens * (1.0 - reuse_ratio * 0.5)))

    claim_budgets: list[dict[str, Any]] = []
    if claims:
        required_ids: set[str] = set()
        if change_report is not None:
            required_ids = set(change_report.required_model_work)

        for claim in claims:
            type_info = _CLAIM_TYPE_WEIGHTS.get(claim.claim_type, (0.10, 0.5))
            type_weight, type_priority = type_info
            allocated_tokens = int(max_reasoning_tokens * type_weight)
            priority = type_priority
            if claim.claim_id in required_ids:
                priority = min(1.0, priority + 0.2)
            claim_budgets.append(
                {
                    "claim_id": claim.claim_id,
                    "claim_type": claim.claim_type,
                    "allocated_tokens": allocated_tokens,
                    "priority": priority,
                }
            )

    return ByteReasoningBudget(
        intent_class=intent_class,
        difficulty_score=difficulty,
        max_reasoning_tokens=max_reasoning_tokens,
        convergence_threshold=convergence_threshold,
        claim_budgets=claim_budgets,
    )