from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


def approx_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)
from byte_answer_change.engine import ByteChangeReport
from byte_work_graph.engine import ByteClaim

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

_TRIVIAL_PATTERNS: re.Pattern[str] = re.compile(
    r"^(?:hi|hello|hey|thanks|thank you|ok|okay|yes|no|sure|got it|cool|nice)\s*[!.?]?\s*$",
    re.IGNORECASE,
)

_GREETING_PATTERNS: re.Pattern[str] = re.compile(
    r"^(?:good (?:morning|afternoon|evening)|how are you|what(?:'s| is) up)\s*[!.?]?\s*$",
    re.IGNORECASE,
)

_HARD_REASONING_PATTERNS: re.Pattern[str] = re.compile(
    r"\b(proof|prove|derive|derivation|theorem|lemma|induction|contradiction|"
    r"mathematical|equation|differential|integral|eigenvalue|algorithm complexity|"
    r"time complexity|space complexity|NP-hard|recursion|dynamic programming|"
    r"concurrent|deadlock|race condition|memory model|consensus protocol|"
    r"distributed system|CAP theorem|byzantine|formal verification|"
    r"type theory|lambda calculus|category theory|homomorphism|isomorphism|"
    r"security vulnerability|exploit|buffer overflow|injection attack|"
    r"cryptographic|encryption scheme|zero knowledge|"
    r"architecture|system design|scalability|tradeoff|edge case)\b",
    re.IGNORECASE,
)

_MULTI_STEP_INDICATORS: re.Pattern[str] = re.compile(
    r"\b(step[- ]by[- ]step|first.*then.*finally|compare.*and.*contrast|"
    r"analyze.*and.*recommend|evaluate.*pros.*cons|"
    r"implement.*test.*deploy|design.*implement|"
    r"1\).*2\).*3\)|step 1.*step 2)\b",
    re.IGNORECASE | re.DOTALL,
)

_FORMAT_CONVERSION_PATTERNS: re.Pattern[str] = re.compile(
    r"\b(convert|rewrite|translate|transform|format|reformat|rename|replace all|"
    r"change.*to|switch.*from.*to|uppercase|lowercase|camelcase|snake_case)\b",
    re.IGNORECASE,
)

_LOOKUP_PATTERNS: re.Pattern[str] = re.compile(
    r"\b(what (?:is|are|was|were)|who (?:is|are|was)|when (?:did|was|is)|"
    r"where (?:is|are|was)|how many|how much|which (?:one|is))\b",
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

_DIFFICULTY_BUDGET_MAP: list[tuple[float, float, float]] = [
    (0.10, 0.00, 0.70),
    (0.20, 0.05, 0.75),
    (0.30, 0.10, 0.80),
    (0.40, 0.20, 0.85),
    (0.50, 0.35, 0.88),
    (0.60, 0.50, 0.90),
    (0.70, 0.65, 0.92),
    (0.80, 0.80, 0.94),
    (0.90, 0.90, 0.96),
    (1.01, 1.00, 0.98),
]


_CONSTRAINT_TERMS: tuple[str, ...] = ("must", "required", "constraint", "exactly", "precisely", "strictly")
_NEGATION_TERMS: tuple[str, ...] = ("but not", "except", "unless", "however", "although", "despite")


def byte_reasoning_difficulty(
    messages: list[dict[str, Any]],
    intent_class: str,
) -> tuple[float, dict[str, Any]]:
    """Canonical Byte difficulty estimator.

    Single source of truth for prompt difficulty across the reasoning budget and the
    single-model reasoning governor. Returns the difficulty score in ``[0, 1]`` together
    with a clean, extensible feature vector. The feature dict is a superset suitable for a
    future learned effort policy (it carries the raw signal counts, not just the rolled-up
    score) and is intentionally JSON-friendly (plain ints/floats/strings).

    The numeric scoring is preserved from the prior heuristic so the default (cold-start)
    effort tiers and budgets remain unchanged — this only single-sources the computation.
    """
    base = _INTENT_BASE_SCORES.get(intent_class, 0.4)
    intent_base = base
    combined_text = " ".join(m.get("content", "") for m in messages if isinstance(m.get("content"), str))
    lowered = combined_text.lower()

    user_texts = [m.get("content", "") for m in messages if isinstance(m.get("content"), str) and str(m.get("role") or "") == "user"]
    last_user = user_texts[-1].strip() if user_texts else ""

    total_tokens = sum(approx_tokens(m.get("content", "")) for m in messages if isinstance(m.get("content"), str))
    last_user_tokens = approx_tokens(last_user)
    code_fence_count = combined_text.count("```") // 2
    question_count = combined_text.count("?")
    imperative_matches = _IMPERATIVE_VERBS.findall(combined_text)
    unique_imperatives = set(v.lower() for v in imperative_matches)
    hard_matches = _HARD_REASONING_PATTERNS.findall(combined_text)
    unique_hard_terms = set(m.lower() for m in hard_matches)
    simple_match = bool(_SIMPLE_PATTERNS.search(combined_text))
    lookup_match = bool(_LOOKUP_PATTERNS.search(last_user))
    format_conversion = bool(_FORMAT_CONVERSION_PATTERNS.search(combined_text))
    multi_step = bool(_MULTI_STEP_INDICATORS.search(combined_text))
    is_trivial = bool(_TRIVIAL_PATTERNS.match(last_user) or _GREETING_PATTERNS.match(last_user))
    constraint_count = sum(1 for term in _CONSTRAINT_TERMS if term in lowered)
    negation_count = sum(1 for term in _NEGATION_TERMS if term in lowered)

    features: dict[str, Any] = {
        "intent_class": intent_class,
        "intent_base": round(intent_base, 4),
        "total_tokens": total_tokens,
        "last_user_tokens": last_user_tokens,
        "code_fence_count": code_fence_count,
        "question_count": question_count,
        "imperative_verb_count": len(unique_imperatives),
        "hard_term_count": len(unique_hard_terms),
        "simple_term": int(simple_match),
        "lookup_term": int(lookup_match),
        "format_conversion": int(format_conversion),
        "multi_step": int(multi_step),
        "constraint_count": constraint_count,
        "negation_count": negation_count,
        "is_trivial": int(is_trivial),
    }

    if is_trivial:
        score = max(0.0, min(0.10, intent_base * 0.15))
        features["score"] = round(score, 6)
        return score, features

    if simple_match:
        base -= 0.15

    if lookup_match and len(last_user) < 120:
        base -= 0.10

    if format_conversion and not hard_matches:
        base -= 0.05

    if code_fence_count:
        base += min(0.15, 0.05 * code_fence_count)

    if total_tokens > 4000:
        base += 0.15
    elif total_tokens > 2000:
        base += 0.10
    elif total_tokens < 100:
        base -= 0.10

    base += min(0.20, 0.04 * len(unique_imperatives))

    if hard_matches:
        base += min(0.30, 0.06 * len(unique_hard_terms))

    if multi_step:
        base += 0.12

    if question_count >= 3:
        base += min(0.10, 0.03 * question_count)

    base += min(0.10, 0.03 * constraint_count)
    base += min(0.08, 0.03 * negation_count)

    score = max(0.0, min(1.0, base))
    features["score"] = round(score, 6)
    return score, features


def _score_difficulty(messages: list[dict[str, Any]], intent_class: str) -> float:
    score, _features = byte_reasoning_difficulty(messages, intent_class)
    return score


@dataclass(frozen=True)
class ByteReasoningBudget:
    intent_class: str
    difficulty_score: float
    max_reasoning_tokens: int
    convergence_threshold: float
    claim_budgets: list[dict[str, Any]] = field(default_factory=list)
    difficulty_features: dict[str, Any] = field(default_factory=dict)


def _budget_for_difficulty(difficulty: float) -> tuple[float, float]:
    for threshold, multiplier, convergence in _DIFFICULTY_BUDGET_MAP:
        if difficulty < threshold:
            return multiplier, convergence
    return 1.0, 0.98


def difficulty_level(score: float) -> int:
    return max(1, min(10, int(score * 10) + 1))


def compute_reasoning_budget(
    *,
    messages: list[dict[str, Any]],
    intent_class: str,
    claims: list[ByteClaim] | None = None,
    change_report: ByteChangeReport | None = None,
    model_max_tokens: int = 8192,
) -> ByteReasoningBudget:
    difficulty, difficulty_features = byte_reasoning_difficulty(messages, intent_class)

    multiplier, convergence_threshold = _budget_for_difficulty(difficulty)

    max_reasoning_tokens = max(64, int(model_max_tokens * multiplier))

    if change_report is not None and change_report.same_work_class:
        reuse_ratio = len(change_report.safe_to_reuse) / max(
            1, len(change_report.safe_to_reuse) + len(change_report.required_model_work)
        )
        reduced = int(max_reasoning_tokens * (1.0 - reuse_ratio * 0.5))
        max_reasoning_tokens = min(max_reasoning_tokens, max(512, reduced))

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
        difficulty_features=difficulty_features,
    )