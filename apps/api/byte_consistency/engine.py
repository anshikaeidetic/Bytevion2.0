"""Self-consistency for high-stakes intents.

Sample N candidate answers from the same model (varied temperature) and pick
the answer that appears most often. On math / code / multi-step reasoning,
literature shows 5-15 accuracy-point lifts over greedy single-sample sampling.

The policy is **doubly gated** so cost stays bounded:
1. The intent has to be high-stakes (reasoning, math_problem, structured math).
2. The pre-existing `byte_cascade` confidence must be below a threshold --
   if the cheap signal is already confident, don't fan out.

Vote keys are normalized per intent so superficially different formats compare:
- "math_problem" votes on the trailing numeric answer.
- "reasoning" / generic intents vote on whitespace-normalized full text.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

HIGH_STAKES_INTENTS = frozenset(
    {
        "reasoning",
        "math_problem",
        "code_generation_long",
        "code_edit",
    }
)


@dataclass(slots=True)
class ConsistencyPolicy:
    enabled: bool
    samples: int  # >= 2
    temperature: float  # temperature override for the additional samples
    confidence_threshold: float  # only fan out if the existing confidence is below this

    def as_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "samples": self.samples,
            "temperature": self.temperature,
            "confidence_threshold": self.confidence_threshold,
        }


@dataclass(slots=True)
class ConsistencyResult:
    winning_content: str
    samples: list[str] = field(default_factory=list)
    vote_count: int = 0
    total_samples: int = 0
    vote_key: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "samples": len(self.samples),
            "vote_count": self.vote_count,
            "total_samples": self.total_samples,
            "vote_key": self.vote_key[:120],
        }


def should_run_consistency(
    *,
    policy: ConsistencyPolicy,
    intent_class: str,
    existing_confidence: float | None,
) -> bool:
    if not policy.enabled or policy.samples < 2:
        return False
    if intent_class not in HIGH_STAKES_INTENTS:
        return False
    return not (existing_confidence is not None and existing_confidence >= policy.confidence_threshold)


_MATH_TRAILING_RE = re.compile(r"-?\d+(?:\.\d+)?(?:/\d+)?\s*[%]?\s*$")
_MULTI_WS_RE = re.compile(r"\s+")


def _normalize_for_vote(content: str, intent_class: str) -> str:
    text = (content or "").strip()
    if not text:
        return ""
    if intent_class == "math_problem":
        # Pull the last numeric expression from the response (most LLMs end
        # math answers with `... = 42` or `**42**`).
        candidates = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", text)
        if candidates:
            return candidates[-1]
    if intent_class in ("code_edit", "code_generation_long"):
        # Code: normalize by extracting the first fenced block content (or
        # whole text if unfenced). Whitespace-collapse for vote equality.
        match = re.search(r"```[a-zA-Z0-9_+\-]*\n(.+?)\n```", text, re.DOTALL)
        body = match.group(1) if match else text
        return _MULTI_WS_RE.sub(" ", body.strip())
    return _MULTI_WS_RE.sub(" ", text.lower())


def majority_vote(samples: list[str], intent_class: str) -> ConsistencyResult:
    """Return the most-common-by-normalized-key sample. Ties broken by the
    sample that appears first (preserves the leading-arrival answer)."""
    keyed = [(idx, sample, _normalize_for_vote(sample, intent_class)) for idx, sample in enumerate(samples) if sample]
    if not keyed:
        return ConsistencyResult(winning_content="", total_samples=len(samples))
    counts = Counter(key for _, _, key in keyed)
    top_key, top_count = counts.most_common(1)[0]
    for _, sample, key in keyed:
        if key == top_key:
            return ConsistencyResult(
                winning_content=sample,
                samples=[s for _, s, _ in keyed],
                vote_count=top_count,
                total_samples=len(samples),
                vote_key=top_key,
            )
    return ConsistencyResult(winning_content=samples[0], total_samples=len(samples))


__all__ = [
    "HIGH_STAKES_INTENTS",
    "ConsistencyPolicy",
    "ConsistencyResult",
    "majority_vote",
    "should_run_consistency",
]
