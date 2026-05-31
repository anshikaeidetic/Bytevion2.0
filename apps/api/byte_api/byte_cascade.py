from __future__ import annotations

import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class CascadePolicy:
    enabled: bool
    confidence_threshold: float
    preset: str
    reason: str = ""
    escalate_allowed: bool = False
    mode: str = "cost"

    @staticmethod
    def for_request(
        *,
        preset: str,
        routing_status: str,
        is_stream: bool,
        selected_lane: str,
        intent_class: str,
    ) -> CascadePolicy:
        if preset == "reliability_first":
            return CascadePolicy(False, 1.0, preset, "reliability_first")
        if is_stream:
            return CascadePolicy(False, 1.0, preset, "streaming")
        if routing_status != "active":
            return CascadePolicy(False, 1.0, preset, "routing_inactive")
        if selected_lane == "efficiency":
            return CascadePolicy(False, 1.0, preset, "already_efficiency")
        if selected_lane == "precision" and preset not in {"max_savings", "lowest_latency", "maximum"}:
            return CascadePolicy(False, 1.0, preset, "routing_chose_precision")
        if intent_class in {"full_generation", "creative"}:
            return CascadePolicy(False, 1.0, preset, "full_generation")
        threshold = 0.50 if preset in {"max_savings", "maximum"} else 0.55
        return CascadePolicy(True, threshold, preset)

    @staticmethod
    def for_escalation(
        *,
        preset: str,
        routing_status: str,
        is_stream: bool,
        selected_lane: str,
        intent_class: str,
        mode: str,
    ) -> CascadePolicy:
        """Cascade policy for the verified accuracy path. Reuses ``for_request``'s
        disable rules so the cheap-first probe path is byte-for-byte the same, then
        -- only when ``mode == 'accuracy'`` -- enables the escalation edge for the
        two presets ``for_request`` deliberately disables (``reliability_first`` and
        the default ``balanced`` lane). Streaming / routing-inactive / already-cheap /
        full-generation+creative stay disabled in every mode, so accuracy mode can
        only ever route a cheap answer *up* to the strong alias, never down."""
        normalized_mode = (mode or "cost").strip().lower() or "cost"
        if normalized_mode != "accuracy":
            base = CascadePolicy.for_request(
                preset=preset,
                routing_status=routing_status,
                is_stream=is_stream,
                selected_lane=selected_lane,
                intent_class=intent_class,
            )
            base.mode = normalized_mode
            return base
        # Hard disables that hold even in accuracy mode (never escalate these).
        if is_stream:
            return CascadePolicy(False, 1.0, preset, "streaming", False, normalized_mode)
        if routing_status != "active":
            return CascadePolicy(False, 1.0, preset, "routing_inactive", False, normalized_mode)
        if selected_lane == "efficiency":
            return CascadePolicy(False, 1.0, preset, "already_efficiency", False, normalized_mode)
        if intent_class in {"full_generation", "creative"}:
            return CascadePolicy(False, 1.0, preset, "full_generation", False, normalized_mode)
        # reliability_first and balanced are the cases for_request force-disables; accuracy
        # mode turns them into an escalate-allowed verified cascade.
        threshold = 0.50 if preset in {"max_savings", "maximum"} else (0.86 if preset == "reliability_first" else 0.55)
        return CascadePolicy(True, threshold, preset, "accuracy_escalation", True, normalized_mode)

    def as_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "confidence_threshold": self.confidence_threshold,
            "preset": self.preset,
            "reason": self.reason,
            "escalate_allowed": self.escalate_allowed,
            "mode": self.mode,
        }


def should_escalate(
    *,
    confidence: float,
    quality_pass: bool,
    verifier_failed: bool,
    policy: CascadePolicy,
) -> tuple[bool, str]:
    """Decide whether a cheap probe answer should be escalated to the strong alias.

    Pure and dependency-free (mirrors ``score_response_confidence``'s style) so it is
    unit-testable without a DB or network. ``quality_pass`` is the already-normalized
    verdict from the deterministic quality gate and ``verifier_failed`` the receipt
    verdict, so the pass-state set is owned by the caller and never duplicated here.

    Returns ``(escalate?, reason)``. In ``cost`` mode the answer is never escalated:
    a low-confidence reject simply returns ``None`` upstream and the strong path runs
    implicitly, exactly as it does today. Escalation is the only new control edge and
    is one-directional (cheap -> strong), so accuracy can only rise."""
    if not policy.enabled:
        return False, policy.reason or "disabled"
    if not policy.escalate_allowed:
        return False, "cost_mode"
    if confidence < policy.confidence_threshold:
        return True, "low_confidence"
    if verifier_failed:
        return True, "verifier_failed"
    if not quality_pass:
        return True, "quality_gate"
    return False, "accept"


@dataclass(slots=True)
class CascadeResult:
    accepted: bool
    confidence: float
    content: str
    telemetry: dict[str, Any] = field(default_factory=dict)
    signals: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"accepted": self.accepted, "confidence": round(self.confidence, 4), "signals": {k: round(v, 4) for k, v in self.signals.items()}}


def score_response_confidence(
    prompt: str,
    content: str,
    *,
    intent_class: str,
    finish_reason: str,
    logprob_mean: float | None = None,
) -> tuple[float, dict[str, float]]:
    if not content.strip():
        return 0.0, {"empty": 0.0}
    signals: dict[str, float] = {}
    if finish_reason in ("length", "max_tokens", "max_output_tokens"):
        signals["completion"] = 0.15
    elif content.rstrip().endswith(("...", "[truncated]")):
        signals["completion"] = 0.25
    else:
        signals["completion"] = 0.95
    lowered_prompt = prompt.lower()
    lowered_output = content.lower()
    quoted: list[str] = []
    for marker in ("`", '"'):
        parts = lowered_prompt.split(marker)
        quoted.extend(p.strip() for i, p in enumerate(parts) if i % 2 == 1 and 2 <= len(p.strip()) <= 80 and "\n" not in p)
    if quoted:
        preserved = sum(1 for t in quoted[:12] if t in lowered_output)
        signals["terms"] = preserved / min(len(quoted), 12)
    else:
        signals["terms"] = 0.80
    if intent_class in ("code_example", "code_edit"):
        has_code = "```" in content or "def " in content or "function " in content or "class " in content
        balanced = content.count("```") % 2 == 0
        signals["structure"] = 0.90 if (has_code and balanced) else 0.30
    else:
        signals["structure"] = 0.85 if len(content.strip()) >= 20 else 0.30
    if any(t in lowered_prompt for t in ("cite", "citation", "source", "reference")):
        has_citation = bool(re.search(r"\[[0-9]+\]|\[source:|\(source:|https?://", content, re.I))
        signals["citation"] = 0.90 if has_citation else 0.25
    if logprob_mean is not None:
        # logprob_mean is the mean per-token natural log probability of generated
        # tokens (always <= 0). exp(mean) is the geometric-mean probability per
        # token, a clean [0, 1] confidence signal.
        import math
        try:
            signals["logprob"] = max(0.0, min(1.0, math.exp(float(logprob_mean))))
        except (ValueError, OverflowError):
            signals["logprob"] = 0.5
    return sum(signals.values()) / len(signals), signals


_ABSTENTION_RE = re.compile(
    r"\b(not (?:in|present|found|mentioned|covered|available|specified|stated|provided|given)"
    r"|cannot (?:determine|find|answer|tell|locate)"
    r"|can't (?:determine|find|answer|tell|locate)"
    r"|no (?:information|mention|details?|data|reference)"
    r"|(?:isn't|is not|aren't|are not|wasn't|was not) (?:in|provided|included|mentioned|specified)"
    r"|insufficient (?:context|information)"
    r"|don't have (?:enough|the) (?:information|context|details?)"
    r"|unable to (?:find|determine|answer|locate))\b",
    re.IGNORECASE,
)
_HEDGE_RE = re.compile(
    r"\b(appears?|seems?|seemingly|might|may be|possibly|perhaps|unclear|uncertain|presumably)\b",
    re.IGNORECASE,
)

_ORACLE_PROMPT = (
    "You check whether an answer is complete given a summary of the full document.\n\n"
    "Question: {question}\n\n"
    "Proposed answer:\n{answer}\n\n"
    "Summary of the full document:\n{digest}\n\n"
    "Reply with exactly one line: SUFFICIENT if the proposed answer is complete and "
    "consistent with the full document, or INSUFFICIENT if the full document would change "
    "or extend it. If INSUFFICIENT, add the most relevant missing section title after a "
    "colon, for example: INSUFFICIENT: Rollback procedure"
)


@dataclass(slots=True)
class SufficiencyVerdict:
    verdict: str  # "sufficient" | "insufficient" | "uncertain"
    confidence: float
    missing_hint: str = ""
    signals: dict[str, float] = field(default_factory=dict)
    oracle_ms: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "confidence": round(self.confidence, 4),
            "missing_hint": self.missing_hint,
            "oracle_ms": self.oracle_ms,
        }


def score_context_sufficiency(prompt: str, content: str, *, intent_class: str, finish_reason: str) -> tuple[float, dict[str, float]]:
    """A free, deterministic estimate that the context was sufficient to answer.
    Drops to zero when the answer abstains; low when it hedges heavily."""
    base, signals = score_response_confidence(prompt, content, intent_class=intent_class, finish_reason=finish_reason)
    if not content.strip():
        return 0.0, {**signals, "sufficiency": 0.0}
    if _ABSTENTION_RE.search(content):
        signals["abstention"] = 0.0
        return 0.0, signals
    sentences = max(1, content.count(".") + content.count("!") + content.count("?"))
    hedge_signal = max(0.0, 1.0 - len(_HEDGE_RE.findall(content)) / sentences)
    signals["hedge"] = hedge_signal
    return min(base, hedge_signal), signals


async def run_sufficiency_oracle(
    *,
    ask_fn: Callable[[str], Awaitable[str]],
    question: str,
    minimal_answer: str,
    doc_digest: str,
    intent_class: str,
) -> SufficiencyVerdict:
    """Verify, with a cheap model, that a minimal-context answer is sufficient --
    that the full document would not change it. An unparseable or failed reply
    fails safe to a non-sufficient verdict, so a miss is never served."""
    started = time.perf_counter()
    prompt = _ORACLE_PROMPT.format(
        question=question.strip()[:2000],
        answer=minimal_answer.strip()[:4000],
        digest=doc_digest.strip()[:8000],
    )
    try:
        reply = str(await ask_fn(prompt) or "").strip()
    except Exception:
        return SufficiencyVerdict("uncertain", 0.0, "", {"oracle": 0.0}, int((time.perf_counter() - started) * 1000))
    elapsed = int((time.perf_counter() - started) * 1000)
    upper = reply.upper()
    if upper.startswith("SUFFICIENT"):
        return SufficiencyVerdict("sufficient", 1.0, "", {"oracle": 1.0}, elapsed)
    if "INSUFFICIENT" in upper:
        hint = reply.split(":", 1)[1].strip()[:120] if ":" in reply else ""
        return SufficiencyVerdict("insufficient", 1.0, hint, {"oracle": 0.0}, elapsed)
    return SufficiencyVerdict("uncertain", 0.0, "", {"oracle": 0.0}, elapsed)
