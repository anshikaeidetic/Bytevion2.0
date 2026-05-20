from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class CascadePolicy:
    enabled: bool
    confidence_threshold: float
    preset: str
    reason: str = ""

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
        if selected_lane == "precision" and preset not in {"max_savings", "lowest_latency"}:
            return CascadePolicy(False, 1.0, preset, "routing_chose_precision")
        if intent_class in {"full_generation", "creative"}:
            return CascadePolicy(False, 1.0, preset, "full_generation")
        threshold = 0.50 if preset == "max_savings" else 0.55
        return CascadePolicy(True, threshold, preset)

    def as_dict(self) -> dict[str, Any]:
        return {"enabled": self.enabled, "confidence_threshold": self.confidence_threshold, "preset": self.preset, "reason": self.reason}


@dataclass(slots=True)
class CascadeResult:
    accepted: bool
    confidence: float
    content: str
    telemetry: dict[str, Any] = field(default_factory=dict)
    signals: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"accepted": self.accepted, "confidence": round(self.confidence, 4), "signals": {k: round(v, 4) for k, v in self.signals.items()}}


def score_response_confidence(prompt: str, content: str, *, intent_class: str, finish_reason: str) -> tuple[float, dict[str, float]]:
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
    for marker in ("`", '"', "'"):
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
    return (sum(signals.values()) / len(signals), signals) if signals else (0.0, signals)
