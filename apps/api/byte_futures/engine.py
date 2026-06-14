"""Byte Conversation Futures + Loop Short-Circuit engine.

Two ways the gateway turns time the user is not waiting into latency the user never feels:

  * **Conversation futures** — sessions have measurably predictable next turns. The gateway
    mines per-org transitions over ``work_class_hash`` (which work class follows which) and,
    when one continuation dominates (count and share floors) and the daily speculation budget
    has room, pre-generates the likely next answer on discounted/efficiency capacity. The
    speculative answer is stored flagged ``speculative`` and is NEVER blind-served: it can only
    reach a response through the salvage verification lane (the live model confirms or patches
    it against the user's actual next prompt) or an exact-match re-store. A wrong speculation
    costs only its EV-bounded, budget-metered price and expires with the cache row.
  * **Loop short-circuit** — when a harness opts in (``byte_loop: gateway`` metadata; the Byte
    CLI sets it), a model tool call whose result the gateway can produce authoritatively (a
    fresh, contract-bound cached tool result, or any virtual Toolspace tool) never travels back
    to the client: the gateway appends the synthetic turns and re-calls the provider itself, up
    to a hop cap, returning the final answer WITH the itemized intermediate transcript so the
    harness can audit and replay. Every absorbed hop deletes a full client round trip and a
    re-prefill.

Pure functions only; wiring, storage, and the provider loop live in services.py.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

_CONTINUATION_PROMPTS: dict[str, str] = {
    "explanation": "Explain that in more detail.",
    "short_answer": "Explain that in more detail.",
    "summary": "Expand the summary with the key supporting details.",
    "structured_output": "Continue.",
    "code_example": "Show the complete code.",
    "code_edit": "Show the complete updated code.",
    "default": "Continue.",
}


@dataclass(frozen=True)
class FuturesPolicy:
    mode: str = "shadow"  # off | shadow | active
    org_enabled: bool = True
    daily_budget_usd: float = 1.0
    min_transition_count: int = 3
    min_transition_share: float = 0.5
    loop_short_circuit_mode: str = "shadow"
    loop_short_circuit_org_enabled: bool = True
    max_hops: int = 3

    @property
    def engaged(self) -> bool:
        return self.mode in {"shadow", "active"} and self.org_enabled

    @property
    def active(self) -> bool:
        return self.mode == "active" and self.org_enabled

    @property
    def loop_active(self) -> bool:
        return self.loop_short_circuit_mode == "active" and self.loop_short_circuit_org_enabled

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "org_enabled": self.org_enabled,
            "daily_budget_usd": self.daily_budget_usd,
            "min_transition_count": self.min_transition_count,
            "min_transition_share": self.min_transition_share,
            "loop_short_circuit_mode": self.loop_short_circuit_mode,
            "loop_short_circuit_org_enabled": self.loop_short_circuit_org_enabled,
            "max_hops": self.max_hops,
        }


def transition_prediction(
    transitions: list[tuple[str, int]],
    *,
    min_count: int = 3,
    min_share: float = 0.5,
) -> tuple[str, float] | None:
    """Pick the dominant next work class from observed (to_hash, count) transitions, or None
    when no continuation clears both the count and share floors. Deterministic tie-break."""
    counted = [(str(to_hash), int(count)) for to_hash, count in transitions or [] if str(to_hash) and int(count) > 0]
    if not counted:
        return None
    total = sum(count for _, count in counted)
    best_hash, best_count = max(counted, key=lambda item: (item[1], item[0]))
    share = best_count / total if total else 0.0
    if best_count < max(1, min_count) or share < min(1.0, max(0.0, min_share)):
        return None
    return best_hash, round(share, 4)


def continuation_prompt(intent_class: str) -> str:
    return _CONTINUATION_PROMPTS.get(str(intent_class or "").strip() or "default", _CONTINUATION_PROMPTS["default"])


def speculative_messages(
    messages: list[dict[str, Any]],
    answer: str,
    follow_up: str,
) -> list[dict[str, Any]]:
    """The next-turn transcript a follow-up would produce: prior turns + the just-served answer
    + the predicted user follow-up. This is what gets pre-generated against."""
    return [
        *[dict(item) for item in messages or []],
        {"role": "assistant", "content": answer},
        {"role": "user", "content": follow_up},
    ]


def loop_short_circuit_admitted(metadata: dict[str, Any] | None, policy: FuturesPolicy) -> bool:
    """Short-circuiting is OPT-IN per request: the harness must declare it understands that the
    gateway may continue the loop on its behalf (the Byte CLI sets this by default)."""
    if not policy.loop_active:
        return False
    value = str((metadata or {}).get("byte_loop") or "").strip().lower()
    return value == "gateway"


def synthetic_tool_turns(
    assistant_content: str,
    tool_calls: list[dict[str, Any]],
    results: dict[str, str],
) -> list[dict[str, Any]]:
    """The two-sided synthetic turn the gateway appends when it satisfies tool calls itself:
    the assistant's tool_calls message followed by one tool message per call, in call order."""
    turns: list[dict[str, Any]] = [
        {"role": "assistant", "content": assistant_content or "", "tool_calls": [dict(call) for call in tool_calls]}
    ]
    for call in tool_calls:
        call_id = str(call.get("id") or "")
        turns.append({"role": "tool", "tool_call_id": call_id, "content": str(results.get(call_id) or "")})
    return turns


def loop_trace_entry(
    *,
    hop: int,
    tool_calls: list[dict[str, Any]],
    sources: dict[str, str],
    tokens_in: int,
    tokens_out: int,
) -> dict[str, Any]:
    """One auditable entry per absorbed hop: which calls the gateway satisfied, from where."""
    described = []
    for call in tool_calls:
        func = call.get("function") if isinstance(call.get("function"), dict) else call
        call_id = str(call.get("id") or "")
        described.append(
            {
                "id": call_id,
                "name": str(func.get("name") or ""),
                "arguments": str(func.get("arguments") or "")[:400],
                "source": sources.get(call_id, "unknown"),
            }
        )
    return {"hop": hop, "satisfied_calls": described, "tokens_in": tokens_in, "tokens_out": tokens_out}


def serialize_loop_trace(entries: list[dict[str, Any]]) -> str:
    return json.dumps(entries, separators=(",", ":"), default=str)
