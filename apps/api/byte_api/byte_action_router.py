from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .byte_utils import VOLATILE_CACHE_TERMS, approx_tokens
from .config import get_settings
from .schemas import ChatRequest

ACTION_KEYS = (
    "verified_reuse",
    "context_distill",
    "rag_budget_controller",
    "tool_contract_gate",
    "output_bound",
    "repair_not_retry",
    "savings_ledger",
    "gateway_slo_scheduler",
    "batch_offline",
    "runtime_evidence",
    "reasoning_budget_gate",
    "claim_level_cascade",
    "prediction_prepared_tokens",
    "confidence_cascade",
)

ROUTED_ACTION_KEYS = (
    "context_distill",
    "rag_budget_controller",
    "tool_contract_gate",
    "output_bound",
    "repair_not_retry",
    "reasoning_budget_gate",
    "claim_level_cascade",
    "prediction_prepared_tokens",
)

ALWAYS_CONSIDERED_KEYS = (
    "verified_reuse",
    "savings_ledger",
    "gateway_slo_scheduler",
    "runtime_evidence",
    "batch_offline",
    "confidence_cascade",
)


@dataclass(slots=True)
class ActionBid:
    key: str
    score: int
    expected_tokens: int
    expected_latency_ms: int
    reason: str
    calibration_only: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "score": self.score,
            "expected_tokens": self.expected_tokens,
            "expected_latency_ms": self.expected_latency_ms,
            "reason": self.reason,
            "calibration_only": self.calibration_only,
        }


def _message_texts(messages: list[dict[str, Any]]) -> list[str]:
    texts: list[str] = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            parts = [str(item.get("text") or "") for item in content if isinstance(item, dict)]
            texts.append("\n".join(part for part in parts if part))
        elif content is not None:
            texts.append(str(content))
    return texts


def _retrieval_chunks(metadata: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ("retrieval_chunks", "workspace_context", "chunks"):
        value = metadata.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
    return []


def _tool_choice_is_explicit(request: ChatRequest) -> bool:
    choice = request.tool_choice
    if isinstance(choice, dict):
        return True
    if isinstance(choice, str):
        return choice.lower() not in {"auto", "none", ""}
    return False


def _has_structured_output(text: str, request: ChatRequest, output_contract: str) -> bool:
    if request.response_format:
        return True
    lowered = text.lower()
    if output_contract:
        return True
    return any(term in lowered for term in ("json", "table", "schema", "exactly", "sections:", "bullets", "checklist"))


def _long_context_policy(*, prompt: str, prompt_tokens: int, retrieval_count: int, context_kind: str, intent_class: str) -> str:
    lowered = prompt.lower()
    positional_terms = ("diff", "patch", "line ", "table", "csv", "formula", "equation", "contract", "policy clause")
    if context_kind == "code" or any(term in lowered for term in positional_terms):
        return "positional_exact"
    if retrieval_count:
        return "retrieval_budgeted"
    if intent_class == "full_generation":
        return "protected_full_generation"
    if prompt_tokens >= 700:
        return "distill_candidate"
    return "passthrough"


def _risk_class(prompt: str, intent_class: str) -> str:
    lowered = prompt.lower()
    if intent_class in {"code_edit", "full_generation"}:
        return "high_precision"
    if any(term in lowered for term in VOLATILE_CACHE_TERMS):
        return "volatile"
    if any(term in lowered for term in ("credential", "secret", "private key", "token", "password")):
        return "sensitive"
    return "normal"


def _expected_schema_tokens(tools: list[dict[str, Any]]) -> int:
    return sum(approx_tokens(str(tool)) for tool in tools)


def build_action_router_plan(
    *,
    request: ChatRequest,
    messages: list[dict[str, Any]],
    surface: str,
    flags: dict[str, Any],
    intent_class: str,
    context_kind: str,
    output_contract: str,
) -> dict[str, Any]:
    metadata = request.metadata or {}
    preset = str(flags.get("preset") or "balanced")
    texts = _message_texts(messages)
    prompt = "\n".join(texts)
    prompt_tokens = sum(approx_tokens(text) for text in texts)
    chunks = _retrieval_chunks(metadata)
    tools = request.tools or []
    tools_before = len(tools)
    explicit_tool_choice = _tool_choice_is_explicit(request)
    risk_class = _risk_class(prompt, intent_class)
    long_context_policy = _long_context_policy(
        prompt=prompt,
        prompt_tokens=prompt_tokens,
        retrieval_count=len(chunks),
        context_kind=context_kind,
        intent_class=intent_class,
    )
    slo_class = str(metadata.get("slo_class") or "").lower()
    is_batch = bool(metadata.get("batch_job_id") or surface == "byte_batch" or slo_class == "batch")
    structured_output = _has_structured_output(prompt, request, output_contract)
    full_generation = intent_class == "full_generation" or long_context_policy == "protected_full_generation"
    bids: list[ActionBid] = []

    distill_floor = 420 if preset in {"max_savings", "maximum"} else 760 if preset == "balanced" else 1200
    if bool(flags.get("context_distill")) and preset != "reliability_first" and not full_generation and prompt_tokens >= distill_floor:
        ratio = 0.38 if preset in {"max_savings", "maximum"} else 0.28 if preset == "balanced" else 0.2
        bids.append(ActionBid("context_distill", 84, max(0, int(prompt_tokens * ratio)), 18, "long separable context"))
    if bool(flags.get("rag_budget_controller")) and chunks:
        chunk_tokens = sum(approx_tokens(str(chunk.get("text") or chunk.get("content") or chunk)) for chunk in chunks)
        try:
            budget = int(metadata.get("rag_token_budget") or 1200)
        except (TypeError, ValueError):
            budget = 1200
        expected = max(0, chunk_tokens - budget) if chunk_tokens else max(0, (len(chunks) - 4) * 80)
        bids.append(ActionBid("rag_budget_controller", 88, expected, 12, "retrieval budget present"))
    if bool(flags.get("tool_contract_gate")) and tools_before > 6 and not explicit_tool_choice and not (tools_before > 0 and get_settings().agentic_tool_carveout_enabled):
        expected = max(0, _expected_schema_tokens(tools) - _expected_schema_tokens(tools[:6]))
        bids.append(ActionBid("tool_contract_gate", 78, expected, 8, "automatic tool list can be narrowed"))
    if bool(flags.get("output_bound")) and structured_output and not full_generation and preset != "reliability_first":
        expected_output = 180 if preset in {"max_savings", "maximum"} else 120 if preset == "balanced" else 80
        bids.append(ActionBid("output_bound", 52, expected_output, 20, "bounded structured output"))
    if bool(flags.get("repair_not_retry")) and structured_output and not str(surface).endswith("stream"):
        bids.append(ActionBid("repair_not_retry", 34, 60, 35, "bounded repair candidate"))
    if bool(flags.get("reasoning_budget_gate")):
        score = 48 if risk_class == "normal" and not full_generation else 22
        bids.append(ActionBid("reasoning_budget_gate", score, 180, 30, "reasoning budget enforcement"))
    if bool(flags.get("claim_level_cascade")) and structured_output and risk_class in {"normal", "high_precision"}:
        bids.append(ActionBid("claim_level_cascade", 36, 0, 0, "claim-level section reuse"))
    active_content = str(metadata.get("active_content") or metadata.get("content") or "")
    if bool(flags.get("prediction_prepared_tokens")) and context_kind == "code" and len(active_content) >= 120:
        bids.append(ActionBid("prediction_prepared_tokens", 42, approx_tokens(active_content[:16000]), 15, "code prediction candidate", calibration_only=True))

    bid_by_key = {bid.key: bid for bid in bids}
    activated: list[str] = []
    skipped: list[dict[str, str]] = []
    for key in ALWAYS_CONSIDERED_KEYS:
        if key == "batch_offline" and not is_batch:
            continue
        if bool(flags.get(key)):
            activated.append(key)
    for key in ROUTED_ACTION_KEYS:
        if not bool(flags.get(key)):
            skipped.append({"key": key, "reason": "disabled"})
        elif key in bid_by_key:
            activated.append(key)
        else:
            skipped.append({"key": key, "reason": "no request-local opportunity"})

    projected_tokens = sum(max(0, bid.expected_tokens) for bid in bids if bid.key in activated and not bid.calibration_only)
    projected_latency_ms = sum(max(0, bid.expected_latency_ms) for bid in bids if bid.key in activated and not bid.calibration_only)
    fast_thought_state = "disabled"
    if bool(flags.get("reasoning_budget_gate")):
        fast_thought_state = "candidate_low_effort" if risk_class == "normal" and not full_generation else "guarded"

    return {
        "state": "active",
        "activated_actions": list(dict.fromkeys(activated)),
        "skipped_actions": skipped,
        "bids": [bid.as_dict() for bid in sorted(bids, key=lambda item: (-item.score, item.key))],
        "shared_preflight": {
            "prompt_tokens": prompt_tokens,
            "message_count": len(messages),
            "retrieval_chunks": len(chunks),
            "tools_before": tools_before,
            "explicit_tool_choice": explicit_tool_choice,
            "risk_class": risk_class,
            "intent_class": intent_class,
            "context_kind": context_kind,
            "surface": surface,
        },
        "long_context_policy": long_context_policy,
        "fast_thought_state": fast_thought_state,
        "preset": preset,
        "activated_cost_delta": {
            "projected_tokens_saved": projected_tokens,
            "projected_latency_ms": projected_latency_ms,
            "claim_state": "measured_after_provider" if projected_tokens else "no_claim",
        },
    }


def apply_action_router_plan(
    optimizations: dict[str, Any],
    plan: dict[str, Any],
    *,
    explicit_overrides: set[str] | None = None,
) -> dict[str, Any]:
    explicit_overrides = explicit_overrides or set()
    for skipped in plan.get("skipped_actions", []):
        if not isinstance(skipped, dict):
            continue
        key = str(skipped.get("key") or "")
        if key in explicit_overrides:
            continue
        if key in ROUTED_ACTION_KEYS:
            optimizations[key] = False
    optimizations["action_router_state"] = str(plan.get("state") or "active")
    optimizations["activated_actions"] = [str(item) for item in plan.get("activated_actions", [])]
    optimizations["skipped_actions"] = [item for item in plan.get("skipped_actions", []) if isinstance(item, dict)]
    optimizations["action_router_decision"] = {
        "state": plan.get("state"),
        "shared_preflight": plan.get("shared_preflight") or {},
        "bids": plan.get("bids") or [],
        "long_context_policy": plan.get("long_context_policy") or "",
        "fast_thought_state": plan.get("fast_thought_state") or "",
    }
    optimizations["long_context_policy"] = str(plan.get("long_context_policy") or "")
    optimizations["fast_thought_state"] = str(plan.get("fast_thought_state") or "")
    optimizations["activated_cost_delta"] = dict(plan.get("activated_cost_delta") or {})
    return optimizations
