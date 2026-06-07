from __future__ import annotations

import os

from byte_api.byte_action_router import (
    apply_action_router_plan,
    build_action_router_plan,
)
from byte_api.config import get_settings
from byte_api.schemas import ByteMessage, ChatRequest


def _request(content: str, **overrides):
    payload = {
        "model": "byte-test",
        "messages": [ByteMessage(role="user", content=content)],
        **overrides,
    }
    return ChatRequest(**payload)


def _flags(**overrides):
    values = {
        "verified_reuse": True,
        "context_distill": True,
        "rag_budget_controller": True,
        "tool_contract_gate": True,
        "output_bound": True,
        "repair_not_retry": True,
        "savings_ledger": True,
        "gateway_slo_scheduler": True,
        "batch_offline": True,
        "runtime_evidence": True,
        "reasoning_budget_gate": False,
        "claim_level_cascade": False,
        "prediction_prepared_tokens": False,
    }
    values.update(overrides)
    return values


def test_action_router_skips_clear_no_opportunity_controls() -> None:
    request = _request("Define Byte request evidence.")
    flags = _flags()
    plan = build_action_router_plan(
        request=request,
        messages=[message.model_dump() for message in request.messages],
        surface="byte",
        flags=flags,
        intent_class="short_answer",
        context_kind="chat",
        output_contract="",
    )
    optimizations = apply_action_router_plan(flags.copy(), plan)

    assert optimizations["action_router_state"] == "active"
    assert "verified_reuse" in optimizations["activated_actions"]
    assert optimizations["context_distill"] is False
    assert optimizations["rag_budget_controller"] is False
    assert optimizations["tool_contract_gate"] is False
    assert optimizations["long_context_policy"] == "passthrough"
    assert plan["activated_cost_delta"]["claim_state"] == "no_claim"


def test_action_router_activates_rag_tool_and_context_candidates() -> None:
    # This case exercises the tool_contract_gate BID logic, which the default-on agentic carve-out now
    # suppresses for tool-bearing requests. Turn the carve-out off so the gate's narrowing bid is the
    # behaviour under test (the carve-out itself is covered in test_cli_backend_fixes.py).
    os.environ["BYTE_AGENTIC_TOOL_CARVEOUT"] = "0"
    get_settings.cache_clear()
    try:
        chunks = [
            {"id": f"c{index}", "text": "refund billing policy evidence " * 120}
            for index in range(9)
        ]
        tools = [
            {"type": "function", "function": {"name": f"lookup_{index}", "description": "refund billing policy search"}}
            for index in range(9)
        ]
        request = _request(
            "Analyze the retrieved refund billing evidence and return JSON with risks and next actions. " * 70,
            metadata={"retrieval_chunks": chunks, "rag_token_budget": 700},
            tools=tools,
            tool_choice="auto",
            response_format={"type": "json_object"},
        )
        plan = build_action_router_plan(
            request=request,
            messages=[message.model_dump() for message in request.messages],
            surface="byte",
            flags=_flags(reasoning_budget_gate=True),
            intent_class="analysis",
            context_kind="chat",
            output_contract="json",
        )

        assert {"context_distill", "rag_budget_controller", "tool_contract_gate", "output_bound", "reasoning_budget_gate"}.issubset(set(plan["activated_actions"]))
        assert plan["long_context_policy"] == "retrieval_budgeted"
        assert plan["fast_thought_state"] == "candidate_low_effort"
        assert plan["activated_cost_delta"]["projected_tokens_saved"] > 0
    finally:
        os.environ.pop("BYTE_AGENTIC_TOOL_CARVEOUT", None)
        get_settings.cache_clear()


def test_action_router_preserves_explicit_tool_choice() -> None:
    tools = [
        {"type": "function", "function": {"name": f"lookup_{index}", "description": "policy search"}}
        for index in range(9)
    ]
    request = _request(
        "Use lookup_7 for this Byte policy lookup.",
        tools=tools,
        tool_choice={"type": "function", "function": {"name": "lookup_7"}},
    )
    plan = build_action_router_plan(
        request=request,
        messages=[message.model_dump() for message in request.messages],
        surface="byte",
        flags=_flags(),
        intent_class="explanation",
        context_kind="chat",
        output_contract="",
    )

    assert "tool_contract_gate" not in plan["activated_actions"]
    assert any(item["key"] == "tool_contract_gate" for item in plan["skipped_actions"])
    assert plan["shared_preflight"]["explicit_tool_choice"] is True
