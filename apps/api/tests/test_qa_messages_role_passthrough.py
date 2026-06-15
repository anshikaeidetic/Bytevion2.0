"""Regression: /v1/messages role translation must accept every role real
Anthropic + OpenAI style clients emit, so Claude Code (and any client) works
through the gateway. A genuinely unknown role string is still rejected (BV-072).

Trigger: dogfooding Claude Code through the gateway 400'd with
BYTE_MESSAGES_INVALID_ROLE because the translator only allowed user/assistant
and hard-rejected system/developer/tool/function turns and missing roles.
"""

import pytest
from byte_api.services import anthropic_to_chat_request


def _roles(body):
    return [m.role for m in anthropic_to_chat_request(body).messages]


def test_system_role_inside_messages_is_hoisted_not_rejected() -> None:
    roles = _roles({
        "model": "auto", "max_tokens": 16,
        "messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hi"},
        ],
    })
    assert roles == ["system", "user"]


def test_developer_role_maps_to_system() -> None:
    roles = _roles({
        "model": "auto", "max_tokens": 16,
        "messages": [
            {"role": "developer", "content": "be terse"},
            {"role": "user", "content": "hi"},
        ],
    })
    assert roles == ["system", "user"]


def test_tool_and_function_roles_preserve_tool_role() -> None:
    # tool/function turns keep role 'tool' now (was flattened to 'user', which
    # destroyed tool structure and zeroed harness savings). function -> tool too.
    roles = _roles({
        "model": "auto", "max_tokens": 16,
        "messages": [
            {"role": "user", "content": "use a tool"},
            {"role": "assistant", "content": "ok"},
            {"role": "tool", "content": "tool output"},
            {"role": "function", "content": "fn output"},
            {"role": "user", "content": "continue"},
        ],
    })
    assert roles == ["user", "assistant", "tool", "tool", "user"]


def test_missing_role_defaults_to_user() -> None:
    roles = _roles({
        "model": "auto", "max_tokens": 16,
        "messages": [{"content": "hi there"}],
    })
    assert roles == ["user"]


def test_role_matching_is_case_insensitive() -> None:
    roles = _roles({
        "model": "auto", "max_tokens": 16,
        "messages": [
            {"role": "System", "content": "be brief"},
            {"role": "USER", "content": "hi"},
            {"role": "Assistant", "content": "ok"},
            {"role": "user", "content": "go"},
        ],
    })
    assert roles == ["system", "user", "assistant", "user"]


def test_genuinely_unknown_role_is_still_rejected() -> None:
    # BV-072: a non-empty role outside the real-client union stays a 400.
    with pytest.raises(ValueError, match="BYTE_MESSAGES_INVALID_ROLE"):
        anthropic_to_chat_request({
            "model": "auto", "max_tokens": 16,
            "messages": [{"role": "banana", "content": "hi"}],
        })


def test_full_agentic_turn_with_tool_blocks_translates() -> None:
    # The shape Claude Code sends mid-agentic-loop: tool_use on assistant, tool_result on user.
    # tool_result rides its own role 'tool' turn (carries tool_call_id) instead of collapsing
    # onto the user role -- preserves the tool_use/tool_result pairing the provider needs.
    roles = _roles({
        "model": "auto", "max_tokens": 16, "system": "you are helpful",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "edit the file"}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "edit", "input": {"path": "a.ts"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "done"}]},
        ],
    })
    assert roles == ["system", "user", "assistant", "tool"]
