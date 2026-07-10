"""Pure-unit locks for the v0.8.1 CLI QA backend fixes (no app/DB needed).

Covers the ChatRequest message/token-alias validators (BV-055/072), the Anthropic translator
role + empty validation (BV-055/072), the reasoning-budget reservation (BV-037), the resolved
model echo + opaque id helpers (BV-038/073), and the attest verify-key material (BV-018/033).
"""

from __future__ import annotations

import hashlib
import hmac

import pytest
from byte_api import byte_attest
from byte_api.config import get_settings
from byte_api.schemas import ChatRequest
from pydantic import ValidationError

# --- BV-055 / BV-072: ChatRequest validation + max_completion_tokens alias ---


def test_chat_request_requires_at_least_one_message() -> None:
    with pytest.raises(ValidationError):
        ChatRequest(model="auto", messages=[])


def test_chat_request_rejects_system_only() -> None:
    with pytest.raises(ValidationError):
        ChatRequest(model="auto", messages=[{"role": "system", "content": "be brief"}])


def test_chat_request_rejects_assistant_only() -> None:
    with pytest.raises(ValidationError):
        ChatRequest(model="auto", messages=[{"role": "assistant", "content": "hi"}])


def test_chat_request_accepts_user_turn() -> None:
    req = ChatRequest(model="auto", messages=[{"role": "user", "content": "hi"}])
    assert req.messages[0].role == "user"


def test_chat_request_normalizes_developer_role() -> None:
    req = ChatRequest(
        model="auto",
        messages=[
            {"role": "developer", "content": "Keep code changes focused."},
            {"role": "user", "content": "Fix the failing test."},
        ],
    )
    assert req.messages[0].role == "system"


def test_chat_request_accepts_tool_result_turn() -> None:
    # A system + assistant(tool_call) + tool(result) turn is a legitimate follow-up.
    req = ChatRequest(
        model="auto",
        messages=[
            {"role": "system", "content": "x"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "content": "42", "tool_call_id": "t1"},
        ],
    )
    assert any(m.role == "tool" for m in req.messages)


def test_max_completion_tokens_folds_into_max_tokens() -> None:
    req = ChatRequest(model="auto", messages=[{"role": "user", "content": "hi"}], max_completion_tokens=128)
    assert req.max_tokens == 128


def test_explicit_max_tokens_wins_over_alias() -> None:
    req = ChatRequest(model="auto", messages=[{"role": "user", "content": "hi"}], max_tokens=64, max_completion_tokens=999)
    assert req.max_tokens == 64


# --- BV-055 / BV-072: Anthropic translator role + empty validation ---


def test_anthropic_translator_rejects_unknown_role() -> None:
    from byte_api.services import anthropic_to_chat_request

    with pytest.raises(ValueError, match="BYTE_MESSAGES_INVALID_ROLE"):
        anthropic_to_chat_request({"model": "auto", "max_tokens": 16, "messages": [{"role": "banana", "content": "hi"}]})


def test_anthropic_translator_rejects_empty_and_system_only() -> None:
    from byte_api.services import anthropic_to_chat_request

    with pytest.raises(ValueError, match="BYTE_MESSAGES_EMPTY"):
        anthropic_to_chat_request({"model": "auto", "max_tokens": 16, "messages": []})
    with pytest.raises(ValueError, match="BYTE_MESSAGES_EMPTY"):
        anthropic_to_chat_request({"model": "auto", "system": "be brief", "max_tokens": 16, "messages": []})


def test_anthropic_translator_accepts_user_turn() -> None:
    from byte_api.services import anthropic_to_chat_request

    req = anthropic_to_chat_request({"model": "auto", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]})
    assert req.messages[-1].role == "user"


# --- BV-037: reasoning-budget reservation + budget finish-reason detection ---


def test_finish_reason_hit_budget() -> None:
    from byte_api.services import _finish_reason_hit_budget

    assert _finish_reason_hit_budget("length") is True
    assert _finish_reason_hit_budget("max_tokens") is True
    assert _finish_reason_hit_budget("max_output_tokens") is True
    assert _finish_reason_hit_budget("stop") is False
    assert _finish_reason_hit_budget("") is False
    assert _finish_reason_hit_budget(None) is False


def test_reserve_reasoning_budget_floors_small_max_tokens_for_reasoning_model() -> None:
    from byte_api.services import _reserve_reasoning_output_budget

    get_settings.cache_clear()
    floor = get_settings().reasoning_output_floor_tokens
    assert floor > 0
    payload = {"max_tokens": 5}
    optimizations: dict = {}
    _reserve_reasoning_output_budget(payload, {"family": "reasoning"}, optimizations)
    assert payload["max_tokens"] == floor
    assert optimizations["reasoning_output_budget_metrics"]["requested_max_tokens"] == 5


def test_reserve_reasoning_budget_noop_for_non_reasoning_model() -> None:
    from byte_api.services import _reserve_reasoning_output_budget

    payload = {"max_tokens": 5}
    optimizations: dict = {}
    _reserve_reasoning_output_budget(payload, {"family": "compatible", "supports_reasoning_effort": False}, optimizations)
    # A normal model keeps its (deliberately small) budget unchanged.
    assert payload["max_tokens"] == 5
    assert "reasoning_output_budget_metrics" not in optimizations


def test_reserve_reasoning_budget_never_lowers_a_large_budget() -> None:
    from byte_api.services import _reserve_reasoning_output_budget

    payload = {"max_tokens": 4096}
    optimizations: dict = {}
    _reserve_reasoning_output_budget(payload, {"family": "reasoning"}, optimizations)
    assert payload["max_tokens"] == 4096


# --- BV-038 / BV-073: resolved model echo + opaque ids ---


def test_resolved_model_echo_prefers_selected_alias() -> None:
    from byte_api.app import _resolved_model_echo

    assert _resolved_model_echo({"selected_alias": "byte-2-flash", "alias": "auto"}, "auto") == "byte-2-flash"
    assert _resolved_model_echo({}, "fallback-model") == "fallback-model"


def test_opaque_ids_are_non_sequential_and_unique() -> None:
    from byte_api.app import _chat_completion_id, _text_completion_id

    a = _chat_completion_id({"request_id": 1636})
    b = _chat_completion_id({"request_id": 1637})
    assert a.startswith("chatcmpl-") and not a.startswith("byte-")
    assert a != b
    # The bare row id is not the visible suffix prefix.
    assert "byte-1636" not in a
    assert _text_completion_id({"request_id": 5}).startswith("cmpl-")


def test_lookup_error_response_maps_disabled_and_unknown_to_404() -> None:
    from byte_api.app import _lookup_error_response

    disabled = _lookup_error_response(LookupError("BYTE_MODEL_DISABLED"))
    assert disabled.status_code == 404
    unknown = _lookup_error_response(LookupError("BYTE_MODEL_NOT_FOUND"))
    assert unknown.status_code == 404
    other = _lookup_error_response(LookupError("BYTE_ALIAS_NOT_CONFIGURED"))
    assert other.status_code == 503


# --- BV-018 / BV-033: attest verify-key material is HMAC-consistent ---


def test_verify_key_material_reproduces_fingerprint_and_signature() -> None:
    material = byte_attest.verify_key_material_for_org(7)
    key_bytes = bytes.fromhex(material["key_hex"])
    # fingerprint == sha256(raw key)[:16] (matches key_fingerprint_for_org and the CLI recompute).
    assert hashlib.sha256(key_bytes).hexdigest()[:16] == material["fingerprint"]
    assert material["fingerprint"] == byte_attest.key_fingerprint_for_org(7)
    # The key reproduces the server's signature over a real envelope's digest.
    env = byte_attest.sign_for_org(7, {"plan": "x"}, schema_version="byte.plan.v1", signed_at="2026-06-08T00:00:00Z")
    recomputed = hmac.new(key_bytes, env["payload_sha256"].encode(), hashlib.sha256).hexdigest()
    assert recomputed == env["signature"]


def test_verify_key_material_is_per_org() -> None:
    a = byte_attest.verify_key_material_for_org(1)
    b = byte_attest.verify_key_material_for_org(2)
    assert a["key_hex"] != b["key_hex"]
    assert a["fingerprint"] != b["fingerprint"]
