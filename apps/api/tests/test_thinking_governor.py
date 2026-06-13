"""Byte thinking governor: mechanical agentic continuations on thinking-priced providers run
with thinking disabled; planning turns, client-pinned knobs, other providers, and the org
opt-out all keep full thinking."""

from __future__ import annotations

import json
from typing import Any
from uuid import uuid4

from byte_api import services
from byte_api.app import create_app
from byte_api.native_adapters import ByteNativeResult, _chat_payload
from fastapi.testclient import TestClient

_TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Read", "parameters": {"type": "object", "properties": {}}}}]


def _mechanical_transcript() -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": "Fix the failing test."},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "exit code 1: expected 41 got 40"},
    ]


def _setup(client: TestClient) -> tuple[dict[str, str], str, str]:
    suffix = uuid4().hex[:8]
    signup = client.post("/api/v1/auth/signup", json={"email": f"tg-{suffix}@byte.test", "password": "Byte-password-123", "org_name": f"Org {suffix}"})
    headers = {"Authorization": f"Bearer {signup.json()['access_token']}"}
    alias = f"byte-tg-{suffix}"
    endpoint = client.post("/api/v1/endpoints", headers=headers, json={"label": f"endpoint-{alias}", "endpoint_url": f"https://deepseek-{alias}.byte.test/v1", "secret_key": "secret", "adapter_profile": "byte_compatible"})
    client.post("/api/v1/aliases", headers=headers, json={"endpoint_id": endpoint.json()["id"], "alias": alias, "model_ref": "deepseek-v4-flash", "input_price_per_million": 0.14, "output_price_per_million": 0.28})
    key = client.post("/api/v1/keys", headers=headers, json={"name": "tg"}).json()["key"]
    return headers, alias, key


def _capture(monkeypatch) -> list[dict[str, Any]]:
    captured: list[dict[str, Any]] = []

    async def fake(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        captured.append(json.loads(json.dumps({k: v for k, v in payload.items() if k != "secret_key"})))
        return ByteNativeResult(content="ok", usage={"prompt_tokens": 60, "completion_tokens": 8}, finish_reason="stop")

    monkeypatch.setattr(services, "native_complete", fake)
    return captured


def test_mechanical_turn_disables_thinking(monkeypatch) -> None:
    captured = _capture(monkeypatch)
    with TestClient(create_app()) as client:
        _headers, alias, key = _setup(client)
        response = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json={"model": alias, "messages": _mechanical_transcript(), "tools": _TOOLS})
        assert response.status_code == 200, response.text
    assert captured[0].get("thinking") == {"type": "disabled"}


def test_planning_turn_keeps_full_thinking(monkeypatch) -> None:
    captured = _capture(monkeypatch)
    messages = [*_mechanical_transcript(), {"role": "assistant", "content": "fixed"}, {"role": "user", "content": "Now plan the refactor of the billing module."}]
    with TestClient(create_app()) as client:
        _headers, alias, key = _setup(client)
        response = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json={"model": alias, "messages": messages, "tools": _TOOLS})
        assert response.status_code == 200, response.text
    assert "thinking" not in captured[0]


def test_org_opt_out_keeps_full_thinking(monkeypatch) -> None:
    captured = _capture(monkeypatch)
    with TestClient(create_app()) as client:
        headers, alias, key = _setup(client)
        patched = client.patch("/api/v1/optimizations", headers=headers, json={"thinking_governor": False})
        assert patched.status_code == 200
        response = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json={"model": alias, "messages": _mechanical_transcript(), "tools": _TOOLS})
        assert response.status_code == 200, response.text
    assert "thinking" not in captured[0]


def test_chat_payload_strips_thinking_for_other_hosts() -> None:
    body = _chat_payload({"model_ref": "gpt-5.1", "endpoint_url": "https://api.openai.com/v1", "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": "hi"}]})
    assert "thinking" not in body
    kept = _chat_payload({"model_ref": "deepseek-v4-flash", "endpoint_url": "https://api.deepseek.com/v1", "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": "hi"}]})
    assert kept.get("thinking") == {"type": "disabled"}
