"""Byte Context Engine wiring: stale agentic tool bodies reach the provider as typed
digests with recall handles, originals stay served by byte_recall, accounting flows
through the compression channel, and the org toggle restores verbatim pass-through."""

from __future__ import annotations

import asyncio
import json
from typing import Any
from uuid import uuid4

from byte_api import services
from byte_api.app import create_app
from byte_api.db import SessionLocal, engine
from byte_api.models import ByteRequest
from byte_api.native_adapters import ByteNativeResult
from fastapi.testclient import TestClient
from sqlalchemy import select

_TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]

_BIG_LOG = "\n".join(
    [f"test_case_{i} PASSED in 0.{i:03d}s with output row checksum {i * 7}" for i in range(220)]
    + ["test_billing FAILED expected 41 got 40", "exit code 1"]
)


def _transcript() -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": "Find the failing test."},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": _BIG_LOG},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "x"}'}}]},
        {"role": "tool", "tool_call_id": "c2", "content": "short fresh result"},
        {"role": "user", "content": "Final answer: which test failed and what were the totals?"},
    ]


def _client_setup(client: TestClient) -> tuple[dict[str, str], str, str]:
    suffix = uuid4().hex[:8]
    signup = client.post("/api/v1/auth/signup", json={"email": f"ctxe-{suffix}@byte.test", "password": "Byte-password-123", "org_name": f"Org {suffix}"})
    headers = {"Authorization": f"Bearer {signup.json()['access_token']}"}
    alias = f"byte-ctxe-{suffix}"
    endpoint = client.post("/api/v1/endpoints", headers=headers, json={"label": f"endpoint-{alias}", "endpoint_url": f"https://provider-{alias}.byte.test/v1", "secret_key": "secret", "adapter_profile": "byte_compatible"})
    client.post("/api/v1/aliases", headers=headers, json={"endpoint_id": endpoint.json()["id"], "alias": alias, "model_ref": "deepseek-chat", "input_price_per_million": 0.2, "output_price_per_million": 0.6})
    key = client.post("/api/v1/keys", headers=headers, json={"name": "ctxe"}).json()["key"]
    return headers, alias, key


def test_stale_tool_body_is_crushed_with_recallable_original(monkeypatch) -> None:
    captured: list[list[dict[str, Any]]] = []

    async def capture_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        captured.append(json.loads(json.dumps(payload.get("messages") or [])))
        return ByteNativeResult(content="test_billing failed: expected 41 got 40", usage={"prompt_tokens": 500, "completion_tokens": 20}, finish_reason="stop")

    monkeypatch.setattr(services, "native_complete", capture_complete)
    with TestClient(create_app()) as client:
        headers, alias, key = _client_setup(client)
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": alias, "messages": _transcript(), "tools": _TOOLS},
        )
        assert response.status_code == 200, response.text

    sent = captured[0]
    stale_body = next(m["content"] for m in sent if m.get("role") == "tool" and m.get("tool_call_id") == "c1")
    fresh_body = next(m["content"] for m in sent if m.get("role") == "tool" and m.get("tool_call_id") == "c2")
    assert "byte_recall" in stale_body and "ctx-" in stale_body
    assert "test_billing FAILED expected 41 got 40" in stale_body
    assert len(stale_body) < len(_BIG_LOG) // 2
    assert fresh_body == "short fresh result"
    user_bodies = [m["content"] for m in sent if m.get("role") == "user"]
    assert "Final answer: which test failed and what were the totals?" in user_bodies

    async def _row() -> ByteRequest:
        await engine.dispose()
        async with SessionLocal() as session:
            result = await session.execute(select(ByteRequest).order_by(ByteRequest.id.desc()).limit(1))
            return result.scalars().first()

    row = asyncio.run(_row())
    assert row.compression_status == "context_engine"


def test_recall_serves_the_stored_original(monkeypatch) -> None:
    state = {"calls": 0}

    async def recalling_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        state["calls"] += 1
        if state["calls"] == 1:
            return ByteNativeResult(
                content="",
                usage={"prompt_tokens": 400, "completion_tokens": 10},
                finish_reason="tool_calls",
                tool_calls=[{"id": "r1", "type": "function", "function": {"name": "byte_recall", "arguments": json.dumps({"handle": state["handle"]})}}],
            )
        messages = payload.get("messages") or []
        recall_turn = next((m for m in messages if m.get("role") == "tool" and "test_case_137" in str(m.get("content") or "")), None)
        state["recall_served_original"] = recall_turn is not None
        return ByteNativeResult(content="done", usage={"prompt_tokens": 400, "completion_tokens": 8}, finish_reason="stop")

    captured: list[list[dict[str, Any]]] = []

    async def first_pass(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        captured.append(json.loads(json.dumps(payload.get("messages") or [])))
        return ByteNativeResult(content="ok", usage={"prompt_tokens": 400, "completion_tokens": 8}, finish_reason="stop")

    monkeypatch.setattr(services, "native_complete", first_pass)
    with TestClient(create_app()) as client:
        headers, alias, key = _client_setup(client)
        first = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json={"model": alias, "messages": _transcript(), "tools": _TOOLS})
        assert first.status_code == 200, first.text
        stale_body = next(m["content"] for m in captured[0] if m.get("role") == "tool" and m.get("tool_call_id") == "c1")
        # Marker now packs the handle as [byte-archived:ctx-<hash>] (one shared shape); pull the
        # ctx- handle back out of it rather than expecting a whitespace-delimited token.
        marker = next(part for part in stale_body.split() if "ctx-" in part)
        state["handle"] = "ctx-" + marker.split("ctx-", 1)[1].rstrip("]")

        monkeypatch.setattr(services, "native_complete", recalling_complete)
        second = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json={"model": alias, "messages": _transcript(), "tools": _TOOLS})
        assert second.status_code == 200, second.text

    assert state["calls"] == 2
    assert state.get("recall_served_original") is True


def test_org_opt_out_restores_verbatim(monkeypatch) -> None:
    captured: list[list[dict[str, Any]]] = []

    async def capture_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        captured.append(json.loads(json.dumps(payload.get("messages") or [])))
        return ByteNativeResult(content="ok", usage={"prompt_tokens": 400, "completion_tokens": 8}, finish_reason="stop")

    monkeypatch.setattr(services, "native_complete", capture_complete)
    with TestClient(create_app()) as client:
        headers, alias, key = _client_setup(client)
        patched = client.patch("/api/v1/optimizations", headers=headers, json={"context_engine": False})
        assert patched.status_code == 200
        assert patched.json()["settings"]["context_engine"] is False
        response = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json={"model": alias, "messages": _transcript(), "tools": _TOOLS})
        assert response.status_code == 200, response.text

    stale_body = next(m["content"] for m in captured[0] if m.get("role") == "tool" and m.get("tool_call_id") == "c1")
    assert stale_body == _BIG_LOG
