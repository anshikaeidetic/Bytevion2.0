"""Byte Agentic Memory wiring: on a long agentic session the OLD non-salient plain
conversational turns collapse into one condensed turn (pinned facts + salience summary +
byte_recall handle); the system prompt, recent window, salient turns, and every tool-call
unit survive verbatim; the original block stays served by byte_recall; the org toggle restores
the full transcript; and tool-call pairing is never broken by the fold."""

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


def _long_session(with_mid_tool_unit: bool = False) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [{"role": "system", "content": "You are a coding agent."}]
    for i in range(3):
        messages.append({"role": "user", "content": f"Let us go over general project background topic {i} for a bit."})
        messages.append({"role": "assistant", "content": f"Sure, here is some general discussion of background topic {i}."})
    if with_mid_tool_unit:
        messages.append({"role": "assistant", "content": "", "tool_calls": [{"id": "m1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]})
        messages.append({"role": "tool", "tool_call_id": "m1", "content": "old paired tool body that must keep its declaring assistant"})
    messages.append({"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]})
    messages.append({"role": "tool", "tool_call_id": "c1", "content": "recent file contents line one line two"})
    for i in range(5):
        messages.append({"role": "user", "content": f"Recent question number {i} about the current code."})
        messages.append({"role": "assistant", "content": f"Recent answer number {i}."})
    messages.append({"role": "user", "content": "Final: summarize what we discussed and what the recent file held."})
    return messages


def _client_setup(client: TestClient) -> tuple[dict[str, str], str, str]:
    suffix = uuid4().hex[:8]
    signup = client.post("/api/v1/auth/signup", json={"email": f"mem-{suffix}@byte.test", "password": "Byte-password-123", "org_name": f"Org {suffix}"})
    headers = {"Authorization": f"Bearer {signup.json()['access_token']}"}
    alias = f"byte-mem-{suffix}"
    endpoint = client.post("/api/v1/endpoints", headers=headers, json={"label": f"endpoint-{alias}", "endpoint_url": f"https://provider-{alias}.byte.test/v1", "secret_key": "secret", "adapter_profile": "byte_compatible"})
    client.post("/api/v1/aliases", headers=headers, json={"endpoint_id": endpoint.json()["id"], "alias": alias, "model_ref": "deepseek-chat", "input_price_per_million": 0.2, "output_price_per_million": 0.6})
    key = client.post("/api/v1/keys", headers=headers, json={"name": "mem"}).json()["key"]
    return headers, alias, key


def test_long_session_collapses_old_plain_turns(monkeypatch) -> None:
    captured: list[list[dict[str, Any]]] = []

    async def capture_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        captured.append(json.loads(json.dumps(payload.get("messages") or [])))
        return ByteNativeResult(content="summary done", usage={"prompt_tokens": 300, "completion_tokens": 12}, finish_reason="stop")

    monkeypatch.setattr(services, "native_complete", capture_complete)
    original = _long_session()
    with TestClient(create_app()) as client:
        headers, alias, key = _client_setup(client)
        response = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json={"model": alias, "messages": original, "tools": _TOOLS})
        assert response.status_code == 200, response.text

    sent = captured[0]
    # The fold replaced the old plain turns with exactly one condensed memory turn -> fewer messages.
    assert len(sent) < len(original)
    condensed = [m for m in sent if m.get("role") == "user" and "[Byte session memory" in str(m.get("content") or "")]
    assert len(condensed) == 1
    assert "byte_recall" in condensed[0]["content"]
    # The first old background line is gone from the verbatim transcript (it lives in the page now).
    assert not any("general project background topic 0" in str(m.get("content") or "") for m in sent if m is not condensed[0])
    # The recent window and the final question survive verbatim.
    assert any("Recent answer number 4" in str(m.get("content") or "") for m in sent)
    assert any(str(m.get("content") or "").startswith("Final: summarize") for m in sent)
    # The recent tool unit survives intact (assistant tool_call + its result both present, paired).
    assert any(m.get("role") == "assistant" and m.get("tool_calls") for m in sent)
    assert any(m.get("role") == "tool" and m.get("tool_call_id") == "c1" for m in sent)

    async def _row() -> ByteRequest:
        await engine.dispose()
        async with SessionLocal() as session:
            result = await session.execute(select(ByteRequest).order_by(ByteRequest.id.desc()).limit(1))
            return result.scalars().first()

    row = asyncio.run(_row())
    assert row.session_memory_status == "compacted"
    assert int(row.session_memory_tokens_saved or 0) > 0


def test_fold_never_orphans_a_tool_result(monkeypatch) -> None:
    captured: list[list[dict[str, Any]]] = []

    async def capture_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        captured.append(json.loads(json.dumps(payload.get("messages") or [])))
        return ByteNativeResult(content="ok", usage={"prompt_tokens": 300, "completion_tokens": 8}, finish_reason="stop")

    monkeypatch.setattr(services, "native_complete", capture_complete)
    with TestClient(create_app()) as client:
        headers, alias, key = _client_setup(client)
        response = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json={"model": alias, "messages": _long_session(with_mid_tool_unit=True), "tools": _TOOLS})
        assert response.status_code == 200, response.text

    sent = captured[0]
    # Every tool result the provider sees still has its declaring assistant immediately before it:
    # the fold stops at the first tool unit, so a tool message can never be left an orphan (400).
    for index, message in enumerate(sent):
        if message.get("role") == "tool":
            assert index > 0
            prior = sent[index - 1]
            assert prior.get("role") == "assistant" and prior.get("tool_calls"), f"orphan tool at {index}"


def test_cache_warm_prefix_holds_the_fold(monkeypatch) -> None:
    captured: list[list[dict[str, Any]]] = []

    async def capture_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        captured.append(json.loads(json.dumps(payload.get("messages") or [])))
        return ByteNativeResult(content="ok", usage={"prompt_tokens": 300, "completion_tokens": 8}, finish_reason="stop")

    monkeypatch.setattr(services, "native_complete", capture_complete)
    # A cache-warm scope: the provider already discounts a large cached prefix, so folding it
    # would forfeit more than it saves. P6 must HOLD the fold (no prefix-break loss) — the fix
    # for the live-traffic finding that an unconditional fold cost 6x on warm continuations.
    monkeypatch.setattr(services, "forge_observed_cached_tokens", lambda scope: 100_000.0)
    with TestClient(create_app()) as client:
        headers, alias, key = _client_setup(client)
        response = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json={"model": alias, "messages": _long_session(), "tools": _TOOLS})
        assert response.status_code == 200, response.text

    sent = captured[0]
    assert not any("[Byte session memory" in str(m.get("content") or "") for m in sent)
    assert any("general project background topic 0" in str(m.get("content") or "") for m in sent)

    async def _row():
        await engine.dispose()
        async with SessionLocal() as session:
            result = await session.execute(select(ByteRequest).order_by(ByteRequest.id.desc()).limit(1))
            return result.scalars().first()

    row = asyncio.run(_row())
    assert row.session_memory_status == "cache_held"
    assert int(row.session_memory_tokens_saved or 0) == 0


def test_org_opt_out_restores_full_transcript(monkeypatch) -> None:
    captured: list[list[dict[str, Any]]] = []

    async def capture_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        captured.append(json.loads(json.dumps(payload.get("messages") or [])))
        return ByteNativeResult(content="ok", usage={"prompt_tokens": 300, "completion_tokens": 8}, finish_reason="stop")

    monkeypatch.setattr(services, "native_complete", capture_complete)
    with TestClient(create_app()) as client:
        headers, alias, key = _client_setup(client)
        patched = client.patch("/api/v1/optimizations", headers=headers, json={"session_memory": False})
        assert patched.status_code == 200
        assert patched.json()["settings"]["session_memory"] is False
        response = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json={"model": alias, "messages": _long_session(), "tools": _TOOLS})
        assert response.status_code == 200, response.text

    sent = captured[0]
    assert not any("[Byte session memory" in str(m.get("content") or "") for m in sent)
    assert any("general project background topic 0" in str(m.get("content") or "") for m in sent)


def test_short_session_passes_through(monkeypatch) -> None:
    captured: list[list[dict[str, Any]]] = []

    async def capture_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        captured.append(json.loads(json.dumps(payload.get("messages") or [])))
        return ByteNativeResult(content="ok", usage={"prompt_tokens": 200, "completion_tokens": 8}, finish_reason="stop")

    monkeypatch.setattr(services, "native_complete", capture_complete)
    short = [
        {"role": "system", "content": "agent"},
        {"role": "user", "content": "one short question"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "small body"},
        {"role": "user", "content": "final"},
    ]
    with TestClient(create_app()) as client:
        headers, alias, key = _client_setup(client)
        response = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json={"model": alias, "messages": short, "tools": _TOOLS})
        assert response.status_code == 200, response.text

    assert not any("[Byte session memory" in str(m.get("content") or "") for m in captured[0])
