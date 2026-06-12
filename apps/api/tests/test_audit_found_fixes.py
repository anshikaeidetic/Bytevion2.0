"""Fixes surfaced by the live value audit: thinking-history restoration for reasoning
providers, and the semantic-cache tail-agreement serve gate."""

from __future__ import annotations

from byte_api.native_adapters import _chat_payload
from byte_semantic_cache.engine import (
    _tail_agreement,
    lookup_semantic_response,
    record_semantic_response,
)


def _agentic_messages() -> list[dict]:
    return [
        {"role": "user", "content": "Investigate the failure."},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "run_tests", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "exit code 1"},
    ]


def test_reasoning_history_restored_for_thinking_provider() -> None:
    body = _chat_payload({"model_ref": "deepseek-v4-flash", "endpoint_url": "https://api.deepseek.com/v1", "messages": _agentic_messages()})
    assistant = [m for m in body["messages"] if m.get("role") == "assistant"]
    assert assistant and all("reasoning_content" in m for m in assistant)


def test_reasoning_history_passthrough_when_client_sent_it() -> None:
    messages = _agentic_messages()
    messages[1]["reasoning_content"] = "prior thought"
    body = _chat_payload({"model_ref": "deepseek-v4-flash", "endpoint_url": "https://api.deepseek.com/v1", "messages": messages})
    assistant = [m for m in body["messages"] if m.get("role") == "assistant"]
    assert assistant[0]["reasoning_content"] == "prior thought"


def test_reasoning_history_untouched_for_other_providers() -> None:
    body = _chat_payload({"model_ref": "gpt-5.1", "endpoint_url": "https://api.openai.com/v1", "messages": _agentic_messages()})
    assistant = [m for m in body["messages"] if m.get("role") == "assistant"]
    assert assistant and all("reasoning_content" not in m for m in assistant)


def test_tail_agreement_separates_shared_prefix_questions() -> None:
    prefix = " ".join(f"record {i}: status=ok amount={i}" for i in range(300))
    a = prefix + " Question: which record has status FAILED, and what is its amount?"
    b = prefix + " Question: what is the amount of record 250? Number only."
    assert _tail_agreement(a, b) < 0.5
    assert _tail_agreement(a, a) == 1.0


def test_semantic_cache_refuses_shared_prefix_different_question() -> None:
    prefix = " ".join(f"row {i}: value={i * 3} state=ok" for i in range(300))
    stored = prefix + " Question: which row failed and why? Explain."
    query = prefix + " Question: what is the value of row 250? Number only."
    record_semantic_response(org_id=991, alias="tail-gate", prompt=stored, content="row 900 failed", prompt_tokens=900, completion_tokens=12)
    assert lookup_semantic_response(org_id=991, alias="tail-gate", prompt=stored) is not None
    assert lookup_semantic_response(org_id=991, alias="tail-gate", prompt=query) is None


def test_semantic_cache_still_serves_paraphrased_question() -> None:
    stored = "Summarize in one sentence why content-addressed caching avoids recomputation of identical work units."
    query = "Summarize in one sentence why content-addressed caching avoids recomputation of identical work items."
    record_semantic_response(org_id=992, alias="tail-gate", prompt=stored, content="because identical inputs hash identically", prompt_tokens=30, completion_tokens=10)
    assert lookup_semantic_response(org_id=992, alias="tail-gate", prompt=query) is not None


def test_db_semantic_lane_refuses_shared_prefix_different_question(monkeypatch) -> None:
    import asyncio
    from uuid import uuid4

    from byte_api import services
    from byte_api.app import create_app
    from byte_api.db import SessionLocal, engine
    from byte_api.models import ByteRequest
    from byte_api.native_adapters import ByteNativeResult
    from fastapi.testclient import TestClient
    from sqlalchemy import select

    async def fake_complete(payload, timeout_seconds):
        text = str(payload.get("messages") or "")
        answer = "the amount of record 250 is 750" if "record 250" in text else "the failed record is 900 with amount 999"
        return ByteNativeResult(content=answer, usage={"prompt_tokens": 2000, "completion_tokens": 16}, finish_reason="stop")

    monkeypatch.setattr(services, "native_complete", fake_complete)
    alias = f"byte-dbgate-{uuid4().hex[:8]}"
    prefix = " ".join(f"record {i}: status=ok amount={i * 3}" for i in range(400))
    with TestClient(create_app()) as client:
        suffix = uuid4().hex[:8]
        signup = client.post("/api/v1/auth/signup", json={"email": f"dbgate-{suffix}@byte.test", "password": "Byte-password-123", "org_name": f"Org {suffix}"})
        headers = {"Authorization": f"Bearer {signup.json()['access_token']}"}
        endpoint = client.post("/api/v1/endpoints", headers=headers, json={"label": f"endpoint-{alias}", "endpoint_url": f"https://provider-{alias}.byte.test/v1", "secret_key": "secret", "adapter_profile": "byte_compatible"})
        assert endpoint.status_code == 200, endpoint.text
        client.post("/api/v1/aliases", headers=headers, json={"endpoint_id": endpoint.json()["id"], "alias": alias, "model_ref": "deepseek-chat", "input_price_per_million": 0.2, "output_price_per_million": 0.6})
        key = client.post("/api/v1/keys", headers=headers, json={"name": "g"}).json()["key"]
        first = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json={"model": alias, "messages": [{"role": "user", "content": prefix + " Question: which record failed and what is its amount?"}]})
        second = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json={"model": alias, "messages": [{"role": "user", "content": prefix + " Question: what is the amount of record 250? Number only."}]})
        assert first.status_code == 200 and second.status_code == 200
        assert "750" in second.json()["choices"][0]["message"]["content"]
        assert "900" not in second.json()["choices"][0]["message"]["content"]

    async def _rows():
        await engine.dispose()
        async with SessionLocal() as session:
            result = await session.execute(select(ByteRequest).where(ByteRequest.alias == alias).order_by(ByteRequest.id))
            return result.scalars().all()

    rows = asyncio.run(_rows())
    assert [r.cache_layer for r in rows] == ["miss", "miss"]
