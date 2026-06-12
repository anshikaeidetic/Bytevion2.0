"""Honest cache metrics: "Cached" means SERVED FROM CACHE, nothing else.

Pins the ground-truth contract that killed the usage-page lie:

* A coding-harness session (tool-bearing, full transcript resent every turn) produces
  KV plan-overlap on every turn after the first - chunks of the shared prefix are
  "prior seen" - but the planner never serves a byte. Those requests are full-price
  provider calls and must read cache_layer="miss" everywhere: row, requests list,
  dashboard hit-rate, usage timeseries.
* True response reuse (identical prompt, provider call skipped) is still a hit, still
  counted, and carries the reuse-kind provenance.

The old writers minted cache_layer="hit" from kv_cache.hit_tokens (planning telemetry),
which labeled 26/27 unique agentic requests "Cached" on a real session.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any
from uuid import uuid4

import byte_api.services as services
from byte_api.app import create_app
from byte_api.db import SessionLocal, engine
from byte_api.models import ByteRequest
from byte_api.native_adapters import ByteNativeResult
from fastapi.testclient import TestClient
from sqlalchemy import select


def _signup(client: TestClient) -> dict[str, str]:
    suffix = uuid4().hex[:8]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"honest-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Byte Honest {suffix}"},
    )
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def _create_alias(client: TestClient, headers: dict[str, str], alias_name: str) -> None:
    endpoint = client.post(
        "/api/v1/endpoints",
        headers=headers,
        json={
            "label": f"endpoint-{alias_name}",
            "endpoint_url": f"https://provider-{alias_name}.byte.test/v1",
            "secret_key": "secret",
            "adapter_profile": "byte_compatible",
        },
    )
    assert endpoint.status_code == 200
    alias = client.post(
        "/api/v1/aliases",
        headers=headers,
        json={
            "endpoint_id": endpoint.json()["id"],
            "alias": alias_name,
            "model_ref": "private-model",
            "input_price_per_million": 0.2,
            "output_price_per_million": 0.6,
        },
    )
    assert alias.status_code == 200


def _api_key(client: TestClient, headers: dict[str, str]) -> str:
    return client.post("/api/v1/keys", headers=headers, json={"name": "honest"}).json()["key"]


_SYSTEM = (
    "You are a coding agent operating on the Byte order-service repository. "
    "Follow the engineering conventions exactly: every handler validates its payload, "
    "every storage call goes through the repository layer, and every change lands with "
    "a regression test. The build pipeline runs lint, types, unit and integration suites. "
) * 4

_TASK = (
    "Implement idempotent order cancellation across the API: a cancel request must be safe "
    "to retry, refunds are issued exactly once, the audit trail records every attempt, and "
    "inventory holds release on the first successful cancel. Touch the handler, the service "
    "layer, the repository, and the notification fan-out. Keep the public schema unchanged. "
) * 3

_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a repository file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write a repository file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]},
        },
    },
]


def _tool_result_blob(step: int) -> str:
    return (
        f"File src/orders/stage_{step}.py contents: module stage {step} defines the cancellation "
        f"helpers for step {step}. It exposes validate_{step}(), apply_{step}() and rollback_{step}() "
        f"with retry-safe semantics, plus the audit record builder used by the service layer. "
        f"Unique fixture marker {uuid4().hex} keeps this tool answer distinct from every other turn. "
    ) * 3


def _agentic_turn(alias: str, step: int) -> dict[str, Any]:
    """Turn ``step`` of an agentic session: the FULL transcript so far, resent, plus a new ask."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": _TASK},
    ]
    for j in range(1, step):
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"call_{j}",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": json.dumps({"path": f"src/orders/stage_{j}.py"})},
                    }
                ],
            }
        )
        messages.append({"role": "tool", "tool_call_id": f"call_{j}", "content": _tool_result_blob(j)})
    messages.append({"role": "user", "content": f"Continue with implementation step {step}: wire stage {step} into the service layer."})
    return {"model": alias, "messages": messages, "tools": _TOOLS}


def test_unique_agentic_prompts_never_cached(monkeypatch: Any) -> None:
    calls = 0

    async def counted(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        nonlocal calls
        calls += 1
        messages = payload.get("messages") or []
        prompt_tokens = max(1, sum(len(str(item.get("content") or "").split()) for item in messages))
        return ByteNativeResult(
            content=f"Step acknowledged ({calls}); proceeding with the requested stage.",
            usage={"prompt_tokens": prompt_tokens, "completion_tokens": 12},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", counted)
    alias = f"byte-honest-{uuid4().hex[:8]}"
    with TestClient(create_app()) as client:
        headers = _signup(client)
        _create_alias(client, headers, alias)
        key = _api_key(client, headers)
        for step in range(1, 6):
            response = client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json=_agentic_turn(alias, step),
            )
            assert response.status_code == 200, response.text
        # Round-2 / probe layers may add provider calls; the contract here is that NO turn
        # was served from cache, i.e. every turn cost at least one real provider call.
        assert calls >= 5, "every unique agentic turn must reach the provider"

        dashboard = client.get("/api/v1/dashboard/summary", headers=headers).json()
        assert dashboard["cache_hit_rate"] == 0, dashboard["cache_hit_rate"]
        assert dashboard["served_from_cache"] == 0
        series = client.get("/api/v1/usage/timeseries", headers=headers).json()["series"]
        assert sum(int(bucket["cached"]) for bucket in series) == 0
        assert sum(int(bucket["served_from_cache"]) for bucket in series) == 0
        listing = client.get("/api/v1/requests", headers=headers, params={"page": 1, "limit": 10}).json()
        assert len(listing["requests"]) == 5
        for row in listing["requests"]:
            assert row["cache_hit"] is False
            assert row["cache_layer"] == "miss"
            assert row["cache_hit_type"] is None
        # The cache_hit=true filter must return nothing for this org's alias.
        filtered = client.get("/api/v1/requests", headers=headers, params={"page": 1, "limit": 10, "cache_hit": "true"}).json()
        assert filtered["total"] == 0

    async def _rows() -> list[ByteRequest]:
        await engine.dispose()
        async with SessionLocal() as session:
            result = await session.execute(select(ByteRequest).where(ByteRequest.alias == alias).order_by(ByteRequest.id))
            return list(result.scalars())

    rows = asyncio.run(_rows())
    assert len(rows) == 5
    # The pathology actually occurred: later turns saw KV plan overlap on the resent
    # transcript - and it stayed telemetry, never a "hit", never reuse tokens.
    assert any(int(row.kv_hit_tokens or 0) > 0 for row in rows[1:]), "plan overlap never engaged; the test lost its regression power"
    for row in rows:
        assert row.cache_layer == "miss"
        assert not row.provider_call_skipped
        assert int(row.exact_hit_tokens or 0) == 0
        assert int(row.semantic_hit_tokens or 0) == 0


def test_true_reuse_still_hit(monkeypatch: Any) -> None:
    calls = 0

    async def counted(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        nonlocal calls
        calls += 1
        return ByteNativeResult(
            content="Byte refund policy answer with stable wording for the reuse proof.",
            usage={"prompt_tokens": 18, "completion_tokens": 9},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", counted)
    alias = f"byte-reuse-{uuid4().hex[:8]}"
    with TestClient(create_app()) as client:
        headers = _signup(client)
        _create_alias(client, headers, alias)
        key = _api_key(client, headers)
        payload = {
            "model": alias,
            "messages": [{"role": "user", "content": "Summarize the Byte refund policy for enterprise plans."}],
        }
        first = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=payload)
        second = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=payload)
        assert first.status_code == 200 and second.status_code == 200
        assert calls == 1, "identical prompt was not served from cache"

        dashboard = client.get("/api/v1/dashboard/summary", headers=headers).json()
        assert dashboard["served_from_cache"] == 1
        assert dashboard["cache_hit_rate"] == 50.0
        listing = client.get("/api/v1/requests", headers=headers, params={"page": 1, "limit": 10}).json()
        served = [row for row in listing["requests"] if row["cache_hit"]]
        assert len(served) == 1
        assert served[0]["cache_layer"] == "hit"
        assert served[0]["cache_hit_type"] in {"exact", "semantic", "response"}

    async def _rows() -> list[ByteRequest]:
        await engine.dispose()
        async with SessionLocal() as session:
            result = await session.execute(select(ByteRequest).where(ByteRequest.alias == alias).order_by(ByteRequest.id))
            return list(result.scalars())

    rows = asyncio.run(_rows())
    assert len(rows) == 2
    assert rows[0].cache_layer == "miss" and not rows[0].provider_call_skipped
    assert rows[1].cache_layer == "hit" and rows[1].provider_call_skipped
    assert int(rows[1].exact_hit_tokens or 0) > 0
