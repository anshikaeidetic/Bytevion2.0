"""Latency credits are measured only - no minted ttft, no skip floors.

The old code invented saved_ttft = min(1500, cached_tokens*1.4) for provider-discounted
requests and floored serve-from-cache latency wins at -max(25, tokens). Both flowed into
latency_delta and dominance. Now: unmeasured latency is 0, the KV planner's estimate is
telemetry under its own name, and honest wins (cost, avoided tokens) still stand.
"""

from __future__ import annotations

import asyncio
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
        json={"email": f"lat-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Byte Latency {suffix}"},
    )
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def _create_alias(client: TestClient, headers: dict[str, str], alias_name: str, model_ref: str) -> None:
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
            "model_ref": model_ref,
            "input_price_per_million": 0.2,
            "output_price_per_million": 0.6,
        },
    )
    assert alias.status_code == 200


def _rows(alias: str) -> list[ByteRequest]:
    async def _fetch() -> list[ByteRequest]:
        await engine.dispose()
        async with SessionLocal() as session:
            result = await session.execute(select(ByteRequest).where(ByteRequest.alias == alias).order_by(ByteRequest.id))
            return list(result.scalars())

    return asyncio.run(_fetch())


def test_provider_discount_mints_no_latency_win(monkeypatch: Any) -> None:
    async def discounted(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        return ByteNativeResult(
            content="Answer over a provider-cached prefix.",
            usage={"prompt_tokens": 4000, "completion_tokens": 20, "cached_tokens": 1000},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", discounted)
    alias = f"byte-lat-disc-{uuid4().hex[:8]}"
    with TestClient(create_app()) as client:
        headers = _signup(client)
        _create_alias(client, headers, alias, "deepseek-chat")
        key = client.post("/api/v1/keys", headers=headers, json={"name": "lat"}).json()["key"]
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": alias, "messages": [{"role": "user", "content": "Summarize the cached-prefix latency contract."}]},
        )
        assert response.status_code == 200, response.text

    row = _rows(alias)[0]
    assert int(row.latency_saved_ms or 0) == 0, "minted ttft credit survived"
    assert int(row.kv_saved_ttft_ms or 0) == 0, "simulated KV ttft reached the persisted latency column"
    assert int(row.latency_delta_ms or 0) >= 0, "a latency win was claimed without a measurement"
    assert str(row.dominance_status or "") != "dominant", "dominance minted from a provider discount"


def test_true_serve_still_wins_without_latency_mint(monkeypatch: Any) -> None:
    calls = 0

    async def counted(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        nonlocal calls
        calls += 1
        return ByteNativeResult(
            content="Byte refund policy answer with stable wording for the latency proof.",
            usage={"prompt_tokens": 18, "completion_tokens": 9},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", counted)
    alias = f"byte-lat-serve-{uuid4().hex[:8]}"
    with TestClient(create_app()) as client:
        headers = _signup(client)
        _create_alias(client, headers, alias, "private-model")
        key = client.post("/api/v1/keys", headers=headers, json={"name": "lat"}).json()["key"]
        payload = {"model": alias, "messages": [{"role": "user", "content": "Summarize the Byte refund policy for enterprise plans."}]}
        first = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=payload)
        second = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=payload)
        assert first.status_code == 200 and second.status_code == 200
        assert calls == 1

    served = _rows(alias)[1]
    assert served.provider_call_skipped is True
    # The honest win survives in the cost/token axes with zero invented latency. Without a
    # measured latency baseline the verdict is "partial" - dominant requires a MEASURED
    # latency win, which is exactly the point.
    assert int(served.latency_saved_ms or 0) == 0
    assert int(served.kv_saved_ttft_ms or 0) == 0
    assert int(served.latency_delta_ms or 0) == 0
    assert float(served.cache_savings_usd) > 0.0
    assert str(served.dominance_status or "") == "partial"
