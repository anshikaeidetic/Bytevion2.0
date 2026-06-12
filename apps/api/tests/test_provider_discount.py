"""Provider prompt-cache discounts ride their own surface, never Byte's savings.

The old math booked cached_tokens x price x (1-flat 0.5 ratio) into cache_savings_usd and
quoted the would-have-paid baseline at FULL price - claiming the provider's own discount as
Byte savings and double-dipping it against an undiscounted counterfactual. Now:

* provider_cached_discount_usd carries the discount (per-model published ratio),
* the baseline quote is discounted by the same direct-use benefit,
* savings_usd never contains a provider discount, and byte_cost + savings == would_have_paid.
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
from byte_api.provider_capabilities import cached_input_price_ratio
from fastapi.testclient import TestClient
from sqlalchemy import select


def test_cached_ratio_fragment_matching() -> None:
    # Rates as published 2026-06 (litellm/openrouter catalogs + provider pricing pages).
    assert cached_input_price_ratio("deepseek-chat") == 0.10
    assert cached_input_price_ratio("deepseek-reasoner") == 0.10
    assert cached_input_price_ratio("gpt-4o-mini") == 0.50
    assert cached_input_price_ratio("gpt-4.1-nano") == 0.25
    assert cached_input_price_ratio("o4-mini") == 0.25
    assert cached_input_price_ratio("gpt-5.1-codex") == 0.10
    assert cached_input_price_ratio("claude-opus-4-7") == 0.10
    assert cached_input_price_ratio("gemini-2.5-pro") == 0.10
    assert cached_input_price_ratio("gemini-3-pro-preview") == 0.10
    assert cached_input_price_ratio("gemini-2.0-flash") == 0.25
    assert cached_input_price_ratio("kimi-k2-instruct") == 0.25
    assert cached_input_price_ratio("kimi-k2.5") == 0.167
    assert cached_input_price_ratio("grok-4") == 0.25
    assert cached_input_price_ratio("grok-4.3-latest") == 0.16
    assert cached_input_price_ratio("glm-4.7") == 0.183
    assert cached_input_price_ratio("glm-5-code") == 0.20
    assert cached_input_price_ratio("minimax-m2.5") == 0.10
    assert cached_input_price_ratio("qwen3.7-max") == 0.10
    assert cached_input_price_ratio("amazon.nova-2-pro-preview-20251202-v1:0") == 0.25
    # Longest fragment wins: "deepseek" (8) beats "llama" (5) in a distill ref.
    assert cached_input_price_ratio("deepseek-r1-distill-llama-70b") == 0.10
    # Unknown models take the caller's fallback.
    assert cached_input_price_ratio("private-model") == 0.5
    assert cached_input_price_ratio("private-model", fallback=0.33) == 0.33


def _signup(client: TestClient) -> dict[str, str]:
    suffix = uuid4().hex[:8]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"disc-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Byte Discount {suffix}"},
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


def test_provider_discount_is_surfaced_not_saved(monkeypatch: Any) -> None:
    async def discounted(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        return ByteNativeResult(
            content="Measured answer over a provider-cached prefix.",
            usage={"prompt_tokens": 4000, "completion_tokens": 20, "cached_tokens": 1000},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", discounted)
    alias = f"byte-disc-{uuid4().hex[:8]}"
    with TestClient(create_app()) as client:
        headers = _signup(client)
        _create_alias(client, headers, alias, "deepseek-chat")
        key = client.post("/api/v1/keys", headers=headers, json={"name": "disc"}).json()["key"]
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": alias, "messages": [{"role": "user", "content": "Summarize the cached-prefix contract."}]},
        )
        assert response.status_code == 200, response.text

        dashboard = client.get("/api/v1/dashboard/summary", headers=headers).json()
        assert dashboard["provider_discounted"] == 1
        assert dashboard["provider_cached_discount_usd"] > 0.0
        assert dashboard["would_have_paid_usd"] == dashboard["cost_raw_usd"]
        series = client.get("/api/v1/usage/timeseries", headers=headers).json()["series"]
        assert sum(int(bucket["provider_discounted"]) for bucket in series) == 1
        assert sum(float(bucket["provider_cached_discount_usd"]) for bucket in series) > 0.0

    async def _row() -> ByteRequest:
        await engine.dispose()
        async with SessionLocal() as session:
            result = await session.execute(select(ByteRequest).where(ByteRequest.alias == alias))
            return result.scalars().one()

    row = asyncio.run(_row())
    # deepseek ratio 0.10: 1000 cached tokens at $0.2/M discount 90% of their input price.
    expected_discount = (1000 / 1_000_000) * 0.2 * (1.0 - 0.10)
    assert abs(float(row.provider_cached_discount_usd) - expected_discount) < 1e-12
    assert float(row.cache_savings_usd) == 0.0, "provider discount leaked into Byte's cache channel"
    assert row.cache_layer == "miss"
    # Reconciliation: the bill plus claimed savings equals the would-have-paid quote.
    assert abs(float(row.byte_cost_usd) + float(row.savings_usd) - float(row.raw_cost_usd)) < 1e-9
    # Both sides of the counterfactual carry the discount: byte cost is below the undiscounted
    # quote, and the single-model baseline matches it (no compression, no routing).
    undiscounted_quote = (4000 / 1_000_000) * 0.2 + (20 / 1_000_000) * 0.6
    assert float(row.byte_cost_usd) < undiscounted_quote
    assert abs(float(row.raw_cost_usd) - float(row.byte_cost_usd)) < 1e-9
    assert float(row.savings_usd) == 0.0


def test_provider_reported_cache_ingested_even_when_signals_opted_out(monkeypatch: Any) -> None:
    async def discounted(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        return ByteNativeResult(
            content="Answer over a provider-cached prefix with signals opted out.",
            usage={"prompt_tokens": 4000, "completion_tokens": 20, "cached_tokens": 1000},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", discounted)
    alias = f"byte-optout-{uuid4().hex[:8]}"
    with TestClient(create_app()) as client:
        headers = _signup(client)
        _create_alias(client, headers, alias, "deepseek-chat")
        patched = client.patch("/api/v1/optimizations", headers=headers, json={"provider_cache_signals": False})
        assert patched.status_code == 200
        key = client.post("/api/v1/keys", headers=headers, json={"name": "optout"}).json()["key"]
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": alias, "messages": [{"role": "user", "content": "Summarize the cached-prefix contract."}]},
        )
        assert response.status_code == 200, response.text

    async def _row() -> ByteRequest:
        await engine.dispose()
        async with SessionLocal() as session:
            result = await session.execute(select(ByteRequest).where(ByteRequest.alias == alias))
            return result.scalars().one()

    row = asyncio.run(_row())
    # The opt-out gates ACTIVE cache planning, never the provider-REPORTED facts: the
    # reported cached tokens and their discount still land on the row, so the bill is real.
    assert int(row.provider_cached_tokens) == 1000
    expected_discount = (1000 / 1_000_000) * 0.2 * (1.0 - 0.10)
    assert abs(float(row.provider_cached_discount_usd) - expected_discount) < 1e-12
    assert abs(float(row.byte_cost_usd) + float(row.savings_usd) - float(row.raw_cost_usd)) < 1e-9
