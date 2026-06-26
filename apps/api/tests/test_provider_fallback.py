from __future__ import annotations

import asyncio
from typing import Any
from uuid import uuid4

import byte_api.services as services
from byte_api.app import create_app
from byte_api.db import SessionLocal
from byte_api.native_adapters import ByteNativeDelta, ByteNativeError, ByteNativeResult
from byte_api.schemas import ChatRequest
from fastapi.testclient import TestClient


def _create_alias(
    client: TestClient,
    alias_name: str,
    *,
    endpoint_url: str = "https://primary.provider.test/v1",
    model_ref: str = "primary-private-model",
    input_price_per_million: float = 0.1,
    output_price_per_million: float = 0.2,
) -> None:
    endpoint = client.post(
        "/api/v1/endpoints",
        json={"label": f"endpoint-{alias_name}", "endpoint_url": endpoint_url, "secret_key": f"secret-{alias_name}", "adapter_profile": "byte_compatible"},
    )
    assert endpoint.status_code == 200
    alias = client.post(
        "/api/v1/aliases",
        json={
            "endpoint_id": endpoint.json()["id"],
            "alias": alias_name,
            "model_ref": model_ref,
            "input_price_per_million": input_price_per_million,
            "output_price_per_million": output_price_per_million,
        },
    )
    assert alias.status_code == 200


def _create_fallback_profile(client: TestClient, alias_name: str = "byte-provider-fallback-test", *, rank: int = 1) -> dict[str, Any]:
    private_model = f"fallback-private-model-{uuid4().hex}"
    private_secret = f"fallback-private-secret-{uuid4().hex}"
    response = client.post(
        "/api/v1/engine/profiles",
        json={
            "slug": alias_name,
            "label": "Byte Provider Fallback Test",
            "backend": "byte_provider",
            "alias": alias_name,
            "adapter_profile": "byte_compatible",
            "provider_base_url": "https://fallback.provider.test/v1",
            "model_ref": private_model,
            "secret_key": private_secret,
            "rank": rank,
            "reason_policy": "retryable_native_error",
            "preview_token_cap": 128,
            "concurrency_cap": 4,
            "streaming_enabled": True,
            "claim_gate": True,
        },
    )
    assert response.status_code == 200
    assert private_model not in response.text
    assert private_secret not in response.text
    return response.json()


def test_engine_profile_sanitizes_private_values_and_creates_alias() -> None:
    with TestClient(create_app()) as client:
        body = _create_fallback_profile(client, rank=10)
        assert body["slug"] == "byte-provider-fallback-test"
        assert body["backend"] == "byte_provider"
        assert body["model_state"] == "configured"
        assert body["ready"] is True
        assert body["plan_kind"] == "native_provider_fallback"
        assert body["rank"] == 10
        assert body["params"]["preview_token_cap"] == 128

        blocked_terms = (
            "source" + "_dir",
            "command" + "_template",
            "host",
            "port",
            "memory" + "_utilization",
            "cpu" + "_offload",
            "swap" + "_space",
        )
        for blocked in blocked_terms:
            assert blocked not in response_text(body)

        aliases = client.get("/api/v1/aliases")
        assert aliases.status_code == 200
        assert any(item["alias"] == "byte-provider-fallback-test" for item in aliases.json())

        plan = client.post("/api/v1/engine/profiles/byte-provider-fallback-test/launch-plan")
        assert plan.status_code == 200
        plan_body = plan.json()
        assert plan_body["plan_kind"] == "native_provider_fallback"
        assert plan_body["base_url_state"] == "configured"
        assert "command_template" not in plan_body
        assert "provider_base_url" not in plan_body


def response_text(value: Any) -> str:
    return str(value).lower()


def test_fallback_descriptive_routes_are_removed() -> None:
    with TestClient(create_app()) as client:
        assert client.get("/api/v1/engine/fallback/dossier").status_code == 404
        assert client.get("/api/v1/engine/fallback/workflows").status_code == 404


def test_retryable_provider_failure_uses_byte_fallback_and_records_metrics(monkeypatch: Any) -> None:
    calls: list[dict[str, Any]] = []

    async def fake_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        calls.append(payload)
        if len(calls) == 1:
            raise ByteNativeError("BYTE_NATIVE_REQUEST_FAILED")
        return ByteNativeResult(
            content="Fallback answer",
            usage={"prompt_tokens": 8, "completion_tokens": 3, "cached_input_tokens": 2},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", fake_complete)

    with TestClient(create_app()) as client:
        primary_alias = f"byte-primary-{uuid4().hex[:8]}"
        fallback_alias = f"byte-fallback-{uuid4().hex[:8]}"
        _create_alias(client, primary_alias)
        _create_fallback_profile(client, fallback_alias)

        response = client.post(
            "/api/v1/chat/complete",
            json={"model": primary_alias, "messages": [{"role": "user", "content": "hello"}]},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["content"] == "Fallback answer"
        metrics = body["byte"]["metrics"]
        assert metrics["selected_alias"] == fallback_alias
        assert metrics["fallback_attempts"] == 1
        assert metrics["fallback_alias"] == fallback_alias
        assert metrics["fallback_reason"] == "BYTE_NATIVE_REQUEST_FAILED"
        assert metrics["fallback_status"] == "used"
        assert calls[0]["model_ref"] == "primary-private-model"
        assert calls[1]["model_ref"].startswith("fallback-private-model")

        requests = client.get("/api/v1/requests")
        assert requests.status_code == 200
        row = requests.json()[0]
        assert row["fallback_attempts"] == 1
        assert row["fallback_alias"] == fallback_alias
        assert row["usage_source"] == "provider"
        assert row["provider_cache_state"] in {"provider_cache_reported", "provider_cache_hint", "partial_cache_signal", "no_cache_signal", ""}


def test_non_stream_fallback_uses_snapshot_accounting_when_alias_resolution_disappears(monkeypatch: Any) -> None:
    calls: list[dict[str, Any]] = []
    state: dict[str, Any] = {"fallback_alias": "", "fallback_resolves": True}
    original_resolve_alias = services.resolve_alias

    async def flaky_resolve_alias(session: Any, alias_name: str, org_id: int):
        if alias_name == state["fallback_alias"] and not state["fallback_resolves"]:
            raise LookupError("BYTE_ALIAS_NOT_FOUND")
        return await original_resolve_alias(session, alias_name, org_id)

    async def fake_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        calls.append(payload)
        if len(calls) == 1:
            raise ByteNativeError("BYTE_NATIVE_REQUEST_FAILED")
        state["fallback_resolves"] = False
        return ByteNativeResult(
            content="Fallback answer",
            usage={"prompt_tokens": 10, "completion_tokens": 4},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "resolve_alias", flaky_resolve_alias)
    monkeypatch.setattr(services, "native_complete", fake_complete)

    with TestClient(create_app()) as client:
        primary_alias = f"byte-primary-{uuid4().hex[:8]}"
        fallback_alias = f"byte-fallback-{uuid4().hex[:8]}"
        state["fallback_alias"] = fallback_alias
        _create_alias(client, primary_alias, input_price_per_million=0.1, output_price_per_million=0.2)
        _create_alias(
            client,
            fallback_alias,
            endpoint_url="https://fallback.provider.test/v1",
            model_ref="fallback-priced-model",
            input_price_per_million=0.9,
            output_price_per_million=1.1,
        )
        _create_fallback_profile(client, fallback_alias)

        response = client.post(
            "/api/v1/chat/complete",
            json={"model": primary_alias, "messages": [{"role": "user", "content": "hello"}]},
        )
        assert response.status_code == 200
        metrics = response.json()["byte"]["metrics"]
        assert metrics["selected_alias"] == fallback_alias
        assert metrics["fallback_alias"] == fallback_alias
        assert metrics["fallback_status"] == "used"
        assert metrics["fallback_alias_attribution"] == "fallback_snapshot"
        assert metrics["fallback_unresolved_alias"] == fallback_alias
        assert metrics["fallback_accounting_failure"] == ""
        assert metrics["input_price_per_million"] == 0.9
        assert metrics["output_price_per_million"] == 1.1
        expected_cost = (10 / 1_000_000 * 0.9) + (4 / 1_000_000 * 1.1)
        assert abs(metrics["cost_usd"] - expected_cost) < 0.000000000001

        requests = client.get("/api/v1/requests")
        assert requests.status_code == 200
        row = requests.json()[0]
        assert row["selected_alias"] == fallback_alias
        assert row["fallback_alias"] == fallback_alias
        assert row["input_price_per_million"] == 0.9
        assert row["output_price_per_million"] == 1.1


def test_non_retryable_provider_error_does_not_use_fallback(monkeypatch: Any) -> None:
    calls = 0

    async def fake_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        nonlocal calls
        calls += 1
        raise ByteNativeError("BYTE_MODEL_KEY_REJECTED")

    monkeypatch.setattr(services, "native_complete", fake_complete)

    with TestClient(create_app()) as client:
        primary_alias = f"byte-primary-{uuid4().hex[:8]}"
        fallback_alias = f"byte-fallback-{uuid4().hex[:8]}"
        _create_alias(client, primary_alias)
        _create_fallback_profile(client, fallback_alias)

        response = client.post(
            "/api/v1/chat/complete",
            json={"model": primary_alias, "messages": [{"role": "user", "content": "hello"}]},
        )
        assert response.status_code == 200
        metrics = response.json()["byte"]["metrics"]
        assert calls == 1
        assert metrics["status"] == "error"
        assert metrics["error_code"] == "BYTE_MODEL_KEY_REJECTED"
        assert metrics["fallback_attempts"] == 0
        assert metrics["fallback_status"] == "not_used"


def test_streaming_pre_output_fallback_records_selected_provider(monkeypatch: Any) -> None:
    calls: list[str] = []

    async def fake_stream(payload: dict[str, Any], timeout_seconds: float):
        calls.append(str(payload["model_ref"]))
        if len(calls) == 1:
            raise ByteNativeError("BYTE_NATIVE_UNAVAILABLE")
        yield ByteNativeDelta(delta="fallback-stream")
        yield ByteNativeDelta(usage={"prompt_tokens": 5, "completion_tokens": 2}, finish_reason="stop", done=True)

    monkeypatch.setattr(services, "native_stream", fake_stream)

    with TestClient(create_app()) as client:
        primary_alias = f"byte-primary-{uuid4().hex[:8]}"
        fallback_alias = f"byte-fallback-{uuid4().hex[:8]}"
        _create_alias(client, primary_alias)
        _create_fallback_profile(client, fallback_alias)

        async def collect() -> list[dict[str, Any]]:
            async with SessionLocal() as session:
                request = ChatRequest(model=primary_alias, messages=[{"role": "user", "content": "hello"}], stream=True)
                return [event async for event in services.execute_chat_stream_events(session, request)]

        events = asyncio.run(collect())
        assert [event.get("delta") for event in events if event.get("delta")] == ["fallback-stream"]
        assert events[-1]["done"] is True
        assert events[-1]["metrics"]["selected_alias"] == fallback_alias
        assert events[-1]["metrics"]["fallback_attempts"] == 1
        assert events[-1]["metrics"]["fallback_status"] == "used"
        assert len(calls) == 2


def test_streaming_does_not_switch_provider_after_output(monkeypatch: Any) -> None:
    calls = 0

    async def fake_stream(payload: dict[str, Any], timeout_seconds: float):
        nonlocal calls
        calls += 1
        yield ByteNativeDelta(delta="partial")
        raise ByteNativeError("BYTE_NATIVE_REQUEST_FAILED")

    monkeypatch.setattr(services, "native_stream", fake_stream)

    with TestClient(create_app()) as client:
        primary_alias = f"byte-primary-{uuid4().hex[:8]}"
        fallback_alias = f"byte-fallback-{uuid4().hex[:8]}"
        _create_alias(client, primary_alias)
        _create_fallback_profile(client, fallback_alias)

        async def collect() -> list[dict[str, Any]]:
            async with SessionLocal() as session:
                request = ChatRequest(model=primary_alias, messages=[{"role": "user", "content": "hello"}], stream=True)
                return [event async for event in services.execute_chat_stream_events(session, request)]

        events = asyncio.run(collect())
        assert calls == 1
        assert events[0]["delta"] == "partial"
        assert events[1]["error"] == "BYTE_NATIVE_REQUEST_FAILED"
        assert events[-1]["done"] is True
        assert events[-1]["metrics"]["fallback_attempts"] == 0
