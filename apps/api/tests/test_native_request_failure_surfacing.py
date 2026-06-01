"""Tests for the BYTE_NATIVE_REQUEST_FAILED request path: distinct codes for distinct
failure modes, the real upstream reason surfaced end-to-end, transient retry/backoff
tuning, and the OpenAI/Anthropic-compatible error envelopes the CLI parses.

These guard the fix that stopped a genuine upstream failure from being swallowed into a
200 "Byte request failed." body (non-stream) or an opaque code-only SSE frame (stream)."""

from __future__ import annotations

import asyncio
import json
from typing import Any
from uuid import uuid4

import byte_api.native_adapters as na
import byte_api.services as services
from byte_api.app import _status_for_byte_error, create_app
from byte_api.db import SessionLocal
from byte_api.native_adapters import ByteNativeError, ByteNativeResult
from byte_api.schemas import ChatRequest
from fastapi.testclient import TestClient

# --------------------------------------------------------------------------- #
# Unit: error enrichment + status mapping
# --------------------------------------------------------------------------- #


def test_provider_reason_extracts_openai_shape() -> None:
    body = json.dumps({"error": {"message": "The model `gpt-x` does not exist", "type": "invalid_request_error"}})
    assert na._provider_reason(body) == "The model `gpt-x` does not exist"


def test_provider_reason_extracts_anthropic_and_plain_text() -> None:
    assert na._provider_reason(json.dumps({"error": {"type": "overloaded_error", "message": "Overloaded"}})) == "Overloaded"
    assert na._provider_reason("upstream exploded") == "upstream exploded"
    assert na._provider_reason("") == ""


def test_byte_native_error_carries_status_and_message() -> None:
    exc = ByteNativeError("BYTE_NATIVE_BAD_REQUEST", json.dumps({"error": {"message": "context_length_exceeded"}}), status=400)
    assert exc.status == 400
    assert exc.provider_message == "context_length_exceeded"


def test_status_for_byte_error_prefers_upstream_then_map() -> None:
    # A meaningful upstream status wins so the contract mirrors the provider.
    assert _status_for_byte_error("BYTE_NATIVE_REQUEST_FAILED", 503) == 503
    # Otherwise the code map applies, defaulting to 502 for unknown codes.
    assert _status_for_byte_error("BYTE_NATIVE_RATE_LIMITED") == 429
    assert _status_for_byte_error("BYTE_MODEL_KEY_REJECTED") == 401
    assert _status_for_byte_error("BYTE_NATIVE_BAD_REQUEST") == 400
    assert _status_for_byte_error("BYTE_SOMETHING_NEW") == 502


def test_retry_after_seconds_parsed_and_capped() -> None:
    class _Resp:
        def __init__(self, value: str) -> None:
            self.headers = {"retry-after": value}

    assert na._retry_after_seconds(_Resp("2")) == 2.0
    assert na._retry_after_seconds(_Resp("999"), cap=4.0) == 4.0  # clamped
    assert na._retry_after_seconds(_Resp("garbage")) is None


# --------------------------------------------------------------------------- #
# Non-stream gateway: genuine failure -> non-2xx envelope with the real reason
# --------------------------------------------------------------------------- #


def _create_alias(client: TestClient, alias_name: str) -> None:
    endpoint = client.post(
        "/api/v1/endpoints",
        json={"label": f"endpoint-{alias_name}", "endpoint_url": "https://primary.provider.test/v1", "secret_key": f"secret-{alias_name}", "adapter_profile": "byte_compatible"},
    )
    assert endpoint.status_code == 200, endpoint.text
    alias = client.post(
        "/api/v1/aliases",
        json={"endpoint_id": endpoint.json()["id"], "alias": alias_name, "model_ref": "primary-model", "input_price_per_million": 0.1, "output_price_per_million": 0.2},
    )
    assert alias.status_code == 200, alias.text


def _client_key(client: TestClient) -> str:
    created = client.post("/api/v1/keys", json={"name": "surfacing-key"})
    assert created.status_code == 200, created.text
    return created.json()["key"]


def test_compatible_chat_failure_returns_envelope_with_provider_reason(monkeypatch: Any) -> None:
    async def _fail(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        raise ByteNativeError(
            "BYTE_NATIVE_BAD_REQUEST",
            json.dumps({"error": {"message": "context_length_exceeded"}}),
            status=400,
            provider_message="context_length_exceeded",
        )

    monkeypatch.setattr(services, "native_complete", _fail)

    with TestClient(create_app()) as client:
        alias = f"byte-fail-{uuid4().hex[:8]}"
        _create_alias(client, alias)
        key = _client_key(client)
        resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": alias, "messages": [{"role": "user", "content": "hi"}]},
        )
        # The upstream 400 is mirrored, not masked as a 200.
        assert resp.status_code == 400, resp.text
        body = resp.json()
        # OpenAI-compatible error union: {error:{message,type,code}}.
        assert body["error"]["code"] == "BYTE_NATIVE_BAD_REQUEST"
        assert "context_length_exceeded" in body["error"]["message"]
        assert body["error"]["type"] == "byte_gateway_error"
        # Legacy detail key preserved for first-party callers.
        assert body["detail"] == "BYTE_NATIVE_BAD_REQUEST"


def test_compatible_messages_failure_returns_anthropic_envelope(monkeypatch: Any) -> None:
    async def _fail(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        raise ByteNativeError("BYTE_NATIVE_REQUEST_FAILED", "boom", status=502, provider_message="upstream 502")

    monkeypatch.setattr(services, "native_complete", _fail)

    with TestClient(create_app()) as client:
        alias = f"byte-fail-{uuid4().hex[:8]}"
        _create_alias(client, alias)
        key = _client_key(client)
        resp = client.post(
            "/v1/messages",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": alias, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16},
        )
        assert resp.status_code == 502, resp.text
        body = resp.json()
        assert body["type"] == "error"
        assert body["error"]["code"] == "BYTE_NATIVE_REQUEST_FAILED"
        assert "upstream 502" in body["error"]["message"]


# --------------------------------------------------------------------------- #
# Streaming: SSE error frame carries the real reason + upstream status
# --------------------------------------------------------------------------- #


def test_stream_error_frame_includes_provider_reason(monkeypatch: Any) -> None:
    async def _fail_stream(payload: dict[str, Any], timeout_seconds: float):
        raise ByteNativeError("BYTE_NATIVE_REQUEST_FAILED", "detail", status=503, provider_message="service unavailable")
        yield  # pragma: no cover - generator marker

    monkeypatch.setattr(services, "native_stream", _fail_stream)

    with TestClient(create_app()) as client:
        alias = f"byte-fail-{uuid4().hex[:8]}"
        _create_alias(client, alias)
        key = _client_key(client)
        resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": alias, "messages": [{"role": "user", "content": "hi"}], "stream": True},
        )
        assert resp.status_code == 200  # SSE transport is 200; the error rides in a frame.
        frames = [line[len("data: ") :] for line in resp.text.splitlines() if line.startswith("data: ") and "[DONE]" not in line]
        errors = [json.loads(f) for f in frames if '"error"' in f]
        assert errors, resp.text
        err = errors[0]["error"]
        assert err["code"] == "BYTE_NATIVE_REQUEST_FAILED"
        assert "service unavailable" in err["message"]
        assert err["param"] == "upstream_status=503"


def test_stream_error_event_carries_detail(monkeypatch: Any) -> None:
    async def _fail_stream(payload: dict[str, Any], timeout_seconds: float):
        raise ByteNativeError("BYTE_NATIVE_RATE_LIMITED", "rate", status=429, provider_message="slow down")
        yield  # pragma: no cover

    monkeypatch.setattr(services, "native_stream", _fail_stream)

    with TestClient(create_app()) as client:
        alias = f"byte-fail-{uuid4().hex[:8]}"
        _create_alias(client, alias)

        async def collect() -> list[dict[str, Any]]:
            async with SessionLocal() as session:
                request = ChatRequest(model=alias, messages=[{"role": "user", "content": "hi"}], stream=True)
                return [event async for event in services.execute_chat_stream_events(session, request)]

        events = asyncio.run(collect())
        err_events = [e for e in events if e.get("error")]
        assert err_events
        assert err_events[0]["error"] == "BYTE_NATIVE_RATE_LIMITED"
        assert err_events[0]["error_detail"] == "slow down"
        assert err_events[0]["error_status"] == 429
        # Metrics persist the reason for observability.
        assert events[-1]["metrics"]["error_code"] == "BYTE_NATIVE_RATE_LIMITED"
        assert events[-1]["metrics"]["error_detail"] == "slow down"
        assert events[-1]["metrics"]["error_status"] == 429


# --------------------------------------------------------------------------- #
# Reliability: a transient throttle that clears mid-retry succeeds (no hard fail)
# --------------------------------------------------------------------------- #


def test_rate_limited_then_recovers_via_fallback(monkeypatch: Any) -> None:
    # A 429 that survives the primary is retryable on a fallback provider.
    calls: list[str] = []

    async def _fake(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        calls.append(str(payload["model_ref"]))
        if len(calls) == 1:
            raise ByteNativeError("BYTE_NATIVE_RATE_LIMITED", "429", status=429)
        return ByteNativeResult(content="recovered", usage={"prompt_tokens": 5, "completion_tokens": 2}, finish_reason="stop")

    monkeypatch.setattr(services, "native_complete", _fake)

    with TestClient(create_app()) as client:
        primary = f"byte-primary-{uuid4().hex[:8]}"
        fallback = f"byte-fallback-{uuid4().hex[:8]}"
        _create_alias(client, primary)
        client.post(
            "/api/v1/engine/profiles",
            json={
                "slug": fallback,
                "label": "Fallback",
                "backend": "byte_provider",
                "alias": fallback,
                "adapter_profile": "byte_compatible",
                "provider_base_url": "https://fallback.provider.test/v1",
                "model_ref": f"fallback-model-{uuid4().hex}",
                "secret_key": f"fallback-secret-{uuid4().hex}",
                "rank": 1,
                "reason_policy": "retryable_native_error",
                "preview_token_cap": 128,
                "concurrency_cap": 4,
                "streaming_enabled": True,
                "claim_gate": True,
            },
        )
        resp = client.post(
            "/api/v1/chat/complete",
            json={"model": primary, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["content"] == "recovered"
        metrics = body["byte"]["metrics"]
        assert metrics["fallback_status"] == "used"
        assert metrics["fallback_reason"] == "BYTE_NATIVE_RATE_LIMITED"
        assert len(calls) == 2
