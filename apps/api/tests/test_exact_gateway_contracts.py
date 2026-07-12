from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import byte_api.native_adapters as native_adapters
import byte_api.services as services
import pytest
from byte_api.app import create_app
from byte_api.native_adapters import (
    ByteNativeDelta,
    ByteNativeEmbeddingResult,
    ByteNativeError,
    ByteNativeResult,
)
from fastapi.testclient import TestClient


@dataclass(slots=True)
class ScopedGateway:
    client: TestClient
    alias: str
    key: str

    @property
    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.key}"}


@dataclass(slots=True)
class NativeGenerateGateway:
    client: TestClient
    alias: str
    key: str

    @property
    def headers(self) -> dict[str, str]:
        return {"x-goog-api-key": self.key}


@pytest.fixture
def scoped_gateway() -> Iterator[ScopedGateway]:
    alias = f"exact-{uuid4().hex[:10]}"
    with TestClient(create_app()) as client:
        endpoint = client.post(
            "/api/v1/endpoints",
            json={
                "label": f"endpoint-{alias}",
                "endpoint_url": "https://provider.test/v1",
                "secret_key": f"secret-{uuid4().hex}",
                "adapter_profile": "byte_compatible",
            },
        )
        assert endpoint.status_code == 200, endpoint.text
        model = client.post(
            "/api/v1/aliases",
            json={
                "endpoint_id": endpoint.json()["id"],
                "alias": alias,
                "model_ref": "provider-model-a",
                "input_price_per_million": 2.0,
                "output_price_per_million": 4.0,
            },
        )
        assert model.status_code == 200, model.text
        key = client.post(
            "/api/v1/keys",
            json={"name": f"key-{alias}", "harness": "cline", "model_alias": alias},
        )
        assert key.status_code == 200, key.text
        yield ScopedGateway(client=client, alias=alias, key=key.json()["key"])


@pytest.fixture
def native_generate_gateway() -> Iterator[NativeGenerateGateway]:
    alias = f"generate-{uuid4().hex[:10]}"
    with TestClient(create_app()) as client:
        endpoint = client.post(
            "/api/v1/endpoints",
            json={
                "label": f"endpoint-{alias}",
                "endpoint_url": "https://generativelanguage.googleapis.com/v1beta",
                "secret_key": f"secret-{uuid4().hex}",
                "adapter_profile": "byte_generative",
            },
        )
        assert endpoint.status_code == 200, endpoint.text
        model = client.post(
            "/api/v1/aliases",
            json={
                "endpoint_id": endpoint.json()["id"],
                "alias": alias,
                "model_ref": "gemini-provider-model",
                "input_price_per_million": 2.0,
                "output_price_per_million": 4.0,
            },
        )
        assert model.status_code == 200, model.text
        key = client.post(
            "/api/v1/keys",
            json={"name": f"key-{alias}", "harness": "gemini-cli", "model_alias": alias},
        )
        assert key.status_code == 200, key.text
        yield NativeGenerateGateway(
            client=client,
            alias=alias,
            key=key.json()["key"],
        )


def _success_result(
    content: str = "done",
    *,
    tool_calls: list[dict[str, Any]] | None = None,
) -> ByteNativeResult:
    calls = list(tool_calls or [])
    return ByteNativeResult(
        content=content,
        usage={"prompt_tokens": 12, "completion_tokens": 3},
        model="provider-model-a",
        finish_reason="tool_calls" if calls else "stop",
        raw={
            "model": "provider-model-a",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content, "tool_calls": calls},
                    "finish_reason": "tool_calls" if calls else "stop",
                }
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3},
        },
        tool_calls=calls,
    )


def test_key_scoped_models_and_auto_resolution(scoped_gateway: ScopedGateway, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    async def fake_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        _ = timeout_seconds
        calls.append(payload)
        return _success_result()

    monkeypatch.setattr(services, "native_complete", fake_complete)
    listed = scoped_gateway.client.get("/v1/models", headers=scoped_gateway.headers)
    assert listed.status_code == 200
    assert [item["id"] for item in listed.json()["data"]] == [scoped_gateway.alias]
    selected = scoped_gateway.client.get(f"/v1/models/{scoped_gateway.alias}", headers=scoped_gateway.headers)
    assert selected.status_code == 200
    assert selected.json()["id"] == scoped_gateway.alias

    response = scoped_gateway.client.post(
        "/v1/chat/completions",
        headers=scoped_gateway.headers,
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "Return one word."}],
            "temperature": 0,
            "top_p": 0.7,
            "seed": 9,
            "user": "owner-1",
            "custom_extension": {"mode": "strict"},
        },
    )
    assert response.status_code == 200, response.text
    assert response.json()["model"] == scoped_gateway.alias
    assert calls[-1]["model_ref"] == "provider-model-a"
    assert calls[-1]["temperature"] == 0
    assert calls[-1]["top_p"] == 0.7
    assert calls[-1]["seed"] == 9
    assert calls[-1]["user"] == "owner-1"
    assert calls[-1]["native_request_body"]["model"] == "auto"
    assert calls[-1]["native_request_body"]["custom_extension"] == {
        "mode": "strict"
    }


def test_model_scope_mismatch_is_rejected_before_provider_call(scoped_gateway: ScopedGateway, monkeypatch: pytest.MonkeyPatch) -> None:
    called = False

    async def fake_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        nonlocal called
        _ = (payload, timeout_seconds)
        called = True
        return _success_result()

    monkeypatch.setattr(services, "native_complete", fake_complete)
    response = scoped_gateway.client.post(
        "/v1/chat/completions",
        headers=scoped_gateway.headers,
        json={"model": "outside-key-scope", "messages": [{"role": "user", "content": "hello"}]},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "BYTE_MODEL_SCOPE_MISMATCH"
    assert called is False


def test_chat_tools_preserve_parallel_calls_and_malformed_arguments(scoped_gateway: ScopedGateway, monkeypatch: pytest.MonkeyPatch) -> None:
    tool_calls = [
        {
            "index": 0,
            "id": "call-shell",
            "type": "function",
            "function": {"name": "run_commands", "arguments": '{"command":"exit 1"}'},
        },
        {
            "index": 1,
            "id": "call-browser",
            "type": "function",
            "function": {"name": "open_browser", "arguments": "{malformed"},
        },
    ]

    async def fake_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        _ = timeout_seconds
        assert payload["parallel_tool_calls"] is True
        assert [tool["function"]["name"] for tool in payload["tools"]] == [
            "run_commands",
            "open_browser",
        ]
        return _success_result("", tool_calls=tool_calls)

    monkeypatch.setattr(services, "native_complete", fake_complete)
    response = scoped_gateway.client.post(
        "/v1/chat/completions",
        headers=scoped_gateway.headers,
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "Use both tools."}],
            "parallel_tool_calls": True,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "run_commands",
                        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "open_browser",
                        "parameters": {"type": "object", "properties": {"url": {"type": "string"}}},
                    },
                },
            ],
        },
    )
    assert response.status_code == 200, response.text
    returned = response.json()["choices"][0]["message"]["tool_calls"]
    assert returned == tool_calls
    assert returned[1]["function"]["arguments"] == "{malformed"


@pytest.mark.parametrize(
    ("path", "payload", "object_type"),
    [
        (
            "/v1/chat/completions",
            {"model": "auto", "messages": [{"role": "user", "content": "hello"}]},
            "chat.completion",
        ),
        (
            "/v1/completions",
            {"model": "auto", "prompt": ["first", "second"]},
            "text_completion",
        ),
        (
            "/v1/responses",
            {"model": "auto", "input": "hello"},
            "response",
        ),
        (
            "/v1/interactions",
            {"model": "auto", "input": "hello", "store": False},
            "interaction",
        ),
    ],
)
def test_openai_compatible_nonstream_surfaces(
    scoped_gateway: ScopedGateway,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    payload: dict[str, Any],
    object_type: str,
) -> None:
    calls: list[dict[str, Any]] = []

    async def fake_complete(provider_payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        _ = timeout_seconds
        calls.append(provider_payload)
        return _success_result("surface-ok")

    monkeypatch.setattr(services, "native_complete", fake_complete)
    response = scoped_gateway.client.post(path, headers=scoped_gateway.headers, json=payload)
    assert response.status_code == 200, response.text
    assert response.json()["object"] == object_type
    assert response.json()["model"] == scoped_gateway.alias
    if path == "/v1/completions":
        assert calls[-1]["native_api_surface"] == "completions"
        assert calls[-1]["prompt"] == ["first", "second"]


def test_messages_nonstream_surface(scoped_gateway: ScopedGateway, monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        _ = (payload, timeout_seconds)
        return _success_result("message-ok")

    monkeypatch.setattr(services, "native_complete", fake_complete)
    response = scoped_gateway.client.post(
        "/v1/messages",
        headers=scoped_gateway.headers,
        json={"model": "auto", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 40},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["type"] == "message"
    assert body["model"] == scoped_gateway.alias
    assert body["content"] == [{"type": "text", "text": "message-ok"}]


def test_native_generate_content_preserves_body_response_and_google_auth(
    native_generate_gateway: NativeGenerateGateway,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    native_response = {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": "native-ok"}]},
                "finishReason": "STOP",
                "index": 0,
                "futureField": {"preserved": True},
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 5,
            "candidatesTokenCount": 2,
            "totalTokenCount": 7,
        },
    }

    async def fake_complete(
        payload: dict[str, Any], timeout_seconds: float
    ) -> ByteNativeResult:
        _ = timeout_seconds
        calls.append(payload)
        return ByteNativeResult(
            content="native-ok",
            usage={"prompt_tokens": 5, "completion_tokens": 2},
            model="gemini-provider-model",
            finish_reason="STOP",
            raw=native_response,
        )

    monkeypatch.setattr(services, "native_complete", fake_complete)
    raw_request = {
        "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
        "generationConfig": {"temperature": 0},
        "futureRequestField": {"preserved": True},
    }
    response = native_generate_gateway.client.post(
        f"/v1beta/models/{native_generate_gateway.alias}:generateContent",
        headers=native_generate_gateway.headers,
        json=raw_request,
    )
    assert response.status_code == 200, response.text
    assert response.json() == native_response
    assert calls[-1]["native_api_surface"] == "generate"
    assert calls[-1]["native_inbound_surface"] == "generate"
    assert calls[-1]["native_request_body"] == raw_request


def test_native_generate_stream_preserves_raw_fragments(
    native_generate_gateway: NativeGenerateGateway,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_event = {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": "part"}]},
                "index": 0,
            }
        ]
    }

    async def fake_stream(payload: dict[str, Any], timeout_seconds: float):
        _ = (payload, timeout_seconds)
        yield ByteNativeDelta(delta="part", raw_event=raw_event)
        yield ByteNativeDelta(done=True)

    monkeypatch.setattr(services, "native_stream", fake_stream)
    response = native_generate_gateway.client.post(
        f"/v1beta/models/{native_generate_gateway.alias}:streamGenerateContent",
        headers=native_generate_gateway.headers,
        json={"contents": [{"role": "user", "parts": [{"text": "hello"}]}]},
    )
    assert response.status_code == 200, response.text
    frames = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    assert frames == [raw_event]


@pytest.mark.parametrize(
    ("path", "payload", "expected"),
    [
        (
            "/v1/chat/completions",
            {"model": "auto", "messages": [{"role": "user", "content": "hello"}], "stream": True},
            "chat.completion.chunk",
        ),
        (
            "/v1/completions",
            {"model": "auto", "prompt": "hello", "stream": True},
            "text_completion",
        ),
        (
            "/v1/responses",
            {"model": "auto", "input": "hello", "stream": True},
            "response.output_text.delta",
        ),
        (
            "/v1/messages",
            {"model": "auto", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 40, "stream": True},
            "message_start",
        ),
    ],
)
def test_streaming_surfaces_preserve_native_framing(
    scoped_gateway: ScopedGateway,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    payload: dict[str, Any],
    expected: str,
) -> None:
    async def fake_stream(provider_payload: dict[str, Any], timeout_seconds: float):
        _ = (provider_payload, timeout_seconds)
        yield ByteNativeDelta(delta="part", usage={"prompt_tokens": 8})
        yield ByteNativeDelta(usage={"completion_tokens": 1}, finish_reason="stop")
        yield ByteNativeDelta(done=True)

    monkeypatch.setattr(services, "native_stream", fake_stream)
    response = scoped_gateway.client.post(path, headers=scoped_gateway.headers, json=payload)
    assert response.status_code == 200, response.text
    assert expected in response.text
    if path in {"/v1/chat/completions", "/v1/completions"}:
        assert "[DONE]" in response.text


def test_embeddings_preserve_dimensions_order_and_exact_dedup_scope(
    scoped_gateway: ScopedGateway,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[list[str], int | None]] = []

    async def fake_embed(
        connection: dict[str, Any],
        model: str,
        texts: list[str],
        *,
        timeout_seconds: float,
        dimensions: int | None,
    ) -> ByteNativeEmbeddingResult:
        _ = (connection, model, timeout_seconds)
        calls.append((list(texts), dimensions))
        return ByteNativeEmbeddingResult(
            vectors=[[float(index), 1.0, 2.0] for index, _text in enumerate(texts)],
            usage={"prompt_tokens": 3},
        )

    monkeypatch.setattr(native_adapters, "embed_result", fake_embed)
    response = scoped_gateway.client.post(
        "/v1/embeddings",
        headers=scoped_gateway.headers,
        json={
            "model": "auto",
            "input": ["same", "other", "same"],
            "dimensions": 3,
            "encoding_format": "float",
        },
    )
    assert response.status_code == 200, response.text
    assert calls == [(["same", "other"], 3)]
    assert [item["index"] for item in response.json()["data"]] == [0, 1, 2]
    assert response.json()["data"][0]["embedding"] == response.json()["data"][2]["embedding"]
    assert response.json()["byte"]["method_ids"] == ["byte_asset_ledger"]
    assert response.json()["byte"]["measurement_basis"] == "none"


def test_embeddings_batch_limit_rejects_before_provider_call(
    scoped_gateway: ScopedGateway,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    async def fake_embed(*args: Any, **kwargs: Any) -> ByteNativeEmbeddingResult:
        nonlocal called
        _ = (args, kwargs)
        called = True
        return ByteNativeEmbeddingResult(vectors=[])

    monkeypatch.setattr(native_adapters, "embed_result", fake_embed)
    response = scoped_gateway.client.post(
        "/v1/embeddings",
        headers=scoped_gateway.headers,
        json={"model": "auto", "input": [f"item-{index}" for index in range(2049)]},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "BYTE_EMBEDDINGS_BATCH_TOO_LARGE"
    assert called is False


def test_same_endpoint_retry_never_switches_model_or_endpoint(
    scoped_gateway: ScopedGateway,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str]] = []

    async def flaky(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        _ = timeout_seconds
        calls.append((str(payload["endpoint_url"]), str(payload["model_ref"])))
        if len(calls) == 1:
            raise ByteNativeError("BYTE_NATIVE_RATE_LIMITED", "slow down", status=429)
        return _success_result("recovered")

    monkeypatch.setattr(services, "native_complete", flaky)
    response = scoped_gateway.client.post(
        "/v1/chat/completions",
        headers=scoped_gateway.headers,
        json={"model": "auto", "messages": [{"role": "user", "content": "retry"}]},
    )
    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "recovered"
    assert calls == [
        ("https://provider.test/v1", "provider-model-a"),
        ("https://provider.test/v1", "provider-model-a"),
    ]


def test_native_error_body_and_status_survive_same_endpoint_retry(
    scoped_gateway: ScopedGateway,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    async def fail(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        nonlocal calls
        _ = (payload, timeout_seconds)
        calls += 1
        raise ByteNativeError(
            "BYTE_NATIVE_BAD_REQUEST",
            json.dumps({"error": {"message": "context_length_exceeded"}}),
            status=400,
            provider_message="context_length_exceeded",
        )

    monkeypatch.setattr(services, "native_complete", fail)
    response = scoped_gateway.client.post(
        "/v1/chat/completions",
        headers=scoped_gateway.headers,
        json={"model": "auto", "messages": [{"role": "user", "content": "overflow"}]},
    )
    assert response.status_code == 400
    assert response.json() == {"error": {"message": "context_length_exceeded"}}
    assert calls == 1


def test_empty_tool_turn_is_rejected_before_provider_call(
    scoped_gateway: ScopedGateway,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    async def fake_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        nonlocal called
        _ = (payload, timeout_seconds)
        called = True
        return _success_result()

    monkeypatch.setattr(services, "native_complete", fake_complete)
    response = scoped_gateway.client.post(
        "/v1/chat/completions",
        headers=scoped_gateway.headers,
        json={
            "model": "auto",
            "messages": [
                {"role": "user", "content": "run"},
                {"role": "tool", "tool_call_id": "missing-call", "content": ""},
            ],
        },
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "BYTE_TOOL_TURN_PAIRING_INVALID"
    assert called is False
