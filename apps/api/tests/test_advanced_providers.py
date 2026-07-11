from __future__ import annotations

import asyncio
import json
import struct
import zlib
from typing import Any

import byte_api.native_adapters as na
import pytest
from byte_api.native_adapters import (
    BYTE_AZURE,
    BYTE_BEDROCK,
    BYTE_COHERE,
    BYTE_VERTEX,
    ByteNativeDelta,
    ByteNativeError,
)


def test_native_message_and_generative_dialects_mark_failed_tool_results() -> None:
    messages = [
        {"role": "user", "content": "Run a check."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_failed",
                    "type": "function",
                    "function": {"name": "run_commands", "arguments": '{"commands":["exit 1"]}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_failed",
            "content": '[{"success":false,"error":"Command exited with code 1"}]',
        },
    ]

    messages_body = na._messages_payload(messages, {}, "claude-test")
    generative_body = na._generate_payload(messages, {})

    anthropic_result = messages_body["messages"][2]["content"][0]
    assert anthropic_result["tool_use_id"] == "call_failed"
    assert anthropic_result["is_error"] is True
    gemini_result = generative_body["contents"][2]["parts"][0]["functionResponse"]
    assert gemini_result["name"] == "run_commands"
    assert gemini_result["response"]["result"][0]["success"] is False


# ---------------------------------------------------------------------------
# Fake httpx primitives -- no real sockets are touched. Mirrors the helpers in
# test_cov_native_adapters.py so the advanced-provider transport paths are
# exercised end-to-end without a live provider.
# ---------------------------------------------------------------------------
class FakeResponse:
    def __init__(self, status_code: int = 200, json_data: Any = None, text: str = "") -> None:
        self.status_code = status_code
        self._json = json_data
        self.text = text

    def json(self) -> Any:
        if isinstance(self._json, Exception):
            raise self._json
        if self._json is None:
            raise ValueError("no json")
        return self._json


class FakeStreamCtx:
    def __init__(self, response: FakeStreamResponse) -> None:
        self._response = response

    async def __aenter__(self) -> FakeStreamResponse:
        return self._response

    async def __aexit__(self, *exc: Any) -> bool:
        return False


class FakeStreamResponse:
    def __init__(
        self,
        status_code: int = 200,
        chunks: list[str] | None = None,
        text: str = "",
        byte_chunks: list[bytes] | None = None,
    ) -> None:
        self.status_code = status_code
        self._chunks = chunks or []
        self._byte_chunks = byte_chunks or []
        self.text = text

    async def aread(self) -> bytes:
        return self.text.encode()

    async def aiter_text(self):  # type: ignore[no-untyped-def]
        for chunk in self._chunks:
            yield chunk

    async def aiter_bytes(self):  # type: ignore[no-untyped-def]
        for chunk in self._byte_chunks:
            yield chunk


class FakeClient:
    def __init__(self) -> None:
        self.is_closed = False
        self.request_result: Any = None
        self.post_result: Any = None
        self.stream_response: FakeStreamResponse | None = None
        self.requests: list[dict[str, Any]] = []
        self.posts: list[dict[str, Any]] = []

    async def request(self, method: str, url: str, **kwargs: Any) -> Any:
        self.requests.append({"method": method, "url": url, **kwargs})
        if isinstance(self.request_result, Exception):
            raise self.request_result
        return self.request_result

    async def post(self, url: str, **kwargs: Any) -> Any:
        self.posts.append({"url": url, **kwargs})
        if isinstance(self.post_result, Exception):
            raise self.post_result
        return self.post_result

    def stream(self, method: str, url: str, **kwargs: Any) -> FakeStreamCtx:
        self.requests.append({"method": method, "url": url, "stream": True, **kwargs})
        assert self.stream_response is not None
        return FakeStreamCtx(self.stream_response)

    async def aclose(self) -> None:
        self.is_closed = True


def _install_client(monkeypatch: Any, client: FakeClient) -> FakeClient:
    async def _fake_get_client(url: str) -> FakeClient:
        return client

    monkeypatch.setattr(na, "_get_client", _fake_get_client)
    return client


def _reset_state() -> None:
    na.breaker_reset()
    na.reset_provider_concurrency()
    na.reset_vertex_token_cache()


def _collect(agen_factory) -> list[ByteNativeDelta]:  # type: ignore[no-untyped-def]
    async def run() -> list[ByteNativeDelta]:
        out: list[ByteNativeDelta] = []
        async for event in agen_factory():
            out.append(event)
        return out

    return asyncio.run(run())


def _event_stream_frame(event_type: str, payload: dict[str, Any]) -> bytes:
    def header(name: str, value: str) -> bytes:
        raw_name = name.encode("utf-8")
        raw_value = value.encode("utf-8")
        return bytes([len(raw_name)]) + raw_name + bytes([7]) + struct.pack(">H", len(raw_value)) + raw_value

    headers = b"".join(
        (
            header(":message-type", "event"),
            header(":event-type", event_type),
            header(":content-type", "application/json"),
        )
    )
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    total_length = 16 + len(headers) + len(body)
    prelude = struct.pack(">II", total_length, len(headers))
    prelude_crc = struct.pack(">I", zlib.crc32(prelude) & 0xFFFFFFFF)
    message = prelude + prelude_crc + headers + body
    return message + struct.pack(">I", zlib.crc32(message) & 0xFFFFFFFF)


# ---------------------------------------------------------------------------
# 1) Azure OpenAI -- api-key header + api-version on the URL.
# ---------------------------------------------------------------------------
def test_azure_headers_use_api_key_not_bearer() -> None:
    headers = na._headers(BYTE_AZURE, "azure-secret")
    assert headers["api-key"] == "azure-secret"
    assert "Authorization" not in headers
    assert headers["content-type"] == "application/json"


def test_azure_chat_url_carries_api_version(monkeypatch: Any) -> None:
    monkeypatch.delenv("BYTE_AZURE_API_VERSION", raising=False)
    base = "https://my-resource.openai.azure.com/openai/deployments/gpt-4o"
    url = na._chat_url(base, BYTE_AZURE, "gpt-4o", "k")
    assert url == f"{base}/chat/completions?api-version=2024-10-21"


def test_azure_api_version_overridable(monkeypatch: Any) -> None:
    monkeypatch.setenv("BYTE_AZURE_API_VERSION", "2025-01-01-preview")
    assert na._azure_api_version() == "2025-01-01-preview"
    base = "https://r.openai.azure.com/openai/deployments/d"
    assert "api-version=2025-01-01-preview" in na._chat_url(base, BYTE_AZURE, "d", "k")


def test_azure_models_url_carries_api_version(monkeypatch: Any) -> None:
    monkeypatch.delenv("BYTE_AZURE_API_VERSION", raising=False)
    url = na._models_url("https://r.openai.azure.com/openai/deployments/d", BYTE_AZURE, "k")
    assert "api-version=2024-10-21" in url


def test_azure_complete_uses_openai_body_and_api_key(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    client.request_result = FakeResponse(
        200,
        {
            "model": "gpt-4o",
            "choices": [{"message": {"content": "azure reply"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 4, "completion_tokens": 3},
        },
    )
    _install_client(monkeypatch, client)
    result = asyncio.run(
        na.complete(
            {
                "adapter_profile": BYTE_AZURE,
                "endpoint_url": "https://r.openai.azure.com/openai/deployments/gpt-4o",
                "secret_key": "azure-secret",
                "model_ref": "gpt-4o",
                "messages": [{"role": "user", "content": "hi"}],
            }
        )
    )
    assert result.content == "azure reply"
    assert result.usage["input_tokens"] == 4
    sent = client.requests[0]
    assert sent["headers"]["api-key"] == "azure-secret"
    assert "api-version=" in sent["url"]
    # OpenAI-compatible body shape.
    assert sent["json"]["messages"] == [{"role": "user", "content": "hi"}]
    _reset_state()


# ---------------------------------------------------------------------------
# 2) Cohere v2 -- Bearer, /v2/chat, translated body + response + SSE deltas.
# ---------------------------------------------------------------------------
def test_cohere_default_base_and_chat_url() -> None:
    assert na.default_base_url(BYTE_COHERE) == "https://api.cohere.com"
    assert na._chat_url("https://api.cohere.com", BYTE_COHERE, "command-r", "k") == "https://api.cohere.com/v2/chat"


def test_cohere_headers_are_bearer() -> None:
    headers = na._headers(BYTE_COHERE, "co-key")
    assert headers["Authorization"] == "Bearer co-key"


def test_cohere_body_shape() -> None:
    body = na._cohere_payload(
        [{"role": "system", "content": "be terse"}, {"role": "user", "content": "hi"}],
        {"max_tokens": 50, "temperature": 0.2, "top_p": 0.9, "stop": "END"},
        "command-r",
        stream=True,
    )
    assert body["model"] == "command-r"
    assert body["messages"] == [
        {"role": "system", "content": "be terse"},
        {"role": "user", "content": "hi"},
    ]
    assert body["max_tokens"] == 50
    assert body["temperature"] == 0.2
    assert body["p"] == 0.9
    assert body["stop_sequences"] == ["END"]
    assert body["stream"] is True


def test_cohere_preserves_parallel_tool_results() -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "run_commands",
                "description": "Run commands.",
                "parameters": {"type": "object", "properties": {"commands": {"type": "array"}}},
            },
        }
    ]
    body = na._cohere_payload(
        [
            {"role": "user", "content": "Run both checks."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call_ok", "type": "function", "function": {"name": "run_commands", "arguments": '{"commands":["Get-Date"]}'}},
                    {"id": "call_fail", "type": "function", "function": {"name": "run_commands", "arguments": '{"commands":["exit 1"]}'}},
                ],
            },
            {"role": "tool", "tool_call_id": "call_ok", "content": '[{"success":true,"result":"ok"}]'},
            {"role": "tool", "tool_call_id": "call_fail", "content": '[{"success":false,"error":"exit 1"}]'},
        ],
        {"tools": tools, "tool_choice": "required"},
        "command-r",
    )

    assert body["messages"][1]["tool_calls"][0]["id"] == "call_ok"
    assert body["messages"][2] == {
        "role": "tool",
        "tool_call_id": "call_ok",
        "content": [{"type": "document", "document": {"data": '[{"success":true,"result":"ok"}]'}}],
    }
    assert body["messages"][3]["tool_call_id"] == "call_fail"
    assert body["tools"] == tools
    assert body["tool_choice"] == "REQUIRED"


def test_cohere_complete_normalizes_content_and_usage(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    client.request_result = FakeResponse(
        200,
        {
            "message": {"content": [{"type": "text", "text": "cohere reply"}]},
            "finish_reason": "COMPLETE",
            "usage": {"tokens": {"input_tokens": 7, "output_tokens": 5}},
        },
    )
    _install_client(monkeypatch, client)
    result = asyncio.run(
        na.complete(
            {
                "adapter_profile": BYTE_COHERE,
                "endpoint_url": "https://api.cohere.com",
                "secret_key": "co-key",
                "model_ref": "command-r",
                "messages": [{"role": "user", "content": "hi"}],
            }
        )
    )
    assert result.content == "cohere reply"
    assert result.finish_reason == "COMPLETE"
    assert result.usage["input_tokens"] == 7
    assert result.usage["output_tokens"] == 5
    assert result.usage["total_tokens"] == 12
    assert client.requests[0]["url"] == "https://api.cohere.com/v2/chat"
    _reset_state()


def test_cohere_complete_surfaces_tool_calls(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    client.request_result = FakeResponse(
        200,
        {
            "message": {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_cohere",
                        "type": "function",
                        "function": {"name": "search", "arguments": '{"query":"Byte"}'},
                    }
                ],
            },
            "finish_reason": "TOOL_CALL",
            "usage": {"tokens": {"input_tokens": 4, "output_tokens": 3}},
        },
    )
    _install_client(monkeypatch, client)

    result = asyncio.run(
        na.complete(
            {
                "adapter_profile": BYTE_COHERE,
                "endpoint_url": "https://api.cohere.com",
                "secret_key": "co-key",
                "model_ref": "command-r",
                "messages": [{"role": "user", "content": "search"}],
            }
        )
    )

    assert result.content == ""
    assert result.finish_reason == "TOOL_CALL"
    assert result.tool_calls[0]["id"] == "call_cohere"
    _reset_state()


def test_cohere_stream_reassembles_parallel_tool_calls() -> None:
    state = na._CohereStreamState()
    events = [
        {"type": "tool-call-start", "index": 0, "delta": {"message": {"tool_calls": {"id": "call_a", "function": {"name": "search", "arguments": ""}}}}},
        {"type": "tool-call-delta", "index": 0, "delta": {"message": {"tool_calls": {"function": {"arguments": '{"q":"A"}'}}}}},
        {"type": "tool-call-start", "index": 1, "delta": {"message": {"tool_calls": {"id": "call_b", "function": {"name": "search", "arguments": ""}}}}},
        {"type": "tool-call-delta", "index": 1, "delta": {"message": {"tool_calls": {"function": {"arguments": '{"q":"B"}'}}}}},
        {"type": "tool-call-end", "index": 0},
        {"type": "tool-call-end", "index": 1},
    ]

    calls = [call for event in events for call in state.feed(event).tool_calls]

    assert [call["id"] for call in calls] == ["call_a", "call_b"]
    assert [json.loads(call["function"]["arguments"])["q"] for call in calls] == ["A", "B"]


def test_cohere_stream_translates_sse_deltas(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    client.stream_response = FakeStreamResponse(
        200,
        chunks=[
            'data: {"type":"content-delta","delta":{"message":{"content":{"text":"Hel"}}}}\n\n',
            'data: {"type":"content-delta","delta":{"message":{"content":{"text":"lo"}}}}\n\n',
            'data: {"type":"message-end","delta":{"finish_reason":"COMPLETE"},"usage":{"tokens":{"input_tokens":3,"output_tokens":2}}}\n\n',
        ],
    )
    _install_client(monkeypatch, client)
    events = _collect(
        lambda: na.stream(
            {
                "adapter_profile": BYTE_COHERE,
                "endpoint_url": "https://api.cohere.com",
                "secret_key": "co-key",
                "model_ref": "command-r",
                "messages": [{"role": "user", "content": "hi"}],
            }
        )
    )
    joined = "".join(e.delta for e in events)
    assert joined == "Hello"
    assert events[-1].done is True
    finishes = [e.finish_reason for e in events if e.finish_reason]
    assert "COMPLETE" in finishes
    _reset_state()


# ---------------------------------------------------------------------------
# 3) Vertex -- OAuth bearer + generative body + vertex URL.
# ---------------------------------------------------------------------------
def test_vertex_profile_is_never_silently_changed() -> None:
    assert na.normalize_adapter_profile(BYTE_VERTEX) == BYTE_VERTEX


def test_vertex_project_region_parsed_from_base_url() -> None:
    base = "https://us-central1-aiplatform.googleapis.com/v1/projects/my-proj/locations/us-central1"
    project, region = na._vertex_project_region(base)
    assert project == "my-proj"
    assert region == "us-central1"


def test_vertex_chat_url_shape() -> None:
    base = "https://us-central1-aiplatform.googleapis.com/v1/projects/my-proj/locations/us-central1"
    url = na._chat_url(base, BYTE_VERTEX, "gemini-1.5-pro", "{}")
    assert url == ("https://us-central1-aiplatform.googleapis.com/v1/projects/my-proj/locations/us-central1/publishers/google/models/gemini-1.5-pro:generateContent")
    stream_url = na._chat_url(base, BYTE_VERTEX, "gemini-1.5-pro", "{}", stream=True)
    assert stream_url.endswith(":streamGenerateContent?alt=sse")


def test_vertex_complete_uses_generative_body_and_bearer(monkeypatch: Any) -> None:
    _reset_state()
    # Monkeypatch the token mint so google-auth is never actually invoked.
    monkeypatch.setattr(na, "_vertex_access_token", lambda secret_key: "fake-vertex-token")
    client = FakeClient()
    client.request_result = FakeResponse(
        200,
        {
            "candidates": [{"content": {"parts": [{"text": "vertex reply"}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 6, "candidatesTokenCount": 4, "totalTokenCount": 10},
        },
    )
    _install_client(monkeypatch, client)
    result = asyncio.run(
        na.complete(
            {
                "adapter_profile": BYTE_VERTEX,
                "endpoint_url": "https://us-central1-aiplatform.googleapis.com/v1/projects/my-proj/locations/us-central1",
                "secret_key": json.dumps({"client_email": "svc@x.iam"}),
                "model_ref": "gemini-1.5-pro",
                "messages": [{"role": "user", "content": "hi"}],
            }
        )
    )
    assert result.content == "vertex reply"
    assert result.usage["input_tokens"] == 6
    sent = client.requests[0]
    assert sent["headers"]["Authorization"] == "Bearer fake-vertex-token"
    assert ":generateContent" in sent["url"]
    # Body reuses the Gemini generative shape (contents/parts), not OpenAI messages.
    assert "contents" in sent["json"]
    assert sent["json"]["contents"][0]["parts"][0]["text"] == "hi"
    _reset_state()


def test_vertex_surfaces_generative_tool_calls() -> None:
    calls = na._extract_tool_calls(
        {
            "candidates": [
                {
                    "content": {"parts": [{"functionCall": {"name": "search", "args": {"query": "Byte"}}}]},
                    "finishReason": "STOP",
                }
            ]
        },
        BYTE_VERTEX,
    )

    assert calls[0]["function"]["name"] == "search"
    assert json.loads(calls[0]["function"]["arguments"]) == {"query": "Byte"}


def test_vertex_token_minted_and_cached(monkeypatch: Any) -> None:
    _reset_state()
    # google-auth is a real dependency; patch the credential factory on the installed module so the
    # mint path runs without a live token exchange. Skip cleanly if the lib is absent.
    service_account = pytest.importorskip("google.oauth2.service_account")
    pytest.importorskip("google.auth.transport.requests")
    calls = {"n": 0}

    class _Exp:
        @staticmethod
        def timestamp() -> float:
            return 9_999_999_999.0

    class _FakeCreds:
        token = "minted-token"
        expiry = _Exp()

        def refresh(self, _request: Any) -> None:
            calls["n"] += 1

    monkeypatch.setattr(
        service_account.Credentials,
        "from_service_account_info",
        staticmethod(lambda info, scopes: _FakeCreds()),
    )
    secret = json.dumps({"client_email": "svc@x.iam", "private_key_id": "kid"})
    token1 = na._vertex_access_token(secret)
    token2 = na._vertex_access_token(secret)
    assert token1 == "minted-token"
    assert token2 == "minted-token"
    # Second call served from cache -> refresh only happened once.
    assert calls["n"] == 1
    _reset_state()


def test_vertex_bad_service_account_raises(monkeypatch: Any) -> None:
    with pytest.raises(ByteNativeError) as exc:
        na._vertex_access_token("not-json")
    assert exc.value.code == "BYTE_MODEL_KEY_INVALID"


# ---------------------------------------------------------------------------
# 4) AWS Bedrock -- SigV4 + Converse body/response + native event stream.
# ---------------------------------------------------------------------------
def test_bedrock_profile_is_never_silently_changed() -> None:
    assert na.normalize_adapter_profile(BYTE_BEDROCK) == BYTE_BEDROCK


def test_bedrock_region_and_url() -> None:
    base = "https://bedrock-runtime.us-west-2.amazonaws.com"
    assert na._bedrock_region(base) == "us-west-2"
    url = na._bedrock_url(base, "acme.model-v1", stream=False)
    assert url == "https://bedrock-runtime.us-west-2.amazonaws.com/model/acme.model-v1/converse"
    stream_url = na._bedrock_url(base, "acme.model-v1", stream=True)
    assert stream_url.endswith("/converse-stream")


def test_bedrock_body_converse_shape() -> None:
    body = na._bedrock_payload(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
        {"max_tokens": 20, "temperature": 0.3, "top_p": 0.8},
    )
    assert body["messages"] == [{"role": "user", "content": [{"text": "hi"}]}]
    assert body["system"] == [{"text": "sys"}]
    assert body["inferenceConfig"] == {"maxTokens": 20, "temperature": 0.3, "topP": 0.8}


def test_bedrock_preserves_tool_calls_results_and_failure_status() -> None:
    tool = {
        "type": "function",
        "function": {
            "name": "run_commands",
            "description": "Run commands.",
            "parameters": {"type": "object", "properties": {"commands": {"type": "array"}}},
        },
    }
    body = na._bedrock_payload(
        [
            {"role": "user", "content": "Run the command."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_failed",
                        "type": "function",
                        "function": {"name": "run_commands", "arguments": '{"commands":["exit 1"]}'},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_failed",
                "content": '[{"success":false,"error":"Command exited with code 1"}]',
            },
        ],
        {"tools": [tool], "tool_choice": "required"},
    )

    assert body["messages"][1] == {
        "role": "assistant",
        "content": [
            {
                "toolUse": {
                    "toolUseId": "call_failed",
                    "name": "run_commands",
                    "input": {"commands": ["exit 1"]},
                }
            }
        ],
    }
    result = body["messages"][2]["content"][0]["toolResult"]
    assert result["toolUseId"] == "call_failed"
    assert result["status"] == "error"
    assert result["content"][0]["json"][0]["success"] is False
    assert body["toolConfig"]["tools"][0]["toolSpec"]["name"] == "run_commands"
    assert body["toolConfig"]["toolChoice"] == {"any": {}}

    text_only = na._bedrock_payload(
        [{"role": "user", "content": "Answer without tools."}],
        {"tools": [tool], "tool_choice": "none"},
    )
    assert "toolConfig" not in text_only


def test_bedrock_complete_signs_and_normalizes(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    client.request_result = FakeResponse(
        200,
        {
            "output": {"message": {"content": [{"text": "bedrock reply"}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 9, "outputTokens": 6, "totalTokens": 15},
        },
    )
    _install_client(monkeypatch, client)
    result = asyncio.run(
        na.complete(
            {
                "adapter_profile": BYTE_BEDROCK,
                "endpoint_url": "https://bedrock-runtime.us-east-1.amazonaws.com",
                "secret_key": "AKIAEXAMPLE:secretkeyvalue",
                "model_ref": "acme.model-v1",
                "messages": [{"role": "user", "content": "hi"}],
            }
        )
    )
    assert result.content == "bedrock reply"
    assert result.finish_reason == "end_turn"
    assert result.usage["input_tokens"] == 9
    assert result.usage["output_tokens"] == 6
    sent = client.requests[0]
    # SigV4 signs the request -> Authorization begins with the AWS4 algorithm marker.
    auth = sent["headers"].get("Authorization") or sent["headers"].get("authorization")
    assert auth is not None and auth.startswith("AWS4-HMAC-SHA256")
    assert "/converse" in sent["url"]
    # Body is the Converse shape.
    body = json.loads(sent["content"])
    assert body["messages"] == [{"role": "user", "content": [{"text": "hi"}]}]
    _reset_state()


def test_bedrock_complete_and_native_stream_surface_tool_calls(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    client.request_result = FakeResponse(
        200,
        {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "toolUse": {
                                "toolUseId": "call_bedrock",
                                "name": "search",
                                "input": {"query": "Byte"},
                            }
                        }
                    ],
                }
            },
            "stopReason": "tool_use",
            "usage": {"inputTokens": 3, "outputTokens": 2, "totalTokens": 5},
        },
    )
    frames = b"".join(
        (
            _event_stream_frame(
                "contentBlockStart",
                {
                    "contentBlockIndex": 0,
                    "start": {"toolUse": {"toolUseId": "call_bedrock", "name": "search"}},
                },
            ),
            _event_stream_frame(
                "contentBlockDelta",
                {"contentBlockIndex": 0, "delta": {"toolUse": {"input": '{"query"'}}},
            ),
            _event_stream_frame(
                "contentBlockDelta",
                {"contentBlockIndex": 0, "delta": {"toolUse": {"input": ':"Byte"}'}}},
            ),
            _event_stream_frame("messageStop", {"stopReason": "tool_use"}),
            _event_stream_frame(
                "metadata",
                {"usage": {"inputTokens": 3, "outputTokens": 2, "totalTokens": 5}},
            ),
        )
    )
    client.stream_response = FakeStreamResponse(byte_chunks=[frames[:19], frames[19:103], frames[103:]])
    _install_client(monkeypatch, client)
    payload = {
        "adapter_profile": BYTE_BEDROCK,
        "endpoint_url": "https://bedrock-runtime.us-east-1.amazonaws.com",
        "secret_key": "AKIAEXAMPLE:secretkeyvalue",
        "model_ref": "acme.model-v1",
        "messages": [{"role": "user", "content": "search"}],
    }

    complete = asyncio.run(na.complete(payload))
    streamed = _collect(lambda: na.stream(payload))

    assert complete.tool_calls[0]["id"] == "call_bedrock"
    stream_calls = [call for event in streamed for call in event.tool_calls]
    assert stream_calls[0]["id"] == "call_bedrock"
    assert stream_calls[0]["function"]["name"] == "search"
    arguments = "".join(call["function"]["arguments"] for call in stream_calls)
    assert json.loads(arguments) == {"query": "Byte"}
    assert next(event.finish_reason for event in streamed if event.finish_reason) == "tool_use"
    assert next(event.usage for event in streamed if event.usage)["input_tokens"] == 3
    assert streamed[-1].done is True
    _reset_state()


def test_bedrock_bad_credentials_raise() -> None:
    with pytest.raises(ByteNativeError) as exc:
        na._bedrock_credentials("only-one-part")
    assert exc.value.code == "BYTE_MODEL_KEY_INVALID"


def test_bedrock_stream_preserves_incremental_text(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    frames = b"".join(
        (
            _event_stream_frame("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "stream-"}}),
            _event_stream_frame("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "native"}}),
            _event_stream_frame("messageStop", {"stopReason": "end_turn"}),
            _event_stream_frame(
                "metadata",
                {"usage": {"inputTokens": 2, "outputTokens": 3, "totalTokens": 5}},
            ),
        )
    )
    client.stream_response = FakeStreamResponse(byte_chunks=[frames[:7], frames[7:61], frames[61:]])
    _install_client(monkeypatch, client)
    events = _collect(
        lambda: na.stream(
            {
                "adapter_profile": BYTE_BEDROCK,
                "endpoint_url": "https://bedrock-runtime.us-east-1.amazonaws.com",
                "secret_key": "AKIAEXAMPLE:secretkeyvalue",
                "model_ref": "acme.model-v1",
                "messages": [{"role": "user", "content": "hi"}],
            }
        )
    )
    joined = "".join(e.delta for e in events)
    assert joined == "stream-native"
    assert [event.delta for event in events if event.delta] == ["stream-", "native"]
    assert next(event.finish_reason for event in events if event.finish_reason) == "end_turn"
    assert next(event.usage for event in events if event.usage)["output_tokens"] == 3
    assert events[-1].done is True
    _reset_state()


# ---------------------------------------------------------------------------
# 5) Cloudflare Workers -- suppress stream_options only for that host.
# ---------------------------------------------------------------------------
def test_cloudflare_stream_body_omits_stream_options() -> None:
    body = na._chat_payload(
        {
            "model_ref": "@cf/meta/llama-3-8b-instruct",
            "endpoint_url": "https://api.cloudflare.com/client/v4/accounts/x/ai/v1",
            "messages": [{"role": "user", "content": "hi"}],
        },
        stream=True,
    )
    assert body["stream"] is True
    assert "stream_options" not in body


def test_openai_stream_body_keeps_stream_options() -> None:
    body = na._chat_payload(
        {
            "model_ref": "gpt-4o",
            "endpoint_url": "https://api.openai.com/v1",
            "messages": [{"role": "user", "content": "hi"}],
        },
        stream=True,
    )
    assert body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}


# ---------------------------------------------------------------------------
# Registration -- the new profiles must be in _CHAT_PROFILES + GATEWAY_PROFILES.
# ---------------------------------------------------------------------------
def test_new_profiles_registered_in_chat_profiles() -> None:
    for profile in (BYTE_AZURE, BYTE_COHERE, BYTE_VERTEX, BYTE_BEDROCK):
        assert profile in na._CHAT_PROFILES


def test_gateway_profiles_expose_new_providers() -> None:
    from byte_api.product import GATEWAY_PROFILES

    for mode in ("byte_azure", "byte_cohere", "byte_vertex", "byte_bedrock"):
        assert mode in GATEWAY_PROFILES
        assert GATEWAY_PROFILES[mode]["adapter_profile"] == mode
        assert GATEWAY_PROFILES[mode]["label"].startswith("Byte ")
        assert "settings_key" in GATEWAY_PROFILES[mode]
