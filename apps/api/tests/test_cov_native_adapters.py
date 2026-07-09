from __future__ import annotations

import asyncio
from typing import Any

import byte_api.native_adapters as na
import httpx
import pytest
from byte_api.native_adapters import (
    BYTE_AUTO,
    BYTE_COMPATIBLE,
    BYTE_GENERATIVE,
    BYTE_MESSAGES,
    BYTE_PRIVATE,
    BYTE_REASONING,
    ByteNativeDelta,
    ByteNativeError,
    ByteNativeListResult,
    ByteNativeResult,
)


# ---------------------------------------------------------------------------
# Fake httpx primitives -- no real sockets or subprocess are touched.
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
    """Async context manager mimicking httpx client.stream(...)."""

    def __init__(self, response: FakeStreamResponse) -> None:
        self._response = response

    async def __aenter__(self) -> FakeStreamResponse:
        return self._response

    async def __aexit__(self, *exc: Any) -> bool:
        return False


class FakeStreamResponse:
    def __init__(self, status_code: int = 200, chunks: list[str] | None = None, raise_request_error: bool = False, text: str = "") -> None:
        self.status_code = status_code
        self._chunks = chunks or []
        self._raise = raise_request_error
        self.text = text

    async def aread(self) -> bytes:
        # Mirror httpx: a streamed body must be explicitly read before ``.text`` is valid.
        return self.text.encode()

    async def aiter_text(self):  # type: ignore[no-untyped-def]
        if self._raise:
            raise httpx.ConnectError("boom")
        for chunk in self._chunks:
            yield chunk


class FakeClient:
    """Drop-in for httpx.AsyncClient. Scripts request/post/stream behaviour."""

    def __init__(self) -> None:
        self.is_closed = False
        self.request_result: Any = None
        self.request_results: list[Any] | None = None
        self.post_result: Any = None
        self.stream_response: FakeStreamResponse | None = None
        self.stream_exc: Exception | None = None
        self.requests: list[dict[str, Any]] = []
        self.posts: list[dict[str, Any]] = []
        self.closed_count = 0

    async def request(self, method: str, url: str, **kwargs: Any) -> Any:
        self.requests.append({"method": method, "url": url, **kwargs})
        result = self.request_results.pop(0) if self.request_results is not None else self.request_result
        if isinstance(result, Exception):
            raise result
        return result

    async def post(self, url: str, **kwargs: Any) -> Any:
        self.posts.append({"url": url, **kwargs})
        if isinstance(self.post_result, Exception):
            raise self.post_result
        return self.post_result

    def stream(self, method: str, url: str, **kwargs: Any) -> FakeStreamCtx:
        if self.stream_exc is not None:
            raise self.stream_exc
        assert self.stream_response is not None
        return FakeStreamCtx(self.stream_response)

    async def aclose(self) -> None:
        self.closed_count += 1
        self.is_closed = True


def _install_client(monkeypatch: Any, client: FakeClient) -> FakeClient:
    async def _fake_get_client(url: str) -> FakeClient:
        return client

    monkeypatch.setattr(na, "_get_client", _fake_get_client)
    return client


def _reset_state() -> None:
    na.breaker_reset()
    na.reset_provider_concurrency()


# ---------------------------------------------------------------------------
# normalize_adapter_profile / hints / default_base_url
# ---------------------------------------------------------------------------
def test_normalize_none_defaults_to_auto() -> None:
    assert na.normalize_adapter_profile(None) == BYTE_AUTO


def test_normalize_blank_falls_back_to_compatible() -> None:
    # A non-empty-but-whitespace string is truthy, so the BYTE_AUTO default is
    # skipped; stripping leaves "" which is unknown -> BYTE_COMPATIBLE.
    assert na.normalize_adapter_profile("   ") == BYTE_COMPATIBLE


def test_normalize_legacy_aliases() -> None:
    assert na.normalize_adapter_profile("byte_adapter") == BYTE_AUTO
    assert na.normalize_adapter_profile("byte_native_auto") == BYTE_AUTO
    assert na.normalize_adapter_profile("byte_native_chat") == BYTE_COMPATIBLE
    assert na.normalize_adapter_profile("byte_native_messages") == BYTE_MESSAGES
    assert na.normalize_adapter_profile("byte_native_generate") == BYTE_GENERATIVE
    assert na.normalize_adapter_profile("byte_gateway") == BYTE_PRIVATE


def test_normalize_known_passthrough() -> None:
    for profile in (BYTE_AUTO, BYTE_COMPATIBLE, BYTE_REASONING, BYTE_MESSAGES, BYTE_GENERATIVE, BYTE_PRIVATE):
        assert na.normalize_adapter_profile(profile) == profile


def test_normalize_unknown_falls_back_to_compatible() -> None:
    assert na.normalize_adapter_profile("totally_unknown") == BYTE_COMPATIBLE


def test_default_base_url_per_profile() -> None:
    assert na.default_base_url(BYTE_MESSAGES).endswith("/v1")
    assert "anthropic" in na.default_base_url(BYTE_MESSAGES)
    assert "generativelanguage" in na.default_base_url(BYTE_GENERATIVE)
    assert "v1beta" in na.default_base_url(BYTE_GENERATIVE)
    assert "deepseek" in na.default_base_url(BYTE_REASONING)
    assert "openai" in na.default_base_url(BYTE_COMPATIBLE)


def test_default_base_url_auto_is_empty() -> None:
    assert na.default_base_url(BYTE_AUTO) == ""
    assert na.default_base_url(BYTE_PRIVATE) == ""


def test_secret_profile_hint() -> None:
    assert na.secret_profile_hint("AIzaSyXYZ") == BYTE_GENERATIVE
    assert na.secret_profile_hint("sk-ant-1234") == BYTE_MESSAGES
    assert na.secret_profile_hint("sk-proj-abc") == BYTE_COMPATIBLE
    assert na.secret_profile_hint("sk-svcacct-abc") == BYTE_COMPATIBLE
    assert na.secret_profile_hint("sk-ambiguous-provider-key") == ""
    assert na.secret_profile_hint("nope") == ""


def test_url_profile_hint() -> None:
    assert na.url_profile_hint("https://generativelanguage.googleapis.com/v1beta") == BYTE_GENERATIVE
    assert na.url_profile_hint("https://host/v1beta/x") == BYTE_GENERATIVE
    assert na.url_profile_hint("https://api.anthropic.com/v1") == BYTE_MESSAGES
    assert na.url_profile_hint("https://api.deepseek.com") == BYTE_REASONING
    assert na.url_profile_hint("https://api.openai.com/v1") == BYTE_COMPATIBLE
    assert na.url_profile_hint("https://x/v1", fallback=BYTE_PRIVATE) == BYTE_PRIVATE


# ---------------------------------------------------------------------------
# header / url builders
# ---------------------------------------------------------------------------
def test_headers_messages() -> None:
    headers = na._headers(BYTE_MESSAGES, "secret-1")
    assert headers["x-api-key"] == "secret-1"
    assert headers["anthropic-version"] == "2023-06-01"
    assert headers["content-type"] == "application/json"


def test_headers_generative() -> None:
    headers = na._headers(BYTE_GENERATIVE, "secret-2")
    assert headers == {"content-type": "application/json"}


def test_headers_compatible_bearer() -> None:
    headers = na._headers(BYTE_COMPATIBLE, "secret-3")
    assert headers["Authorization"] == "Bearer secret-3"


def test_models_url_compatible_and_generative() -> None:
    assert na._models_url("https://host/v1", BYTE_COMPATIBLE, "k") == "https://host/v1/models"
    # Generative/messages listings pin the provider's max page size so the catalog is complete.
    gen = na._models_url("https://host/v1beta", BYTE_GENERATIVE, "k")
    assert gen == "https://host/v1beta/models?key=k&pageSize=1000"
    gen_q = na._models_url("https://host/v1beta?x=1", BYTE_GENERATIVE, "k")
    assert "&key=k" in gen_q and "pageSize=1000" in gen_q
    assert na._models_url("https://host/v1", BYTE_MESSAGES, "k") == "https://host/v1/models?limit=1000"


def test_models_url_uses_default_when_blank() -> None:
    url = na._models_url("", BYTE_COMPATIBLE, "k")
    assert url.endswith("/models")


def test_chat_url_messages() -> None:
    assert na._chat_url("https://host/v1", BYTE_MESSAGES, "m", "k") == "https://host/v1/messages"


def test_chat_url_compatible() -> None:
    assert na._chat_url("https://host/v1", BYTE_COMPATIBLE, "m", "k") == "https://host/v1/chat/completions"


def test_chat_url_generative_non_stream() -> None:
    url = na._chat_url("https://host/v1beta", BYTE_GENERATIVE, "gemini-2.0", "k")
    assert "models/gemini-2.0:generateContent" in url
    assert "key=k" in url
    assert "alt=sse" not in url


def test_chat_url_generative_stream_and_prefixed_model() -> None:
    url = na._chat_url("https://host/v1beta?proj=1", BYTE_GENERATIVE, "models/gemini-2.0", "k", stream=True)
    assert "models/gemini-2.0:streamGenerateContent" in url
    assert "&key=k" in url
    assert "&alt=sse" in url


# ---------------------------------------------------------------------------
# _generation filtering, _message_text
# ---------------------------------------------------------------------------
def test_generation_filters_disallowed_and_empty() -> None:
    out = na._generation(
        {
            "temperature": 0.5,
            "max_tokens": 10,
            "unknown_key": "x",
            "stop": None,
            "tools": [],
            "metadata": {},
            "top_p": 0.9,
        }
    )
    assert out == {"temperature": 0.5, "max_tokens": 10, "top_p": 0.9}


def test_message_text_variants() -> None:
    assert na._message_text("hi") == "hi"
    assert na._message_text([{"text": "a"}, {"text": "b"}, {"no": "x"}]) == "a\nb"
    assert na._message_text(None) == ""
    assert na._message_text(123) == "123"


# ---------------------------------------------------------------------------
# _messages_payload (Anthropic)
# ---------------------------------------------------------------------------
def test_messages_payload_basic_and_system_join() -> None:
    body = na._messages_payload(
        [
            {"role": "system", "content": "sys-a"},
            {"role": "system", "content": "sys-b"},
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
        ],
        {"max_tokens": 50, "temperature": 0.2, "top_p": 0.8, "stop": "END"},
        "claude-x",
    )
    assert body["model"] == "claude-x"
    assert body["max_tokens"] == 50
    assert body["system"] == "sys-a\n\nsys-b"
    assert body["temperature"] == 0.2
    assert body["top_p"] == 0.8
    assert body["stop_sequences"] == ["END"]
    assert {"role": "user", "content": "hello"} in body["messages"]
    assert {"role": "assistant", "content": "hi"} in body["messages"]


def test_messages_payload_empty_messages_default() -> None:
    body = na._messages_payload([], {}, "claude-x")
    assert body["messages"] == [{"role": "user", "content": ""}]
    assert body["max_tokens"] == 1024


def test_messages_payload_stop_list_and_stream_and_effort(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BYTE_ANTHROPIC_ADAPTIVE_THINKING", "1")
    body = na._messages_payload(
        [{"role": "user", "content": "q"}],
        {"stop": ["a", "b"], "adaptive_effort": "high"},
        "claude-x",
        stream=True,
    )
    assert body["stop_sequences"] == ["a", "b"]
    assert body["stream"] is True
    assert body["output_config"] == {"effort": "high"}


def test_messages_payload_prompt_cache_blocks() -> None:
    body = na._messages_payload(
        [
            {"role": "system", "content": "s0"},
            {"role": "system", "content": "s1"},
            {"role": "user", "content": "q"},
        ],
        {"prompt_cache_enabled": True, "prompt_cache_boundary": 1},
        "claude-x",
    )
    assert isinstance(body["system"], list)
    cached = [block for block in body["system"] if "cache_control" in block]
    assert len(cached) == 1
    assert cached[0]["text"] == "s1"


# ---------------------------------------------------------------------------
# _generate_payload (Gemini)
# ---------------------------------------------------------------------------
def test_generate_payload_full() -> None:
    body = na._generate_payload(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
        ],
        {
            "temperature": 0.3,
            "top_p": 0.7,
            "max_tokens": 256,
            "stop": ["X"],
            "thinking_budget": 5000,
            "thinking_level": "high",
            "cached_content_name": "cachedContents/abc",
        },
    )
    assert body["systemInstruction"]["parts"][0]["text"] == "sys"
    roles = [c["role"] for c in body["contents"]]
    assert roles == ["user", "model"]
    cfg = body["generationConfig"]
    assert cfg["temperature"] == 0.3
    assert cfg["topP"] == 0.7
    assert cfg["maxOutputTokens"] == 256
    assert cfg["stopSequences"] == ["X"]
    assert cfg["thinkingConfig"] == {"thinkingBudget": 5000, "thinkingLevel": "high"}
    assert body["cachedContent"] == "cachedContents/abc"


def test_generate_payload_empty_defaults() -> None:
    body = na._generate_payload([], {})
    assert body["contents"] == [{"role": "user", "parts": [{"text": ""}]}]
    assert "generationConfig" not in body
    assert "systemInstruction" not in body


def test_generate_payload_stop_scalar() -> None:
    body = na._generate_payload([{"role": "user", "content": "q"}], {"stop": "END"})
    assert body["generationConfig"]["stopSequences"] == ["END"]


# ---------------------------------------------------------------------------
# _chat_payload (OpenAI-compatible)
# ---------------------------------------------------------------------------
def test_chat_payload_basic_and_generation() -> None:
    body = na._chat_payload(
        {
            "model_ref": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.4,
            "thinking_budget": 100,
            "adaptive_effort": "low",
        }
    )
    assert body["model"] == "gpt-4o"
    assert body["temperature"] == 0.4
    assert "thinking_budget" not in body
    assert "adaptive_effort" not in body


def test_chat_payload_messages_not_list() -> None:
    body = na._chat_payload({"model_ref": "m", "messages": "nope"})
    assert body["messages"] == []


def test_chat_payload_drops_metadata_without_store() -> None:
    body = na._chat_payload({"model_ref": "m", "messages": [], "metadata": {"a": 1}})
    assert "metadata" not in body


def test_chat_payload_keeps_metadata_with_store() -> None:
    body = na._chat_payload({"model_ref": "m", "messages": [], "metadata": {"a": 1}, "store": True})
    assert body["metadata"] == {"a": 1}
    assert body["store"] is True


def test_chat_payload_stream_options() -> None:
    body = na._chat_payload({"model_ref": "m", "messages": []}, stream=True)
    assert body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}


# ---------------------------------------------------------------------------
# model_supports_vision / model_supports_voice
# ---------------------------------------------------------------------------
def test_model_supports_vision() -> None:
    assert na.model_supports_vision(BYTE_COMPATIBLE, "gpt-4o") is True
    assert na.model_supports_vision(BYTE_COMPATIBLE, "some-base-model") is False
    assert na.model_supports_vision(BYTE_COMPATIBLE, "o1-mini") is False
    assert na.model_supports_vision(BYTE_MESSAGES, "claude-anything") is True
    assert na.model_supports_vision(BYTE_GENERATIVE, "gemini") is True
    assert na.model_supports_vision(BYTE_COMPATIBLE, "o3") is False


def test_model_supports_voice() -> None:
    assert na.model_supports_voice(BYTE_COMPATIBLE, "gpt-4o-audio-preview") is True
    assert na.model_supports_voice(BYTE_COMPATIBLE, "gpt-4o") is False
    assert na.model_supports_voice(BYTE_COMPATIBLE, "o1-mini") is False
    assert na.model_supports_voice(BYTE_GENERATIVE, "gemini-2.0-flash") is True
    assert na.model_supports_voice(BYTE_GENERATIVE, "gemini-3.0") is False
    assert na.model_supports_voice(BYTE_MESSAGES, "claude") is False
    assert na.model_supports_voice(BYTE_REASONING, "deepseek-reasoner") is False


# ---------------------------------------------------------------------------
# _attach_vision_images
# ---------------------------------------------------------------------------
def test_attach_vision_compatible() -> None:
    body = {"messages": [{"role": "user", "content": "look"}]}
    na._attach_vision_images(
        body,
        BYTE_COMPATIBLE,
        [{"b64": "AAA", "media_type": "image/png"}],
        [{"b64": "BBB", "timestamp_ms": 100}],
    )
    content = body["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "look"}
    assert any(p.get("type") == "image_url" for p in content)
    assert any(p.get("type") == "text" and "Frame at 100ms" in p.get("text", "") for p in content)


def test_attach_vision_messages_anthropic() -> None:
    body = {"messages": [{"role": "user", "content": "see"}]}
    na._attach_vision_images(body, BYTE_MESSAGES, [{"b64": "AAA", "media_type": "image/png"}])
    content = body["messages"][0]["content"]
    img = next(p for p in content if p.get("type") == "image")
    assert img["source"]["type"] == "base64"
    assert img["source"]["data"] == "AAA"


def test_attach_vision_generative() -> None:
    body = {"contents": [{"role": "user", "parts": [{"text": "q"}]}]}
    na._attach_vision_images(
        body,
        BYTE_GENERATIVE,
        [{"b64": "AAA"}],
        [{"b64": "BBB", "timestamp_ms": 50, "media_type": "image/jpeg"}],
    )
    parts = body["contents"][0]["parts"]
    assert any("inline_data" in p for p in parts)
    assert any(p.get("text", "").startswith("[Frame at 50ms") for p in parts)


def test_attach_vision_no_parts_noop() -> None:
    body = {"messages": [{"role": "user", "content": "x"}]}
    na._attach_vision_images(body, BYTE_COMPATIBLE, [{"no_b64": 1}])
    assert body["messages"][0]["content"] == "x"


def test_attach_vision_no_user_target() -> None:
    body = {"messages": [{"role": "assistant", "content": "x"}]}
    na._attach_vision_images(body, BYTE_COMPATIBLE, [{"b64": "AAA"}])
    assert body["messages"][0]["content"] == "x"


def test_attach_vision_generative_no_contents() -> None:
    body: dict[str, Any] = {"messages": []}
    na._attach_vision_images(body, BYTE_GENERATIVE, [{"b64": "AAA"}])
    assert body == {"messages": []}


# ---------------------------------------------------------------------------
# _attach_voice_audio
# ---------------------------------------------------------------------------
def test_attach_voice_compatible_format_from_media_type() -> None:
    body = {"messages": [{"role": "user", "content": "hear"}]}
    na._attach_voice_audio(body, BYTE_COMPATIBLE, {"b64": "ZZZ", "media_type": "audio/mp3"})
    content = body["messages"][0]["content"]
    audio = next(p for p in content if p.get("type") == "input_audio")
    assert audio["input_audio"] == {"data": "ZZZ", "format": "mp3"}


def test_attach_voice_messages_document() -> None:
    body = {"messages": [{"role": "user", "content": "hear"}]}
    na._attach_voice_audio(body, BYTE_MESSAGES, {"b64": "ZZZ", "media_type": "audio/wav"})
    content = body["messages"][0]["content"]
    assert any(p.get("type") == "document" for p in content)


def test_attach_voice_generative_inline() -> None:
    body = {"contents": [{"role": "user", "parts": [{"text": "q"}]}]}
    na._attach_voice_audio(body, BYTE_GENERATIVE, {"b64": "ZZZ"})
    parts = body["contents"][0]["parts"]
    assert any(p.get("inline_data", {}).get("data") == "ZZZ" for p in parts)


def test_attach_voice_invalid_noop() -> None:
    body = {"messages": [{"role": "user", "content": "x"}]}
    na._attach_voice_audio(body, BYTE_COMPATIBLE, {"no_b64": 1})
    assert body["messages"][0]["content"] == "x"


# ---------------------------------------------------------------------------
# _request_body / provider_request_body dispatch
# ---------------------------------------------------------------------------
def test_request_body_messages_dispatch() -> None:
    body = na._request_body(
        {
            "adapter_profile": BYTE_MESSAGES,
            "messages": [{"role": "user", "content": "hi"}],
            "model_ref": "claude-x",
            "max_tokens": 64,
        }
    )
    assert body["model"] == "claude-x"
    assert "messages" in body


def test_request_body_generative_dispatch() -> None:
    body = na._request_body(
        {
            "adapter_profile": BYTE_GENERATIVE,
            "messages": [{"role": "user", "content": "hi"}],
            "model_ref": "gemini-2.0",
        }
    )
    assert "contents" in body


def test_request_body_compatible_with_vision() -> None:
    body = na.provider_request_body(
        {
            "adapter_profile": BYTE_COMPATIBLE,
            "messages": [{"role": "user", "content": "hi"}],
            "model_ref": "gpt-4o",
            "byte_vision_images": [{"b64": "AAA"}],
        }
    )
    content = body["messages"][0]["content"]
    assert any(p.get("type") == "image_url" for p in content)


def test_request_body_compatible_with_voice() -> None:
    body = na.provider_request_body(
        {
            "adapter_profile": BYTE_COMPATIBLE,
            "messages": [{"role": "user", "content": "hi"}],
            "model_ref": "gpt-4o-audio-preview",
            "byte_voice_audio": {"b64": "ZZZ", "media_type": "audio/wav"},
        }
    )
    content = body["messages"][0]["content"]
    assert any(p.get("type") == "input_audio" for p in content)


def test_request_body_vision_skipped_when_unsupported() -> None:
    body = na._request_body(
        {
            "adapter_profile": BYTE_COMPATIBLE,
            "messages": [{"role": "user", "content": "hi"}],
            "model_ref": "o1-mini",
            "byte_vision_images": [{"b64": "AAA"}],
        }
    )
    assert body["messages"][0]["content"] == "hi"


# ---------------------------------------------------------------------------
# usage extraction
# ---------------------------------------------------------------------------
def test_merge_usage_skips_none() -> None:
    assert na._merge_usage({"a": 1, "b": None}, {"c": 2}) == {"a": 1, "c": 2}


def test_compatible_usage() -> None:
    usage = na._compatible_usage(
        {
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 4,
                "prompt_tokens_details": {"cached_tokens": 3},
                "completion_tokens_details": {"reasoning_tokens": 2, "accepted_prediction_tokens": 1},
            }
        }
    )
    assert usage["input_tokens"] == 10
    assert usage["output_tokens"] == 4
    assert usage["cached_tokens"] == 3
    assert usage["reasoning_tokens"] == 2
    assert usage["prediction_accepted_tokens"] == 1


def test_messages_usage_total() -> None:
    usage = na._messages_usage({"usage": {"input_tokens": 7, "output_tokens": 3, "cache_read_input_tokens": 4}})
    assert usage["prompt_tokens"] == 7
    assert usage["completion_tokens"] == 3
    assert usage["total_tokens"] == 10
    assert usage["cached_tokens"] == 4


def test_messages_usage_no_tokens() -> None:
    usage = na._messages_usage({"usage": {}})
    assert usage.get("total_tokens") is None


def test_generate_usage() -> None:
    usage = na._generate_usage(
        {"usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 4, "totalTokenCount": 13, "cachedContentTokenCount": 6}}
    )
    assert usage["prompt_tokens"] == 9
    assert usage["completion_tokens"] == 4
    assert usage["total_tokens"] == 13
    assert usage["cached_tokens"] == 6


# ---------------------------------------------------------------------------
# logprob mean + content extraction
# ---------------------------------------------------------------------------
def test_extract_logprob_mean() -> None:
    payload = {"choices": [{"logprobs": {"content": [{"logprob": -1.0}, {"logprob": -3.0}]}}]}
    assert na.extract_logprob_mean(payload) == -2.0


def test_extract_logprob_mean_absent() -> None:
    assert na.extract_logprob_mean({}) is None
    assert na.extract_logprob_mean({"choices": [{}]}) is None
    assert na.extract_logprob_mean({"choices": [{"logprobs": {"content": []}}]}) is None


def test_compatible_content_message_and_text() -> None:
    assert na._compatible_content({"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}]}) == ("hi", "stop")
    assert na._compatible_content({"choices": [{"text": "legacy", "finish_reason": "length"}]}) == ("legacy", "length")
    assert na._compatible_content({"choices": []}) == ("", "")
    assert na._compatible_content({"choices": [{"finish_reason": "stop"}]}) == ("", "stop")


def test_messages_content() -> None:
    content, reason = na._messages_content(
        {"content": [{"type": "text", "text": "a"}, {"type": "tool", "text": "x"}, {"type": "text", "text": "b"}], "stop_reason": "end_turn"}
    )
    assert content == "ab"
    assert reason == "end_turn"


def test_generate_content() -> None:
    content, reason = na._generate_content(
        {"candidates": [{"content": {"parts": [{"text": "x"}, {"text": "y"}]}, "finishReason": "STOP"}]}
    )
    assert content == "xy"
    assert reason == "STOP"
    assert na._generate_content({"candidates": []}) == ("", "")


# ---------------------------------------------------------------------------
# SSE parsing + delta parsers
# ---------------------------------------------------------------------------
def test_sse_payloads() -> None:
    payloads, remainder = na._sse_payloads("data: a\ndata: b\n\ndata: c\n\npartial")
    assert payloads == ["a\nb", "c"]
    assert remainder == "partial"


def test_compatible_delta() -> None:
    d = na._compatible_delta({"choices": [{"delta": {"content": "hi"}, "finish_reason": "stop"}]})
    assert d.delta == "hi"
    assert d.finish_reason == "stop"
    empty = na._compatible_delta({"choices": []})
    assert empty.delta == ""


def test_compatible_delta_from_message() -> None:
    d = na._compatible_delta({"choices": [{"message": {"content": "full"}}]})
    assert d.delta == "full"


def test_messages_delta_variants() -> None:
    start = na._messages_delta({"type": "message_start", "message": {"usage": {"input_tokens": 5}}})
    assert start.usage["prompt_tokens"] == 5
    mid = na._messages_delta({"type": "content_block_delta", "delta": {"text": "hi", "stop_reason": "end_turn"}})
    assert mid.delta == "hi"
    assert mid.finish_reason == "end_turn"
    md = na._messages_delta({"type": "message_delta", "usage": {"output_tokens": 3}, "delta": {}})
    assert md.usage["completion_tokens"] == 3


def test_generate_delta() -> None:
    d = na._generate_delta({"candidates": [{"content": {"parts": [{"text": "z"}]}, "finishReason": "STOP"}], "usageMetadata": {"promptTokenCount": 1}})
    assert d.delta == "z"
    assert d.finish_reason == "STOP"


def test_delta_from_payload_dispatch() -> None:
    compat = na._delta_from_payload(BYTE_COMPATIBLE, {"choices": [{"delta": {"content": "c"}}]})
    assert compat.delta == "c"
    msg = na._delta_from_payload(BYTE_MESSAGES, {"type": "content_block_delta", "delta": {"text": "m"}})
    assert msg.delta == "m"
    msg_content = na._delta_from_payload(BYTE_MESSAGES, {"content": [{"type": "text", "text": "whole"}]})
    assert msg_content.delta == "whole"
    gen = na._delta_from_payload(BYTE_GENERATIVE, {"candidates": [{"content": {"parts": [{"text": "g"}]}}]})
    assert gen.delta == "g"
    fallthrough = na._delta_from_payload(BYTE_COMPATIBLE, {"nothing": True})
    assert fallthrough.delta == ""


# ---------------------------------------------------------------------------
# gateway payload / url helpers
# ---------------------------------------------------------------------------
def test_gateway_execute_url() -> None:
    assert na._gateway_execute_url({"byte_gateway_url": "https://gw/"}) == "https://gw/byte/execute"
    assert na._gateway_execute_url({}) == ""


def test_gateway_payload() -> None:
    body = na._gateway_payload(
        {
            "endpoint_url": "https://e",
            "secret_key": "s",
            "model_ref": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "adapter_profile": "byte_native_chat",
            "temperature": 0.1,
        },
        stream=True,
    )
    assert body["adapter_profile"] == BYTE_COMPATIBLE
    assert body["temperature"] == 0.1
    assert body["stream"] is True


def test_result_from_gateway_payload_with_content() -> None:
    result = na._result_from_gateway_payload({"content": "hello", "usage": {"prompt_tokens": 1}, "model": "m"}, model_ref="ref")
    assert result.content == "hello"
    assert result.model == "m"


def test_result_from_gateway_payload_delta_fallback() -> None:
    result = na._result_from_gateway_payload({"choices": [{"delta": {"content": "d"}, "finish_reason": "stop"}]}, model_ref="ref")
    assert result.content == "d"
    assert result.finish_reason == "stop"
    assert result.model == "ref"


def test_result_from_gateway_payload_invalid() -> None:
    with pytest.raises(ByteNativeError) as exc:
        na._result_from_gateway_payload("not-a-dict", model_ref="ref")
    assert exc.value.code == "BYTE_NATIVE_RESPONSE_INVALID"


# ---------------------------------------------------------------------------
# error type + dataclasses
# ---------------------------------------------------------------------------
def test_byte_native_error_fields() -> None:
    err = ByteNativeError("CODE_X", "some detail")
    assert err.code == "CODE_X"
    assert err.detail == "some detail"
    assert str(err) == "CODE_X"
    assert isinstance(err, RuntimeError)


def test_dataclasses_defaults() -> None:
    assert ByteNativeResult(content="c").usage == {}
    assert ByteNativeDelta().done is False
    lst = ByteNativeListResult(url="u", payload={}, base_url="b", adapter_profile="p")
    assert lst.url == "u"


# ---------------------------------------------------------------------------
# circuit breaker
# ---------------------------------------------------------------------------
def test_breaker_opens_after_threshold_and_resets() -> None:
    _reset_state()
    url = "https://breaker-test.example/v1/chat"
    for _ in range(na._BREAKER_FAILURE_THRESHOLD):
        na.breaker_record_failure(url)
    assert na.breaker_is_open(url) is True
    na.breaker_record_success(url)
    assert na.breaker_is_open(url) is False
    na.breaker_reset(url)
    na.breaker_reset()


def test_breaker_scope_isolates_same_host_credentials() -> None:
    _reset_state()
    url = "https://scoped-breaker.example/v1/chat"
    for _ in range(na._BREAKER_FAILURE_THRESHOLD):
        na.breaker_record_failure(url, "bad-provider-key")
    assert na.breaker_is_open(url, "bad-provider-key") is True
    assert na.breaker_is_open(url, "healthy-provider-key") is False
    assert na.breaker_is_open(url) is False
    na.breaker_reset(url, "bad-provider-key")
    assert na.breaker_is_open(url, "bad-provider-key") is False


def test_breaker_not_open_when_no_state() -> None:
    _reset_state()
    assert na.breaker_is_open("https://fresh-host.example/x") is False


def test_breaker_window_rollover() -> None:
    _reset_state()
    url = "https://win.example/v1"
    na.breaker_record_failure(url)
    host = na._breaker_host(url)
    # Force first_failure far in the past so the window rolls over.
    na._BREAKER_STATE[host]["first_failure_at"] = na.time.monotonic() - (na._BREAKER_WINDOW_SECONDS + 5)
    na.breaker_record_failure(url)
    assert na._BREAKER_STATE[host]["failures"] == 1
    na.breaker_reset()


def test_breaker_half_open_probe() -> None:
    _reset_state()
    url = "https://halfopen.example/v1"
    host = na._breaker_host(url)
    na._BREAKER_STATE[host] = {"opened_at": na.time.monotonic() - (na._BREAKER_OPEN_SECONDS + 1), "half_open_probe": False}
    # First call after cooldown is allowed (probe), subsequent ones fast-fail.
    assert na.breaker_is_open(url) is False
    assert na.breaker_is_open(url) is True
    na.breaker_reset()


def test_breaker_host_fallback() -> None:
    assert na._breaker_host("not a url") == "not a url"


# ---------------------------------------------------------------------------
# provider concurrency / 429 handling
# ---------------------------------------------------------------------------
def test_provider_semaphore_default_and_cache() -> None:
    _reset_state()
    sem1, host = asyncio.run(na._provider_semaphore("https://api.openai.com/v1/chat"))
    assert host == "api.openai.com"
    assert na._PROVIDER_SEMAPHORE_LIMITS[host] == 32
    sem2, _ = asyncio.run(na._provider_semaphore("https://api.openai.com/v1/chat"))
    assert sem1 is sem2
    na.reset_provider_concurrency()


def test_provider_semaphore_unknown_host_default_16() -> None:
    _reset_state()
    _, host = asyncio.run(na._provider_semaphore("https://novel-host.example/v1"))
    assert na._PROVIDER_SEMAPHORE_LIMITS[host] == 16
    na.reset_provider_concurrency()


def test_on_provider_429_halves_to_floor() -> None:
    _reset_state()
    host = "api.openai.com"
    asyncio.run(na._provider_semaphore(f"https://{host}/v1"))
    na._on_provider_429(host)
    assert na._PROVIDER_SEMAPHORE_LIMITS[host] == 16
    # Drive down to the floor.
    for _ in range(6):
        na._on_provider_429(host)
    assert na._PROVIDER_SEMAPHORE_LIMITS[host] == na._PROVIDER_FLOOR_CONCURRENCY
    na._on_provider_429(host)  # no-op at floor
    assert na._PROVIDER_SEMAPHORE_LIMITS[host] == na._PROVIDER_FLOOR_CONCURRENCY
    na.reset_provider_concurrency()


def test_on_provider_429_unknown_host_noop() -> None:
    _reset_state()
    na._on_provider_429("never-seen-host")  # should not raise
    na.reset_provider_concurrency()


# ---------------------------------------------------------------------------
# _origin_key / _get_client / aclose_clients
# ---------------------------------------------------------------------------
def test_origin_key() -> None:
    assert na._origin_key("https://host:8080/path?x=1") == "https://host:8080"


def test_get_client_caches_and_aclose(monkeypatch: Any) -> None:
    async def scenario() -> None:
        na._CLIENT_CACHE.clear()
        c1 = await na._get_client("https://cachetest.example/v1/a")
        c2 = await na._get_client("https://cachetest.example/v1/b")
        assert c1 is c2
        await na.aclose_clients()
        assert na._CLIENT_CACHE == {}

    asyncio.run(scenario())


def test_get_client_http2_fallback(monkeypatch: Any) -> None:
    calls: list[dict[str, Any]] = []
    real_client_cls = httpx.AsyncClient

    def fake_async_client(*args: Any, **kwargs: Any) -> Any:
        calls.append(kwargs)
        if kwargs.get("http2"):
            raise ImportError("h2 missing")
        return real_client_cls(*args, **kwargs)

    monkeypatch.setattr(na.httpx, "AsyncClient", fake_async_client)

    async def scenario() -> None:
        na._CLIENT_CACHE.clear()
        client = await na._get_client("https://h2fallback.example/v1")
        assert client is not None
        await client.aclose()
        na._CLIENT_CACHE.clear()

    asyncio.run(scenario())
    assert any(c.get("http2") for c in calls)
    assert any("http2" not in c for c in calls)


# ---------------------------------------------------------------------------
# _request_json (async transport, mocked client)
# ---------------------------------------------------------------------------
def test_request_json_success(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    client.request_result = FakeResponse(200, {"ok": True})
    _install_client(monkeypatch, client)
    out = asyncio.run(na._request_json("GET", "https://reqjson.example/v1/models"))
    assert out == {"ok": True}
    na.reset_provider_concurrency()


def test_request_json_breaker_open_fast_fails(monkeypatch: Any) -> None:
    _reset_state()
    url = "https://reqjson-open.example/v1/models"
    host = na._breaker_host(url)
    na._BREAKER_STATE[host] = {"opened_at": na.time.monotonic()}
    client = FakeClient()
    _install_client(monkeypatch, client)
    with pytest.raises(ByteNativeError) as exc:
        asyncio.run(na._request_json("GET", url))
    assert exc.value.code == "BYTE_NATIVE_UNAVAILABLE"
    assert exc.value.detail == "breaker_open"
    na.breaker_reset()


def test_request_json_breaker_scope_keeps_same_host_healthy_key_live(monkeypatch: Any) -> None:
    _reset_state()
    url = "https://reqjson-scoped.example/v1/models"
    for _ in range(na._BREAKER_FAILURE_THRESHOLD):
        na.breaker_record_failure(url, "bad-provider-key")
    client = FakeClient()
    client.request_result = FakeResponse(200, {"ok": True})
    _install_client(monkeypatch, client)
    out = asyncio.run(na._request_json("GET", url, breaker_scope="healthy-provider-key"))
    assert out == {"ok": True}
    with pytest.raises(ByteNativeError) as exc:
        asyncio.run(na._request_json("GET", url, breaker_scope="bad-provider-key"))
    assert exc.value.code == "BYTE_NATIVE_UNAVAILABLE"
    assert exc.value.detail == "breaker_open"
    na.breaker_reset()
    na.reset_provider_concurrency()


def test_request_json_auth_rejected(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    client.request_result = FakeResponse(401, text="bad key")
    _install_client(monkeypatch, client)
    with pytest.raises(ByteNativeError) as exc:
        asyncio.run(na._request_json("GET", "https://reqjson-401.example/v1/models"))
    assert exc.value.code == "BYTE_MODEL_KEY_REJECTED"
    na.reset_provider_concurrency()


def test_request_json_404_route(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    client.request_result = FakeResponse(404, text="missing")
    _install_client(monkeypatch, client)
    with pytest.raises(ByteNativeError) as exc:
        asyncio.run(na._request_json("GET", "https://reqjson-404.example/v1/models"))
    assert exc.value.code == "BYTE_NATIVE_ROUTE_UNAVAILABLE"
    na.reset_provider_concurrency()


def test_request_json_4xx(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    # A 4xx (other than auth/404) is a deterministic bad request: distinct code, the
    # upstream body is carried as detail, and the status is preserved for the contract.
    client.request_result = FakeResponse(400, text='{"error": {"message": "context_length_exceeded"}}')
    _install_client(monkeypatch, client)
    with pytest.raises(ByteNativeError) as exc:
        asyncio.run(na._request_json("POST", "https://reqjson-400.example/v1/chat"))
    assert exc.value.code == "BYTE_NATIVE_BAD_REQUEST"
    assert exc.value.status == 400
    assert exc.value.provider_message == "context_length_exceeded"
    na.reset_provider_concurrency()


def test_request_json_5xx_trips_breaker(monkeypatch: Any) -> None:
    _reset_state()
    url = "https://reqjson-500.example/v1/chat"
    client = FakeClient()
    # Every attempt returns 500 -> retried up to the attempt cap, then raised as a
    # provider failure carrying the upstream status.
    client.request_results = [FakeResponse(500, text="err") for _ in range(na._REQUEST_MAX_ATTEMPTS)]
    _install_client(monkeypatch, client)
    monkeypatch.setattr(na.asyncio, "sleep", _no_sleep)
    with pytest.raises(ByteNativeError) as exc:
        asyncio.run(na._request_json("POST", url))
    assert exc.value.code == "BYTE_NATIVE_REQUEST_FAILED"
    assert exc.value.status == 500
    na.breaker_reset()
    na.reset_provider_concurrency()


def test_request_json_429_after_retries_is_rate_limited(monkeypatch: Any) -> None:
    _reset_state()
    url = "https://reqjson-429.example/v1/chat"
    client = FakeClient()
    # A throttle that survives every retry surfaces as a distinct, retryable rate-limit
    # code (not a generic failure) so the right remediation and fallback can fire.
    client.request_results = [FakeResponse(429, text="slow down") for _ in range(na._REQUEST_MAX_ATTEMPTS)]
    _install_client(monkeypatch, client)
    monkeypatch.setattr(na.asyncio, "sleep", _no_sleep)
    with pytest.raises(ByteNativeError) as exc:
        asyncio.run(na._request_json("POST", url))
    assert exc.value.code == "BYTE_NATIVE_RATE_LIMITED"
    assert exc.value.status == 429
    na.breaker_reset()
    na.reset_provider_concurrency()


def test_request_json_invalid_json(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    client.request_result = FakeResponse(200, json_data=ValueError("nope"))
    _install_client(monkeypatch, client)
    with pytest.raises(ByteNativeError) as exc:
        asyncio.run(na._request_json("GET", "https://reqjson-badjson.example/v1/models"))
    assert exc.value.code == "BYTE_NATIVE_RESPONSE_INVALID"
    na.reset_provider_concurrency()


def test_request_json_unicode_key_invalid(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    client.request_result = UnicodeEncodeError("utf-8", "x", 0, 1, "bad")
    _install_client(monkeypatch, client)
    with pytest.raises(ByteNativeError) as exc:
        asyncio.run(na._request_json("GET", "https://reqjson-uni.example/v1/models"))
    assert exc.value.code == "BYTE_MODEL_KEY_INVALID"
    na.reset_provider_concurrency()


def test_request_json_retries_then_succeeds(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    client.request_results = [FakeResponse(503, text="busy"), FakeResponse(200, {"ok": 1})]
    _install_client(monkeypatch, client)
    monkeypatch.setattr(na.asyncio, "sleep", _no_sleep)
    out = asyncio.run(na._request_json("GET", "https://reqjson-retry.example/v1/models"))
    assert out == {"ok": 1}
    na.reset_provider_concurrency()


def test_request_json_request_error_retries_then_raises(monkeypatch: Any) -> None:
    _reset_state()
    url = "https://reqjson-neterr.example/v1/models"
    client = FakeClient()
    client.request_results = [httpx.ConnectError("x") for _ in range(na._REQUEST_MAX_ATTEMPTS)]
    _install_client(monkeypatch, client)
    monkeypatch.setattr(na.asyncio, "sleep", _no_sleep)
    with pytest.raises(ByteNativeError) as exc:
        asyncio.run(na._request_json("GET", url))
    assert exc.value.code == "BYTE_NATIVE_UNAVAILABLE"
    na.breaker_reset()
    na.reset_provider_concurrency()


def test_request_json_429_decrements_then_succeeds(monkeypatch: Any) -> None:
    _reset_state()
    host = "api.openai.com"
    asyncio.run(na._provider_semaphore(f"https://{host}/v1"))
    client = FakeClient()
    client.request_results = [FakeResponse(429, text="rate"), FakeResponse(200, {"ok": 1})]
    _install_client(monkeypatch, client)
    monkeypatch.setattr(na.asyncio, "sleep", _no_sleep)
    out = asyncio.run(na._request_json("GET", f"https://{host}/v1/models"))
    assert out == {"ok": 1}
    assert na._PROVIDER_SEMAPHORE_LIMITS[host] == 16
    na.reset_provider_concurrency()


async def _no_sleep(*_args: Any, **_kwargs: Any) -> None:
    return None


# ---------------------------------------------------------------------------
# list_models
# ---------------------------------------------------------------------------
def test_list_models_success(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    client.request_result = FakeResponse(200, {"data": [{"id": "m1"}]})
    _install_client(monkeypatch, client)
    result = asyncio.run(na.list_models("https://listmodels.example/v1", "sk-x", BYTE_COMPATIBLE))
    assert isinstance(result, ByteNativeListResult)
    assert result.payload == {"data": [{"id": "m1"}]}
    assert result.adapter_profile == BYTE_COMPATIBLE
    assert result.url.endswith("/models")
    na.reset_provider_concurrency()


def test_list_models_requires_base_url() -> None:
    with pytest.raises(ByteNativeError) as exc:
        asyncio.run(na.list_models("", "sk-x", BYTE_AUTO))
    assert exc.value.code == "BYTE_GATEWAY_PROFILE_URL_REQUIRED"


# ---------------------------------------------------------------------------
# complete (non-gateway path)
# ---------------------------------------------------------------------------
def test_complete_compatible(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    client.request_result = FakeResponse(
        200,
        {
            "model": "gpt-4o",
            "choices": [{"message": {"content": "hello world"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2},
        },
    )
    _install_client(monkeypatch, client)
    result = asyncio.run(
        na.complete(
            {
                "adapter_profile": BYTE_COMPATIBLE,
                "endpoint_url": "https://complete-compat.example/v1",
                "secret_key": "sk-x",
                "model_ref": "gpt-4o",
                "messages": [{"role": "user", "content": "hi"}],
            }
        )
    )
    assert result.content == "hello world"
    assert result.finish_reason == "stop"
    assert result.usage["input_tokens"] == 3
    na.reset_provider_concurrency()


def test_complete_messages_profile(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    client.request_result = FakeResponse(
        200,
        {
            "model": "claude-x",
            "content": [{"type": "text", "text": "claude reply"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 5, "output_tokens": 2},
        },
    )
    _install_client(monkeypatch, client)
    result = asyncio.run(
        na.complete(
            {
                "adapter_profile": BYTE_MESSAGES,
                "endpoint_url": "https://complete-msg.example/v1",
                "secret_key": "sk-ant-x",
                "model_ref": "claude-x",
                "messages": [{"role": "user", "content": "hi"}],
            }
        )
    )
    assert result.content == "claude reply"
    assert result.finish_reason == "end_turn"
    na.reset_provider_concurrency()


def test_complete_generative_profile(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    client.request_result = FakeResponse(
        200,
        {
            "candidates": [{"content": {"parts": [{"text": "gemini reply"}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 2, "totalTokenCount": 6},
        },
    )
    _install_client(monkeypatch, client)
    result = asyncio.run(
        na.complete(
            {
                "adapter_profile": BYTE_GENERATIVE,
                "endpoint_url": "https://complete-gen.example/v1beta",
                "secret_key": "AIza-x",
                "model_ref": "gemini-2.0",
                "messages": [{"role": "user", "content": "hi"}],
            }
        )
    )
    assert result.content == "gemini reply"
    na.reset_provider_concurrency()


def test_complete_response_not_dict(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    client.request_result = FakeResponse(200, ["not", "a", "dict"])
    _install_client(monkeypatch, client)
    with pytest.raises(ByteNativeError) as exc:
        asyncio.run(
            na.complete(
                {
                    "adapter_profile": BYTE_COMPATIBLE,
                    "endpoint_url": "https://complete-bad.example/v1",
                    "secret_key": "sk",
                    "model_ref": "m",
                    "messages": [],
                    "_byte_no_empty_stream_fallback": True,
                }
            )
        )
    assert exc.value.code == "BYTE_NATIVE_RESPONSE_INVALID"
    na.reset_provider_concurrency()


def test_complete_with_logprobs(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    client.request_result = FakeResponse(
        200,
        {
            "model": "gpt-4o",
            "choices": [
                {
                    "message": {"content": "ok"},
                    "finish_reason": "stop",
                    "logprobs": {"content": [{"logprob": -0.5}, {"logprob": -1.5}]},
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        },
    )
    _install_client(monkeypatch, client)
    result = asyncio.run(
        na.complete(
            {
                "adapter_profile": BYTE_COMPATIBLE,
                "endpoint_url": "https://complete-lp.example/v1",
                "secret_key": "sk",
                "model_ref": "gpt-4o",
                "messages": [{"role": "user", "content": "hi"}],
            }
        )
    )
    assert result.usage["logprob_mean"] == -1.0
    na.reset_provider_concurrency()


# ---------------------------------------------------------------------------
# _gateway_complete
# ---------------------------------------------------------------------------
def test_gateway_complete_no_url_returns_none(monkeypatch: Any) -> None:
    _reset_state()
    result = asyncio.run(na._gateway_complete({"adapter_profile": BYTE_COMPATIBLE}, 30.0))
    assert result is None


def test_gateway_complete_success(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    client.post_result = FakeResponse(200, {"content": "via gateway", "model": "m", "usage": {"prompt_tokens": 1}})
    _install_client(monkeypatch, client)
    result = asyncio.run(
        na._gateway_complete(
            {
                "adapter_profile": BYTE_COMPATIBLE,
                "byte_gateway_url": "https://gwcomplete.example",
                "model_ref": "m",
                "messages": [{"role": "user", "content": "hi"}],
            },
            30.0,
        )
    )
    assert result is not None
    assert result.content == "via gateway"
    na.reset_provider_concurrency()


def test_gateway_complete_auth_rejected(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    client.post_result = FakeResponse(403, text="forbidden")
    _install_client(monkeypatch, client)
    with pytest.raises(ByteNativeError) as exc:
        asyncio.run(
            na._gateway_complete(
                {"adapter_profile": BYTE_COMPATIBLE, "byte_gateway_url": "https://gw403.example", "model_ref": "m", "messages": []},
                30.0,
            )
        )
    assert exc.value.code == "BYTE_MODEL_KEY_REJECTED"
    na.reset_provider_concurrency()


def test_gateway_complete_404_returns_none(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    client.post_result = FakeResponse(404, text="nope")
    _install_client(monkeypatch, client)
    result = asyncio.run(
        na._gateway_complete(
            {"adapter_profile": BYTE_COMPATIBLE, "byte_gateway_url": "https://gw404.example", "model_ref": "m", "messages": []},
            30.0,
        )
    )
    assert result is None
    na.reset_provider_concurrency()


def test_gateway_complete_request_error_returns_none(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    client.post_result = httpx.ConnectError("down")
    _install_client(monkeypatch, client)
    result = asyncio.run(
        na._gateway_complete(
            {"adapter_profile": BYTE_COMPATIBLE, "byte_gateway_url": "https://gwerr.example", "model_ref": "m", "messages": []},
            30.0,
        )
    )
    assert result is None
    na.breaker_reset()
    na.reset_provider_concurrency()


def test_gateway_complete_empty_compatible_returns_none(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    # Empty content on a compatible profile -> caller falls through to direct path.
    client.post_result = FakeResponse(200, {"content": "", "choices": []})
    _install_client(monkeypatch, client)
    result = asyncio.run(
        na._gateway_complete(
            {"adapter_profile": BYTE_COMPATIBLE, "byte_gateway_url": "https://gwempty.example", "model_ref": "m", "messages": []},
            30.0,
        )
    )
    assert result is None
    na.reset_provider_concurrency()


def test_gateway_complete_messages_empty_content_uses_delta(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    client.post_result = FakeResponse(200, {"content": "", "type": "content_block_delta", "delta": {"text": "anth-delta"}})
    _install_client(monkeypatch, client)
    result = asyncio.run(
        na._gateway_complete(
            {"adapter_profile": BYTE_MESSAGES, "byte_gateway_url": "https://gwmsg.example", "model_ref": "m", "messages": []},
            30.0,
        )
    )
    assert result is not None
    assert result.content == "anth-delta"
    na.reset_provider_concurrency()


def test_gateway_complete_invalid_json(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    client.post_result = FakeResponse(200, json_data=ValueError("bad"))
    _install_client(monkeypatch, client)
    with pytest.raises(ByteNativeError) as exc:
        asyncio.run(
            na._gateway_complete(
                {"adapter_profile": BYTE_COMPATIBLE, "byte_gateway_url": "https://gwbadjson.example", "model_ref": "m", "messages": []},
                30.0,
            )
        )
    assert exc.value.code == "BYTE_NATIVE_RESPONSE_INVALID"
    na.reset_provider_concurrency()


# ---------------------------------------------------------------------------
# stream (direct provider path, mocked client.stream)
# ---------------------------------------------------------------------------
def _collect(agen_factory) -> list[ByteNativeDelta]:  # type: ignore[no-untyped-def]
    async def run() -> list[ByteNativeDelta]:
        out: list[ByteNativeDelta] = []
        async for event in agen_factory():
            out.append(event)
        return out

    return asyncio.run(run())


def test_stream_compatible_sse(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    client.stream_response = FakeStreamResponse(
        200,
        chunks=[
            'data: {"choices":[{"delta":{"content":"Hello "},"finish_reason":null}]}\n\n',
            'data: {"choices":[{"delta":{"content":"world"},"finish_reason":null}]}\n\n',
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n',
            "data: [DONE]\n\n",
        ],
    )
    _install_client(monkeypatch, client)
    events = _collect(
        lambda: na.stream(
            {
                "adapter_profile": BYTE_COMPATIBLE,
                "endpoint_url": "https://streamcompat.example/v1",
                "secret_key": "sk",
                "model_ref": "gpt-4o",
                "messages": [{"role": "user", "content": "hi"}],
                "_byte_no_empty_stream_fallback": True,
            }
        )
    )
    text = "".join(e.delta for e in events)
    assert text == "Hello world"
    assert events[-1].done is True
    na.reset_provider_concurrency()


def test_stream_auth_rejected(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    client.stream_response = FakeStreamResponse(401, chunks=[])
    _install_client(monkeypatch, client)
    with pytest.raises(ByteNativeError) as exc:
        _collect(
            lambda: na.stream(
                {
                    "adapter_profile": BYTE_COMPATIBLE,
                    "endpoint_url": "https://streamauth.example/v1",
                    "secret_key": "sk",
                    "model_ref": "gpt-4o",
                    "messages": [],
                }
            )
        )
    assert exc.value.code == "BYTE_MODEL_KEY_REJECTED"
    na.reset_provider_concurrency()


def test_stream_4xx_falls_back_to_completion(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    # Stream returns 400 -> single completion fallback; that completion call uses request().
    client.stream_response = FakeStreamResponse(400, chunks=[])
    client.request_result = FakeResponse(
        200,
        {
            "model": "gpt-4o",
            "choices": [{"message": {"content": "fallback body"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        },
    )
    _install_client(monkeypatch, client)
    events = _collect(
        lambda: na.stream(
            {
                "adapter_profile": BYTE_COMPATIBLE,
                "endpoint_url": "https://stream400.example/v1",
                "secret_key": "sk",
                "model_ref": "gpt-4o",
                "messages": [{"role": "user", "content": "hi"}],
            }
        )
    )
    joined = "".join(e.delta for e in events)
    assert "fallback body" in joined
    assert events[-1].done is True
    na.reset_provider_concurrency()


def test_stream_5xx_raises(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    client.stream_response = FakeStreamResponse(500, chunks=[])
    _install_client(monkeypatch, client)
    with pytest.raises(ByteNativeError) as exc:
        _collect(
            lambda: na.stream(
                {
                    "adapter_profile": BYTE_COMPATIBLE,
                    "endpoint_url": "https://stream500.example/v1",
                    "secret_key": "sk",
                    "model_ref": "gpt-4o",
                    "messages": [],
                }
            )
        )
    assert exc.value.code == "BYTE_NATIVE_REQUEST_FAILED"
    na.breaker_reset()
    na.reset_provider_concurrency()


def test_stream_request_error_raises(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    client.stream_response = FakeStreamResponse(200, raise_request_error=True)
    _install_client(monkeypatch, client)
    with pytest.raises(ByteNativeError) as exc:
        _collect(
            lambda: na.stream(
                {
                    "adapter_profile": BYTE_COMPATIBLE,
                    "endpoint_url": "https://streamneterr.example/v1",
                    "secret_key": "sk",
                    "model_ref": "gpt-4o",
                    "messages": [],
                }
            )
        )
    assert exc.value.code == "BYTE_NATIVE_UNAVAILABLE"
    na.breaker_reset()
    na.reset_provider_concurrency()


def test_stream_generative_json_chunks(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    client.stream_response = FakeStreamResponse(
        200,
        chunks=[
            '{"candidates":[{"content":{"parts":[{"text":"Gem "}]},"finishReason":""}]}',
            '{"candidates":[{"content":{"parts":[{"text":"reply"}]},"finishReason":"STOP"}]}',
        ],
    )
    _install_client(monkeypatch, client)
    events = _collect(
        lambda: na.stream(
            {
                "adapter_profile": BYTE_GENERATIVE,
                "endpoint_url": "https://streamgen.example/v1beta",
                "secret_key": "AIza",
                "model_ref": "gemini-2.0",
                "messages": [{"role": "user", "content": "hi"}],
                "_byte_no_empty_stream_fallback": True,
            }
        )
    )
    joined = "".join(e.delta for e in events)
    assert "Gem reply" in joined
    na.reset_provider_concurrency()


def test_stream_empty_triggers_completion_fallback(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    # Stream yields only a terminal frame with no content -> empty fallback to completion.
    client.stream_response = FakeStreamResponse(
        200,
        chunks=['data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n', "data: [DONE]\n\n"],
    )
    client.request_result = FakeResponse(
        200,
        {
            "model": "gpt-4o",
            "choices": [{"message": {"content": "recovered"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        },
    )
    _install_client(monkeypatch, client)
    events = _collect(
        lambda: na.stream(
            {
                "adapter_profile": BYTE_COMPATIBLE,
                "endpoint_url": "https://streamfallback.example/v1",
                "secret_key": "sk",
                "model_ref": "gpt-4o",
                "messages": [{"role": "user", "content": "hi"}],
            }
        )
    )
    joined = "".join(e.delta for e in events)
    assert "recovered" in joined
    na.reset_provider_concurrency()


def test_stream_breaker_open_raises(monkeypatch: Any) -> None:
    _reset_state()
    url = "https://api.openai.com/v1/chat/completions"
    for _ in range(na._BREAKER_FAILURE_THRESHOLD):
        na.breaker_record_failure(url, "sk")
    client = FakeClient()
    _install_client(monkeypatch, client)
    with pytest.raises(ByteNativeError) as exc:
        _collect(
            lambda: na.stream(
                {
                    "adapter_profile": BYTE_COMPATIBLE,
                    "secret_key": "sk",
                    "model_ref": "gpt-4o",
                    "messages": [],
                    "_byte_no_empty_stream_fallback": True,
                }
            )
        )
    assert exc.value.code == "BYTE_NATIVE_UNAVAILABLE"
    na.breaker_reset()
    na.reset_provider_concurrency()


def test_stream_via_gateway(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    client.stream_response = FakeStreamResponse(
        200,
        chunks=[
            'data: {"choices":[{"delta":{"content":"gw "},"finish_reason":null}]}\n\n',
            'data: {"choices":[{"delta":{"content":"stream"},"finish_reason":"stop"}]}\n\n',
            "data: [DONE]\n\n",
        ],
    )
    _install_client(monkeypatch, client)
    events = _collect(
        lambda: na.stream(
            {
                "adapter_profile": BYTE_COMPATIBLE,
                "byte_gateway_url": "https://gwstream.example",
                "endpoint_url": "https://provider.example/v1",
                "secret_key": "sk",
                "model_ref": "gpt-4o",
                "messages": [{"role": "user", "content": "hi"}],
                "_byte_no_empty_stream_fallback": True,
            }
        )
    )
    joined = "".join(e.delta for e in events)
    assert joined == "gw stream"
    assert events[-1].done is True
    na.reset_provider_concurrency()


# ---------------------------------------------------------------------------
# _single_completion_delta direct
# ---------------------------------------------------------------------------
def test_single_completion_delta(monkeypatch: Any) -> None:
    _reset_state()
    client = FakeClient()
    client.request_result = FakeResponse(
        200,
        {
            "model": "gpt-4o",
            "choices": [{"message": {"content": "single"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        },
    )
    _install_client(monkeypatch, client)
    events = _collect(
        lambda: na._single_completion_delta(
            {
                "adapter_profile": BYTE_COMPATIBLE,
                "endpoint_url": "https://single.example/v1",
                "secret_key": "sk",
                "model_ref": "gpt-4o",
                "messages": [{"role": "user", "content": "hi"}],
                "_byte_no_empty_stream_fallback": True,
            },
            30.0,
        )
    )
    assert events[0].delta == "single"
    assert events[-1].done is True
    na.reset_provider_concurrency()
