"""Coverage for byte_voice_native_bridge — HTTP wired through a mock client."""

from __future__ import annotations

import asyncio

import byte_api.native_adapters as na
import pytest
from byte_api.native_adapters import BYTE_MESSAGES, ByteNativeError, breaker_reset
from byte_audio import native_bridge as voice_native_bridge


class _MockResponse:
    def __init__(self, *, status_code: int, payload: dict | None = None, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text

    def json(self) -> dict:
        return self._payload


class _MockClient:
    def __init__(self, response: _MockResponse) -> None:
        self.response = response
        self.calls: list[dict] = []

    async def post(self, url: str, *, headers=None, data=None, files=None, timeout=None):  # type: ignore[no-untyped-def]
        self.calls.append({"url": url, "headers": headers, "data": data, "files": files})
        return self.response


@pytest.fixture(autouse=True)
def _reset_breaker() -> None:
    breaker_reset()
    yield
    breaker_reset()


def test_transcribe_returns_parsed_segments_on_success(monkeypatch: pytest.MonkeyPatch) -> None:
    response = _MockResponse(
        status_code=200,
        payload={
            "text": "hello byte",
            "language": "en",
            "segments": [
                {"id": 0, "start": 0.0, "end": 1.5, "text": "hello", "avg_logprob": -0.20},
                {"id": 1, "start": 1.5, "end": 3.0, "text": "byte", "avg_logprob": -0.60},
                {"id": 2, "start": 3.0, "end": 4.5, "text": "ok"},
            ],
        },
    )
    client = _MockClient(response)

    async def fake_get_client(_url: str) -> _MockClient:
        return client

    monkeypatch.setattr(voice_native_bridge, "_get_client", fake_get_client)

    async def go() -> None:
        result = await voice_native_bridge.transcribe(
            base_url="https://api.openai.com/v1",
            secret_key="byte-test-secret",
            adapter_profile="byte_compatible",
            model_ref="whisper-1",
            audio_bytes=b"RIFF....fakewav",
            filename="byte-test.wav",
            language_hint="en",
        )
        assert result.text == "hello byte"
        assert result.language == "en"
        assert len(result.segments) == 3
        assert result.segments[0].text == "hello"
        # avg_logprob -0.20 yields high confidence; -0.60 yields lower; missing yields
        # the unknown sentinel (never a sub-threshold score that flags everything)
        assert result.segments[0].confidence > result.segments[1].confidence
        assert result.segments[2].confidence == voice_native_bridge.CONFIDENCE_UNKNOWN
        assert result.provider_latency_ms >= 0
        assert client.calls and client.calls[0]["url"].endswith("/audio/transcriptions")
        assert client.calls[0]["data"]["model"] == "whisper-1"
        assert client.calls[0]["data"]["language"] == "en"

    asyncio.run(go())


def test_transcribe_rejects_unsupported_adapter_profile() -> None:
    async def go() -> None:
        with pytest.raises(ByteNativeError) as excinfo:
            await voice_native_bridge.transcribe(
                base_url="https://api.anthropic.com/v1",
                secret_key="x",
                adapter_profile=BYTE_MESSAGES,
                model_ref="claude-3",
                audio_bytes=b"data",
            )
        assert excinfo.value.code == "BYTE_NATIVE_VOICE_UNSUPPORTED"

    asyncio.run(go())


def test_transcribe_raises_on_401_403(monkeypatch: pytest.MonkeyPatch) -> None:
    response = _MockResponse(status_code=401, text="unauthorized")
    client = _MockClient(response)

    async def fake_get_client(_url: str) -> _MockClient:
        return client

    monkeypatch.setattr(voice_native_bridge, "_get_client", fake_get_client)

    async def go() -> None:
        with pytest.raises(ByteNativeError) as excinfo:
            await voice_native_bridge.transcribe(
                base_url="https://api.openai.com/v1",
                secret_key="bad-key",
                adapter_profile="byte_compatible",
                model_ref="whisper-1",
                audio_bytes=b"data",
            )
        assert excinfo.value.code == "BYTE_MODEL_KEY_REJECTED"

    asyncio.run(go())


def test_transcribe_breaker_is_scoped_by_provider_key(monkeypatch: pytest.MonkeyPatch) -> None:
    url = "https://api.openai.com/v1/audio/transcriptions"
    for _ in range(na._BREAKER_FAILURE_THRESHOLD):
        na.breaker_record_failure(url, "bad-key")
    response = _MockResponse(status_code=200, payload={"text": "ok", "language": "en"})
    client = _MockClient(response)

    async def fake_get_client(_url: str) -> _MockClient:
        return client

    monkeypatch.setattr(voice_native_bridge, "_get_client", fake_get_client)

    async def go() -> None:
        result = await voice_native_bridge.transcribe(
            base_url="https://api.openai.com/v1",
            secret_key="healthy-key",
            adapter_profile="byte_compatible",
            model_ref="whisper-1",
            audio_bytes=b"data",
        )
        assert result.text == "ok"
        with pytest.raises(ByteNativeError) as excinfo:
            await voice_native_bridge.transcribe(
                base_url="https://api.openai.com/v1",
                secret_key="bad-key",
                adapter_profile="byte_compatible",
                model_ref="whisper-1",
                audio_bytes=b"data",
            )
        assert excinfo.value.code == "BYTE_NATIVE_UNAVAILABLE"
        assert excinfo.value.detail == "breaker_open"

    asyncio.run(go())


def test_transcribe_raises_on_500(monkeypatch: pytest.MonkeyPatch) -> None:
    response = _MockResponse(status_code=503, text="upstream error")
    client = _MockClient(response)

    async def fake_get_client(_url: str) -> _MockClient:
        return client

    monkeypatch.setattr(voice_native_bridge, "_get_client", fake_get_client)

    async def go() -> None:
        with pytest.raises(ByteNativeError) as excinfo:
            await voice_native_bridge.transcribe(
                base_url="https://api.openai.com/v1",
                secret_key="x",
                adapter_profile="byte_compatible",
                model_ref="whisper-1",
                audio_bytes=b"data",
            )
        assert excinfo.value.code == "BYTE_NATIVE_REQUEST_FAILED"

    asyncio.run(go())


def test_transcribe_requires_base_url() -> None:
    async def go() -> None:
        with pytest.raises(ByteNativeError) as excinfo:
            await voice_native_bridge.transcribe(
                base_url="",
                secret_key="x",
                adapter_profile="byte_compatible",
                model_ref="whisper-1",
                audio_bytes=b"data",
            )
        assert excinfo.value.code == "BYTE_GATEWAY_PROFILE_URL_REQUIRED"

    asyncio.run(go())
