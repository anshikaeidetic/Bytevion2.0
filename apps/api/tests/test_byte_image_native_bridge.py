"""byte_image_native_bridge unit tests — payload assembly + complete() wiring.

native_bridge.ask() base64-encodes the image, builds a chat payload with
byte_vision_images, and delegates to native_adapters.complete(). We
monkeypatch complete() with a stub that records the payload and returns
a canned result so the ask() shape can be verified end-to-end without
touching a real provider.
"""

from __future__ import annotations

import asyncio
import base64

from byte_api.native_adapters import ByteNativeResult
from byte_image import native_bridge as image_native_bridge
from byte_image.native_bridge import ImageAnswer, ask


def test_ask_builds_vision_payload_with_base64_image(monkeypatch) -> None:
    captured: dict = {}

    async def fake_complete(payload, timeout_seconds: float = 60.0):
        captured["payload"] = payload
        captured["timeout"] = timeout_seconds
        return ByteNativeResult(
            content="byte answer text",
            usage={"input_tokens": 10, "output_tokens": 5},
            model="stub-model",
            finish_reason="stop",
            raw={},
        )

    monkeypatch.setattr(image_native_bridge, "complete", fake_complete)

    async def go() -> ImageAnswer:
        return await ask(
            base_url="https://stub.byte/",
            secret_key="byte-secret",
            adapter_profile="byte_compatible",
            model_ref="stub-model",
            question="what is this",
            image_bytes=b"\x89PNG\r\n\x1a\n-fake",
            media_type="image/png",
            system_prompt="be terse",
            timeout_seconds=12.5,
        )

    answer = asyncio.run(go())
    assert isinstance(answer, ImageAnswer)
    assert answer.text == "byte answer text"
    assert answer.finish_reason == "stop"
    assert answer.usage["input_tokens"] == 10
    assert answer.provider_latency_ms >= 0

    payload = captured["payload"]
    assert payload["model_ref"] == "stub-model"
    assert payload["endpoint_url"] == "https://stub.byte/"
    assert payload["secret_key"] == "byte-secret"
    assert payload["adapter_profile"] == "byte_compatible"
    assert captured["timeout"] == 12.5

    # System prompt should land first, user question last.
    messages = payload["messages"]
    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == "be terse"
    assert messages[-1]["role"] == "user"
    assert messages[-1]["content"] == "what is this"

    # Vision image attached with base64 encoding of the original bytes.
    vision = payload["byte_vision_images"]
    assert isinstance(vision, list)
    assert len(vision) == 1
    assert vision[0]["media_type"] == "image/png"
    decoded = base64.b64decode(vision[0]["b64"])
    assert decoded == b"\x89PNG\r\n\x1a\n-fake"


def test_ask_omits_system_prompt_when_blank(monkeypatch) -> None:
    captured: dict = {}

    async def fake_complete(payload, timeout_seconds: float = 60.0):
        captured["payload"] = payload
        return ByteNativeResult(content="", usage={}, model="m", finish_reason="", raw={})

    monkeypatch.setattr(image_native_bridge, "complete", fake_complete)

    async def go() -> ImageAnswer:
        return await ask(
            base_url="https://stub.byte",
            secret_key="k",
            adapter_profile="byte_compatible",
            model_ref="m",
            question="q?",
            image_bytes=b"xx",
            system_prompt="",
        )

    answer = asyncio.run(go())
    assert answer.text == ""
    messages = captured["payload"]["messages"]
    assert len(messages) == 1
    assert messages[0]["role"] == "user"
