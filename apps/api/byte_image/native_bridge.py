"""byte_image_native_bridge — ask the user's wired vision provider a question.

Reuses `native_adapters.complete()` so we inherit the per-host semaphore,
the circuit breaker, the gateway fast-path, and all three provider
payload shapes (BYTE_COMPATIBLE / BYTE_MESSAGES / BYTE_GENERATIVE). Image
bytes are base64-encoded and passed via `byte_vision_images=[…]`.
"""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass

from byte_api.native_adapters import complete


@dataclass(slots=True)
class ImageAnswer:
    text: str
    finish_reason: str
    usage: dict
    provider_latency_ms: int


async def ask(
    *,
    base_url: str,
    secret_key: str,
    adapter_profile: str,
    model_ref: str,
    question: str,
    image_bytes: bytes,
    media_type: str = "image/jpeg",
    system_prompt: str = "",
    timeout_seconds: float = 60.0,
) -> ImageAnswer:
    b64 = base64.b64encode(image_bytes).decode("ascii")
    messages: list[dict] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": question})
    payload = {
        "adapter_profile": adapter_profile,
        "endpoint_url": base_url,
        "secret_key": secret_key,
        "model_ref": model_ref,
        "messages": messages,
        "byte_vision_images": [{"b64": b64, "media_type": media_type}],
    }
    started_ms = int(time.perf_counter() * 1000)
    result = await complete(payload, timeout_seconds=timeout_seconds)
    elapsed_ms = int(time.perf_counter() * 1000) - started_ms
    return ImageAnswer(
        text=result.content,
        finish_reason=result.finish_reason,
        usage=dict(result.usage or {}),
        provider_latency_ms=elapsed_ms,
    )
