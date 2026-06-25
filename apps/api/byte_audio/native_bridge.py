"""byte_voice_native_bridge — ship audio bytes to the user's wired provider.

Reuses `native_adapters` per-host semaphore + circuit breaker. The first
implementation covers the OpenAI-compatible `/audio/transcriptions` path
(adapter_profile = byte_compatible), which covers OpenAI, Groq, DeepInfra,
Fireworks, and a long tail of compatible providers. Other adapter
profiles return BYTE_NATIVE_VOICE_UNSUPPORTED so the intake can fall back
to the legacy local-Whisper path (still gated behind the kill switch).
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Any

import httpx
from byte_api.native_adapters import (
    BYTE_COMPATIBLE,
    ByteNativeError,
    _get_client,
    _on_provider_429,
    _provider_semaphore,
    breaker_is_open,
    breaker_record_failure,
    breaker_record_success,
    normalize_adapter_profile,
)

_OPENAI_TRANSCRIPTIONS_PATH = "/audio/transcriptions"

# Provider surfaced no avg_logprob: confidence is UNKNOWN, not "0.5". The gate
# (byte_audio.confidence) treats negatives as unmeasured — never flagged for
# rescore, never folded into confidence_mean.
CONFIDENCE_UNKNOWN = -1.0


@dataclass(slots=True)
class VoiceSegmentPayload:
    seq: int
    start_ms: int
    end_ms: int
    text: str
    confidence: float


@dataclass(slots=True)
class VoiceTranscribeResult:
    text: str
    language: str
    segments: list[VoiceSegmentPayload] = field(default_factory=list)
    provider_latency_ms: int = 0
    raw: dict[str, Any] = field(default_factory=dict)


async def transcribe(
    *,
    base_url: str,
    secret_key: str,
    adapter_profile: str,
    model_ref: str,
    audio_bytes: bytes,
    filename: str = "audio.wav",
    timeout_seconds: float = 120.0,
    language_hint: str | None = None,
) -> VoiceTranscribeResult:
    profile = normalize_adapter_profile(adapter_profile)
    if profile != BYTE_COMPATIBLE:
        raise ByteNativeError("BYTE_NATIVE_VOICE_UNSUPPORTED", detail=f"adapter_profile={profile}")

    root = base_url.strip().rstrip("/")
    if not root:
        raise ByteNativeError("BYTE_GATEWAY_PROFILE_URL_REQUIRED")
    url = f"{root}{_OPENAI_TRANSCRIPTIONS_PATH}"
    breaker_scope = secret_key
    if breaker_is_open(url, breaker_scope):
        raise ByteNativeError("BYTE_NATIVE_UNAVAILABLE", detail="breaker_open")

    timeout = httpx.Timeout(timeout_seconds, connect=min(10.0, timeout_seconds))
    client = await _get_client(url)
    sem, host = await _provider_semaphore(url)
    files = {"file": (filename, io.BytesIO(audio_bytes), "application/octet-stream")}
    data: dict[str, Any] = {
        "model": model_ref,
        "response_format": "verbose_json",
    }
    if language_hint:
        data["language"] = language_hint
    headers = {"Authorization": f"Bearer {secret_key}"}

    started_ms = int(__import__("time").perf_counter() * 1000)
    async with sem:
        try:
            response = await client.post(url, headers=headers, data=data, files=files, timeout=timeout)
        except UnicodeEncodeError as exc:
            raise ByteNativeError("BYTE_MODEL_KEY_INVALID") from exc
        except httpx.RequestError as exc:
            breaker_record_failure(url, breaker_scope)
            raise ByteNativeError("BYTE_NATIVE_UNAVAILABLE") from exc

    if response.status_code == 429:
        _on_provider_429(host)
    if response.status_code in {401, 403}:
        raise ByteNativeError("BYTE_MODEL_KEY_REJECTED")
    if response.status_code == 404:
        raise ByteNativeError("BYTE_NATIVE_ROUTE_UNAVAILABLE")
    if response.status_code >= 500:
        breaker_record_failure(url, breaker_scope)
        raise ByteNativeError("BYTE_NATIVE_REQUEST_FAILED", detail=response.text[:500])
    if response.status_code >= 400:
        raise ByteNativeError("BYTE_NATIVE_REQUEST_FAILED", detail=response.text[:500])

    try:
        body = response.json()
    except Exception as exc:
        raise ByteNativeError("BYTE_NATIVE_RESPONSE_INVALID") from exc
    breaker_record_success(url, breaker_scope)

    elapsed_ms = int(__import__("time").perf_counter() * 1000) - started_ms
    return _parse_openai_transcription(body, host=host, elapsed_ms=elapsed_ms)


def _parse_openai_transcription(body: dict[str, Any], *, host: str, elapsed_ms: int) -> VoiceTranscribeResult:
    text = str(body.get("text") or "")
    language = str(body.get("language") or "")
    segments_in = body.get("segments") if isinstance(body.get("segments"), list) else []
    segments: list[VoiceSegmentPayload] = []
    for idx, raw in enumerate(segments_in):
        if not isinstance(raw, dict):
            continue
        start_ms = int(float(raw.get("start") or 0.0) * 1000)
        end_ms = int(float(raw.get("end") or 0.0) * 1000)
        text_part = str(raw.get("text") or "").strip()
        # OpenAI exposes `avg_logprob` (negative = lower confidence).
        # Map to (0, 1] via sigmoid-ish so a 0.78 threshold makes sense.
        # A missing avg_logprob is the UNKNOWN sentinel, not a sub-threshold score.
        log_prob = raw.get("avg_logprob")
        confidence = (
            max(0.0, min(1.0, 1.0 - min(1.0, -float(log_prob) / 2.0)))
            if isinstance(log_prob, int | float)
            else CONFIDENCE_UNKNOWN
        )
        segments.append(
            VoiceSegmentPayload(
                seq=int(raw.get("id") or idx),
                start_ms=start_ms,
                end_ms=end_ms,
                text=text_part,
                confidence=confidence,
            )
        )
    _ = host  # already attributed by the semaphore key
    return VoiceTranscribeResult(text=text, language=language, segments=segments, provider_latency_ms=elapsed_ms, raw=body)
