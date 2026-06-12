"""Verify that silence trimming is actually applied to the bytes sent to the provider.

We monkeypatch `voice_native_bridge.transcribe` and assert that the audio_bytes
argument is shorter than the original when the recording contains meaningful
silence spans.
"""

from __future__ import annotations

import asyncio
import io
import wave
from dataclasses import dataclass
from unittest.mock import AsyncMock

import numpy as np
from byte_audio import intake as audio_intake
from byte_audio import silence_gate as voice_silence_gate
from byte_audio.intake import _spans_to_wav

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_int16_pcm(*, speech_samples: int, silence_samples: int, sample_rate: int = 16_000) -> np.ndarray:
    """Create a PCM array: speech (non-zero) followed by silence (zero)."""
    speech = (np.random.default_rng(seed=7).integers(1000, 8000, size=speech_samples, dtype=np.int16))
    silence = np.zeros(silence_samples, dtype=np.int16)
    return np.concatenate([speech, silence])


def _pcm_to_wav(pcm: np.ndarray, sample_rate: int = 16_000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


# ---------------------------------------------------------------------------
# _spans_to_wav unit test
# ---------------------------------------------------------------------------

def test_spans_to_wav_produces_shorter_wav_than_full() -> None:
    sample_rate = 16_000
    speech_s = 3
    silence_s = 4
    speech_samples = speech_s * sample_rate
    silence_samples = silence_s * sample_rate
    pcm = _make_int16_pcm(speech_samples=speech_samples, silence_samples=silence_samples)
    spans = [voice_silence_gate.SpokenSpan(0, speech_s * 1000)]

    trimmed_wav = _spans_to_wav(pcm, spans, sample_rate)
    full_wav = _pcm_to_wav(pcm, sample_rate)

    # Trimmed should be meaningfully shorter
    assert len(trimmed_wav) < len(full_wav)
    # Trimmed WAV should be a valid WAV file
    with wave.open(io.BytesIO(trimmed_wav)) as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == sample_rate
        # Frame count ≈ speech_s * sample_rate (within rounding)
        assert abs(wf.getnframes() - speech_samples) < sample_rate * 0.05  # <5% rounding


def test_spans_to_wav_all_speech_returns_full_audio() -> None:
    sample_rate = 16_000
    pcm = _make_int16_pcm(speech_samples=2 * sample_rate, silence_samples=0)
    spans = [voice_silence_gate.SpokenSpan(0, 2000)]
    trimmed = _spans_to_wav(pcm, spans, sample_rate)
    full = _pcm_to_wav(pcm, sample_rate)
    # Should be essentially the same length
    assert abs(len(trimmed) - len(full)) < 100


def test_spans_to_wav_empty_spans_returns_minimal_wav() -> None:
    sample_rate = 16_000
    pcm = np.zeros(sample_rate, dtype=np.int16)
    wav = _spans_to_wav(pcm, [], sample_rate)
    with wave.open(io.BytesIO(wav)) as wf:
        assert wf.getnframes() == 0


# ---------------------------------------------------------------------------
# Integration: intake.ingest passes trimmed bytes to native_bridge
# ---------------------------------------------------------------------------

@dataclass
class _FakeAttachment:
    id: str = "att-silence-test"
    org_id: int = 1
    filename: str = "test.wav"
    voice_transcript_id: str = ""
    voice_tier_last: int = -1
    voice_duration_ms: int = 0
    voice_fingerprint: str = ""


class _FakeSession:
    def __init__(self) -> None:
        self.added: list = []

    def add(self, row) -> None:
        self.added.append(row)

    async def flush(self) -> None:
        pass

    async def execute(self, _q) -> _FakeResult:
        return _FakeResult()

    async def commit(self) -> None:
        pass


class _FakeResult:
    def scalar_one_or_none(self):
        return None

    def scalars(self):
        return self

    def all(self):
        return []


def test_intake_passes_trimmed_bytes_to_provider(monkeypatch) -> None:
    """When audio has ~50% silence, intake should pass shorter bytes to transcribe()."""
    sample_rate = 16_000
    speech_s = 3
    silence_s = 3
    pcm = _make_int16_pcm(speech_samples=speech_s * sample_rate, silence_samples=silence_s * sample_rate)
    original_wav = _pcm_to_wav(pcm, sample_rate)

    received_bytes: list[bytes] = []

    @dataclass
    class _FakeTranscriptResult:
        text: str = "hello world"
        language: str = "en"
        provider_latency_ms: int = 100
        segments: list = ()

    @dataclass
    class _FakeRouteSelection:
        tier: int = 1
        provider_alias: str = "byte_test"
        model_ref: str = "byte-test-model"
        base_url: str = "http://fake"
        secret_key: str = "sk-fake"
        adapter_profile: str = "BYTE_COMPATIBLE"
        cost_rank: float = 0.006
        price_per_minute_usd: float | None = None
        detail: str = ""

    @dataclass
    class _FakeFingerprint:
        bits: bytes = b"\x00" * 32
        bucket: int = 0

    async def fake_transcribe(**kwargs) -> _FakeTranscriptResult:
        received_bytes.append(kwargs["audio_bytes"])
        return _FakeTranscriptResult()

    async def fake_choose_tier(session, *, org_id, duration_ms):
        return _FakeRouteSelection()

    def fake_fingerprint(pcm, sample_rate):
        return _FakeFingerprint()

    def fake_content_sha(data: bytes) -> str:
        return "aabbccdd" * 8

    monkeypatch.setattr("byte_audio.intake.voice_native_bridge.transcribe", fake_transcribe)
    monkeypatch.setattr("byte_audio.intake.choose_tier", fake_choose_tier)
    monkeypatch.setattr("byte_audio.intake.voice_fingerprint.fingerprint", fake_fingerprint)
    monkeypatch.setattr("byte_audio.intake.voice_fingerprint.content_sha256", fake_content_sha)
    monkeypatch.setattr("byte_audio.intake.voice_dominance.record_voice_route", AsyncMock())

    session = _FakeSession()
    attachment = _FakeAttachment()

    async def run() -> audio_intake.VoiceIngestResult:
        return await audio_intake.ingest(session, attachment=attachment, audio_bytes=original_wav)

    result = asyncio.run(run())
    assert result.ok is True
    assert len(received_bytes) == 1
    # The provider should have received FEWER bytes than the original
    # (silence trimmed out ≈ 50% of the audio)
    assert len(received_bytes[0]) < len(original_wav)
