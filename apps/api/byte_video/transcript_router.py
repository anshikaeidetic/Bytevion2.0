"""byte_video_transcript_router — demux audio from a video container.

Pure PyAV. Reads the audio track of a video upload and returns the raw
PCM bytes that `byte_audio.intake` consumes. Keeps the video pipeline
free from ASR concerns — transcription stays the audio pipeline's job.
"""

from __future__ import annotations

import io
import wave
from dataclasses import dataclass

import av
import numpy as np

_TARGET_SAMPLE_RATE = 16_000


@dataclass(slots=True)
class DemuxedAudio:
    wav_bytes: bytes
    sample_rate: int
    duration_ms: int


def _to_mono(samples: np.ndarray) -> np.ndarray:
    if samples.ndim == 1:
        return samples
    return samples.mean(axis=0).astype(samples.dtype, copy=False)


def _resample(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate or len(samples) == 0:
        return samples
    duration_seconds = len(samples) / src_rate
    target_len = max(1, int(round(duration_seconds * dst_rate)))
    src_index = np.linspace(0.0, len(samples) - 1, num=target_len)
    floor_idx = np.floor(src_index).astype(np.int64)
    ceil_idx = np.clip(floor_idx + 1, 0, len(samples) - 1)
    frac = (src_index - floor_idx).astype(np.float32)
    return ((1.0 - frac) * samples[floor_idx] + frac * samples[ceil_idx]).astype(samples.dtype, copy=False)


def demux_audio(data: bytes) -> DemuxedAudio | None:
    """Extract the audio track from a video container as a 16 kHz mono WAV.

    Returns None if the container has no audio stream or decode fails —
    callers route those uploads through the visual-only path.
    """

    buffer = io.BytesIO(data)
    try:
        container = av.open(buffer, "r")
    except Exception:
        return None
    try:
        audio_stream = next((s for s in container.streams if s.type == "audio"), None)
        if audio_stream is None:
            return None
        original_rate = int(audio_stream.rate or _TARGET_SAMPLE_RATE)
        chunks: list[np.ndarray] = []
        for frame in container.decode(audio_stream):
            try:
                arr = frame.to_ndarray()
            except Exception:
                continue
            if np.issubdtype(arr.dtype, np.floating):
                arr = np.clip(arr.astype(np.float32) * 32767.0, -32768.0, 32767.0).astype(np.int16)
            elif arr.dtype != np.int16:
                arr = arr.astype(np.int16, copy=False)
            chunks.append(arr if arr.ndim == 1 else arr)
        if not chunks:
            return None
        merged = np.concatenate(chunks, axis=-1)
    finally:
        container.close()

    mono = _to_mono(merged)
    resampled = _resample(mono, original_rate, _TARGET_SAMPLE_RATE)
    duration_ms = int(round((len(resampled) / _TARGET_SAMPLE_RATE) * 1000)) if len(resampled) else 0

    wav_buffer = io.BytesIO()
    with wave.open(wav_buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(_TARGET_SAMPLE_RATE)
        wav.writeframes(resampled.tobytes())
    return DemuxedAudio(wav_bytes=wav_buffer.getvalue(), sample_rate=_TARGET_SAMPLE_RATE, duration_ms=duration_ms)
