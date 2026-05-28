"""byte_voice_preflight — server-side audio normalization.

Pure PyAV + numpy. Decodes the upload, mixes to mono, resamples to a
canonical 16 kHz, normalizes loudness, and returns the PCM int16 buffer
plus duration_ms. No ML model is loaded; everything runs in the executor.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import av
import numpy as np

TARGET_SAMPLE_RATE = 16_000
TARGET_PEAK_DBFS = -3.0


@dataclass(slots=True)
class VoicePreflight:
    pcm: np.ndarray  # int16 mono @ 16 kHz
    sample_rate: int
    duration_ms: int
    channels_seen: int
    original_sample_rate: int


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


def _normalize_peak(samples: np.ndarray, target_dbfs: float) -> np.ndarray:
    if samples.size == 0:
        return samples
    floats = samples.astype(np.float32)
    peak = float(np.max(np.abs(floats)))
    if peak <= 0:
        return samples
    target_amp = (10.0 ** (target_dbfs / 20.0)) * 32767.0
    if peak >= target_amp:
        return samples
    gain = target_amp / peak
    boosted = np.clip(floats * gain, -32768.0, 32767.0)
    return boosted.astype(np.int16)


def preflight(data: bytes) -> VoicePreflight:
    """Decode an arbitrary container, return mono int16 @ 16 kHz."""

    buffer = io.BytesIO(data)
    container = av.open(buffer, "r")
    try:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise ValueError("BYTE_VOICE_NO_AUDIO_STREAM")
        channels = int(stream.channels or 1)
        original_rate = int(stream.rate or TARGET_SAMPLE_RATE)
        chunks: list[np.ndarray] = []
        for frame in container.decode(stream):
            frame_array = frame.to_ndarray()
            if frame_array.dtype != np.int16:
                # Reinterpret to int16 via float scaling — PyAV may decode to
                # float32 depending on codec; we use 16-bit downstream.
                floats = frame_array.astype(np.float32)
                if np.issubdtype(frame_array.dtype, np.floating):
                    floats = np.clip(floats * 32767.0, -32768.0, 32767.0)
                frame_array = floats.astype(np.int16)
            chunks.append(frame_array)
        if not chunks:
            raise ValueError("BYTE_VOICE_DECODE_EMPTY")
        joined = np.concatenate([c if c.ndim == 1 else _to_mono(c) for c in chunks], axis=-1)
    finally:
        container.close()

    mono = _to_mono(joined)
    resampled = _resample(mono, original_rate, TARGET_SAMPLE_RATE)
    normalized = _normalize_peak(resampled, TARGET_PEAK_DBFS)
    duration_ms = int(round((len(normalized) / TARGET_SAMPLE_RATE) * 1000)) if len(normalized) else 0
    return VoicePreflight(
        pcm=normalized,
        sample_rate=TARGET_SAMPLE_RATE,
        duration_ms=duration_ms,
        channels_seen=channels,
        original_sample_rate=original_rate,
    )
