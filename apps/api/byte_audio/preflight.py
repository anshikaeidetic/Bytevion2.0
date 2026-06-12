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


def _frame_channels(frame) -> int:
    layout = getattr(frame, "layout", None)
    count = getattr(layout, "nb_channels", None) if layout is not None else None
    if isinstance(count, int) and count > 0:
        return count
    raw = getattr(layout, "channels", None) if layout is not None else None
    if isinstance(raw, int) and raw > 0:
        return raw
    try:
        return max(1, len(raw))
    except TypeError:
        return 1


def _scale_to_int16(samples: np.ndarray) -> np.ndarray:
    """Rescale a decoded PCM buffer to int16 — astype on wide formats wraps around."""
    if samples.dtype == np.int16:
        return samples
    if np.issubdtype(samples.dtype, np.floating):
        return np.clip(samples.astype(np.float32) * 32767.0, -32768.0, 32767.0).astype(np.int16)
    if samples.dtype == np.int32:
        return (samples >> 16).astype(np.int16)  # covers s32 and s24-in-32
    if samples.dtype == np.uint8:
        return ((samples.astype(np.int16) - 128) << 8).astype(np.int16)  # u8 is offset-binary
    return samples.astype(np.int16)


def frame_to_planar_int16(frame) -> np.ndarray:
    """Decode one PyAV audio frame to int16 with channels on axis 0.

    Packed/interleaved frames decode as (1, samples*channels); a stereo WAV fed
    to the channel-mean unreshaped would double its duration instead of
    downmixing, so reshape via the frame's channel count first.
    """
    samples = frame.to_ndarray()
    channels = _frame_channels(frame)
    is_planar = bool(getattr(getattr(frame, "format", None), "is_planar", False))
    if samples.ndim == 2 and samples.shape[0] == 1 and channels > 1 and not is_planar:
        samples = samples.reshape(-1, channels).T
    return _scale_to_int16(samples)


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
            chunks.append(frame_to_planar_int16(frame))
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
