"""byte_voice_fingerprint — acoustic fingerprint via SimHash over log-mel.

Computes a 256-bit SimHash over windowed log-mel magnitude features. No
ML model; pure numpy DFT. The hash + duration is enough to detect exact
or near-duplicate audio across an org, gating Tier-0 cache hits.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from byte_api.byte_utils import content_sha256 as content_sha256  # re-exported for byte_audio.intake

_WINDOW_MS = 25
_HOP_MS = 10
_N_MELS = 32
_BITS = 256


@dataclass(slots=True)
class AcousticFingerprint:
    bits: bytes  # 32 bytes = 256 bits
    bucket: int  # short bucket for indexed nearest-neighbor seek


def _frame(samples: np.ndarray, sample_rate: int, window_ms: int, hop_ms: int) -> np.ndarray:
    if len(samples) == 0:
        return np.zeros((0, 0), dtype=np.float32)
    window = int(sample_rate * window_ms / 1000)
    hop = max(1, int(sample_rate * hop_ms / 1000))
    if len(samples) < window:
        padded = np.pad(samples, (0, window - len(samples)))
        return padded.reshape(1, window).astype(np.float32) / 32768.0
    n_frames = 1 + (len(samples) - window) // hop
    indices = np.arange(window)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = samples[indices].astype(np.float32) / 32768.0
    return frames


def _mel_filters(n_filters: int, n_fft: int, sample_rate: int) -> np.ndarray:
    def hz_to_mel(hz: float) -> float:
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel: float) -> float:
        return 700.0 * (10 ** (mel / 2595.0) - 1.0)

    low_mel = hz_to_mel(0.0)
    high_mel = hz_to_mel(sample_rate / 2)
    mel_points = np.linspace(low_mel, high_mel, n_filters + 2)
    hz_points = np.array([mel_to_hz(m) for m in mel_points])
    bins = np.clip(np.floor((n_fft + 1) * hz_points / sample_rate).astype(int), 0, n_fft // 2)
    filters = np.zeros((n_filters, n_fft // 2 + 1), dtype=np.float32)
    for i in range(1, n_filters + 1):
        left, center, right = bins[i - 1], bins[i], bins[i + 1]
        if center == left:
            center += 1
        if right == center:
            right += 1
        for j in range(left, center):
            filters[i - 1, j] = (j - left) / max(1, center - left)
        for j in range(center, right):
            filters[i - 1, j] = (right - j) / max(1, right - center)
    return filters


def _log_mel(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    if len(samples) == 0:
        return np.zeros((0, _N_MELS), dtype=np.float32)
    frames = _frame(samples, sample_rate, _WINDOW_MS, _HOP_MS)
    if frames.size == 0:
        return np.zeros((0, _N_MELS), dtype=np.float32)
    n_fft = 1 << (int(np.ceil(np.log2(frames.shape[1]))))
    window = np.hanning(frames.shape[1]).astype(np.float32)
    windowed = frames * window
    spectrum = np.fft.rfft(windowed, n=n_fft, axis=1)
    power = np.abs(spectrum).astype(np.float32) ** 2
    filters = _mel_filters(_N_MELS, n_fft, sample_rate)
    mel = power @ filters.T
    return np.log(mel + 1e-9)


def _simhash(features: np.ndarray, n_bits: int) -> bytes:
    if features.size == 0:
        return b"\x00" * (n_bits // 8)
    flat = features.astype(np.float32).reshape(-1, features.shape[-1])
    rng = np.random.default_rng(0)
    projection = rng.standard_normal((flat.shape[1], n_bits)).astype(np.float32)
    projected = flat @ projection
    aggregated = projected.sum(axis=0)
    bits = (aggregated > 0).astype(np.uint8)
    packed = np.packbits(bits)
    return packed.tobytes()


def fingerprint(samples: np.ndarray, sample_rate: int = 16_000) -> AcousticFingerprint:
    features = _log_mel(samples, sample_rate)
    bits = _simhash(features, _BITS)
    # Bucket on the first 32 bits so an index can prefetch likely matches
    # before computing full Hamming distance.
    bucket = int.from_bytes(bits[:4], byteorder="big", signed=False) & 0x7FFFFFFF
    return AcousticFingerprint(bits=bits, bucket=bucket)


def hamming_distance(left: bytes, right: bytes) -> int:
    if len(left) != len(right):
        raise ValueError("BYTE_VOICE_FINGERPRINT_SHAPE_MISMATCH")
    a = np.frombuffer(left, dtype=np.uint8)
    b = np.frombuffer(right, dtype=np.uint8)
    return int(np.unpackbits(a ^ b).sum())


def is_near_duplicate(a: AcousticFingerprint, b: AcousticFingerprint, *, max_distance: int = 24) -> bool:
    return hamming_distance(a.bits, b.bits) <= max_distance
