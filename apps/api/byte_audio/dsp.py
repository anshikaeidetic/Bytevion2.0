"""byte_audio_dsp — shared PCM digital-signal-processing primitives.

Leaf module (numpy only). Holds the canonical mono down-mix and linear
resampler reused by the audio preflight and the video transcript router so
both pipelines stay bit-for-bit aligned on how they reshape raw samples.
"""

from __future__ import annotations

import numpy as np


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
