"""byte_silence_gate — amplitude-RMS voice activity detection.

Pure numpy. No neural VAD model. The output is a list of (start_ms, end_ms)
spans where audio amplitude exceeds the silence threshold for at least
`BYTE_VOICE_SILENCE_MIN_GAP_MS` consecutive frames. The intake passes only
these spans to the chosen provider, which bounds transcription cost to
spoken duration.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from byte_api.config import get_settings

_FRAME_MS = 20  # 20ms RMS frames — same granularity as common neural VAD


@dataclass(slots=True)
class SpokenSpan:
    start_ms: int
    end_ms: int

    @property
    def duration_ms(self) -> int:
        return max(0, self.end_ms - self.start_ms)


def _rms_dbfs(frame: np.ndarray) -> float:
    if frame.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean((frame.astype(np.float32) / 32768.0) ** 2)))
    if rms <= 0:
        return -120.0
    return 20.0 * float(np.log10(rms))


def _frames(samples: np.ndarray, sample_rate: int) -> tuple[int, int]:
    samples_per_frame = max(1, int(sample_rate * _FRAME_MS / 1000))
    n_frames = len(samples) // samples_per_frame
    return samples_per_frame, n_frames


def trim(samples: np.ndarray, sample_rate: int = 16_000) -> list[SpokenSpan]:
    """Return spoken spans in millisecond coordinates.

    Configurable via `BYTE_VOICE_SILENCE_DBFS` (silence threshold) and
    `BYTE_VOICE_SILENCE_MIN_GAP_MS` (minimum gap to consider a span a real
    pause — short gaps within a sentence are bridged).
    """

    settings = get_settings()
    silence_dbfs = settings.voice_silence_dbfs
    min_gap_ms = settings.voice_silence_min_gap_ms

    samples_per_frame, n_frames = _frames(samples, sample_rate)
    if n_frames == 0:
        return []

    speech_mask: list[bool] = []
    for idx in range(n_frames):
        start = idx * samples_per_frame
        frame = samples[start : start + samples_per_frame]
        speech_mask.append(_rms_dbfs(frame) > silence_dbfs)

    spans: list[SpokenSpan] = []
    current_start: int | None = None
    silence_run = 0
    min_gap_frames = max(1, min_gap_ms // _FRAME_MS)

    for idx, is_speech in enumerate(speech_mask):
        if is_speech:
            if current_start is None:
                current_start = idx
            silence_run = 0
        else:
            if current_start is not None:
                silence_run += 1
                if silence_run >= min_gap_frames:
                    # idx - silence_run is the LAST speech frame; the span end is exclusive,
                    # so +1 keeps that frame's full 20ms inside the span.
                    end_frame = idx - silence_run + 1
                    spans.append(SpokenSpan(current_start * _FRAME_MS, end_frame * _FRAME_MS))
                    current_start = None
                    silence_run = 0

    if current_start is not None:
        spans.append(SpokenSpan(current_start * _FRAME_MS, n_frames * _FRAME_MS))

    return spans


def total_spoken_ms(spans: list[SpokenSpan]) -> int:
    return sum(span.duration_ms for span in spans)


def slice_pcm(samples: np.ndarray, span: SpokenSpan, sample_rate: int = 16_000) -> np.ndarray:
    start_idx = max(0, int(span.start_ms * sample_rate / 1000))
    end_idx = min(len(samples), int(span.end_ms * sample_rate / 1000))
    if end_idx <= start_idx:
        return samples[:0]
    return samples[start_idx:end_idx]
