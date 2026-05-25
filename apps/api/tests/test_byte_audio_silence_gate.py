from __future__ import annotations

import numpy as np
from byte_audio import silence_gate


def _silence_pcm(duration_ms: int, sample_rate: int = 16_000) -> np.ndarray:
    return np.zeros(int(duration_ms * sample_rate / 1000), dtype=np.int16)


def _tone_pcm(duration_ms: int, freq_hz: int = 440, sample_rate: int = 16_000, amplitude: int = 16_000) -> np.ndarray:
    n = int(duration_ms * sample_rate / 1000)
    t = np.arange(n) / sample_rate
    return (amplitude * np.sin(2 * np.pi * freq_hz * t)).astype(np.int16)


def test_silence_only_returns_empty_spans() -> None:
    spans = silence_gate.trim(_silence_pcm(2_000))
    assert spans == []
    assert silence_gate.total_spoken_ms(spans) == 0


def test_full_tone_returns_one_span_covering_clip() -> None:
    pcm = _tone_pcm(1_000)
    spans = silence_gate.trim(pcm)
    assert len(spans) == 1
    span = spans[0]
    assert span.start_ms == 0
    assert span.end_ms >= 980
    assert silence_gate.total_spoken_ms(spans) >= 980


def test_silence_between_two_tones_splits_into_two_spans() -> None:
    sample_rate = 16_000
    pcm = np.concatenate([
        _tone_pcm(500, sample_rate=sample_rate),
        _silence_pcm(800, sample_rate=sample_rate),
        _tone_pcm(500, sample_rate=sample_rate),
    ])
    spans = silence_gate.trim(pcm, sample_rate=sample_rate)
    assert len(spans) == 2
    assert spans[0].end_ms < spans[1].start_ms


def test_slice_pcm_returns_only_in_span_samples() -> None:
    pcm = _tone_pcm(1_000)
    spans = silence_gate.trim(pcm)
    assert len(spans) == 1
    out = silence_gate.slice_pcm(pcm, spans[0])
    assert out.size > 0
    # Slicing a zero-length span yields an empty buffer
    empty = silence_gate.slice_pcm(pcm, silence_gate.SpokenSpan(500, 500))
    assert empty.size == 0
