from __future__ import annotations

import numpy as np
from byte_audio import fingerprint as voice_fingerprint


def _tone(duration_ms: int, freq_hz: int, sample_rate: int = 16_000) -> np.ndarray:
    n = int(duration_ms * sample_rate / 1000)
    t = np.arange(n) / sample_rate
    return (12_000 * np.sin(2 * np.pi * freq_hz * t)).astype(np.int16)


def test_fingerprint_is_stable_for_same_input() -> None:
    pcm = _tone(500, 440)
    fp_a = voice_fingerprint.fingerprint(pcm)
    fp_b = voice_fingerprint.fingerprint(pcm)
    assert fp_a.bits == fp_b.bits
    assert fp_a.bucket == fp_b.bucket
    assert voice_fingerprint.hamming_distance(fp_a.bits, fp_b.bits) == 0


def test_different_tones_produce_distinct_fingerprints() -> None:
    fp_a = voice_fingerprint.fingerprint(_tone(500, 220))
    fp_b = voice_fingerprint.fingerprint(_tone(500, 4_400))
    distance = voice_fingerprint.hamming_distance(fp_a.bits, fp_b.bits)
    assert distance > 0


def test_empty_input_yields_zero_fingerprint() -> None:
    fp = voice_fingerprint.fingerprint(np.zeros(0, dtype=np.int16))
    assert fp.bits == b"\x00" * 32
    assert fp.bucket == 0


def test_content_sha256_is_deterministic() -> None:
    payload = b"byte-test-bytes"
    assert voice_fingerprint.content_sha256(payload) == voice_fingerprint.content_sha256(payload)


def test_is_near_duplicate_respects_max_distance() -> None:
    a = voice_fingerprint.fingerprint(_tone(500, 440))
    a_clone = voice_fingerprint.fingerprint(_tone(500, 440))
    assert voice_fingerprint.is_near_duplicate(a, a_clone, max_distance=4)


def test_hamming_distance_rejects_mismatched_lengths() -> None:
    import pytest

    with pytest.raises(ValueError):
        voice_fingerprint.hamming_distance(b"\x00", b"\x00\x00")
