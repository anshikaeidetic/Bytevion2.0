from __future__ import annotations

import pytest
from byte_api.config import get_settings
from byte_audio.clean import SegmentLike
from byte_audio.confidence import evaluate


def _seg(seq: int, confidence: float) -> SegmentLike:
    return SegmentLike(seq=seq, start_ms=seq * 1000, end_ms=(seq + 1) * 1000, text=f"seg {seq}", confidence=confidence)


def test_evaluate_empty_segments_returns_neutral_verdict() -> None:
    verdict = evaluate([])
    assert verdict.flagged_segment_seqs == []
    assert verdict.confidence_mean == 0.0
    assert verdict.flagged_fraction == 0.0


def test_evaluate_flags_below_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BYTE_VOICE_CONF_TAU_1", "0.80")
    get_settings.cache_clear()
    verdict = evaluate([_seg(0, 0.95), _seg(1, 0.60), _seg(2, 0.75)])
    assert set(verdict.flagged_segment_seqs) == {1, 2}
    assert 0.0 < verdict.confidence_mean < 1.0
    assert verdict.confidence_min == 0.60
    assert verdict.flagged_fraction == 2 / 3


def test_evaluate_honors_explicit_threshold_override() -> None:
    verdict = evaluate([_seg(0, 0.50), _seg(1, 0.90)], threshold=0.60)
    assert verdict.flagged_segment_seqs == [0]


def test_evaluate_unknown_sentinel_never_flags_and_never_averages() -> None:
    from byte_audio.native_bridge import CONFIDENCE_UNKNOWN

    verdict = evaluate([_seg(0, CONFIDENCE_UNKNOWN), _seg(1, 0.90)], threshold=0.80)
    # Unmeasured confidence is not low confidence: no rescore flag, no mean drag.
    assert verdict.flagged_segment_seqs == []
    assert verdict.confidence_mean == pytest.approx(0.90)
    assert verdict.confidence_min == pytest.approx(0.90)
    # All-unknown: nothing measured, the verdict stays neutral instead of flagging everything.
    all_unknown = evaluate([_seg(0, CONFIDENCE_UNKNOWN), _seg(1, CONFIDENCE_UNKNOWN)], threshold=0.80)
    assert all_unknown.flagged_segment_seqs == []
    assert all_unknown.confidence_mean == 0.0
