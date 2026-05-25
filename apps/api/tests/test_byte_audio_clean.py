from __future__ import annotations

from byte_audio.clean import SegmentLike, clean


def _seg(seq: int, text: str, *, start_ms: int = 0, end_ms: int = 1000, confidence: float = 0.9) -> SegmentLike:
    return SegmentLike(seq=seq, start_ms=start_ms, end_ms=end_ms, text=text, confidence=confidence)


def test_clean_keeps_real_segments() -> None:
    segments = [_seg(0, "the speaker explained the architecture"), _seg(1, "they shared the diagram")]
    result = clean(segments)
    assert len(result.kept) == 2
    assert result.dropped == []
    assert result.hallucination_score == 0.0


def test_clean_drops_word_repetition_loops() -> None:
    segments = [_seg(0, "hello hello hello hello"), _seg(1, "real content here")]
    result = clean(segments)
    assert len(result.kept) == 1
    assert result.kept[0].seq == 1
    assert len(result.dropped) == 1


def test_clean_drops_known_fixed_loops() -> None:
    segments = [_seg(0, "thanks for watching"), _seg(1, "subscribe to my channel"), _seg(2, "useful content")]
    result = clean(segments)
    kept_seqs = {seg.seq for seg in result.kept}
    assert kept_seqs == {2}
    assert result.hallucination_score == 2 / 3


def test_clean_drops_segments_inside_silence_spans() -> None:
    segments = [_seg(0, "midspeech utterance", start_ms=500, end_ms=1000), _seg(1, "after silence", start_ms=4000, end_ms=4500)]
    result = clean(segments, silence_spans_ms=[(300, 1100)])
    kept_seqs = {seg.seq for seg in result.kept}
    assert kept_seqs == {1}


def test_clean_drops_empty_text_segments() -> None:
    segments = [_seg(0, ""), _seg(1, "actual content")]
    result = clean(segments)
    assert len(result.kept) == 1
    assert result.kept[0].seq == 1
