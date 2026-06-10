"""Unit tests for byte_audio.rescorer — pure prompt assembly + correction application.

The provider call and persistence live in media_routes._voice_escalate_impl
(covered by test_voice_routes); this file locks the windowing and the lenient
strict-JSON corrections contract.
"""

from __future__ import annotations

from byte_audio.clean import SegmentLike
from byte_audio.rescorer import apply_corrections, build_rescore_prompt


def _segments() -> list[SegmentLike]:
    return [
        SegmentLike(seq=0, start_ms=0, end_ms=1_000, text="intro segment", confidence=0.95),
        SegmentLike(seq=1, start_ms=1_000, end_ms=2_000, text="weak segment", confidence=0.50),
        SegmentLike(seq=2, start_ms=2_000, end_ms=3_000, text="middle segment", confidence=0.92),
        SegmentLike(seq=3, start_ms=3_000, end_ms=4_000, text="far segment", confidence=0.97),
    ]


def test_prompt_includes_flagged_window_with_neighbors_only() -> None:
    prompt = build_rescore_prompt(_segments(), [1], context_radius=1)
    # Flagged segment + both immediate neighbors are present...
    assert "weak segment" in prompt
    assert "intro segment" in prompt
    assert "middle segment" in prompt
    # ...but segments outside the window are omitted (the cost contract).
    assert "far segment" not in prompt
    # Only the flagged line carries the review marker.
    flagged_lines = [line for line in prompt.splitlines() if "NEEDS_REVIEW" in line and line.startswith("seq")]
    assert len(flagged_lines) == 1
    assert flagged_lines[0].startswith("seq 1 [1000-2000ms]")


def test_prompt_declares_strict_json_contract() -> None:
    prompt = build_rescore_prompt(_segments(), [1])
    assert '"corrections"' in prompt
    assert "STRICT JSON" in prompt


def test_prompt_merges_overlapping_windows_without_duplicates() -> None:
    prompt = build_rescore_prompt(_segments(), [1, 2], context_radius=1)
    # seq 1 and 2 flagged -> window covers 0..3 with each line exactly once.
    seq_lines = [line for line in prompt.splitlines() if line.startswith("seq ")]
    assert len(seq_lines) == 4
    assert sum(1 for line in seq_lines if "NEEDS_REVIEW" in line) == 2


def test_prompt_radius_zero_lists_flagged_only() -> None:
    prompt = build_rescore_prompt(_segments(), [1], context_radius=0)
    seq_lines = [line for line in prompt.splitlines() if line.startswith("seq ")]
    assert len(seq_lines) == 1
    assert "weak segment" in seq_lines[0]


def test_apply_corrections_only_touches_flagged_seqs() -> None:
    raw = (
        '{"corrections": [{"seq": 1, "text": "weak segment fixed"},'
        ' {"seq": 0, "text": "hijacked"}, {"seq": 99, "text": "ghost"}]}'
    )
    outcome = apply_corrections(_segments(), [1], raw)
    assert outcome.parsed is True
    assert outcome.changed_seqs == (1,)
    assert outcome.reason == "rescored"
    assert [seg.text for seg in outcome.segments] == ["intro segment", "weak segment fixed", "middle segment", "far segment"]


def test_apply_corrections_extracts_first_json_object_from_prose() -> None:
    raw = 'Sure, here are the fixes:\n```json\n{"corrections": [{"seq": 1, "text": "weak segment fixed"}]}\n```\nDone.'
    outcome = apply_corrections(_segments(), [1], raw)
    assert outcome.parsed is True
    assert outcome.changed_seqs == (1,)


def test_apply_corrections_skips_unparseable_prefix_object() -> None:
    raw = '{oops not json} then {"corrections": [{"seq": 1, "text": "weak segment fixed"}]}'
    outcome = apply_corrections(_segments(), [1], raw)
    assert outcome.parsed is True
    assert outcome.changed_seqs == (1,)


def test_apply_corrections_malformed_response_is_noop() -> None:
    original_texts = [seg.text for seg in _segments()]
    for raw in ("not json at all", "{{{", "", '["corrections"]', '{"answer": 42}'):
        outcome = apply_corrections(_segments(), [1], raw)
        assert outcome.parsed is False
        assert outcome.changed_seqs == ()
        assert [seg.text for seg in outcome.segments] == original_texts


def test_apply_corrections_identical_or_empty_text_counts_as_verified() -> None:
    raw = '{"corrections": [{"seq": 1, "text": "weak segment"}, {"seq": 1, "text": "   "}]}'
    outcome = apply_corrections(_segments(), [1], raw)
    assert outcome.parsed is True
    assert outcome.changed_seqs == ()
    assert outcome.reason == "verified_no_changes"
    assert outcome.segments[1].text == "weak segment"


def test_apply_corrections_tolerates_junk_entries_and_string_seq() -> None:
    raw = '{"corrections": ["junk", {"seq": "1", "text": "weak segment fixed"}, {"seq": null, "text": "x"}]}'
    outcome = apply_corrections(_segments(), [1], raw)
    assert outcome.changed_seqs == (1,)
    assert outcome.segments[1].text == "weak segment fixed"


def test_apply_corrections_never_mutates_input_segments() -> None:
    segments = _segments()
    apply_corrections(segments, [1], '{"corrections": [{"seq": 1, "text": "changed"}]}')
    assert segments[1].text == "weak segment"
