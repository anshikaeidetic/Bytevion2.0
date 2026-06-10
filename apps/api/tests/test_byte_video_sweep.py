"""Sweep over the lean byte_video modules: token compactor (wired into video
question prompts via media_routes) and the chapters dataclass export."""

from __future__ import annotations

from byte_video import (
    chapters as video_chapters,
)
from byte_video import (
    token_compactor as video_token_compactor,
)


def test_token_compactor_respects_target_budget() -> None:
    scenes = [
        video_token_compactor.SceneSummary(scene_ordinal=i, start_ms=i * 10_000, end_ms=(i + 1) * 10_000, motion_band="low", summary="x" * 80)
        for i in range(20)
    ]
    compacted = video_token_compactor.compact(chapter_titles=["intro", "body"], scenes=scenes, target_tokens=200)
    assert compacted.total_tokens_estimate <= 220  # tolerance for chapter titles
    assert len(compacted.scenes) <= len(scenes)
    assert compacted.chapters == ["intro", "body"]


def test_token_compactor_tokens_estimate_matches_canonical() -> None:
    from byte_api.byte_utils import approx_tokens

    assert video_token_compactor._tokens_estimate("") == 0
    # Canonical rounding is max(1, (len+3)//4) — "xxxxx" (5 chars) is 2 tokens, not 1.
    assert video_token_compactor._tokens_estimate("xxxxx") == 2
    for sample in ("", "a", "xxxxx", "x" * 80):
        assert video_token_compactor._tokens_estimate(sample) == approx_tokens(sample)


def test_token_compactor_render_lists_chapters_then_scene_lines() -> None:
    scenes = [
        video_token_compactor.SceneSummary(
            scene_ordinal=0,
            start_ms=0,
            end_ms=10_000,
            motion_band="low",
            summary="speaker introduces byte",
            frames=[video_token_compactor.FrameCaption(scene_ordinal=0, timestamp_ms=2_000, caption="title card", ocr_text="byte gateway")],
        ),
        video_token_compactor.SceneSummary(scene_ordinal=1, start_ms=10_000, end_ms=20_000, motion_band="low", summary=""),
    ]
    compacted = video_token_compactor.compact(chapter_titles=["intro", ""], scenes=scenes, target_tokens=512)
    rendered = video_token_compactor.render(compacted)
    lines = rendered.splitlines()
    # Chapters first (blank titles dropped), then scene spans in start_ms order.
    assert lines[0] == "intro"
    assert lines[1] == "[0-10000ms] speaker introduces byte"
    assert "  2000ms: title card" in lines
    assert "  2000ms ocr: byte gateway" in lines
    # A summary-less scene renders its bare span line.
    assert lines[-1] == "[10000-20000ms]"


def test_token_compactor_render_empty_is_empty_string() -> None:
    compacted = video_token_compactor.compact(chapter_titles=[], scenes=[], target_tokens=128)
    assert video_token_compactor.render(compacted) == ""


def test_chapter_dataclass_exports_scene_input() -> None:
    assert video_chapters.SceneInput is video_chapters._SceneInput  # public re-export
