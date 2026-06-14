"""byte_video_token_compactor — hierarchical caption stream for video Q&A.

Given the indexed chapters, scenes, and per-frame text (caption + OCR), build
a compact deterministic text representation the chat model can consume.
`compact` packs scenes into the `BYTE_VIDEO_TOKEN_COMPACTOR_TARGET` budget;
`render` turns the result into the `Video index:` block that
`byte_api.media_routes._video_question_impl` appends to transcript prompts
when the org keeps `video_token_compactor` enabled.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from byte_api.byte_utils import approx_tokens


@dataclass(slots=True)
class FrameCaption:
    scene_ordinal: int
    timestamp_ms: int
    caption: str = ""
    ocr_text: str = ""


@dataclass(slots=True)
class SceneSummary:
    scene_ordinal: int
    start_ms: int
    end_ms: int
    motion_band: str
    summary: str = ""
    frames: list[FrameCaption] = field(default_factory=list)


@dataclass(slots=True)
class CompactedVideo:
    chapters: list[str]
    scenes: list[SceneSummary]
    total_tokens_estimate: int


def _tokens_estimate(text: str) -> int:
    # Canonical estimator (byte_utils.approx_tokens: max(1, (len+3)//4); empty -> 0).
    return approx_tokens(text or "")


def compact(*, chapter_titles: list[str], scenes: list[SceneSummary], target_tokens: int = 4096) -> CompactedVideo:
    """Assemble a hierarchical text rendering of the video.

    Honors a soft target token cap — additional scenes past the budget are
    dropped after sorting by scene duration descending (longest scenes carry
    the most signal). The compactor keeps every chapter title because chapters
    are the global navigation index.
    """

    sorted_scenes = sorted(scenes, key=lambda s: -(s.end_ms - s.start_ms))
    budget = max(0, target_tokens - sum(_tokens_estimate(title) for title in chapter_titles))
    kept: list[SceneSummary] = []
    used = 0
    for scene in sorted_scenes:
        scene_tokens = _tokens_estimate(scene.summary) + sum(_tokens_estimate(f.caption) + _tokens_estimate(f.ocr_text) for f in scene.frames)
        # Greedy fill: skip an over-budget scene but keep trying smaller ones,
        # so a single long scene can't strand shorter scenes that still fit.
        if used + scene_tokens > budget and kept:
            continue
        kept.append(scene)
        used += scene_tokens

    kept.sort(key=lambda s: s.start_ms)
    return CompactedVideo(
        chapters=list(chapter_titles),
        scenes=kept,
        total_tokens_estimate=used + sum(_tokens_estimate(title) for title in chapter_titles),
    )


def render(compacted: CompactedVideo) -> str:
    """Deterministic text rendering: chapter titles first, then one
    ``[start-end ms]`` line per scene (with its summary when present) followed by
    indented frame caption / OCR lines."""
    lines: list[str] = [title.strip() for title in compacted.chapters if (title or "").strip()]
    for scene in compacted.scenes:
        span = f"[{scene.start_ms}-{scene.end_ms}ms]"
        summary = (scene.summary or "").strip()
        lines.append(f"{span} {summary}" if summary else span)
        for frame in scene.frames:
            caption = (frame.caption or "").strip()
            if caption:
                lines.append(f"  {frame.timestamp_ms}ms: {caption}")
            ocr_text = (frame.ocr_text or "").strip()
            if ocr_text:
                lines.append(f"  {frame.timestamp_ms}ms ocr: {ocr_text}")
    return "\n".join(lines)
