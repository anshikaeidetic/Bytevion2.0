"""byte_video_chapters — cluster scenes into chapters with cheap-LLM titling.

Phase 3 ships the clustering primitive — agglomerative merging on motion
similarity + scene duration. Chapter titles + summaries are filled by the
cheap user-wired chat alias in `byte_video_token_compactor` once provider
arbitration is online; this module owns only the structure.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class ChapterSpan:
    ordinal: int
    start_ms: int
    end_ms: int
    member_scene_ordinals: list[int]
    mean_motion: float
    peak_motion: float


@dataclass(slots=True)
class _SceneInput:
    ordinal: int
    start_ms: int
    end_ms: int
    mean_motion: float
    peak_motion: float


def _similar(a: _SceneInput, b: _SceneInput, *, motion_band: float = 0.18) -> bool:
    return abs(a.mean_motion - b.mean_motion) <= motion_band


def cluster_scenes(scenes: list[_SceneInput], *, min_chapter_ms: int = 20_000) -> list[ChapterSpan]:
    """Greedy agglomerative merge: extend the current chapter while adjacent
    scenes share motion character, otherwise close it. Enforces a minimum
    chapter length so the chapter index stays useful for navigation."""

    if not scenes:
        return []

    ordered = sorted(scenes, key=lambda s: s.start_ms)
    chapters: list[ChapterSpan] = []
    bucket: list[_SceneInput] = []

    for scene in ordered:
        if not bucket:
            bucket.append(scene)
            continue
        last = bucket[-1]
        same = _similar(scene, last)
        bucket_duration = bucket[-1].end_ms - bucket[0].start_ms
        if same or bucket_duration < min_chapter_ms:
            bucket.append(scene)
            continue
        chapters.append(_finalize_chapter(len(chapters), bucket))
        bucket = [scene]

    if bucket:
        chapters.append(_finalize_chapter(len(chapters), bucket))
    return chapters


def _finalize_chapter(ordinal: int, bucket: list[_SceneInput]) -> ChapterSpan:
    return ChapterSpan(
        ordinal=ordinal,
        start_ms=bucket[0].start_ms,
        end_ms=bucket[-1].end_ms,
        member_scene_ordinals=[scene.ordinal for scene in bucket],
        mean_motion=sum(s.mean_motion for s in bucket) / len(bucket),
        peak_motion=max(s.peak_motion for s in bucket),
    )


# Re-export so callers can construct inputs without depending on private types.
SceneInput = _SceneInput
