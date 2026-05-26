from __future__ import annotations

from byte_video.chapters import SceneInput, cluster_scenes


def _scene(ordinal: int, start_ms: int, end_ms: int, motion: float) -> SceneInput:
    return SceneInput(ordinal=ordinal, start_ms=start_ms, end_ms=end_ms, mean_motion=motion, peak_motion=motion)


def test_cluster_scenes_empty() -> None:
    assert cluster_scenes([]) == []


def test_cluster_scenes_merges_similar_motion() -> None:
    scenes = [
        _scene(0, 0, 10_000, 0.2),
        _scene(1, 10_000, 25_000, 0.22),
        _scene(2, 25_000, 60_000, 0.21),
    ]
    chapters = cluster_scenes(scenes)
    assert len(chapters) == 1
    assert chapters[0].member_scene_ordinals == [0, 1, 2]


def test_cluster_scenes_splits_on_motion_band() -> None:
    scenes = [
        _scene(0, 0, 30_000, 0.1),
        _scene(1, 30_000, 60_000, 0.15),
        _scene(2, 60_000, 120_000, 0.85),  # big motion shift
        _scene(3, 120_000, 180_000, 0.82),
    ]
    chapters = cluster_scenes(scenes)
    assert len(chapters) == 2
    assert chapters[0].member_scene_ordinals == [0, 1]
    assert chapters[1].member_scene_ordinals == [2, 3]
    assert chapters[1].ordinal == 1
