"""byte_video_decode_once — single-pass scene segmentation + keyframe extraction.

Intake previously opened and decoded the container twice (scene_segmenter then
keyframe_gate). This merges both into ONE decode: it detects shot boundaries
(HSV chi-square, identical to scene_segmenter) and, on the same decoded frames,
collects deduped keyframe candidates (identical phash/dhash/blur logic to
keyframe_gate). Candidates are assigned to FINAL (post-merge) scenes by
timestamp and capped per scene, so the output matches the two-pass contract.

Memory is bounded the same way the old keyframe path was — only candidate
frames are retained (with a hard ceiling), not the whole decoded stream.
"""

from __future__ import annotations

import io

import av

from . import frame_fingerprint as video_fp
from .keyframe_gate import FrameCandidate, laplacian_variance
from .scene_segmenter import (
    _MIN_SCENE_MS,
    _TARGET_FPS,
    SceneSpan,
    _chi_square,
    _hsv_histogram,
    _is_boundary,
    _spans_from_boundaries,
)

# Ceiling on retained candidate frames so a video with very many scenes can't
# grow memory without bound (matches the spirit of the per-scene cap).
_MAX_CANDIDATES = 256


def decode_scenes_and_keyframes(
    data: bytes,
    *,
    target_fps: int = _TARGET_FPS,
    keyframe_fps: int = 2,
    per_scene_max: int = 4,
) -> tuple[list[SceneSpan], list[FrameCandidate]]:
    """Open + decode the container once; return (scene_spans, keyframe_candidates).

    Returns empty lists if the container can't be opened — caller falls back to
    whole-video treatment, exactly as the two-pass path did.
    """
    buffer = io.BytesIO(data)
    try:
        container = av.open(buffer, "r")
    except Exception:
        return [], []

    boundaries_ms: list[int] = []
    distances: list[float] = []
    motion_per_frame: list[float] = []
    prev_hist = None
    last_ms = 0
    raw_candidates: list[tuple[int, int, object, str, str, float]] = []
    kept_hashes: list[str] = []

    try:
        video_stream = next((s for s in container.streams if s.type == "video"), None)
        if video_stream is None:
            return [], []
        source_fps = float(getattr(video_stream, "average_rate", None) or getattr(video_stream, "rate", None) or 0) or 0.0
        if source_fps <= 0:
            source_fps = float(target_fps)
        seg_step = max(1, int(round(source_fps / target_fps)))
        # Keyframe cadence is by TIMESTAMP, not frame index: gating on counter
        # only sampled frames that cleared BOTH seg_step and kf_step, coupling the
        # keyframe rate to the segmentation stride. A ms interval is independent.
        kf_interval_ms = max(1, int(round(1000 / max(1, keyframe_fps))))
        next_kf_ms = 0

        counter = 0
        for frame in container.decode(video_stream):
            if counter % seg_step != 0:
                counter += 1
                continue
            try:
                arr = frame.to_ndarray(format="rgb24")
            except Exception:
                counter += 1
                continue
            ts_ms = int(float(frame.pts or 0) * float(video_stream.time_base or 0) * 1000) if video_stream.time_base else 0
            if ts_ms <= 0:
                ts_ms = last_ms + int(1000 / max(1, target_fps))
            last_ms = ts_ms

            hist = _hsv_histogram(arr)
            if prev_hist is not None:
                dist = _chi_square(hist, prev_hist)
                distances.append(dist)
                motion_per_frame.append(dist)
                if _is_boundary(distances) and (not boundaries_ms or ts_ms - boundaries_ms[-1] >= _MIN_SCENE_MS):
                    boundaries_ms.append(ts_ms)
            prev_hist = hist

            # Keyframe candidate at the (sparser) keyframe cadence, deduped globally;
            # scene assignment + per-scene cap are applied after final spans are known.
            if ts_ms >= next_kf_ms and len(raw_candidates) < _MAX_CANDIDATES:
                next_kf_ms = ts_ms + kf_interval_ms
                ph = video_fp.phash(arr)
                if not any(video_fp.is_near_duplicate(ph, prior, max_distance=4) for prior in kept_hashes):
                    kept_hashes.append(ph)
                    raw_candidates.append((ts_ms, counter, arr, ph, video_fp.dhash(arr), laplacian_variance(arr)))
            counter += 1
    finally:
        container.close()

    spans = _spans_from_boundaries(boundaries_ms, last_ms, motion_per_frame)
    candidates: list[FrameCandidate] = []
    per_scene_count: dict[int, int] = {}
    for ts_ms, idx, arr, ph, dh, blur in raw_candidates:
        scene = next((s for s in spans if s.start_ms <= ts_ms < s.end_ms), None)
        if scene is None:
            continue
        if per_scene_count.get(scene.ordinal, 0) >= per_scene_max:
            continue
        per_scene_count[scene.ordinal] = per_scene_count.get(scene.ordinal, 0) + 1
        candidates.append(
            FrameCandidate(
                scene_ordinal=scene.ordinal,
                frame_index=idx,
                timestamp_ms=ts_ms,
                width=arr.shape[1],
                height=arr.shape[0],
                pixels=arr,
                phash=ph,
                dhash=dh,
                blur_score=blur,
            )
        )
    return spans, candidates


__all__ = ["decode_scenes_and_keyframes"]
