"""byte_keyframe_gate — scene-aware temporal sampling with perceptual-hash dedup.

For each scene we pull up to N candidate frames (PyAV decode at a budget),
compute dHash + pHash, drop near-duplicates against the scene's own kept
frames and the org-wide ByteFrameFingerprint, and return the survivors.
No neural ranker — pure DSP.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import av
import numpy as np

from . import frame_fingerprint as video_fp


@dataclass(slots=True)
class FrameCandidate:
    scene_ordinal: int
    frame_index: int
    timestamp_ms: int
    width: int
    height: int
    pixels: np.ndarray  # H x W x 3 uint8 RGB
    phash: str
    dhash: str
    blur_score: float


@dataclass(slots=True)
class SceneWindow:
    ordinal: int
    start_ms: int
    end_ms: int


def laplacian_variance(frame_rgb: np.ndarray) -> float:
    """Sharpness proxy. Low variance = motion-blurred or out-of-focus."""

    if frame_rgb.ndim != 3:
        return 0.0
    gray = (0.299 * frame_rgb[..., 0] + 0.587 * frame_rgb[..., 1] + 0.114 * frame_rgb[..., 2]).astype(np.float32)
    # 4-neighbor Laplacian
    laplacian = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(laplacian.var())


def extract_candidates(
    data: bytes,
    scenes: list[SceneWindow],
    *,
    per_scene_max: int = 4,
    target_fps: int = 2,
) -> list[FrameCandidate]:
    """Decode the container, pick up to `per_scene_max` deduped frames per scene."""

    if not scenes:
        return []
    buffer = io.BytesIO(data)
    try:
        container = av.open(buffer, "r")
    except Exception:
        return []
    try:
        video_stream = next((s for s in container.streams if s.type == "video"), None)
        if video_stream is None:
            return []
        source_fps = float(getattr(video_stream, "average_rate", None) or getattr(video_stream, "rate", None) or 0) or 0.0
        if source_fps <= 0:
            source_fps = float(target_fps)
        step = max(1, int(round(source_fps / max(1, target_fps))))

        scenes_sorted = sorted(scenes, key=lambda s: s.start_ms)
        candidates: list[FrameCandidate] = []
        kept_per_scene: dict[int, list[str]] = {}
        idx_counter = 0
        next_scene_idx = 0
        for frame in container.decode(video_stream):
            if idx_counter % step != 0:
                idx_counter += 1
                continue
            idx_counter += 1
            ts_ms = int(float(frame.pts or 0) * float(video_stream.time_base or 0) * 1000) if video_stream.time_base else 0
            # Advance the scene pointer to the scene containing this ts.
            while next_scene_idx < len(scenes_sorted) - 1 and ts_ms >= scenes_sorted[next_scene_idx].end_ms:
                next_scene_idx += 1
            scene = scenes_sorted[next_scene_idx]
            if ts_ms < scene.start_ms or ts_ms >= scene.end_ms:
                continue
            kept = kept_per_scene.setdefault(scene.ordinal, [])
            if len(kept) >= per_scene_max:
                continue
            try:
                rgb = frame.to_ndarray(format="rgb24")
            except Exception:
                continue
            ph = video_fp.phash(rgb)
            if any(video_fp.is_near_duplicate(ph, prior, max_distance=4) for prior in kept):
                continue
            dh = video_fp.dhash(rgb)
            blur = laplacian_variance(rgb)
            kept.append(ph)
            candidates.append(
                FrameCandidate(
                    scene_ordinal=scene.ordinal,
                    frame_index=idx_counter,
                    timestamp_ms=ts_ms,
                    width=rgb.shape[1],
                    height=rgb.shape[0],
                    pixels=rgb,
                    phash=ph,
                    dhash=dh,
                    blur_score=blur,
                )
            )
        return candidates
    finally:
        container.close()
