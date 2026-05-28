"""byte_scene_segmenter — shot-boundary detection via HSV histogram chi-square.

Pure numpy. Decodes at preflight-chosen fps, computes per-frame 3D HSV
histograms, and triggers a scene boundary on adaptive chi-square distance
(mean + 3·MAD over a sliding 30-frame window). Minimum scene length 1.5s.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from itertools import pairwise

import av
import numpy as np

_HIST_BINS = (8, 4, 4)
_MIN_SCENE_MS = 1_500
_WINDOW = 30
_MAD_MULTIPLIER = 3.0
_TARGET_FPS = 4


@dataclass(slots=True)
class SceneSpan:
    ordinal: int
    start_ms: int
    end_ms: int
    mean_motion: float
    peak_motion: float


def _hsv_histogram(frame_array: np.ndarray) -> np.ndarray:
    # frame_array is HxWx3 RGB; convert to HSV via vectorized formula.
    r, g, b = frame_array[..., 0].astype(np.float32) / 255.0, frame_array[..., 1].astype(np.float32) / 255.0, frame_array[..., 2].astype(np.float32) / 255.0
    cmax = np.maximum.reduce([r, g, b])
    cmin = np.minimum.reduce([r, g, b])
    delta = cmax - cmin

    hue = np.zeros_like(cmax)
    mask = delta > 0
    rc = (cmax - r) / np.maximum(delta, 1e-6)
    gc = (cmax - g) / np.maximum(delta, 1e-6)
    bc = (cmax - b) / np.maximum(delta, 1e-6)
    hue = np.where(cmax == r, bc - gc, np.where(cmax == g, 2.0 + rc - bc, 4.0 + gc - rc))
    hue = (hue / 6.0) % 1.0
    hue = np.where(mask, hue, 0.0)

    saturation = np.where(cmax > 0, delta / np.maximum(cmax, 1e-6), 0.0)
    value = cmax

    h_bins, s_bins, v_bins = _HIST_BINS
    h_idx = np.minimum((hue * h_bins).astype(np.int32), h_bins - 1)
    s_idx = np.minimum((saturation * s_bins).astype(np.int32), s_bins - 1)
    v_idx = np.minimum((value * v_bins).astype(np.int32), v_bins - 1)
    flat = (h_idx * s_bins * v_bins + s_idx * v_bins + v_idx).ravel()
    hist = np.bincount(flat, minlength=h_bins * s_bins * v_bins).astype(np.float32)
    total = hist.sum()
    return hist / total if total > 0 else hist


def _chi_square(a: np.ndarray, b: np.ndarray) -> float:
    diff = (a - b) ** 2
    denom = a + b + 1e-9
    return float((diff / denom).sum())


def _iter_frames(container: av.container.input.InputContainer, video_stream: av.stream.Stream, target_fps: int):
    if not video_stream:
        return
    source_fps = float(getattr(video_stream, "average_rate", None) or getattr(video_stream, "rate", None) or 0) or 0.0
    if source_fps <= 0:
        source_fps = float(target_fps)
    step = max(1, int(round(source_fps / target_fps)))
    for counter, frame in enumerate(container.decode(video_stream)):
        if counter % step == 0:
            yield frame


def segment(data: bytes, *, target_fps: int = _TARGET_FPS) -> list[SceneSpan]:
    """Decode the video at target_fps and return scene boundaries.

    Returns an empty list if the container can't be opened — caller falls
    back to whole-video treatment.
    """

    buffer = io.BytesIO(data)
    try:
        container = av.open(buffer, "r")
    except Exception:
        return []

    boundaries_ms: list[int] = []
    distances: list[float] = []
    motion_per_frame: list[float] = []
    prev_hist: np.ndarray | None = None
    last_ms = 0

    try:
        video_stream = next((s for s in container.streams if s.type == "video"), None)
        if video_stream is None:
            return []

        for frame in _iter_frames(container, video_stream, target_fps):
            try:
                arr = frame.to_ndarray(format="rgb24")
            except Exception:
                continue
            hist = _hsv_histogram(arr)
            ts_ms = int(float(frame.pts or 0) * float(video_stream.time_base or 0) * 1000) if video_stream.time_base else 0
            if ts_ms <= 0:
                ts_ms = last_ms + int(1000 / max(1, target_fps))
            last_ms = ts_ms

            if prev_hist is not None:
                dist = _chi_square(hist, prev_hist)
                distances.append(dist)
                motion_per_frame.append(dist)
                if _is_boundary(distances) and (not boundaries_ms or ts_ms - boundaries_ms[-1] >= _MIN_SCENE_MS):
                    boundaries_ms.append(ts_ms)
            prev_hist = hist
    finally:
        container.close()

    return _spans_from_boundaries(boundaries_ms, last_ms, motion_per_frame)


def _is_boundary(distances: list[float]) -> bool:
    if len(distances) < _WINDOW // 2:
        return False
    window = distances[-_WINDOW:]
    median = float(np.median(window))
    mad = float(np.median(np.abs(np.array(window) - median))) + 1e-6
    return distances[-1] > median + _MAD_MULTIPLIER * mad


def _spans_from_boundaries(boundaries: list[int], total_ms: int, motion_per_frame: list[float]) -> list[SceneSpan]:
    if total_ms <= 0:
        return []
    cuts = [0, *boundaries, total_ms]
    cuts = sorted(set(max(0, min(total_ms, ms)) for ms in cuts))
    spans: list[SceneSpan] = []
    frames_per_ms = len(motion_per_frame) / max(1, total_ms)
    for ordinal, (start_ms, end_ms) in enumerate(pairwise(cuts)):
        if end_ms - start_ms < _MIN_SCENE_MS and spans:
            # Merge into previous span and recompute motion over the extended range.
            merged_start_idx = max(0, min(int(spans[-1].start_ms * frames_per_ms), len(motion_per_frame) - 1))
            merged_end_idx = min(max(merged_start_idx + 1, int(end_ms * frames_per_ms)), len(motion_per_frame))
            merged_window = motion_per_frame[merged_start_idx:merged_end_idx] or [0.0]
            spans[-1] = SceneSpan(
                ordinal=spans[-1].ordinal,
                start_ms=spans[-1].start_ms,
                end_ms=end_ms,
                mean_motion=float(sum(merged_window) / len(merged_window)),
                peak_motion=float(max(merged_window)),
            )
            continue
        start_idx = int(start_ms * frames_per_ms)
        end_idx = max(start_idx + 1, int(end_ms * frames_per_ms))
        window = motion_per_frame[start_idx:end_idx] or [0.0]
        mean_motion = float(sum(window) / len(window))
        peak_motion = float(max(window))
        spans.append(SceneSpan(ordinal=ordinal, start_ms=start_ms, end_ms=end_ms, mean_motion=mean_motion, peak_motion=peak_motion))
    return spans
