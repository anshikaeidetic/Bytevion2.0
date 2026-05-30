"""Deterministic coverage tests for byte_video.keyframe_gate.

Pure DSP module: builds tiny in-memory mp4 bytes with PyAV so the decode +
scene-windowing + perceptual-hash dedup paths run for real (no network,
or subprocess). Edge branches (bad bytes, no video stream, fps fallback)
are exercised with lightweight fakes that monkeypatch the module's `av.open`.
"""

from __future__ import annotations

import io
from contextlib import contextmanager

import av
import numpy as np
import pytest
from byte_video import keyframe_gate as kg


# --------------------------------------------------------------------------- #
# synthetic video builder
# --------------------------------------------------------------------------- #
def _synthetic_video(
    *,
    width: int = 96,
    height: int = 64,
    fps: int = 8,
    seconds: int = 2,
    palette: list[tuple[int, int, int]] | None = None,
    textured: bool = True,
) -> bytes:
    """Build a tiny H.264 mp4 in memory by stepping through a color palette.

    `textured` overlays a horizontal ramp so frames have real laplacian
    variance and the perceptual hashes differ between palette entries.
    """

    palette = palette or [
        (240, 30, 30),
        (30, 220, 60),
        (40, 60, 220),
        (220, 200, 30),
    ]
    total_frames = fps * seconds
    buffer = io.BytesIO()
    container = av.open(buffer, mode="w", format="mp4")
    try:
        stream = container.add_stream("h264", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.options = {"preset": "ultrafast", "tune": "zerolatency", "crf": "30"}
        for idx in range(total_frames):
            color = palette[(idx // max(1, fps // 2)) % len(palette)]
            rgb = np.zeros((height, width, 3), dtype=np.uint8)
            rgb[..., 0] = color[0]
            rgb[..., 1] = color[1]
            rgb[..., 2] = color[2]
            if textured:
                ramp = (np.arange(width) % 32).astype(np.int16)
                rgb[:, :, 0] = np.clip(rgb[:, :, 0].astype(np.int16) + ramp, 0, 255).astype(np.uint8)
                rgb[:, :, 1] = np.clip(
                    rgb[:, :, 1].astype(np.int16) + (np.arange(height) % 24).astype(np.int16)[:, None],
                    0,
                    255,
                ).astype(np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()
    return buffer.getvalue()


@pytest.fixture(scope="module")
def video_bytes() -> bytes:
    return _synthetic_video()


# --------------------------------------------------------------------------- #
# laplacian_variance
# --------------------------------------------------------------------------- #
def test_laplacian_variance_rejects_non_3d() -> None:
    flat = np.zeros((8, 8), dtype=np.uint8)
    assert kg.laplacian_variance(flat) == 0.0


def test_laplacian_variance_zero_for_solid_frame() -> None:
    solid = np.full((16, 16, 3), 128, dtype=np.uint8)
    assert kg.laplacian_variance(solid) == pytest.approx(0.0)


def test_laplacian_variance_positive_for_textured_frame() -> None:
    rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    rgb[:, :, 0] = (np.arange(16) * 13 % 256).astype(np.uint8)[None, :]
    rgb[:, :, 1] = (np.arange(16) * 7 % 256).astype(np.uint8)[:, None]
    value = kg.laplacian_variance(rgb)
    assert isinstance(value, float)
    assert value > 0.0


# --------------------------------------------------------------------------- #
# extract_candidates — early returns
# --------------------------------------------------------------------------- #
def test_extract_candidates_empty_scenes_returns_empty(video_bytes: bytes) -> None:
    assert kg.extract_candidates(video_bytes, []) == []


def test_extract_candidates_bad_bytes_returns_empty() -> None:
    scenes = [kg.SceneWindow(ordinal=0, start_ms=0, end_ms=10_000)]
    assert kg.extract_candidates(b"not a real container", scenes) == []


# --------------------------------------------------------------------------- #
# fakes for branches that are awkward to hit with a real container
# --------------------------------------------------------------------------- #
class _FakeStream:
    type = "audio"
    average_rate = None
    rate = None
    time_base = None


class _FakeContainer:
    def __init__(self, streams: list[object]) -> None:
        self.streams = streams
        self.closed = False

    def decode(self, _stream: object):  # pragma: no cover - not reached when no video
        return iter(())

    def close(self) -> None:
        self.closed = True


def test_extract_candidates_no_video_stream_returns_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    container = _FakeContainer([_FakeStream()])
    monkeypatch.setattr(kg.av, "open", lambda *a, **k: container)
    scenes = [kg.SceneWindow(ordinal=0, start_ms=0, end_ms=10_000)]
    assert kg.extract_candidates(b"ignored", scenes) == []
    # container.close() runs in the finally block.
    assert container.closed is True


class _FakeFrame:
    def __init__(self, pts: int, rgb: np.ndarray) -> None:
        self.pts = pts
        self._rgb = rgb

    def to_ndarray(self, *, format: str = "rgb24") -> np.ndarray:
        assert format == "rgb24"
        return self._rgb


class _FakeVideoStream:
    type = "video"

    def __init__(self, *, average_rate, time_base, frames: list[_FakeFrame]) -> None:
        self.average_rate = average_rate
        self.rate = None
        self.time_base = time_base
        self._frames = frames


class _FakeDecodeContainer:
    def __init__(self, stream: _FakeVideoStream) -> None:
        self._stream = stream
        self.streams = [stream]
        self.closed = False

    def decode(self, stream: _FakeVideoStream):
        yield from stream._frames

    def close(self) -> None:
        self.closed = True


@contextmanager
def _patched_open(monkeypatch: pytest.MonkeyPatch, container: object):
    monkeypatch.setattr(kg.av, "open", lambda *a, **k: container)
    yield


def _frame(pts: int, color: tuple[int, int, int]) -> _FakeFrame:
    rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    rgb[..., 0] = color[0]
    rgb[..., 1] = color[1]
    rgb[..., 2] = color[2]
    rgb[:, :, 0] = np.clip(
        rgb[:, :, 0].astype(np.int16) + (np.arange(16) % 8).astype(np.int16), 0, 255
    ).astype(np.uint8)
    return _FakeFrame(pts, rgb)


def test_extract_candidates_fps_fallback_and_basic_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    # average_rate=0 forces the `source_fps <= 0` fallback branch; time_base=1ms
    # so pts maps directly to milliseconds.
    frames = [
        _frame(0, (240, 20, 20)),
        _frame(100, (20, 240, 20)),
        _frame(200, (20, 20, 240)),
    ]
    stream = _FakeVideoStream(average_rate=0, time_base=0.001, frames=frames)
    container = _FakeDecodeContainer(stream)
    with _patched_open(monkeypatch, container):
        scenes = [kg.SceneWindow(ordinal=7, start_ms=0, end_ms=1_000)]
        out = kg.extract_candidates(b"x", scenes, per_scene_max=4, target_fps=2)
    assert len(out) == 3
    assert {c.scene_ordinal for c in out} == {7}
    assert all(c.width == 16 and c.height == 16 for c in out)
    assert all(isinstance(c, kg.FrameCandidate) for c in out)
    assert all(c.phash and c.dhash for c in out)
    assert all(c.timestamp_ms in (0, 100, 200) for c in out)
    assert container.closed is True


def test_extract_candidates_dedupes_near_duplicates(monkeypatch: pytest.MonkeyPatch) -> None:
    # Three identical frames in one scene -> only the first survives dedup.
    same = (120, 90, 200)
    frames = [_frame(0, same), _frame(50, same), _frame(100, same)]
    stream = _FakeVideoStream(average_rate=1000.0, time_base=0.001, frames=frames)
    container = _FakeDecodeContainer(stream)
    with _patched_open(monkeypatch, container):
        scenes = [kg.SceneWindow(ordinal=0, start_ms=0, end_ms=1_000)]
        out = kg.extract_candidates(b"x", scenes, per_scene_max=4, target_fps=1000)
    assert len(out) == 1


def test_extract_candidates_per_scene_max_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    frames = [
        _frame(0, (240, 0, 0)),
        _frame(10, (0, 240, 0)),
        _frame(20, (0, 0, 240)),
        _frame(30, (240, 240, 0)),
    ]
    stream = _FakeVideoStream(average_rate=1000.0, time_base=0.001, frames=frames)
    container = _FakeDecodeContainer(stream)
    with _patched_open(monkeypatch, container):
        scenes = [kg.SceneWindow(ordinal=0, start_ms=0, end_ms=1_000)]
        out = kg.extract_candidates(b"x", scenes, per_scene_max=2, target_fps=1000)
    assert len(out) == 2


def test_extract_candidates_advances_scene_pointer_and_filters_gaps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Frame at 150ms falls in the gap between scene 0 (0-100) and scene 1
    # (200-300) and must be dropped; frames in-window land in their scene.
    frames = [
        _frame(0, (240, 0, 0)),  # scene 0
        _frame(150, (0, 240, 0)),  # gap -> dropped
        _frame(250, (0, 0, 240)),  # scene 1
    ]
    stream = _FakeVideoStream(average_rate=1000.0, time_base=0.001, frames=frames)
    container = _FakeDecodeContainer(stream)
    with _patched_open(monkeypatch, container):
        scenes = [
            kg.SceneWindow(ordinal=1, start_ms=200, end_ms=300),  # given out of order
            kg.SceneWindow(ordinal=0, start_ms=0, end_ms=100),
        ]
        out = kg.extract_candidates(b"x", scenes, per_scene_max=4, target_fps=1000)
    ordinals = sorted(c.scene_ordinal for c in out)
    assert ordinals == [0, 1]
    assert all(c.timestamp_ms in (0, 250) for c in out)


def test_extract_candidates_step_subsampling_skips_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    # source_fps=4, target_fps=2 -> step=2: only even-indexed decoded frames sampled.
    frames = [_frame(i * 10, (i * 30 % 256, 10, 250 - i * 20)) for i in range(6)]
    stream = _FakeVideoStream(average_rate=4.0, time_base=0.001, frames=frames)
    container = _FakeDecodeContainer(stream)
    with _patched_open(monkeypatch, container):
        scenes = [kg.SceneWindow(ordinal=0, start_ms=0, end_ms=10_000)]
        out = kg.extract_candidates(b"x", scenes, per_scene_max=10, target_fps=2)
    # 6 frames, step 2 -> indices 0,2,4 considered = 3 sampled (all distinct colors).
    assert len(out) == 3


def test_extract_candidates_no_time_base_uses_zero_ts(monkeypatch: pytest.MonkeyPatch) -> None:
    # time_base falsy -> ts_ms forced to 0; only a scene starting at 0 keeps it.
    frames = [_frame(500, (200, 100, 50))]
    stream = _FakeVideoStream(average_rate=1.0, time_base=None, frames=frames)
    container = _FakeDecodeContainer(stream)
    with _patched_open(monkeypatch, container):
        scenes = [kg.SceneWindow(ordinal=3, start_ms=0, end_ms=1_000)]
        out = kg.extract_candidates(b"x", scenes, per_scene_max=4, target_fps=1)
    assert len(out) == 1
    assert out[0].timestamp_ms == 0


def test_extract_candidates_skips_frame_when_to_ndarray_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _BadFrame(_FakeFrame):
        def to_ndarray(self, *, format: str = "rgb24") -> np.ndarray:
            raise RuntimeError("decode boom")

    good = _frame(0, (10, 200, 30))
    bad = _BadFrame(100, np.zeros((16, 16, 3), dtype=np.uint8))
    stream = _FakeVideoStream(average_rate=1000.0, time_base=0.001, frames=[good, bad])
    container = _FakeDecodeContainer(stream)
    with _patched_open(monkeypatch, container):
        scenes = [kg.SceneWindow(ordinal=0, start_ms=0, end_ms=1_000)]
        out = kg.extract_candidates(b"x", scenes, per_scene_max=4, target_fps=1000)
    # Only the good frame survives; the raising frame is skipped.
    assert len(out) == 1
    assert out[0].timestamp_ms == 0


# --------------------------------------------------------------------------- #
# real-container integration (exercises the genuine PyAV decode path)
# --------------------------------------------------------------------------- #
def test_extract_candidates_real_mp4_yields_candidates(video_bytes: bytes) -> None:
    scenes = [
        kg.SceneWindow(ordinal=0, start_ms=0, end_ms=1_000),
        kg.SceneWindow(ordinal=1, start_ms=1_000, end_ms=2_000),
    ]
    out = kg.extract_candidates(video_bytes, scenes, per_scene_max=4, target_fps=4)
    assert len(out) >= 1
    for cand in out:
        assert isinstance(cand, kg.FrameCandidate)
        assert cand.width == 96
        assert cand.height == 64
        assert cand.pixels.shape == (64, 96, 3)
        assert len(cand.phash) == 16
        assert len(cand.dhash) == 16
        assert cand.blur_score >= 0.0
        assert cand.scene_ordinal in (0, 1)


def test_dataclasses_are_slotted() -> None:
    scene = kg.SceneWindow(ordinal=2, start_ms=5, end_ms=10)
    assert scene.ordinal == 2
    assert not hasattr(scene, "__dict__")
    cand = kg.FrameCandidate(
        scene_ordinal=0,
        frame_index=1,
        timestamp_ms=0,
        width=4,
        height=4,
        pixels=np.zeros((4, 4, 3), dtype=np.uint8),
        phash="00" * 8,
        dhash="ff" * 8,
        blur_score=1.5,
    )
    assert cand.phash == "00" * 8
    assert not hasattr(cand, "__dict__")
