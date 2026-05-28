"""byte_video_preflight — container probe + motion density estimate.

PyAV-only. Reads codec, frame rate, GOP size, resolution, duration and
estimates a coarse motion-density score by hashing every Nth keyframe and
comparing pHash distances. No full decode; we sample only enough to give
the router a coherent picture of what the upload contains.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field

import av


@dataclass(slots=True)
class VideoProbe:
    codec: str = ""
    container: str = ""
    width: int = 0
    height: int = 0
    fps: float = 0.0
    duration_ms: int = 0
    gop_size: int = 0
    has_audio: bool = False
    audio_codec: str = ""
    motion_density: float = 0.0
    keyframes_sampled: int = 0
    diagnostics: dict[str, str] = field(default_factory=dict)


def _safe_int(value: int | float | None, default: int = 0) -> int:
    try:
        return int(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def _safe_float(value: int | float | None, default: float = 0.0) -> float:
    try:
        return float(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def preflight(data: bytes) -> VideoProbe:
    """Probe a video container without doing a full decode.

    Raises ValueError("BYTE_VIDEO_DECODE_FAILED") if PyAV can't open the
    container at all; callers fall back to the legacy keyframe path.
    """

    probe = VideoProbe()
    buffer = io.BytesIO(data)
    try:
        container = av.open(buffer, "r")
    except Exception as exc:
        raise ValueError("BYTE_VIDEO_DECODE_FAILED") from exc

    try:
        probe.container = container.format.name or ""
        video_stream = next((s for s in container.streams if s.type == "video"), None)
        audio_stream = next((s for s in container.streams if s.type == "audio"), None)
        if video_stream is None:
            raise ValueError("BYTE_VIDEO_NO_VIDEO_STREAM")
        codec_ctx = getattr(video_stream, "codec_context", None)
        probe.codec = (getattr(codec_ctx, "name", None) or video_stream.codec.name or "") if codec_ctx else (video_stream.codec.name or "")
        probe.width = _safe_int(video_stream.width)
        probe.height = _safe_int(video_stream.height)
        rate = getattr(video_stream, "average_rate", None) or getattr(video_stream, "rate", None)
        if rate is not None:
            probe.fps = _safe_float(float(rate))
        # `gop_size` is only readable on encoder contexts in PyAV's bindings;
        # accessing it on a decoder raises. We don't strictly need it
        # downstream (informational only), so swallow the error and leave 0.
        gop_value = 0
        if codec_ctx is not None:
            try:
                gop_value = getattr(codec_ctx, "gop_size", 0) or 0
            except (RuntimeError, AttributeError):
                gop_value = 0
        probe.gop_size = _safe_int(gop_value)
        duration_seconds = float(video_stream.duration or 0) * float(video_stream.time_base or 0)
        if duration_seconds <= 0 and container.duration:
            duration_seconds = float(container.duration) / 1_000_000.0
        probe.duration_ms = max(0, int(duration_seconds * 1000))

        if audio_stream is not None:
            probe.has_audio = True
            probe.audio_codec = audio_stream.codec.name or ""

        probe.motion_density, probe.keyframes_sampled = _estimate_motion_density(container, video_stream)
    finally:
        container.close()

    return probe


def _estimate_motion_density(container: av.container.input.InputContainer, video_stream: av.stream.Stream, *, cap_samples: int = 12) -> tuple[float, int]:
    """Coarse motion-density: compare consecutive keyframes' pHash distance.

    Higher = scenes change more often. The metric is intentionally crude and
    bounded; the router uses it as a threshold not as a precise measure.
    """

    import numpy as np
    from PIL import Image

    hashes: list[np.ndarray] = []
    sampled = 0
    for packet in container.demux(video_stream):
        if packet.is_keyframe is False or packet.dts is None:
            continue
        for frame in packet.decode():
            sampled += 1
            try:
                arr = frame.to_ndarray(format="gray8")
            except Exception:
                continue
            small = np.array(Image.fromarray(arr).resize((9, 8))).astype(np.int16)
            bits = (small[:, 1:] > small[:, :-1]).astype(np.uint8).flatten()
            hashes.append(bits)
            if sampled >= cap_samples:
                break
        if sampled >= cap_samples:
            break

    if len(hashes) < 2:
        return 0.0, sampled
    distances = [int(np.sum(hashes[i] ^ hashes[i - 1])) for i in range(1, len(hashes))]
    avg = sum(distances) / len(distances)
    # 0 == identical keyframes; 64 == max for an 8x8 diff hash. Normalize to [0, 1].
    return min(1.0, avg / 64.0), sampled
