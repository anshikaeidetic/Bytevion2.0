"""End-to-end byte_video pipeline test on a synthetic mp4.

Generates a 30-frame H.264 mp4 with varying solid-color frames so scene
segmenter has real chi-square distances, keyframe gate has real frames
to dedup, and intake persists the full row set. No network, no provider
calls — the pipeline is local DSP only by design.
"""

from __future__ import annotations

import asyncio
import io
from uuid import uuid4

import av
import numpy as np
import pytest
from byte_api.db import SessionLocal, engine, init_db
from byte_api.models import (
    Base,
    ByteAttachment,
    ByteFrameFingerprint,
    ByteVideoChapter,
    ByteVideoKeyframe,
    ByteVideoScene,
    Organization,
)
from byte_video import intake as video_intake
from byte_video import preflight as video_preflight
from byte_video import scene_segmenter as video_scene_segmenter
from byte_video import transcript_router as video_transcript_router
from sqlalchemy import select


def _synthetic_video(
    *,
    width: int = 128,
    height: int = 96,
    fps: int = 8,
    seconds: int = 3,
    palette: list[tuple[int, int, int]] | None = None,
) -> bytes:
    """Build a tiny mp4 in memory by stepping through a color palette.

    Color shifts every fps/2 frames so the scene segmenter sees real
    chi-square deltas and emits at least one boundary.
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
        # Choose a profile/CRF that yuv420p accepts on common builds.
        stream.options = {"preset": "ultrafast", "tune": "zerolatency", "crf": "30"}

        for idx in range(total_frames):
            color = palette[(idx // (fps // 2)) % len(palette)]
            rgb = np.zeros((height, width, 3), dtype=np.uint8)
            rgb[..., 0] = color[0]
            rgb[..., 1] = color[1]
            rgb[..., 2] = color[2]
            # Sprinkle a slight gradient so encoder doesn't collapse to nothing.
            rgb[:, :, 0] = np.clip(rgb[:, :, 0].astype(np.int16) + (np.arange(width) % 16).astype(np.int16), 0, 255).astype(np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        # Flush
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()
    return buffer.getvalue()


@pytest.fixture(scope="module")
def synthetic_mp4() -> bytes:
    return _synthetic_video()


def _bootstrap_org() -> int:
    async def setup() -> int:
        await init_db()
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with SessionLocal() as session:
            org = Organization(name=f"test-{uuid4().hex[:8]}", slug=f"test-{uuid4().hex[:8]}")
            session.add(org)
            await session.commit()
            await session.refresh(org)
            return int(org.id)

    return asyncio.run(setup())


def _seed_attachment(org_id: int, blob_size: int) -> str:
    attachment_id = uuid4().hex

    async def go() -> None:
        async with SessionLocal() as session:
            session.add(
                ByteAttachment(
                    id=attachment_id,
                    org_id=org_id,
                    user_id="",
                    filename="byte-test.mp4",
                    mime_type="video/mp4",
                    file_kind="video",
                    size_bytes=blob_size,
                    content_sha256=uuid4().hex,
                    status="extracting",
                )
            )
            await session.commit()

    asyncio.run(go())
    return attachment_id


def test_preflight_parses_synthetic_mp4(synthetic_mp4: bytes) -> None:
    probe = video_preflight.preflight(synthetic_mp4)
    assert probe.codec.startswith("h264") or "264" in probe.codec
    assert probe.width == 128
    assert probe.height == 96
    assert probe.duration_ms > 0
    assert probe.fps > 0
    assert 0.0 <= probe.motion_density <= 1.0


def test_preflight_raises_on_bad_bytes() -> None:
    with pytest.raises(ValueError):
        video_preflight.preflight(b"not a video")


def test_scene_segmenter_returns_spans(synthetic_mp4: bytes) -> None:
    spans = video_scene_segmenter.segment(synthetic_mp4)
    # The synthetic video has color shifts every fps/2 frames; expect ≥1 span.
    assert len(spans) >= 1
    assert all(span.end_ms > span.start_ms for span in spans)


def test_scene_segmenter_returns_empty_for_bad_bytes() -> None:
    assert video_scene_segmenter.segment(b"garbage") == []


def test_transcript_router_returns_none_for_video_without_audio(synthetic_mp4: bytes) -> None:
    # The synthetic video has no audio stream — demux_audio should bail cleanly.
    assert video_transcript_router.demux_audio(synthetic_mp4) is None


def test_transcript_router_returns_none_for_bad_bytes() -> None:
    assert video_transcript_router.demux_audio(b"not a container") is None


def test_intake_runs_full_pipeline(synthetic_mp4: bytes) -> None:
    org_id = _bootstrap_org()
    attachment_id = _seed_attachment(org_id, len(synthetic_mp4))

    async def go() -> None:
        async with SessionLocal() as session:
            attachment = await session.get(ByteAttachment, attachment_id)
            result = await video_intake.ingest(session, attachment=attachment, video_bytes=synthetic_mp4)
            await session.commit()
        assert result.ok is True
        assert result.scenes >= 1
        assert result.keyframes >= 1
        assert result.chapters >= 1
        assert result.duration_ms > 0

        async with SessionLocal() as session:
            scenes = list((await session.execute(select(ByteVideoScene).where(ByteVideoScene.attachment_id == attachment_id))).scalars())
            assert len(scenes) >= 1
            assert any(scene.keyframe_count > 0 for scene in scenes)
            keyframes = list((await session.execute(select(ByteVideoKeyframe).where(ByteVideoKeyframe.attachment_id == attachment_id))).scalars())
            assert len(keyframes) >= 1
            assert all(kf.phash_8x8 for kf in keyframes)
            chapters = list((await session.execute(select(ByteVideoChapter).where(ByteVideoChapter.attachment_id == attachment_id))).scalars())
            assert len(chapters) >= 1
            fingerprints = list((await session.execute(select(ByteFrameFingerprint).where(ByteFrameFingerprint.org_id == org_id))).scalars())
            assert len(fingerprints) >= 1

    asyncio.run(go())


def test_intake_rejects_bad_bytes_gracefully() -> None:
    org_id = _bootstrap_org()
    attachment_id = _seed_attachment(org_id, 16)

    async def go() -> None:
        async with SessionLocal() as session:
            attachment = await session.get(ByteAttachment, attachment_id)
            result = await video_intake.ingest(session, attachment=attachment, video_bytes=b"not a video")
        assert result.ok is False
        assert result.skipped_reason == "preflight_failed"

    asyncio.run(go())
