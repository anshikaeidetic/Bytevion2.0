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
    include_audio: bool = False,
) -> bytes:
    """Build a tiny mp4 in memory by stepping through a color palette.

    Color shifts every fps/2 frames so the scene segmenter sees real
    chi-square deltas and emits at least one boundary. When `include_audio`
    is True we also write a 16 kHz mono sine wave so the transcript router
    has something to demux.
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

        audio_stream = None
        audio_sample_rate = 16_000
        if include_audio:
            audio_stream = container.add_stream("aac", rate=audio_sample_rate)
            audio_stream.layout = "mono"

        for idx in range(total_frames):
            color = palette[(idx // (fps // 2)) % len(palette)]
            rgb = np.zeros((height, width, 3), dtype=np.uint8)
            rgb[..., 0] = color[0]
            rgb[..., 1] = color[1]
            rgb[..., 2] = color[2]
            rgb[:, :, 0] = np.clip(rgb[:, :, 0].astype(np.int16) + (np.arange(width) % 16).astype(np.int16), 0, 255).astype(np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)

        if audio_stream is not None:
            audio_seconds = seconds
            samples_per_frame = 1024
            total_samples = audio_sample_rate * audio_seconds
            tone = (np.sin(np.linspace(0, 2 * np.pi * 440 * audio_seconds, total_samples)) * 8_000).astype(np.int16)
            cursor = 0
            while cursor < total_samples:
                chunk = tone[cursor : cursor + samples_per_frame]
                if chunk.size == 0:
                    break
                # Audio frame layout: 1 x N int16
                frame_array = chunk.reshape(1, -1)
                audio_frame = av.AudioFrame.from_ndarray(frame_array, format="s16", layout="mono")
                audio_frame.sample_rate = audio_sample_rate
                audio_frame.pts = cursor
                for packet in audio_stream.encode(audio_frame):
                    container.mux(packet)
                cursor += samples_per_frame
            for packet in audio_stream.encode():
                container.mux(packet)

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


def test_transcript_router_demuxes_audio_track_when_present() -> None:
    audio_mp4 = _synthetic_video(include_audio=True, seconds=2)
    result = video_transcript_router.demux_audio(audio_mp4)
    assert result is not None
    assert result.sample_rate == 16_000
    assert result.duration_ms > 0
    assert result.wav_bytes.startswith(b"RIFF")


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


def test_intake_reingest_replaces_index_without_duplication(synthetic_mp4: bytes) -> None:
    """Re-running ingest on the same attachment must replace the derived index,
    not duplicate it (or trip the unique scene/chapter/fingerprint constraints)."""
    org_id = _bootstrap_org()
    attachment_id = _seed_attachment(org_id, len(synthetic_mp4))

    async def go() -> None:
        async with SessionLocal() as session:
            attachment = await session.get(ByteAttachment, attachment_id)
            first = await video_intake.ingest(session, attachment=attachment, video_bytes=synthetic_mp4)
            await session.commit()
        async with SessionLocal() as session:
            attachment = await session.get(ByteAttachment, attachment_id)
            second = await video_intake.ingest(session, attachment=attachment, video_bytes=synthetic_mp4)
            await session.commit()
        assert first.ok and second.ok

        async with SessionLocal() as session:
            scenes = list((await session.execute(select(ByteVideoScene).where(ByteVideoScene.attachment_id == attachment_id))).scalars())
            keyframes = list((await session.execute(select(ByteVideoKeyframe).where(ByteVideoKeyframe.attachment_id == attachment_id))).scalars())
            chapters = list((await session.execute(select(ByteVideoChapter).where(ByteVideoChapter.attachment_id == attachment_id))).scalars())
            fingerprints = list((await session.execute(select(ByteFrameFingerprint).where(
                ByteFrameFingerprint.org_id == org_id, ByteFrameFingerprint.attachment_id == attachment_id
            ))).scalars())
            assert len(scenes) == second.scenes
            assert len(keyframes) == second.keyframes
            assert len(chapters) == second.chapters
            assert len(fingerprints) <= second.keyframes

    asyncio.run(go())


def test_intake_writes_deterministic_summaries_for_silent_video(synthetic_mp4: bytes) -> None:
    """A silent (no-audio) video still gets scene + chapter summaries at intake, so
    resolve_media_canonical can produce sections without a transcript."""
    from byte_api.crypto import decrypt_text

    org_id = _bootstrap_org()
    attachment_id = _seed_attachment(org_id, len(synthetic_mp4))

    async def go() -> None:
        async with SessionLocal() as session:
            attachment = await session.get(ByteAttachment, attachment_id)
            result = await video_intake.ingest(session, attachment=attachment, video_bytes=synthetic_mp4)
            await session.commit()
        assert result.ok

        async with SessionLocal() as session:
            scenes = list((await session.execute(select(ByteVideoScene).where(ByteVideoScene.attachment_id == attachment_id))).scalars())
            chapters = list((await session.execute(select(ByteVideoChapter).where(ByteVideoChapter.attachment_id == attachment_id))).scalars())
            assert scenes and all(scene.summary_cipher for scene in scenes)
            assert chapters and any(chapter.summary_cipher for chapter in chapters)
            first_summary = decrypt_text(scenes[0].summary_cipher)
            assert "Scene 1" in first_summary
            assert "motion" in first_summary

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
