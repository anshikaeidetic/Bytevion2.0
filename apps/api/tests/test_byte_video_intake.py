from __future__ import annotations

import asyncio
import io
from uuid import uuid4

import av
import numpy as np
import pytest
from byte_api.crypto import decrypt_text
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
from byte_video import decode_once as video_decode_once
from byte_video import intake as video_intake
from byte_video import preflight as video_preflight
from byte_video import scene_segmenter as video_scene_segmenter
from sqlalchemy import select


def _synthetic_video(
    *,
    width: int = 128,
    height: int = 96,
    fps: int = 8,
    seconds: int = 3,
) -> bytes:
    palette = [
        (240, 30, 30),
        (30, 220, 60),
        (40, 60, 220),
        (220, 200, 30),
    ]
    buffer = io.BytesIO()
    container = av.open(buffer, mode="w", format="mp4")
    try:
        stream = container.add_stream("h264", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.options = {
            "preset": "ultrafast",
            "tune": "zerolatency",
            "crf": "30",
        }
        for index in range(fps * seconds):
            color = palette[(index // max(1, fps // 2)) % len(palette)]
            rgb = np.zeros((height, width, 3), dtype=np.uint8)
            rgb[..., 0] = color[0]
            rgb[..., 1] = color[1]
            rgb[..., 2] = color[2]
            stripe = (np.arange(width) % 16).astype(np.int16)
            rgb[:, :, 0] = np.clip(
                rgb[:, :, 0].astype(np.int16) + stripe,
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
def synthetic_mp4() -> bytes:
    return _synthetic_video()


async def _bootstrap_org() -> int:
    await init_db()
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    async with SessionLocal() as session:
        suffix = uuid4().hex[:8]
        org = Organization(name=f"Video {suffix}", slug=f"video-{suffix}")
        session.add(org)
        await session.commit()
        await session.refresh(org)
        return int(org.id)


async def _seed_attachment(org_id: int, blob_size: int) -> str:
    attachment_id = str(uuid4())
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
    return attachment_id


def test_video_preflight_scene_and_single_decode_contracts(
    synthetic_mp4: bytes,
) -> None:
    probe = video_preflight.preflight(synthetic_mp4)
    assert probe.codec
    assert probe.width == 128
    assert probe.height == 96
    assert probe.duration_ms > 0
    assert probe.fps > 0
    assert 0.0 <= probe.motion_density <= 1.0

    spans = video_scene_segmenter.segment(synthetic_mp4)
    assert spans
    assert all(span.end_ms > span.start_ms for span in spans)
    decoded_spans, candidates = video_decode_once.decode_scenes_and_keyframes(
        synthetic_mp4,
        per_scene_max=2,
    )
    assert decoded_spans
    assert candidates
    assert all(candidate.scene_ordinal >= 0 for candidate in candidates)
    assert all(candidate.width == 128 for candidate in candidates)


def test_video_decoders_reject_invalid_or_empty_containers() -> None:
    with pytest.raises(ValueError, match="BYTE_VIDEO_DECODE_FAILED"):
        video_preflight.preflight(b"not a video")
    assert video_scene_segmenter.segment(b"not a video") == []
    assert video_decode_once.decode_scenes_and_keyframes(b"not a video") == (
        [],
        [],
    )


def test_video_intake_persists_and_replaces_exact_index(
    synthetic_mp4: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        video_intake.video_ocr,
        "ocr_frame",
        lambda _pixels, *, blur_score: video_intake.video_ocr.OCRResult(
            text="Byte title",
            line_count=1,
            blur_score=blur_score,
            blur_rejected=False,
        ),
    )

    async def scenario() -> None:
        org_id = await _bootstrap_org()
        attachment_id = await _seed_attachment(org_id, len(synthetic_mp4))
        async with SessionLocal() as session:
            attachment = await session.get(ByteAttachment, attachment_id)
            assert attachment is not None
            first = await video_intake.ingest(
                session,
                attachment=attachment,
                video_bytes=synthetic_mp4,
            )
            await session.commit()
        async with SessionLocal() as session:
            attachment = await session.get(ByteAttachment, attachment_id)
            assert attachment is not None
            second = await video_intake.ingest(
                session,
                attachment=attachment,
                video_bytes=synthetic_mp4,
            )
            await session.commit()
        assert first.ok and second.ok
        assert second.scenes >= 1
        assert second.keyframes >= 1
        assert second.chapters >= 1
        assert second.duration_ms > 0

        async with SessionLocal() as session:
            scenes = list(
                (
                    await session.execute(
                        select(ByteVideoScene).where(
                            ByteVideoScene.attachment_id == attachment_id
                        )
                    )
                ).scalars()
            )
            keyframes = list(
                (
                    await session.execute(
                        select(ByteVideoKeyframe).where(
                            ByteVideoKeyframe.attachment_id == attachment_id
                        )
                    )
                ).scalars()
            )
            chapters = list(
                (
                    await session.execute(
                        select(ByteVideoChapter).where(
                            ByteVideoChapter.attachment_id == attachment_id
                        )
                    )
                ).scalars()
            )
            fingerprints = list(
                (
                    await session.execute(
                        select(ByteFrameFingerprint).where(
                            ByteFrameFingerprint.org_id == org_id,
                            ByteFrameFingerprint.attachment_id == attachment_id,
                        )
                    )
                ).scalars()
            )
            assert len(scenes) == second.scenes
            assert len(keyframes) == second.keyframes
            assert len(chapters) == second.chapters
            assert len(fingerprints) <= second.keyframes
            assert all(scene.summary_cipher for scene in scenes)
            assert any(chapter.summary_cipher for chapter in chapters)
            assert "motion" in decrypt_text(scenes[0].summary_cipher)
            assert all(keyframe.bytes_uri.startswith("data:image/jpeg;base64,") for keyframe in keyframes)
        await engine.dispose()

    asyncio.run(scenario())


def test_video_intake_handles_bad_bytes_and_summary_bands() -> None:
    async def scenario() -> None:
        org_id = await _bootstrap_org()
        attachment_id = await _seed_attachment(org_id, 11)
        async with SessionLocal() as session:
            attachment = await session.get(ByteAttachment, attachment_id)
            assert attachment is not None
            result = await video_intake.ingest(
                session,
                attachment=attachment,
                video_bytes=b"not a video",
            )
        assert result.ok is False
        assert result.skipped_reason == "preflight_failed"
        await engine.dispose()

    asyncio.run(scenario())
    low = video_intake._scene_summary(
        video_scene_segmenter.SceneSpan(0, 0, 1000, 0.1, 0.1),
        ["  title   text  "],
    )
    medium = video_intake._scene_summary(
        video_scene_segmenter.SceneSpan(1, 1000, 2000, 0.3, 0.4),
        [],
    )
    high = video_intake._scene_summary(
        video_scene_segmenter.SceneSpan(2, 2000, 3000, 0.8, 0.9),
        [],
    )
    assert "low motion" in low and 'on-screen text: "title text"' in low
    assert "medium motion" in medium
    assert "high motion" in high
