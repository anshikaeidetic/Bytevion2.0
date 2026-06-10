"""`video_transcript_router_enabled` gates the video->audio demux inside
attachments._transcribe_background (new-pipeline branch).

Flag on (default) -> demux runs and feeds the voice intake.
Flag off          -> demux + voice ingest are skipped; the visual pipeline still runs.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from uuid import uuid4

import pytest
from byte_api import attachments as attachments_mod
from byte_api.db import SessionLocal, engine, init_db
from byte_api.models import Base, ByteAttachment, ByteOptimizationSettings, Organization


def _bootstrap_org() -> int:
    async def setup() -> int:
        await init_db()
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with SessionLocal() as session:
            org = Organization(name=f"gate-{uuid4().hex[:8]}", slug=f"gate-{uuid4().hex[:8]}")
            session.add(org)
            await session.commit()
            await session.refresh(org)
            return int(org.id)

    return asyncio.run(setup())


def _seed_attachment(org_id: int, *, file_kind: str) -> str:
    attachment_id = uuid4().hex

    async def go() -> None:
        async with SessionLocal() as session:
            session.add(ByteAttachment(
                id=attachment_id, org_id=org_id, user_id="", filename=f"clip.{file_kind}",
                mime_type=f"{file_kind}/test", file_kind=file_kind, size_bytes=64,
                content_sha256=uuid4().hex, status="extracting",
            ))
            await session.commit()

    asyncio.run(go())
    return attachment_id


def _set_transcript_router_flag(org_id: int, enabled: bool) -> None:
    async def go() -> None:
        async with SessionLocal() as session:
            session.add(ByteOptimizationSettings(org_id=org_id, video_transcript_router_enabled=enabled))
            await session.commit()

    asyncio.run(go())


def _run_transcribe(monkeypatch: pytest.MonkeyPatch, attachment_id: str, filename: str) -> dict[str, list]:
    """Drive _transcribe_background with the media pipeline forced on and the
    intakes/demux stubbed + spied."""
    spies: dict[str, list] = {"video": [], "voice": [], "demux": []}

    monkeypatch.setattr(attachments_mod, "get_settings", lambda: SimpleNamespace(media_pipeline_enabled=True))

    async def fake_video_ingest(session, *, attachment, video_bytes):
        spies["video"].append(attachment.id)
        return SimpleNamespace(ok=True, skipped_reason="")

    async def fake_voice_ingest(session, *, attachment, audio_bytes):
        spies["voice"].append(audio_bytes)
        return SimpleNamespace(ok=True, skipped_reason="", transcript_id=uuid4().hex)

    def fake_demux(data):
        spies["demux"].append(len(data))
        return SimpleNamespace(wav_bytes=b"byte-fake-wav", sample_rate=16_000, duration_ms=1_000)

    monkeypatch.setattr("byte_video.intake.ingest", fake_video_ingest)
    monkeypatch.setattr("byte_audio.intake.ingest", fake_voice_ingest)
    monkeypatch.setattr("byte_video.transcript_router.demux_audio", fake_demux)

    asyncio.run(attachments_mod._transcribe_background(attachment_id, filename, b"fake-container-bytes"))
    return spies


def _attachment_status(attachment_id: str) -> str:
    async def go() -> str:
        async with SessionLocal() as session:
            record = await session.get(ByteAttachment, attachment_id)
            return str(record.status)

    return asyncio.run(go())


def test_video_demux_runs_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    org_id = _bootstrap_org()
    attachment_id = _seed_attachment(org_id, file_kind="video")

    spies = _run_transcribe(monkeypatch, attachment_id, "clip.mp4")

    assert spies["video"] == [attachment_id]
    assert spies["demux"] == [len(b"fake-container-bytes")]
    assert spies["voice"] == [b"byte-fake-wav"]  # the demuxed WAV reaches the voice intake
    assert _attachment_status(attachment_id) == "ready"


def test_video_demux_skipped_when_transcript_router_flag_off(monkeypatch: pytest.MonkeyPatch) -> None:
    org_id = _bootstrap_org()
    _set_transcript_router_flag(org_id, False)
    attachment_id = _seed_attachment(org_id, file_kind="video")

    spies = _run_transcribe(monkeypatch, attachment_id, "clip.mp4")

    # Visual pipeline still runs; demux + voice ingest are gated off.
    assert spies["video"] == [attachment_id]
    assert spies["demux"] == []
    assert spies["voice"] == []
    assert _attachment_status(attachment_id) == "ready"


def test_audio_intake_unaffected_by_transcript_router_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    org_id = _bootstrap_org()
    _set_transcript_router_flag(org_id, False)
    attachment_id = _seed_attachment(org_id, file_kind="audio")

    spies = _run_transcribe(monkeypatch, attachment_id, "note.wav")

    # Plain audio never demuxes and routes straight into the voice intake.
    assert spies["video"] == []
    assert spies["demux"] == []
    assert spies["voice"] == [b"fake-container-bytes"]
    assert _attachment_status(attachment_id) == "ready"
