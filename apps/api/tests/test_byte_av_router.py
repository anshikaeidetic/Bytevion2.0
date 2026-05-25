from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest
from byte_api.byte_av_router import gate, route
from byte_api.config import get_settings
from byte_api.db import SessionLocal, engine, init_db
from byte_api.models import Base, ByteAttachment, ByteOptimizationSettings, Organization


def _bootstrap() -> tuple[int, Organization, ByteOptimizationSettings]:
    async def setup() -> tuple[int, Organization, ByteOptimizationSettings]:
        await init_db()
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with SessionLocal() as session:
            org = Organization(name=f"test-{uuid4().hex[:8]}", slug=f"test-{uuid4().hex[:8]}")
            session.add(org)
            await session.commit()
            await session.refresh(org)
            settings_row = ByteOptimizationSettings(org_id=org.id)
            session.add(settings_row)
            await session.commit()
            await session.refresh(settings_row)
            return int(org.id), org, settings_row

    return asyncio.run(setup())


def _audio_attachment(org_id: int) -> ByteAttachment:
    return ByteAttachment(id=uuid4().hex, org_id=org_id, file_kind="audio", mime_type="audio/mpeg")


def _video_attachment(org_id: int) -> ByteAttachment:
    return ByteAttachment(id=uuid4().hex, org_id=org_id, file_kind="video", mime_type="video/mp4")


def test_kill_switch_blocks_when_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BYTE_MEDIA_PIPELINE_ENABLED", "0")
    get_settings.cache_clear()
    _, org, settings_row = _bootstrap()

    async def go() -> None:
        async with SessionLocal() as session:
            enabled, reason = await gate(session, org=org, settings_row=settings_row)
            assert enabled is False
            assert reason == "kill_switch_off"

    asyncio.run(go())


def test_org_override_on_bypasses_kill_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BYTE_MEDIA_PIPELINE_ENABLED", "0")
    get_settings.cache_clear()
    _, org, settings_row = _bootstrap()
    org.media_pipeline_override = "on"

    async def go() -> None:
        async with SessionLocal() as session:
            enabled, reason = await gate(session, org=org, settings_row=settings_row)
            assert enabled is True
            assert reason == "org_override_on"

    asyncio.run(go())


def test_org_override_off_blocks_even_when_kill_switch_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BYTE_MEDIA_PIPELINE_ENABLED", "1")
    get_settings.cache_clear()
    _, org, settings_row = _bootstrap()
    org.media_pipeline_override = "off"

    async def go() -> None:
        async with SessionLocal() as session:
            enabled, reason = await gate(session, org=org, settings_row=settings_row)
            assert enabled is False
            assert reason == "org_override_off"

    asyncio.run(go())


def test_all_features_off_blocks_even_when_kill_switch_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BYTE_MEDIA_PIPELINE_ENABLED", "1")
    get_settings.cache_clear()
    _, org, settings_row = _bootstrap()
    for name in (
        "voice_silence_gate_enabled",
        "voice_segment_reuse_enabled",
        "voice_embed_rag_enabled",
        "voice_rescore_enabled",
        "voice_confidence_gate_enabled",
        "video_scene_segmenter_enabled",
        "video_chapter_index_enabled",
        "video_keyframe_gate_enabled",
        "video_transcript_router_enabled",
        "video_token_compactor_enabled",
        "av_provider_arbitrage_enabled",
        "av_dominance_probe_enabled",
    ):
        setattr(settings_row, name, False)

    async def go() -> None:
        async with SessionLocal() as session:
            enabled, reason = await gate(session, org=org, settings_row=settings_row)
            assert enabled is False
            assert reason == "all_features_off"

    asyncio.run(go())


def test_route_classifies_modality(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BYTE_MEDIA_PIPELINE_ENABLED", "1")
    get_settings.cache_clear()
    org_id, org, settings_row = _bootstrap()

    async def go() -> None:
        async with SessionLocal() as session:
            plan = await route(session, org=org, settings_row=settings_row, attachments=[_audio_attachment(org_id)], prompt_text="transcribe this")
            assert plan.enabled is True
            assert plan.modality == "audio"

            plan = await route(session, org=org, settings_row=settings_row, attachments=[_video_attachment(org_id)], prompt_text="summarize this video")
            assert plan.enabled is True
            assert plan.modality == "video"

            plan = await route(session, org=org, settings_row=settings_row, attachments=[_audio_attachment(org_id), _video_attachment(org_id)], prompt_text="combined media")
            assert plan.enabled is True
            assert plan.modality == "mixed"

            plan = await route(session, org=org, settings_row=settings_row, attachments=[], prompt_text="text only")
            assert plan.enabled is False
            assert plan.reason == "no_media_attachment"

    asyncio.run(go())
