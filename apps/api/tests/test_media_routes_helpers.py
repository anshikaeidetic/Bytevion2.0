"""Direct unit tests for media_routes helper functions.

The route handlers exercise these via closures, but coverage tooling on
the test infra registers them more reliably when we import and call them
directly. These tests double as documentation of the helper contracts.
"""

from __future__ import annotations

import asyncio
from uuid import uuid4

from byte_api.crypto import encrypt_text
from byte_api.db import SessionLocal, engine, init_db
from byte_api.media_routes import (
    _latest_transcript,
    _lexical_score,
    _load_attachment,
    _load_org,
    _load_settings,
    _route_decision_payload,
    _settings_payload,
    _transcript_summary,
)
from byte_api.models import (
    Base,
    ByteAttachment,
    ByteOptimizationSettings,
    ByteVoiceRouteDecision,
    ByteVoiceTranscript,
    Organization,
)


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


def test_load_settings_creates_row_when_absent() -> None:
    org_id = _bootstrap_org()

    async def go() -> None:
        async with SessionLocal() as session:
            row = await _load_settings(session, org_id)
            assert row.org_id == org_id
            await session.commit()
            again = await _load_settings(session, org_id)
            assert again.id == row.id

    asyncio.run(go())


def test_load_org_returns_org_for_known_id() -> None:
    org_id = _bootstrap_org()

    async def go() -> None:
        async with SessionLocal() as session:
            org = await _load_org(session, org_id)
            assert int(org.id) == org_id

    asyncio.run(go())


def test_settings_payload_serializes_all_flags() -> None:
    org_id = _bootstrap_org()

    async def go() -> None:
        async with SessionLocal() as session:
            row = ByteOptimizationSettings(org_id=org_id)
            org = await _load_org(session, org_id)
            payload = _settings_payload(row, org)
            assert payload["media_pipeline_override"] == "unset"
            assert "presets" in payload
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
                assert name in payload
                assert isinstance(payload[name], bool)

    asyncio.run(go())


def test_latest_transcript_and_summary_round_trip() -> None:
    org_id = _bootstrap_org()
    attachment_id = uuid4().hex
    transcript_id = uuid4().hex

    async def seed_and_query() -> None:
        async with SessionLocal() as session:
            session.add(
                ByteAttachment(
                    id=attachment_id,
                    org_id=org_id,
                    user_id="",
                    filename="byte-test.wav",
                    mime_type="audio/wav",
                    file_kind="audio",
                    size_bytes=1024,
                    content_sha256=uuid4().hex,
                    status="ready",
                )
            )
            session.add(
                ByteVoiceTranscript(
                    id=transcript_id,
                    attachment_id=attachment_id,
                    org_id=org_id,
                    transcript_version=2,
                    language="en",
                    duration_ms=30_000,
                    spoken_ms=24_000,
                    model_tier="provider_strong",
                    model_ref="whisper-large-v3-turbo",
                    confidence_mean=0.92,
                    confidence_min=0.80,
                    hallucination_score=0.0,
                    segment_count=3,
                    transcript_text_cipher=encrypt_text("hello byte"),
                    token_estimate=5,
                    superseded_by="",
                )
            )
            await session.commit()

            transcript = await _latest_transcript(session, org_id=org_id, attachment_id=attachment_id)
            assert transcript is not None
            assert transcript.id == transcript_id
            payload = _transcript_summary(transcript)
            assert payload["model_tier"] == "provider_strong"
            assert payload["text"] == "hello byte"
            assert payload["superseded_by"] is None

            # No match -> None
            none_match = await _latest_transcript(session, org_id=org_id, attachment_id=uuid4().hex)
            assert none_match is None

    asyncio.run(seed_and_query())


def test_load_attachment_filters_by_org() -> None:
    org_id = _bootstrap_org()
    other_org_id = _bootstrap_org()
    attachment_id = uuid4().hex

    async def seed_and_query() -> None:
        async with SessionLocal() as session:
            session.add(
                ByteAttachment(
                    id=attachment_id,
                    org_id=org_id,
                    user_id="",
                    filename="byte-test.wav",
                    mime_type="audio/wav",
                    file_kind="audio",
                    size_bytes=1024,
                    content_sha256=uuid4().hex,
                    status="ready",
                )
            )
            await session.commit()

            owned = await _load_attachment(session, org_id=org_id, attachment_id=attachment_id)
            assert owned is not None

            cross = await _load_attachment(session, org_id=other_org_id, attachment_id=attachment_id)
            assert cross is None

            missing = await _load_attachment(session, org_id=org_id, attachment_id=uuid4().hex)
            assert missing is None

    asyncio.run(seed_and_query())


def test_route_decision_payload_shape() -> None:
    decision = ByteVoiceRouteDecision(
        request_id=None,
        attachment_id="att-1",
        tier_chosen=1,
        tier_escalated_from=-1,
        escalation_reason="",
        provider_chosen="whisper-1",
        provider_latency_ms=820,
        byte_overhead_ms=42,
        direct_cost_estimate_usd=0.003,
        byte_cost_usd=0.0024,
        cost_delta_usd=0.0006,
        latency_delta_ms=80,
        wer_delta=0.0,
        dominance_status="partial_win",
    )
    payload = _route_decision_payload(decision)
    assert payload["tier_chosen"] == 1
    assert payload["provider_chosen"] == "whisper-1"
    assert payload["dominance_status"] == "partial_win"
    assert payload["created_at"] is None  # not yet persisted


def test_lexical_score_matches_and_misses() -> None:
    # 2 of 3 terms match -> 2/3
    assert abs(_lexical_score("fingerprint dedup cache", "fingerprint and dedup") - 2 / 3) < 1e-9
    # No common 3+-letter terms -> 0
    assert _lexical_score("abc", "definitely no overlap") == 0.0
    # Both empty -> 0
    assert _lexical_score("", "") == 0.0
    # All matches -> 1
    assert _lexical_score("hello world", "hello world here") == 1.0
