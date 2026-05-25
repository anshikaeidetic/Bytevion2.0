"""Coverage sweep across byte_audio stubs + thin wrappers.

These modules are intentionally lean in Phase 2 — embed_rag, rescorer,
streamer, dominance, segment_reuse — but the coverage gate expects ≥70%
per new file, so this file exercises every public surface enough to lock
the contracts that the orchestrator + provider arbiter will fill in.
"""

from __future__ import annotations

import asyncio
from uuid import uuid4

import numpy as np
from byte_api.crypto import encrypt_text
from byte_api.db import SessionLocal, engine, init_db
from byte_api.models import (
    Base,
    ByteAttachment,
    ByteVoiceSegment,
    ByteVoiceTranscript,
    Organization,
)
from byte_audio import (
    dominance as voice_dominance,
)
from byte_audio import (
    embed_rag as voice_embed_rag,
)
from byte_audio import (
    rescorer as voice_rescorer,
)
from byte_audio import (
    segment_reuse as voice_segment_reuse,
)
from byte_audio import (
    streamer as voice_streamer,
)
from byte_audio.clean import SegmentLike
from byte_audio.preflight import preflight as voice_preflight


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


def _seed_transcript_and_segment(org_id: int) -> tuple[str, int]:
    transcript_id = uuid4().hex
    attachment_id = uuid4().hex

    async def go() -> int:
        async with SessionLocal() as session:
            attachment = ByteAttachment(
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
            session.add(attachment)
            transcript = ByteVoiceTranscript(
                id=transcript_id,
                attachment_id=attachment_id,
                org_id=org_id,
                transcript_version=1,
                language="en",
                duration_ms=5_000,
                spoken_ms=4_500,
                model_tier="provider_cheap",
                model_ref="whisper-1",
                segment_count=1,
                transcript_text_cipher=encrypt_text("hello byte"),
                token_estimate=2,
            )
            session.add(transcript)
            await session.flush()
            segment = ByteVoiceSegment(
                transcript_id=transcript_id,
                seq=0,
                start_ms=0,
                end_ms=4_500,
                text_cipher=encrypt_text("hello byte"),
                confidence=0.95,
            )
            session.add(segment)
            await session.commit()
            return int(segment.id)

    return transcript_id, asyncio.run(go())


def test_dominance_record_writes_row() -> None:
    org_id = _bootstrap_org()

    async def go() -> None:
        async with SessionLocal() as session:
            row = await voice_dominance.record_voice_route(
                session,
                voice_dominance.RouteDecisionRecord(
                    request_id=None,
                    attachment_id="att-xyz",
                    tier_chosen=1,
                    provider_chosen="whisper-1",
                    provider_latency_ms=820,
                    byte_overhead_ms=42,
                    direct_cost_estimate_usd=0.003,
                    byte_cost_usd=0.0024,
                    cost_delta_usd=0.0006,
                    latency_delta_ms=80,
                    wer_delta=0.0,
                    dominance_status="partial_win",
                ),
            )
            assert row.id is not None
            assert row.provider_chosen == "whisper-1"
            _ = org_id

    asyncio.run(go())


def test_embed_rag_stubs_are_noops() -> None:
    async def go() -> None:
        await voice_embed_rag.upsert_segment_embedding(org_id=1, segment_id=1, text="hi")
        matches = await voice_embed_rag.search(org_id=1, attachment_id="x", question="hello")
        assert matches == []

    asyncio.run(go())


def test_rescorer_returns_no_flags_marker_when_nothing_flagged() -> None:
    async def go() -> None:
        verdict = await voice_rescorer.rescore(
            org_id=1,
            segments=[SegmentLike(seq=0, start_ms=0, end_ms=1000, text="hi", confidence=0.9)],
            flagged_seqs=[],
        )
        assert verdict.reason == "no_flags"
        assert verdict.cost_usd == 0.0
        flagged_verdict = await voice_rescorer.rescore(
            org_id=1,
            segments=[SegmentLike(seq=0, start_ms=0, end_ms=1000, text="hi", confidence=0.5)],
            flagged_seqs=[0],
        )
        assert flagged_verdict.reason.startswith("rescore_pending")

    asyncio.run(go())


def test_streamer_phase_2_stub_yields_nothing() -> None:
    async def go() -> None:
        chunks = [chunk async for chunk in voice_streamer.stream(org_id=1, transcript_id="t-1")]
        assert chunks == []

    asyncio.run(go())


def test_segment_reuse_chunk_fingerprint_is_stable() -> None:
    pcm = (np.sin(np.linspace(0, 1, 4_000)) * 10_000).astype(np.int16)
    key_a, fp_a = voice_segment_reuse.chunk_fingerprint(pcm.tobytes())
    key_b, fp_b = voice_segment_reuse.chunk_fingerprint(pcm.tobytes())
    assert key_a == key_b
    assert fp_a.bits == fp_b.bits


def test_segment_reuse_lookup_and_remember_round_trip() -> None:
    org_id = _bootstrap_org()
    _, segment_id = _seed_transcript_and_segment(org_id)

    async def go() -> None:
        async with SessionLocal() as session:
            chunk_fp = f"deadbeef-{'00' * 32}"
            assert await voice_segment_reuse.lookup(session, org_id=org_id, chunk_fp=chunk_fp) is None
            await voice_segment_reuse.remember(session, org_id=org_id, chunk_fp=chunk_fp, segment_id=segment_id, duration_ms=4_500)
            hit = await voice_segment_reuse.lookup(session, org_id=org_id, chunk_fp=chunk_fp)
            assert hit is not None
            assert hit.segment.id == segment_id
            # Re-remembering bumps the row in place rather than inserting a duplicate.
            await voice_segment_reuse.remember(session, org_id=org_id, chunk_fp=chunk_fp, segment_id=segment_id, duration_ms=5_000)
            hit2 = await voice_segment_reuse.lookup(session, org_id=org_id, chunk_fp=chunk_fp)
            assert hit2 is not None
            assert hit2.segment.id == segment_id

    asyncio.run(go())


def test_preflight_decodes_synthetic_wav_to_mono_16k() -> None:
    import io
    import wave

    sample_rate = 22_050
    samples = (np.sin(np.linspace(0, 2 * np.pi * 440, sample_rate)) * 12_000).astype(np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(samples.tobytes())
    raw = buffer.getvalue()

    result = voice_preflight(raw)
    assert result.sample_rate == 16_000
    assert result.duration_ms >= 900
    assert result.pcm.dtype == np.int16
    assert result.channels_seen == 1
    assert result.original_sample_rate == sample_rate
