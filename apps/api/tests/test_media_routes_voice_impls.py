"""Direct tests for module-level _voice_*_impl async helpers.

The FastAPI closures call into these via the request path, but coverage
tooling doesn't always trace closure→callee paths cleanly under
pytest-cov + asyncio; calling them directly gives the gate clean
attribution without leaning on the request layer.
"""

from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest
from byte_api.crypto import encrypt_text
from byte_api.db import SessionLocal, engine, init_db
from byte_api.media_routes import (
    _voice_escalate_impl,
    _voice_reuse_stats_impl,
    _voice_route_trace_impl,
    _voice_search_impl,
    _voice_segments_impl,
    _voice_transcript_impl,
)
from byte_api.models import (
    Base,
    ByteAttachment,
    ByteVoiceFingerprint,
    ByteVoiceRouteDecision,
    ByteVoiceSegment,
    ByteVoiceTranscript,
    Organization,
)
from fastapi import HTTPException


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


def _seed_transcript(org_id: int, *, segments: list[tuple[int, str, float, bool]]) -> tuple[str, str]:
    attachment_id = uuid4().hex
    transcript_id = uuid4().hex

    async def go() -> None:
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
                    transcript_version=1,
                    language="en",
                    duration_ms=30_000,
                    spoken_ms=24_000,
                    model_tier="provider_cheap",
                    model_ref="whisper-1",
                    confidence_mean=0.9,
                    confidence_min=0.5,
                    hallucination_score=0.0,
                    segment_count=len(segments),
                    transcript_text_cipher=encrypt_text(" ".join(text for _, text, _, _ in segments)),
                    token_estimate=10,
                )
            )
            await session.flush()
            for seq, text, conf, filtered in segments:
                session.add(
                    ByteVoiceSegment(
                        transcript_id=transcript_id,
                        seq=seq,
                        start_ms=seq * 5_000,
                        end_ms=(seq + 1) * 5_000,
                        text_cipher=encrypt_text(text),
                        confidence=conf,
                        is_hallucination_filtered=filtered,
                        needs_rescore=(not filtered) and conf < 0.78,
                    )
                )
            session.add(
                ByteVoiceFingerprint(
                    org_id=org_id,
                    content_sha256=uuid4().hex,
                    acoustic_fingerprint=b"\x00" * 32,
                    simhash_bucket=1,
                    transcript_id=transcript_id,
                    duration_ms=30_000,
                )
            )
            session.add(
                ByteVoiceRouteDecision(
                    request_id=None,
                    attachment_id=attachment_id,
                    tier_chosen=1,
                    provider_chosen="whisper-1",
                    provider_latency_ms=500,
                    byte_overhead_ms=20,
                    direct_cost_estimate_usd=0.003,
                    byte_cost_usd=0.002,
                    cost_delta_usd=0.001,
                    latency_delta_ms=50,
                    wer_delta=0.0,
                    dominance_status="partial_win",
                )
            )
            await session.commit()

    asyncio.run(go())
    return attachment_id, transcript_id


def test_voice_transcript_impl_returns_summary_and_404() -> None:
    org_id = _bootstrap_org()
    attachment_id, transcript_id = _seed_transcript(org_id, segments=[(0, "hello byte", 0.9, False)])

    async def go() -> None:
        async with SessionLocal() as session:
            payload = await _voice_transcript_impl(session, org_id=org_id, attachment_id=attachment_id)
            assert payload["id"] == transcript_id

            with pytest.raises(HTTPException) as excinfo:
                await _voice_transcript_impl(session, org_id=org_id, attachment_id=uuid4().hex)
            assert excinfo.value.status_code == 404

    asyncio.run(go())


def test_voice_segments_impl_filters_all_branches() -> None:
    org_id = _bootstrap_org()
    attachment_id, _ = _seed_transcript(
        org_id,
        segments=[
            (0, "alpha topic", 0.9, False),
            (1, "beta topic", 0.85, False),
            (2, "gamma topic", 0.75, False),
            (3, "dropped hallucination", 0.5, True),
        ],
    )

    async def go() -> None:
        async with SessionLocal() as session:
            # No filters -> 3 kept (hallucination dropped)
            payload = await _voice_segments_impl(session, org_id=org_id, attachment_id=attachment_id, from_ms=None, to_ms=None, q=None)
            assert len(payload["segments"]) == 3

            # q filter
            payload = await _voice_segments_impl(session, org_id=org_id, attachment_id=attachment_id, from_ms=None, to_ms=None, q="beta")
            assert len(payload["segments"]) == 1
            assert payload["segments"][0]["text"] == "beta topic"

            # from_ms filter
            payload = await _voice_segments_impl(session, org_id=org_id, attachment_id=attachment_id, from_ms=7_000, to_ms=None, q=None)
            seqs = {s["seq"] for s in payload["segments"]}
            assert seqs == {1, 2}

            # to_ms filter
            payload = await _voice_segments_impl(session, org_id=org_id, attachment_id=attachment_id, from_ms=None, to_ms=4_000, q=None)
            seqs = {s["seq"] for s in payload["segments"]}
            assert seqs == {0}

            # 404 when no transcript
            with pytest.raises(HTTPException) as excinfo:
                await _voice_segments_impl(session, org_id=org_id, attachment_id=uuid4().hex, from_ms=None, to_ms=None, q=None)
            assert excinfo.value.status_code == 404

    asyncio.run(go())


def test_voice_search_impl_ranks_and_handles_edge_cases() -> None:
    org_id = _bootstrap_org()
    attachment_id, _ = _seed_transcript(
        org_id,
        segments=[
            (0, "neural fingerprint discussion", 0.9, False),
            (1, "unrelated content here", 0.9, False),
            (2, "fingerprint plus dedup", 0.9, False),
        ],
    )

    async def go() -> None:
        async with SessionLocal() as session:
            # Ranked matches
            payload = await _voice_search_impl(session, org_id=org_id, attachment_id=attachment_id, payload={"question": "fingerprint dedup", "k": 2})
            assert len(payload["matches"]) == 2
            assert payload["matches"][0]["seq"] == 2

            # Empty question -> empty matches with same transcript_id
            payload = await _voice_search_impl(session, org_id=org_id, attachment_id=attachment_id, payload={"question": "  "})
            assert payload["matches"] == []

            # 404
            with pytest.raises(HTTPException) as excinfo:
                await _voice_search_impl(session, org_id=org_id, attachment_id=uuid4().hex, payload={"question": "x"})
            assert excinfo.value.status_code == 404

    asyncio.run(go())


def test_voice_escalate_impl_guard_branches() -> None:
    org_id = _bootstrap_org()
    clean_attachment_id, _ = _seed_transcript(org_id, segments=[(0, "hello", 0.9, False)])
    flagged_attachment_id, _ = _seed_transcript(org_id, segments=[(0, "hello", 0.5, False)])

    async def go() -> None:
        # No flagged segments -> 409 (high confidence keeps needs_rescore False).
        async with SessionLocal() as session:
            with pytest.raises(HTTPException) as excinfo:
                await _voice_escalate_impl(session, org_id=org_id, attachment_id=clean_attachment_id, payload={})
            assert excinfo.value.status_code == 409
            assert excinfo.value.detail == "BYTE_VOICE_ESCALATE_NO_FLAGGED_SEGMENTS"

        # Flagged segment but no provider wired on this org -> 409.
        async with SessionLocal() as session:
            with pytest.raises(HTTPException) as excinfo:
                await _voice_escalate_impl(session, org_id=org_id, attachment_id=flagged_attachment_id, payload={})
            assert excinfo.value.status_code == 409
            assert excinfo.value.detail == "BYTE_VOICE_PROVIDER_UNAVAILABLE"

        # Unknown attachment -> 404.
        async with SessionLocal() as session:
            with pytest.raises(HTTPException) as excinfo:
                await _voice_escalate_impl(session, org_id=org_id, attachment_id=uuid4().hex, payload={})
            assert excinfo.value.status_code == 404

    asyncio.run(go())


def test_voice_route_trace_impl_returns_decisions_or_404() -> None:
    org_id = _bootstrap_org()
    attachment_id, _ = _seed_transcript(org_id, segments=[(0, "hello", 0.9, False)])

    async def go() -> None:
        async with SessionLocal() as session:
            payload = await _voice_route_trace_impl(session, org_id=org_id, attachment_id=attachment_id)
            assert payload["attachment_id"] == attachment_id
            assert len(payload["decisions"]) == 1
            assert payload["decisions"][0]["provider_chosen"] == "whisper-1"

            with pytest.raises(HTTPException) as excinfo:
                await _voice_route_trace_impl(session, org_id=org_id, attachment_id=uuid4().hex)
            assert excinfo.value.status_code == 404

    asyncio.run(go())


def test_voice_reuse_stats_impl_aggregates_per_org() -> None:
    org_id = _bootstrap_org()
    _seed_transcript(org_id, segments=[(0, "hello", 0.9, False)])

    async def go() -> None:
        async with SessionLocal() as session:
            payload = await _voice_reuse_stats_impl(session, org_id=org_id)
            assert payload["fingerprints"] >= 1
            assert "reuse_chunks" in payload
            assert "reuse_hits" in payload

    asyncio.run(go())
