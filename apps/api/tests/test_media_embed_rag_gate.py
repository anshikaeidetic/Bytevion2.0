"""`voice_embed_rag_enabled` gates the dense re-rank blend at BOTH search call sites
(voice search + video segment_search).

Flag on  -> blended scores can rise above the lexical floor (deterministic stub embedder).
Flag off -> the pure-lexical path is byte-identical and the embedder is never consulted.
"""

from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest
from byte_api.crypto import encrypt_text
from byte_api.db import SessionLocal, engine, init_db
from byte_api.media_routes import _video_segment_search_impl, _voice_search_impl
from byte_api.models import (
    Base,
    ByteAttachment,
    ByteOptimizationSettings,
    ByteVideoChapter,
    ByteVideoKeyframe,
    ByteVideoScene,
    ByteVoiceSegment,
    ByteVoiceTranscript,
    Organization,
)


def _bootstrap_org() -> int:
    async def setup() -> int:
        await init_db()
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with SessionLocal() as session:
            org = Organization(name=f"rag-{uuid4().hex[:8]}", slug=f"rag-{uuid4().hex[:8]}")
            session.add(org)
            await session.commit()
            await session.refresh(org)
            return int(org.id)

    return asyncio.run(setup())


def _set_embed_rag_flag(org_id: int, enabled: bool) -> None:
    async def go() -> None:
        async with SessionLocal() as session:
            session.add(ByteOptimizationSettings(org_id=org_id, voice_embed_rag_enabled=enabled))
            await session.commit()

    asyncio.run(go())


def _seed_voice(org_id: int) -> str:
    attachment_id = uuid4().hex

    async def go() -> None:
        async with SessionLocal() as session:
            session.add(ByteAttachment(
                id=attachment_id, org_id=org_id, user_id="", filename="byte.wav", mime_type="audio/wav",
                file_kind="audio", size_bytes=1024, content_sha256=uuid4().hex, status="ready",
            ))
            transcript_id = uuid4().hex
            session.add(ByteVoiceTranscript(
                id=transcript_id, attachment_id=attachment_id, org_id=org_id, transcript_version=1,
                language="en", duration_ms=10_000, spoken_ms=9_000, model_tier="provider_cheap",
                model_ref="byte-voice-model", segment_count=2,
                transcript_text_cipher=encrypt_text("routing tokens explained fully routing budget"),
                token_estimate=8,
            ))
            await session.flush()
            for seq, text in ((0, "routing tokens explained fully"), (1, "routing budget")):
                session.add(ByteVoiceSegment(
                    transcript_id=transcript_id, seq=seq, start_ms=seq * 1_000, end_ms=(seq + 1) * 1_000,
                    text_cipher=encrypt_text(text), confidence=0.9,
                ))
            await session.commit()

    asyncio.run(go())
    return attachment_id


def _seed_video(org_id: int) -> str:
    attachment_id = uuid4().hex

    async def go() -> None:
        async with SessionLocal() as session:
            session.add(ByteAttachment(
                id=attachment_id, org_id=org_id, user_id="", filename="byte.mp4", mime_type="video/mp4",
                file_kind="video", size_bytes=4096, content_sha256=uuid4().hex, status="ready",
            ))
            scene = ByteVideoScene(attachment_id=attachment_id, ordinal=0, start_ms=0, end_ms=10_000, mean_motion=0.1, peak_motion=0.2, keyframe_count=1)
            session.add(scene)
            await session.flush()
            session.add(ByteVideoChapter(
                attachment_id=attachment_id, ordinal=0, start_ms=0, end_ms=10_000,
                title="routing overview", summary_cipher="", prefix_hash="",
            ))
            session.add(ByteVideoKeyframe(
                attachment_id=attachment_id, scene_id=int(scene.id), frame_index=0, timestamp_ms=2_000,
                bytes_uri="", phash_8x8="00", dhash_8x8="00",
                ocr_text_cipher=encrypt_text("tokens dashboard"), caption_cipher="",
            ))
            await session.commit()

    asyncio.run(go())
    return attachment_id


def _stub_embedder(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Deterministic dense vectors: any text containing 'budget' or 'dashboard' aligns
    with the query vector; everything else is orthogonal."""
    calls = {"available": 0, "embed": 0}

    def fake_available() -> bool:
        calls["available"] += 1
        return True

    def fake_embed_query(text: str) -> list[float]:
        return [1.0, 0.0]

    def fake_embed_segments(texts: list[str]) -> list[list[float]]:
        calls["embed"] += 1
        return [[1.0, 0.0] if ("budget" in text or "dashboard" in text) else [0.0, 1.0] for text in texts]

    monkeypatch.setattr("byte_rag.embedder.available", fake_available)
    monkeypatch.setattr("byte_audio.embed_rag.embed_query", fake_embed_query)
    monkeypatch.setattr("byte_audio.embed_rag.embed_segments", fake_embed_segments)
    return calls


def test_voice_search_blends_dense_scores_when_flag_on(monkeypatch: pytest.MonkeyPatch) -> None:
    org_id = _bootstrap_org()
    attachment_id = _seed_voice(org_id)
    calls = _stub_embedder(monkeypatch)

    async def go() -> dict:
        async with SessionLocal() as session:
            return await _voice_search_impl(session, org_id=org_id, attachment_id=attachment_id, payload={"question": "routing tokens", "k": 4})

    payload = asyncio.run(go())
    scores = {match["seq"]: match["score"] for match in payload["matches"]}
    # seq 0 matches both terms lexically (1.0) and stays at its lexical floor.
    assert scores[0] == 1.0
    # seq 1 ("routing budget") is lexically 0.5 but its stub vector aligns with the
    # query -> blended max(0.5, 0.5*0.5 + 0.5*1.0) = 0.75.
    assert scores[1] == 0.75
    assert calls["embed"] >= 1


def test_voice_search_flag_off_is_pure_lexical_and_skips_embedder(monkeypatch: pytest.MonkeyPatch) -> None:
    org_id = _bootstrap_org()
    attachment_id = _seed_voice(org_id)
    _set_embed_rag_flag(org_id, False)
    calls = _stub_embedder(monkeypatch)

    async def go() -> dict:
        async with SessionLocal() as session:
            return await _voice_search_impl(session, org_id=org_id, attachment_id=attachment_id, payload={"question": "routing tokens", "k": 4})

    payload = asyncio.run(go())
    scores = {match["seq"]: match["score"] for match in payload["matches"]}
    assert scores[0] == 1.0
    assert scores[1] == 0.5  # pure lexical, byte-identical
    assert calls["available"] == 0
    assert calls["embed"] == 0


def test_video_segment_search_blends_dense_scores_when_flag_on(monkeypatch: pytest.MonkeyPatch) -> None:
    org_id = _bootstrap_org()
    attachment_id = _seed_video(org_id)
    calls = _stub_embedder(monkeypatch)

    async def go() -> dict:
        async with SessionLocal() as session:
            return await _video_segment_search_impl(session, org_id=org_id, attachment_id=attachment_id, payload={"question": "routing tokens", "k": 4})

    payload = asyncio.run(go())
    by_kind = {match["kind"]: match for match in payload["matches"]}
    # Keyframe OCR "tokens dashboard": lexical 0.5, dense-aligned -> 0.75 and ranked first.
    assert by_kind["keyframe"]["score"] == 0.75
    # Chapter "routing overview": lexical 0.5, orthogonal vector -> floor preserved at 0.5.
    assert by_kind["chapter"]["score"] == 0.5
    assert payload["matches"][0]["kind"] == "keyframe"
    assert calls["embed"] >= 1


def test_video_segment_search_flag_off_is_pure_lexical_and_skips_embedder(monkeypatch: pytest.MonkeyPatch) -> None:
    org_id = _bootstrap_org()
    attachment_id = _seed_video(org_id)
    _set_embed_rag_flag(org_id, False)
    calls = _stub_embedder(monkeypatch)

    async def go() -> dict:
        async with SessionLocal() as session:
            return await _video_segment_search_impl(session, org_id=org_id, attachment_id=attachment_id, payload={"question": "routing tokens", "k": 4})

    payload = asyncio.run(go())
    assert {match["score"] for match in payload["matches"]} == {0.5}
    assert calls["available"] == 0
    assert calls["embed"] == 0
