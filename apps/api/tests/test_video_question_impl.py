"""Direct tests for _video_question_impl routing paths.

Covers:
- Tier 0 cache hit (no provider call)
- Tier 1 transcript-only (no frames uploaded, monkeypatched complete())
- 409 when no vision provider wired (Tier 2 fallback, empty org)
- 404 when attachment missing
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from uuid import uuid4

import pytest
from byte_api.crypto import encrypt_text
from byte_api.db import SessionLocal, engine, init_db
from byte_api.media_routes import _video_question_impl
from byte_api.models import (
    Base,
    ByteAttachment,
    ByteVideoScene,
    ByteVoiceTranscript,
    Organization,
)
from fastapi import HTTPException

# ---------------------------------------------------------------------------
# Fixtures helpers
# ---------------------------------------------------------------------------

def _bootstrap_org() -> int:
    async def setup() -> int:
        await init_db()
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with SessionLocal() as session:
            org = Organization(name=f"vq-{uuid4().hex[:8]}", slug=f"vq-{uuid4().hex[:8]}")
            session.add(org)
            await session.commit()
            await session.refresh(org)
            return int(org.id)

    return asyncio.run(setup())


def _seed_video_attachment(org_id: int) -> str:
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
                    size_bytes=8192,
                    content_sha256=uuid4().hex,
                    status="ready",
                )
            )
            await session.commit()

    asyncio.run(go())
    return attachment_id


def _seed_transcript(org_id: int, attachment_id: str, *, confidence: float = 0.92, text: str = "The speaker explains that silence is important.") -> str:
    transcript_id = uuid4().hex

    async def go() -> None:
        async with SessionLocal() as session:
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
                    confidence_mean=confidence,
                    confidence_min=0.7,
                    hallucination_score=0.0,
                    segment_count=2,
                    transcript_text_cipher=encrypt_text(text),
                    token_estimate=len(text) // 4,
                )
            )
            await session.commit()

    asyncio.run(go())
    return transcript_id


def _seed_low_motion_scene(org_id: int, attachment_id: str) -> None:
    async def go() -> None:
        async with SessionLocal() as session:
            session.add(
                ByteVideoScene(
                    attachment_id=attachment_id,
                    ordinal=0,
                    start_ms=0,
                    end_ms=30_000,
                    mean_motion=0.05,
                    peak_motion=0.10,
                    keyframe_count=2,
                )
            )
            await session.commit()

    asyncio.run(go())


# ---------------------------------------------------------------------------
# Fake provider objects
# ---------------------------------------------------------------------------

@dataclass
class _FakeProviderChoice:
    tier: int = 2
    provider_alias: str = "byte_test_vlm"
    provider_label: str = "test"
    adapter_profile: str = "BYTE_COMPATIBLE"
    base_url: str = "http://fake.local"
    secret_key: str = "sk-fake"
    model_ref: str = "byte-test-model"
    reason: str = "test"
    input_price_per_million: float = 1.0


@dataclass
class _FakeNativeResult:
    content: str = "The speaker emphasizes the role of silence in speech."
    usage: dict = None
    model: str = "byte-test-model"
    finish_reason: str = "stop"
    raw: dict = None

    def __post_init__(self):
        if self.usage is None:
            self.usage = {}
        if self.raw is None:
            self.raw = {}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_video_question_impl_404_when_attachment_missing() -> None:
    org_id = _bootstrap_org()

    async def go() -> None:
        async with SessionLocal() as session:
            with pytest.raises(HTTPException) as exc:
                await _video_question_impl(
                    session,
                    org_id=org_id,
                    attachment_id=uuid4().hex,
                    payload={"question": "what does the speaker say?"},
                )
            assert exc.value.status_code == 404

    asyncio.run(go())


def test_video_question_impl_400_when_question_empty() -> None:
    org_id = _bootstrap_org()
    attachment_id = _seed_video_attachment(org_id)

    async def go() -> None:
        async with SessionLocal() as session:
            with pytest.raises(HTTPException) as exc:
                await _video_question_impl(
                    session,
                    org_id=org_id,
                    attachment_id=attachment_id,
                    payload={"question": "  "},
                )
            assert exc.value.status_code == 400

    asyncio.run(go())


def test_video_question_impl_tier0_cache_hit(monkeypatch) -> None:
    """Second identical question on same attachment returns from cache (tier=0)."""
    org_id = _bootstrap_org()
    attachment_id = _seed_video_attachment(org_id)
    _seed_transcript(org_id, attachment_id)
    _seed_low_motion_scene(org_id, attachment_id)

    fake_choice = _FakeProviderChoice()
    call_count: dict[str, int] = {"n": 0}

    async def fake_choose(session, *, org_id, tier=2):
        return fake_choice

    async def fake_complete(payload, timeout_seconds=60.0):
        call_count["n"] += 1
        return _FakeNativeResult()

    monkeypatch.setattr("byte_image.provider_arb.choose", fake_choose)
    monkeypatch.setattr("byte_api.native_adapters.complete", fake_complete)

    async def go() -> None:
        question = f"what does the speaker say {uuid4().hex}"
        async with SessionLocal() as session:
            # First call — provider is hit.
            result1 = await _video_question_impl(session, org_id=org_id, attachment_id=attachment_id, payload={"question": question})
            assert result1["tier"] != 0
        # Second call with same question — should come from cache.
        async with SessionLocal() as session:
            result2 = await _video_question_impl(session, org_id=org_id, attachment_id=attachment_id, payload={"question": question})
            assert result2["tier"] == 0
            assert result2.get("cache_hit") is True
        # Provider called exactly once (for the first request).
        assert call_count["n"] == 1

    asyncio.run(go())


def test_video_question_impl_tier1_no_frames_uploaded(monkeypatch) -> None:
    """Tier 1 transcript-only routing: provider receives text, frames_uploaded=0."""
    org_id = _bootstrap_org()
    attachment_id = _seed_video_attachment(org_id)
    _seed_transcript(org_id, attachment_id, confidence=0.92, text="The speaker discusses byte engineering.")
    _seed_low_motion_scene(org_id, attachment_id)

    fake_choice = _FakeProviderChoice()
    received_payloads: list[dict] = []

    async def fake_choose(session, *, org_id, tier=2):
        return fake_choice

    async def fake_complete(payload, timeout_seconds=60.0):
        received_payloads.append(dict(payload))
        return _FakeNativeResult(content="Byte engineering is important.")

    monkeypatch.setattr("byte_image.provider_arb.choose", fake_choose)
    monkeypatch.setattr("byte_api.native_adapters.complete", fake_complete)

    async def go() -> dict:
        # Use a unique question to avoid cache from other tests.
        question = f"what does the speaker say about byte engineering {uuid4().hex}"
        async with SessionLocal() as session:
            return await _video_question_impl(
                session,
                org_id=org_id,
                attachment_id=attachment_id,
                payload={"question": question},
            )

    result = asyncio.run(go())

    assert result["frames_uploaded"] == 0, "Tier 1 must not upload any frames"
    assert result["tier"] == 1
    assert result["answer"] == "Byte engineering is important."

    # The complete() call must NOT contain byte_vision_images
    assert len(received_payloads) == 1
    assert "byte_vision_images" not in received_payloads[0], "Tier 1 must send text-only, no images"
    assert "Transcript:" in received_payloads[0]["messages"][0]["content"]


def test_video_question_impl_tier2_409_when_no_provider(monkeypatch) -> None:
    """When no vision provider is wired and transcript confidence is low, Tier 2 fires
    and hits an empty org — provider_arb.choose returns failure → 409."""
    org_id = _bootstrap_org()
    attachment_id = _seed_video_attachment(org_id)
    # Low confidence → router selects Tier 2
    _seed_transcript(org_id, attachment_id, confidence=0.50, text="barely audible content")
    _seed_low_motion_scene(org_id, attachment_id)

    from byte_image.provider_arb import ImageProviderFailure

    async def fake_choose_fail(session, *, org_id, tier=2):
        return ImageProviderFailure(reason="BYTE_NO_VISION_PROVIDER")

    monkeypatch.setattr("byte_image.provider_arb.choose", fake_choose_fail)

    async def go() -> None:
        question = f"describe what is visible on screen {uuid4().hex}"
        async with SessionLocal() as session:
            with pytest.raises(HTTPException) as exc:
                await _video_question_impl(session, org_id=org_id, attachment_id=attachment_id, payload={"question": question})
            assert exc.value.status_code == 409

    asyncio.run(go())
