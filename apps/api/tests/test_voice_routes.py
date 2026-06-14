from __future__ import annotations

import asyncio
from dataclasses import dataclass
from uuid import uuid4

import pytest
from byte_api.app import create_app
from byte_api.crypto import encrypt_text
from byte_api.db import SessionLocal
from byte_api.models import (
    ByteAttachment,
    ByteRequest,
    ByteUser,
    ByteVoiceFingerprint,
    ByteVoiceRouteDecision,
    ByteVoiceSegment,
    ByteVoiceTranscript,
)
from fastapi.testclient import TestClient
from sqlalchemy import select


def _signup(client: TestClient) -> tuple[dict[str, str], str, int]:
    suffix = uuid4().hex[:10]
    email = f"owner-{suffix}@byte.local"
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": email, "password": "Byte-password-123", "org_name": f"Byte Org {suffix}"},
    )
    assert response.status_code == 200
    body = response.json()

    async def lookup() -> int:
        async with SessionLocal() as session:
            user = (await session.execute(select(ByteUser).where(ByteUser.email == email))).scalar_one()
            return int(user.org_id)

    org_id = asyncio.run(lookup())
    return {"Authorization": f"Bearer {body['access_token']}"}, email, org_id


def _seed_transcript(*, org_id: int, segments: list[tuple[int, str, float]]) -> tuple[str, str]:
    """Insert a ByteAttachment + ByteVoiceTranscript + ByteVoiceSegment rows."""

    attachment_id = uuid4().hex
    transcript_id = uuid4().hex

    async def go() -> None:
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
                duration_ms=30_000,
                spoken_ms=24_000,
                model_tier="provider_cheap",
                model_ref="whisper-1",
                wer_estimate=0.0,
                confidence_mean=0.92,
                confidence_min=0.80,
                hallucination_score=0.0,
                segment_count=len(segments),
                transcript_text_cipher=encrypt_text(" ".join(text for _, text, _ in segments)),
                token_estimate=42,
            )
            session.add(transcript)
            for seq, text, confidence in segments:
                session.add(
                    ByteVoiceSegment(
                        transcript_id=transcript_id,
                        seq=seq,
                        start_ms=seq * 5_000,
                        end_ms=(seq + 1) * 5_000,
                        speaker_label="",
                        text_cipher=encrypt_text(text),
                        confidence=confidence,
                        is_hallucination_filtered=False,
                        needs_rescore=confidence < 0.78,
                        word_timings_json="[]",
                    )
                )
            session.add(
                ByteVoiceFingerprint(
                    org_id=org_id,
                    content_sha256=attachment.content_sha256,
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
                    provider_latency_ms=820,
                    byte_overhead_ms=42,
                    direct_cost_estimate_usd=0.003,
                    byte_cost_usd=0.0024,
                    cost_delta_usd=0.0006,
                    latency_delta_ms=80,
                    wer_delta=0.0,
                    dominance_status="partial_win",
                )
            )
            await session.commit()

    asyncio.run(go())
    return attachment_id, transcript_id


def test_voice_transcript_returns_summary() -> None:
    with TestClient(create_app()) as client:
        headers, _, org_id = _signup(client)
        attachment_id, transcript_id = _seed_transcript(
            org_id=org_id,
            segments=[
                (0, "the speaker explained the architecture", 0.95),
                (1, "they shared the diagram", 0.85),
                (2, "weak segment here", 0.50),
            ],
        )
        response = client.get(f"/api/v1/voice/{attachment_id}/transcript", headers=headers)
        assert response.status_code == 200
        body = response.json()
        assert body["id"] == transcript_id
        assert body["segment_count"] == 3
        assert body["model_tier"] == "provider_cheap"
        assert body["text"]


def test_voice_segments_filters_by_query_and_window() -> None:
    with TestClient(create_app()) as client:
        headers, _, org_id = _signup(client)
        attachment_id, _ = _seed_transcript(
            org_id=org_id,
            segments=[
                (0, "alpha topic", 0.95),
                (1, "beta topic", 0.85),
                (2, "gamma topic", 0.75),
            ],
        )
        response = client.get(f"/api/v1/voice/{attachment_id}/segments?q=beta", headers=headers)
        assert response.status_code == 200
        body = response.json()
        assert len(body["segments"]) == 1
        assert body["segments"][0]["text"] == "beta topic"

        windowed = client.get(f"/api/v1/voice/{attachment_id}/segments?from_ms=7000&to_ms=12000", headers=headers).json()
        seqs = {s["seq"] for s in windowed["segments"]}
        assert seqs == {1, 2}


def test_voice_search_ranks_segments_by_lexical_overlap() -> None:
    with TestClient(create_app()) as client:
        headers, _, org_id = _signup(client)
        attachment_id, _ = _seed_transcript(
            org_id=org_id,
            segments=[
                (0, "neural fingerprint discussion", 0.95),
                (1, "completely unrelated content", 0.85),
                (2, "fingerprint and dedup", 0.75),
            ],
        )
        response = client.post(
            f"/api/v1/voice/{attachment_id}/search",
            headers=headers,
            json={"question": "fingerprint dedup", "k": 2},
        )
        assert response.status_code == 200
        body = response.json()
        assert len(body["matches"]) == 2
        assert body["matches"][0]["seq"] == 2


def test_voice_route_trace_returns_decisions() -> None:
    with TestClient(create_app()) as client:
        headers, _, org_id = _signup(client)
        attachment_id, _ = _seed_transcript(org_id=org_id, segments=[(0, "hello", 0.9)])
        response = client.get(f"/api/v1/voice/{attachment_id}/route-trace", headers=headers)
        assert response.status_code == 200
        body = response.json()
        assert len(body["decisions"]) == 1
        assert body["decisions"][0]["provider_chosen"] == "whisper-1"


def test_voice_reuse_stats_aggregates_per_org() -> None:
    with TestClient(create_app()) as client:
        headers, _, org_id = _signup(client)
        _seed_transcript(org_id=org_id, segments=[(0, "hello", 0.9)])
        response = client.get("/api/v1/voice/reuse-stats", headers=headers)
        assert response.status_code == 200
        body = response.json()
        assert body["fingerprints"] >= 1
        assert "reuse_chunks" in body
        assert "reuse_hits" in body


def test_voice_transcript_for_missing_attachment_is_404() -> None:
    with TestClient(create_app()) as client:
        headers, _, _ = _signup(client)
        response = client.get(f"/api/v1/voice/{uuid4().hex}/transcript", headers=headers)
        assert response.status_code == 404
        assert response.json()["detail"] == "BYTE_VOICE_TRANSCRIPT_NOT_FOUND"


# ---------------------------------------------------------------------------
# Escalate (Tier-3 rescore) — fake provider objects mirroring test_video_question_impl
# ---------------------------------------------------------------------------

@dataclass
class _FakeProviderChoice:
    tier: int = 2
    provider_alias: str = "byte_test_llm"
    provider_label: str = "test"
    adapter_profile: str = "BYTE_COMPATIBLE"
    base_url: str = "http://fake.local"
    secret_key: str = "sk-fake"
    model_ref: str = "byte-test-model"
    reason: str = "test"
    input_price_per_million: float = 1.0


@dataclass
class _FakeNativeResult:
    content: str = '{"corrections": []}'
    usage: dict = None
    model: str = "byte-test-model"
    finish_reason: str = "stop"
    raw: dict = None

    def __post_init__(self):
        if self.usage is None:
            self.usage = {}
        if self.raw is None:
            self.raw = {}


def test_voice_escalate_rescores_flagged_segments(monkeypatch: pytest.MonkeyPatch) -> None:
    with TestClient(create_app()) as client:
        headers, _, org_id = _signup(client)
        attachment_id, transcript_id = _seed_transcript(
            org_id=org_id,
            segments=[
                (0, "the speaker explained the architecture", 0.95),
                (1, "weak segment here", 0.50),
                (2, "closing remarks", 0.93),
            ],
        )
        received: list[dict] = []

        async def fake_choose(session, *, org_id, tier=2):
            return _FakeProviderChoice()

        async def fake_complete(payload, timeout_seconds=60.0):
            received.append(dict(payload))
            return _FakeNativeResult(content='Sure: {"corrections": [{"seq": 1, "text": "weak segment fixed"}]}')

        monkeypatch.setattr("byte_image.provider_arb.choose_text", fake_choose)
        monkeypatch.setattr("byte_api.native_adapters.complete", fake_complete)

        response = client.post(f"/api/v1/voice/{attachment_id}/escalate", headers=headers, json={})
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "rescored"
        assert body["previous_transcript_id"] == transcript_id
        assert body["transcript_version"] == 2
        assert body["segments_reviewed"] == 1
        assert body["segments_changed"] == 1
        assert body["provider_alias"] == "byte_test_llm"
        assert body["cost_usd"] > 0

        # The provider saw the flagged window (with neighbors), never the audio.
        assert len(received) == 1
        prompt = received[0]["messages"][0]["content"]
        assert "NEEDS_REVIEW" in prompt
        assert "weak segment here" in prompt
        assert "byte_vision_images" not in received[0]

        # The new verified transcript is now the latest version with the corrected text.
        transcript = client.get(f"/api/v1/voice/{attachment_id}/transcript", headers=headers).json()
        assert transcript["id"] == body["transcript_id"]
        assert transcript["transcript_version"] == 2
        assert transcript["model_tier"] == "verified"
        assert "weak segment fixed" in transcript["text"]

        # Reviewed segments are no longer flagged on the new version.
        segments = client.get(f"/api/v1/voice/{attachment_id}/segments", headers=headers).json()["segments"]
        assert len(segments) == 3
        assert all(segment["needs_rescore"] is False for segment in segments)

        # Tier-3 route decision recorded with the rescore escalation reason.
        decisions = client.get(f"/api/v1/voice/{attachment_id}/route-trace", headers=headers).json()["decisions"]
        assert any(d["tier_chosen"] == 3 and d["escalation_reason"] == "needs_rescore" for d in decisions)

        async def check_rows() -> tuple[str, int, int]:
            async with SessionLocal() as session:
                old = await session.get(ByteVoiceTranscript, transcript_id)
                attachment = await session.get(ByteAttachment, attachment_id)
                billed = list((await session.execute(
                    select(ByteRequest).where(ByteRequest.org_id == org_id, ByteRequest.surface == "byte_media_voice")
                )).scalars())
                return old.superseded_by, int(attachment.voice_tier_last), len(billed)

        superseded_by, tier_last, billed_rows = asyncio.run(check_rows())
        assert superseded_by == body["transcript_id"]
        assert tier_last == 3
        assert billed_rows == 1


def test_voice_escalate_rescore_failed_on_unparseable_response(monkeypatch: pytest.MonkeyPatch) -> None:
    with TestClient(create_app()) as client:
        headers, _, org_id = _signup(client)
        attachment_id, _ = _seed_transcript(org_id=org_id, segments=[(0, "solid opening", 0.95), (1, "noisy bit", 0.40)])

        async def fake_choose(session, *, org_id, tier=2):
            return _FakeProviderChoice()

        async def fake_complete(payload, timeout_seconds=60.0):
            return _FakeNativeResult(content="no json to be found here")

        monkeypatch.setattr("byte_image.provider_arb.choose_text", fake_choose)
        monkeypatch.setattr("byte_api.native_adapters.complete", fake_complete)

        response = client.post(f"/api/v1/voice/{attachment_id}/escalate", headers=headers, json={})
        # An unparseable rescore must NOT be laundered into a verified transcript:
        # no version bump, the flagged window stays escalatable.
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "rescore_failed"
        assert body["segments_changed"] == 0
        assert body["transcript_version"] == 1
        segments = client.get(f"/api/v1/voice/{attachment_id}/segments", headers=headers).json()["segments"]
        assert any(segment["needs_rescore"] is True for segment in segments)


def test_voice_escalate_409_when_rescore_disabled() -> None:
    with TestClient(create_app()) as client:
        headers, _, org_id = _signup(client)
        attachment_id, _ = _seed_transcript(org_id=org_id, segments=[(0, "hello", 0.5)])
        patched = client.patch("/api/v1/media/optimizations", headers=headers, json={"voice_rescore_enabled": False})
        assert patched.status_code == 200
        response = client.post(f"/api/v1/voice/{attachment_id}/escalate", headers=headers, json={})
        assert response.status_code == 409
        assert response.json()["detail"] == "BYTE_VOICE_RESCORE_DISABLED"


def test_voice_escalate_409_when_nothing_flagged() -> None:
    with TestClient(create_app()) as client:
        headers, _, org_id = _signup(client)
        attachment_id, _ = _seed_transcript(org_id=org_id, segments=[(0, "all good", 0.95), (1, "still good", 0.9)])
        response = client.post(f"/api/v1/voice/{attachment_id}/escalate", headers=headers, json={})
        assert response.status_code == 409
        assert response.json()["detail"] == "BYTE_VOICE_ESCALATE_NO_FLAGGED_SEGMENTS"


def test_voice_escalate_409_when_no_provider_wired() -> None:
    with TestClient(create_app()) as client:
        headers, _, org_id = _signup(client)
        # Fresh org: no provider models wired, so the arbiter returns a failure.
        attachment_id, _ = _seed_transcript(org_id=org_id, segments=[(0, "hello", 0.5)])
        response = client.post(f"/api/v1/voice/{attachment_id}/escalate", headers=headers, json={})
        assert response.status_code == 409
        assert response.json()["detail"] == "BYTE_VOICE_PROVIDER_UNAVAILABLE"


def test_voice_escalate_502_when_provider_call_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    with TestClient(create_app()) as client:
        headers, _, org_id = _signup(client)
        attachment_id, _ = _seed_transcript(org_id=org_id, segments=[(0, "hello", 0.5)])

        async def fake_choose(session, *, org_id, tier=2):
            return _FakeProviderChoice()

        async def fake_complete(payload, timeout_seconds=60.0):
            from byte_api.native_adapters import ByteNativeError

            raise ByteNativeError("BYTE_NATIVE_REQUEST_FAILED", "boom")

        monkeypatch.setattr("byte_image.provider_arb.choose_text", fake_choose)
        monkeypatch.setattr("byte_api.native_adapters.complete", fake_complete)

        response = client.post(f"/api/v1/voice/{attachment_id}/escalate", headers=headers, json={})
        assert response.status_code == 502
        assert response.json()["detail"] == "BYTE_NATIVE_REQUEST_FAILED"


def test_voice_segments_endpoint_filters_with_only_from_ms() -> None:
    with TestClient(create_app()) as client:
        headers, _, org_id = _signup(client)
        attachment_id, _ = _seed_transcript(
            org_id=org_id,
            segments=[
                (0, "first", 0.9),
                (1, "second", 0.9),
                (2, "third", 0.9),
            ],
        )
        response = client.get(f"/api/v1/voice/{attachment_id}/segments?from_ms=8000", headers=headers)
        assert response.status_code == 200
        seqs = {item["seq"] for item in response.json()["segments"]}
        assert seqs == {1, 2}


def test_voice_search_returns_empty_for_blank_question() -> None:
    with TestClient(create_app()) as client:
        headers, _, org_id = _signup(client)
        attachment_id, _ = _seed_transcript(org_id=org_id, segments=[(0, "hello", 0.95)])
        response = client.post(f"/api/v1/voice/{attachment_id}/search", headers=headers, json={"question": "   "})
        assert response.status_code == 200
        assert response.json()["matches"] == []


def test_voice_search_404_when_transcript_missing() -> None:
    with TestClient(create_app()) as client:
        headers, _, _ = _signup(client)
        response = client.post(f"/api/v1/voice/{uuid4().hex}/search", headers=headers, json={"question": "anything"})
        assert response.status_code == 404
        assert response.json()["detail"] == "BYTE_VOICE_TRANSCRIPT_NOT_FOUND"


def test_voice_route_trace_404_when_attachment_missing() -> None:
    with TestClient(create_app()) as client:
        headers, _, _ = _signup(client)
        response = client.get(f"/api/v1/voice/{uuid4().hex}/route-trace", headers=headers)
        assert response.status_code == 404
        assert response.json()["detail"] == "BYTE_ATTACHMENT_NOT_FOUND"


def test_voice_segments_404_when_transcript_missing() -> None:
    with TestClient(create_app()) as client:
        headers, _, _ = _signup(client)
        response = client.get(f"/api/v1/voice/{uuid4().hex}/segments", headers=headers)
        assert response.status_code == 404


def test_voice_escalate_404_when_transcript_missing() -> None:
    with TestClient(create_app()) as client:
        headers, _, _ = _signup(client)
        response = client.post(f"/api/v1/voice/{uuid4().hex}/escalate", headers=headers, json={})
        assert response.status_code == 404


def test_voice_routes_require_auth() -> None:
    with TestClient(create_app()) as client:
        for path, method in [
            (f"/api/v1/voice/{uuid4().hex}/transcript", "get"),
            (f"/api/v1/voice/{uuid4().hex}/segments", "get"),
            (f"/api/v1/voice/{uuid4().hex}/route-trace", "get"),
            ("/api/v1/voice/reuse-stats", "get"),
        ]:
            response = client.request(method, path)
            assert response.status_code == 401, f"{method.upper()} {path} should require auth"
