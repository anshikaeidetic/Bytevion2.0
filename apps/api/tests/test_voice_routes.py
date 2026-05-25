from __future__ import annotations

import asyncio
from uuid import uuid4

from byte_api.app import create_app
from byte_api.crypto import encrypt_text
from byte_api.db import SessionLocal
from byte_api.models import (
    ByteAttachment,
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


def test_voice_escalate_returns_queued_marker() -> None:
    with TestClient(create_app()) as client:
        headers, _, org_id = _signup(client)
        attachment_id, _ = _seed_transcript(org_id=org_id, segments=[(0, "hello", 0.7)])
        response = client.post(f"/api/v1/voice/{attachment_id}/escalate", headers=headers, json={})
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "queued"
        assert body["requested_version"] >= body["current_version"]


def test_voice_escalate_respects_target_tier_override() -> None:
    with TestClient(create_app()) as client:
        headers, _, org_id = _signup(client)
        attachment_id, _ = _seed_transcript(org_id=org_id, segments=[(0, "hello", 0.7)])
        response = client.post(
            f"/api/v1/voice/{attachment_id}/escalate",
            headers=headers,
            json={"target_tier": 5},
        )
        assert response.status_code == 200
        assert response.json()["requested_version"] == 5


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
