"""On-demand dominance probe endpoint + media optimizations admin gate.

POST /api/v1/media/dominance/probe derives a cost-estimate ByteMediaProbe from
persisted route evidence (voice/video route decisions) — raw media bytes are
not retained post-ingest, so no provider call is made.
"""

from __future__ import annotations

import asyncio
from uuid import uuid4

from byte_api.app import create_app
from byte_api.crypto import encrypt_text
from byte_api.db import SessionLocal
from byte_api.media_routes import _load_settings
from byte_api.models import (
    ByteAttachment,
    ByteMediaProbe,
    ByteOptimizationSettings,
    ByteUser,
    ByteVideoRouteDecision,
    ByteVoiceRouteDecision,
    ByteVoiceTranscript,
)
from fastapi.testclient import TestClient
from sqlalchemy import delete, select


def _signup(client: TestClient) -> tuple[dict[str, str], dict[str, str], int]:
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
    return {"Authorization": f"Bearer {body['access_token']}"}, {"email": email, "user_id": body["user"]["id"]}, org_id


def _seed_attachment(org_id: int, *, file_kind: str) -> str:
    attachment_id = uuid4().hex

    async def go() -> None:
        async with SessionLocal() as session:
            session.add(
                ByteAttachment(
                    id=attachment_id,
                    org_id=org_id,
                    user_id="",
                    filename=f"byte-test.{file_kind}",
                    mime_type=f"{file_kind}/test",
                    file_kind=file_kind,
                    size_bytes=2048,
                    content_sha256=uuid4().hex,
                    status="ready",
                )
            )
            await session.commit()

    asyncio.run(go())
    return attachment_id


def _seed_voice_evidence(org_id: int, attachment_id: str) -> None:
    async def go() -> None:
        async with SessionLocal() as session:
            session.add(
                ByteVoiceTranscript(
                    id=uuid4().hex,
                    attachment_id=attachment_id,
                    org_id=org_id,
                    transcript_version=1,
                    language="en",
                    duration_ms=60_000,
                    spoken_ms=48_000,
                    model_tier="provider_cheap",
                    model_ref="byte-voice-model",
                    confidence_mean=0.9,
                    confidence_min=0.7,
                    segment_count=1,
                    transcript_text_cipher=encrypt_text("hello byte transcription"),
                    token_estimate=6,
                )
            )
            session.add(
                ByteVoiceRouteDecision(
                    request_id=None,
                    attachment_id=attachment_id,
                    tier_chosen=1,
                    provider_chosen="byte-voice-alias",
                    provider_latency_ms=800,
                    byte_overhead_ms=40,
                    direct_cost_estimate_usd=0.0030,
                    byte_cost_usd=0.0024,
                    cost_delta_usd=0.0006,
                    dominance_status="win",
                )
            )
            await session.commit()

    asyncio.run(go())


def _seed_video_evidence(attachment_id: str) -> None:
    async def go() -> None:
        async with SessionLocal() as session:
            session.add(
                ByteVideoRouteDecision(
                    request_id=None,
                    attachment_id=attachment_id,
                    chosen_tier=1,
                    chosen_provider="byte-vlm-alias",
                    question_class="transcript",
                    transcript_confidence=0.9,
                    frames_uploaded=0,
                    tokens_avoided=340,
                    decision_reason="transcript_only",
                    byte_cost_usd=0.0010,
                    direct_cost_estimate_usd=0.0042,
                    cost_delta_usd=0.0032,
                    dominance_status="win",
                )
            )
            await session.commit()

    asyncio.run(go())


def test_probe_records_audio_probe_from_route_evidence() -> None:
    with TestClient(create_app()) as client:
        headers, _, org_id = _signup(client)
        attachment_id = _seed_attachment(org_id, file_kind="audio")
        _seed_voice_evidence(org_id, attachment_id)

        response = client.post("/api/v1/media/dominance/probe", headers=headers, json={"attachment_id": attachment_id})
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "recorded"
        probe = body["probe"]
        assert probe["modality"] == "audio"
        assert probe["accuracy_method"] == "cost_estimate"
        assert probe["byte_cost_usd"] == 0.0024
        assert probe["single_model"]["cost_usd"] == 0.0030
        assert round(probe["single_model"]["signed_cost_delta"], 6) == 0.0006
        assert probe["dominance_status"] == "neutral"

        # The recorded probe rolls up into the workspace summary.
        summary = client.get("/api/v1/media/dominance/summary", headers=headers).json()
        assert summary["total_probes"] == 1


def test_probe_records_video_probe_from_route_evidence() -> None:
    with TestClient(create_app()) as client:
        headers, _, org_id = _signup(client)
        attachment_id = _seed_attachment(org_id, file_kind="video")
        _seed_video_evidence(attachment_id)

        response = client.post("/api/v1/media/dominance/probe", headers=headers, json={"attachment_id": attachment_id})
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "recorded"
        probe = body["probe"]
        assert probe["modality"] == "video"
        assert probe["qclass"] == "transcript"
        assert probe["provider_chosen"] == "byte-vlm-alias"
        assert round(probe["single_model"]["signed_cost_delta"], 6) == 0.0032
        assert probe["dominance_status"] == "neutral"

        summary = client.get("/api/v1/media/dominance/summary", headers=headers).json()
        assert summary["total_probes"] == 1


def test_probe_400_when_attachment_id_missing() -> None:
    with TestClient(create_app()) as client:
        headers, _, _ = _signup(client)
        response = client.post("/api/v1/media/dominance/probe", headers=headers, json={})
        assert response.status_code == 400
        assert response.json()["detail"] == "BYTE_MEDIA_PROBE_ATTACHMENT_REQUIRED"


def test_probe_404_when_attachment_unknown() -> None:
    with TestClient(create_app()) as client:
        headers, _, _ = _signup(client)
        response = client.post("/api/v1/media/dominance/probe", headers=headers, json={"attachment_id": uuid4().hex})
        assert response.status_code == 404
        assert response.json()["detail"] == "BYTE_ATTACHMENT_NOT_FOUND"


def test_probe_409_when_org_flag_disabled() -> None:
    with TestClient(create_app()) as client:
        headers, _, org_id = _signup(client)
        attachment_id = _seed_attachment(org_id, file_kind="audio")
        _seed_voice_evidence(org_id, attachment_id)
        patched = client.patch("/api/v1/media/optimizations", headers=headers, json={"av_dominance_probe_enabled": False})
        assert patched.status_code == 200

        response = client.post("/api/v1/media/dominance/probe", headers=headers, json={"attachment_id": attachment_id})
        assert response.status_code == 409
        assert response.json()["detail"] == "BYTE_MEDIA_PROBE_DISABLED"


def test_probe_409_when_no_route_evidence() -> None:
    with TestClient(create_app()) as client:
        headers, _, org_id = _signup(client)
        # Audio attachment with neither a transcript nor a route decision.
        attachment_id = _seed_attachment(org_id, file_kind="audio")
        response = client.post("/api/v1/media/dominance/probe", headers=headers, json={"attachment_id": attachment_id})
        assert response.status_code == 409
        assert response.json()["detail"] == "BYTE_MEDIA_PROBE_NO_EVIDENCE"

        # Video attachment without route decisions behaves the same.
        video_id = _seed_attachment(org_id, file_kind="video")
        response = client.post("/api/v1/media/dominance/probe", headers=headers, json={"attachment_id": video_id})
        assert response.status_code == 409
        assert response.json()["detail"] == "BYTE_MEDIA_PROBE_NO_EVIDENCE"


def test_probe_409_for_image_modality() -> None:
    with TestClient(create_app()) as client:
        headers, _, org_id = _signup(client)
        # Images keep their per-question ByteImageQualityProbe path; the on-demand probe rejects them.
        attachment_id = _seed_attachment(org_id, file_kind="image")
        response = client.post("/api/v1/media/dominance/probe", headers=headers, json={"attachment_id": attachment_id})
        assert response.status_code == 409
        assert response.json()["detail"] == "BYTE_MEDIA_PROBE_UNSUPPORTED_MODALITY"


def test_patch_optimizations_rejects_invalid_override_value() -> None:
    with TestClient(create_app()) as client:
        headers, _, _ = _signup(client)
        response = client.patch(
            "/api/v1/media/optimizations",
            headers=headers,
            json={"media_pipeline_override": "garbage"},
        )
        assert response.status_code == 422


def test_patch_optimizations_accepts_each_override_value() -> None:
    with TestClient(create_app()) as client:
        headers, _, _ = _signup(client)
        for value in ("unset", "on", "off"):
            response = client.patch(
                "/api/v1/media/optimizations",
                headers=headers,
                json={"media_pipeline_override": value},
            )
            assert response.status_code == 200
            assert response.json()["media_pipeline_override"] == value


def test_patch_optimizations_requires_admin() -> None:
    with TestClient(create_app()) as client:
        headers, profile, _ = _signup(client)

        async def demote() -> None:
            async with SessionLocal() as session:
                result = await session.execute(select(ByteUser).where(ByteUser.email == profile["email"]))
                user = result.scalar_one()
                user.role = "member"
                await session.commit()

        asyncio.run(demote())

        response = client.patch(
            "/api/v1/media/optimizations",
            headers=headers,
            json={"voice_silence_gate_enabled": False},
        )
        assert response.status_code == 403
        assert response.json()["detail"] == "BYTE_ADMIN_REQUIRED"


def test_load_settings_creates_row_when_absent() -> None:
    with TestClient(create_app()) as client:
        headers, profile, _ = _signup(client)

        async def wipe_then_load_then_check() -> bool:
            async with SessionLocal() as session:
                user = (await session.execute(select(ByteUser).where(ByteUser.email == profile["email"]))).scalar_one()
                await session.execute(delete(ByteOptimizationSettings).where(ByteOptimizationSettings.org_id == user.org_id))
                await session.commit()
                row = await _load_settings(session, int(user.org_id))
                await session.commit()
                return row.org_id == user.org_id

        assert asyncio.run(wipe_then_load_then_check()) is True

        # Endpoint succeeds afterward and uses the freshly-created row.
        response = client.get("/api/v1/media/optimizations", headers=headers)
        assert response.status_code == 200
        body = response.json()
        assert body["media_pipeline_override"] == "unset"


def test_dominance_for_request_returns_probe_when_present() -> None:
    with TestClient(create_app()) as client:
        headers, profile, _ = _signup(client)
        request_id = 12345
        probe_id = uuid4().hex

        async def seed() -> int:
            async with SessionLocal() as session:
                result = await session.execute(select(ByteUser).where(ByteUser.email == profile["email"]))
                user = result.scalar_one()
                probe = ByteMediaProbe(
                    id=probe_id,
                    org_id=user.org_id,
                    request_id=request_id,
                    modality="audio",
                    qclass="transcribe",
                    provider_chosen="byte_compatible",
                    byte_cost_usd=0.0010,
                    byte_latency_ms=200,
                    byte_output_hash="byte-hash",
                    single_model_baseline_provider="byte_compatible",
                    single_model_baseline_alias="alpha",
                    single_model_baseline_cost_usd=0.003,
                    single_model_baseline_latency_ms=400,
                    single_model_baseline_output_hash="single-hash",
                    single_model_signed_cost_delta=0.002,
                    single_model_signed_latency_delta=200,
                    single_model_accuracy_score=0.0,
                    multi_model_baseline_provider="byte_messages",
                    multi_model_baseline_alias="omega",
                    multi_model_baseline_cost_usd=0.010,
                    multi_model_baseline_latency_ms=900,
                    multi_model_baseline_output_hash="multi-hash",
                    multi_model_signed_cost_delta=0.009,
                    multi_model_signed_latency_delta=700,
                    multi_model_accuracy_score=0.0,
                    accuracy_method="judge_pairwise",
                    judge_model="byte_judge_cheap",
                    dominance_status="win",
                )
                session.add(probe)
                await session.commit()
                return int(user.org_id)

        asyncio.run(seed())

        response = client.get(f"/api/v1/media/dominance/{request_id}", headers=headers)
        assert response.status_code == 200
        body = response.json()
        assert body["id"] == probe_id
        assert body["dominance_status"] == "win"
        assert body["single_model"]["signed_cost_delta"] == 0.002
        assert body["multi_model"]["signed_cost_delta"] == 0.009
        assert body["provider_chosen"] == "byte_compatible"
