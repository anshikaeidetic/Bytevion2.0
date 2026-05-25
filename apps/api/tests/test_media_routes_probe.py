"""Additional media_routes coverage: probe stub + admin gate."""

from __future__ import annotations

import asyncio
from uuid import uuid4

from byte_api.app import create_app
from byte_api.db import SessionLocal
from byte_api.media_routes import _load_settings
from byte_api.models import ByteMediaProbe, ByteOptimizationSettings, ByteUser
from fastapi.testclient import TestClient
from sqlalchemy import delete, select


def _signup(client: TestClient) -> tuple[dict[str, str], dict[str, str]]:
    suffix = uuid4().hex[:10]
    email = f"owner-{suffix}@byte.local"
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": email, "password": "Byte-password-123", "org_name": f"Byte Org {suffix}"},
    )
    assert response.status_code == 200
    body = response.json()
    return {"Authorization": f"Bearer {body['access_token']}"}, {"email": email, "user_id": body["user"]["id"]}


def test_probe_endpoint_returns_pending_phase_marker() -> None:
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        response = client.post("/api/v1/media/dominance/probe", headers=headers, json={"request_id": 1})
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "pending"
        assert body["note"] == "BYTE_MEDIA_PROBE_PENDING_PHASE_2"
        assert "org_id" in body


def test_patch_optimizations_rejects_invalid_override_value() -> None:
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        response = client.patch(
            "/api/v1/media/optimizations",
            headers=headers,
            json={"media_pipeline_override": "garbage"},
        )
        assert response.status_code == 422


def test_patch_optimizations_accepts_each_override_value() -> None:
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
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
        headers, profile = _signup(client)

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
        headers, profile = _signup(client)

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
        headers, profile = _signup(client)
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
