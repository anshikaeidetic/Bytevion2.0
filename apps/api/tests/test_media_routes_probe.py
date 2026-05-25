"""Additional media_routes coverage: probe stub + admin gate."""

from __future__ import annotations

from uuid import uuid4

from byte_api.app import create_app
from fastapi.testclient import TestClient


def _signup(client: TestClient) -> dict[str, str]:
    suffix = uuid4().hex[:10]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"owner-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Byte Org {suffix}"},
    )
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def test_probe_endpoint_returns_pending_phase_marker() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        response = client.post("/api/v1/media/dominance/probe", headers=headers, json={"request_id": 1})
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "pending"
        assert body["note"] == "BYTE_MEDIA_PROBE_PENDING_PHASE_2"
        assert "org_id" in body


def test_patch_optimizations_rejects_invalid_override_value() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        response = client.patch(
            "/api/v1/media/optimizations",
            headers=headers,
            json={"media_pipeline_override": "garbage"},
        )
        assert response.status_code == 422


def test_patch_optimizations_accepts_each_override_value() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        for value in ("unset", "on", "off"):
            response = client.patch(
                "/api/v1/media/optimizations",
                headers=headers,
                json={"media_pipeline_override": value},
            )
            assert response.status_code == 200
            assert response.json()["media_pipeline_override"] == value
