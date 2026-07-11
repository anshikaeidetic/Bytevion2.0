"""byte_image REST endpoints — unauthed access returns 401, basic shape checks."""

from __future__ import annotations

from byte_api.app import create_app
from fastapi.testclient import TestClient


def test_image_preflight_requires_auth() -> None:
    app = create_app()
    client = TestClient(app)
    response = client.get("/api/v1/image/some-attachment-id/preflight")
    assert response.status_code in (401, 403)


def test_image_ocr_requires_auth() -> None:
    app = create_app()
    client = TestClient(app)
    response = client.get("/api/v1/image/some-attachment-id/ocr")
    assert response.status_code in (401, 403)
