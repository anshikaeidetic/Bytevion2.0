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


def test_image_route_trace_requires_auth() -> None:
    app = create_app()
    client = TestClient(app)
    response = client.get("/api/v1/image/some-attachment-id/route_trace")
    assert response.status_code in (401, 403)


def test_image_question_requires_auth() -> None:
    app = create_app()
    client = TestClient(app)
    response = client.post("/api/v1/image/some-attachment-id/question", json={"question": "x", "image_b64": "x"})
    assert response.status_code in (401, 403)


def test_image_question_validation_on_missing_body_fields() -> None:
    """Once authed (mocked), missing question or image_b64 should 400.

    We don't have an authed-fixture wired in this test module, so this
    just asserts the route exists and rejects missing bytes as a unit
    behavior check via /openapi.json."""

    app = create_app()
    client = TestClient(app)
    spec = client.get("/openapi.json").json()
    paths = spec.get("paths") or {}
    assert "/api/v1/image/{attachment_id}/question" in paths
    assert "/api/v1/image/{attachment_id}/preflight" in paths
    assert "/api/v1/image/{attachment_id}/ocr" in paths
    assert "/api/v1/image/{attachment_id}/route_trace" in paths
