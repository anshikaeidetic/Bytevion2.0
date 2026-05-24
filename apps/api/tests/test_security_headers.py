from __future__ import annotations

from byte_api.app import create_app
from fastapi.testclient import TestClient


def test_no_store_header_applies_to_api_paths() -> None:
    with TestClient(create_app()) as client:
        response = client.get("/api/v1/health")
        assert response.headers.get("Cache-Control") == "no-store"


def test_no_store_header_applies_to_v1_paths() -> None:
    with TestClient(create_app()) as client:
        # /v1/models requires an api key; the middleware still sets the header
        # before the 401 response is returned.
        response = client.get("/v1/models")
        assert response.headers.get("Cache-Control") == "no-store"


def test_no_store_header_skipped_on_other_paths() -> None:
    with TestClient(create_app()) as client:
        response = client.get("/this-path-does-not-exist")
        assert response.headers.get("Cache-Control") != "no-store"


def test_baseline_security_headers_always_set() -> None:
    with TestClient(create_app()) as client:
        response = client.get("/api/v1/health")
        assert response.headers.get("X-Content-Type-Options") == "nosniff"
        assert response.headers.get("X-Frame-Options") == "DENY"
        assert response.headers.get("Referrer-Policy") == "no-referrer"
        assert response.headers.get("Cross-Origin-Opener-Policy") == "same-origin"
        csp = response.headers.get("Content-Security-Policy") or ""
        assert "default-src 'self'" in csp
        assert "frame-ancestors 'none'" in csp
        assert "object-src 'none'" in csp
