from __future__ import annotations

import os
from typing import Any
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest

import byte_api.app as app_module
import byte_api.services as services
from byte_api.app import create_app
from byte_api.config import get_settings
from byte_sandbox import ByteSandboxRemoteError, ByteSandboxTimeout


class FakeSandboxClient:
    configured = True

    async def runtimes(self) -> list[dict[str, Any]]:
        return [{"language": "python", "version": "3.12.0", "aliases": ["py"]}]

    async def execute(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "language": payload["language"],
            "version": "3.12.0",
            "status": "ok",
            "run": {"stdout": "Byte ready\n", "stderr": "", "output": "Byte ready\n", "code": 0, "signal": None, "status": None, "cpu_time": 1, "wall_time": 2, "memory": 1024},
            "compile": None,
        }


async def accept_key(session: Any, raw: str | None) -> bool:
    return True


def test_sandbox_health_uses_local_runner_without_managed_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_module, "validate_client_key", accept_key)
    with TestClient(create_app()) as client:
        health = client.get("/api/v1/sandbox/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ready"
        assert health.json()["endpoint_state"] == "local_runner"

        execution = client.post(
            "/api/v1/sandbox/execute",
            json={"language": "python", "version": "*", "files": [{"name": "main.py", "content": "print('Byte')"}]},
        )
        assert execution.status_code == 200
        assert execution.json()["run"]["stdout"] == "Byte\n"


def test_sandbox_runtime_execute_and_telemetry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_module, "validate_client_key", accept_key)
    monkeypatch.setattr(services, "sandbox_client", lambda: FakeSandboxClient())

    with TestClient(create_app()) as client:
        runtimes = client.get("/api/v1/sandbox/runtimes")
        assert runtimes.status_code == 200
        assert runtimes.json()[0]["language"] == "python"

        execution = client.post(
            "/api/v1/sandbox/execute",
            json={"language": "python", "version": "3.12.0", "files": [{"name": "main.py", "content": "print('Byte ready')"}]},
        )
        assert execution.status_code == 200
        body = execution.json()
        assert body["status"] == "ok"
        assert body["run"]["stdout"] == "Byte ready\n"
        assert body["byte"]["input_bytes"] > 0

        runs = client.get("/api/v1/sandbox/runs")
        assert runs.status_code == 200
        row = runs.json()[0]
        assert row["status"] == "ok"
        assert "content" not in row
        assert "stdin" not in row
        assert row["output_bytes"] == len("Byte ready\n".encode("utf-8"))


def test_sandbox_profile_limits_and_filename_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_module, "validate_client_key", accept_key)
    monkeypatch.setattr(services, "sandbox_client", lambda: FakeSandboxClient())

    with TestClient(create_app()) as client:
        profile = client.post(
            "/api/v1/sandbox/profiles",
            json={
                "slug": "tiny-sandbox",
                "label": "Tiny Sandbox",
                "enabled": True,
                "max_files": 1,
                "max_file_bytes": 4,
                "max_stdin_bytes": 4,
                "max_args": 1,
                "compile_timeout_ms": 1000,
                "run_timeout_ms": 1000,
                "compile_cpu_time_ms": 1000,
                "run_cpu_time_ms": 1000,
                "compile_memory_limit": 1024,
                "run_memory_limit": 1024,
                "output_preview_chars": 128,
            },
        )
        assert profile.status_code == 200

        invalid_name = client.post(
            "/api/v1/sandbox/execute",
            json={"profile_slug": "tiny-sandbox", "language": "python", "version": "*", "files": [{"name": "../main.py", "content": "x"}]},
        )
        assert invalid_name.status_code == 422

        oversized = client.post(
            "/api/v1/sandbox/execute",
            json={"profile_slug": "tiny-sandbox", "language": "python", "version": "*", "files": [{"name": "main.py", "content": "print('Byte')"}]},
        )
        assert oversized.status_code == 400
        assert oversized.json()["detail"] == "BYTE_SANDBOX_FILE_SIZE_EXCEEDED"


def test_sandbox_requires_signed_user_in_production(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BYTE_ENV", "production")
    monkeypatch.setenv("BYTE_SECRET", f"prod-secret-{uuid4().hex}")
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            payload = {"language": "python", "version": "*", "files": [{"name": "main.py", "content": "print('Byte')"}]}
            denied = client.post("/api/v1/sandbox/execute", json=payload)
            assert denied.status_code == 401
            assert denied.json()["detail"] == "BYTE_AUTH_REQUIRED"

            signup = client.post(
                "/api/v1/auth/signup",
                json={"email": f"sandbox-{uuid4().hex[:8]}@byte.local", "password": "byte-password-123", "org_name": "Byte Sandbox"},
            )
            assert signup.status_code == 200
            headers = {"Authorization": f"Bearer {signup.json()['access_token']}"}
            execution = client.post("/api/v1/sandbox/execute", headers=headers, json=payload)
            assert execution.status_code == 200
    finally:
        get_settings.cache_clear()


def test_sandbox_timeout_and_remote_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    class TimeoutClient(FakeSandboxClient):
        async def execute(self, payload: dict[str, Any]) -> dict[str, Any]:
            raise ByteSandboxTimeout("BYTE_SANDBOX_TIMEOUT")

    class RemoteRejectClient(FakeSandboxClient):
        async def execute(self, payload: dict[str, Any]) -> dict[str, Any]:
            raise ByteSandboxRemoteError(400, "BYTE_SANDBOX_REMOTE_REJECTED")

    monkeypatch.setattr(app_module, "validate_client_key", accept_key)

    with TestClient(create_app()) as client:
        monkeypatch.setattr(services, "sandbox_client", lambda: TimeoutClient())
        timeout = client.post(
            "/api/v1/sandbox/execute",
            json={"language": "python", "version": "*", "files": [{"name": "main.py", "content": "print('Byte')"}]},
        )
        assert timeout.status_code == 503
        assert timeout.json()["detail"] == "BYTE_SANDBOX_TIMEOUT"

        monkeypatch.setattr(services, "sandbox_client", lambda: RemoteRejectClient())
        rejected = client.post(
            "/api/v1/sandbox/execute",
            json={"language": "python", "version": "*", "files": [{"name": "main.py", "content": "print('Byte')"}]},
        )
        assert rejected.status_code == 400
        assert rejected.json()["detail"] == "BYTE_SANDBOX_REMOTE_REJECTED"


def test_sandbox_brand_terms_are_isolated() -> None:
    with TestClient(create_app()) as client:
        scan = client.get("/api/v1/router/brand-scan")
        assert scan.status_code == 200
        body = scan.json()
        assert body["ok"] is True
        assert body["checked_terms"] >= 21


def test_sandbox_integration_is_gated(monkeypatch: pytest.MonkeyPatch) -> None:
    if not os.environ.get("BYTE_SANDBOX_INTEGRATION"):
        pytest.skip("BYTE_SANDBOX_INTEGRATION not enabled")
    with TestClient(create_app()) as client:
        health = client.get("/api/v1/sandbox/health")
        assert health.status_code == 200
        assert health.json()["status"] in {"ready", "unavailable", "unconfigured"}
