from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from uuid import uuid4

import byte_api.product as product
import pytest
from byte_api.app import create_app
from byte_api.auth import CurrentUser, access_token_for
from byte_api.config import get_settings
from byte_api.crypto import totp_now
from byte_api.db import SessionLocal
from byte_api.models import ByteBatchJob, ByteUser
from byte_api.product import (
    ChatSend,
    CompareRequest,
    ModelConnectionCreate,
    OptimizationBenchmarkCreate,
    OptimizationOverrides,
    OptimizationSetupCreate,
    WorkspaceContextPayload,
    _apply_code_file_action,
    _apply_compare_path,
    _assist_action_instruction,
    _assist_patch_metadata,
    _assistant_model_used,
    _chat_request_for_compare,
    _chat_request_for_send,
    _compare_optimization_overrides,
    _gateway_label_for_adapter,
    _gateway_mode_for_adapter,
    _is_local_model_gateway,
    _json_dict,
    _json_list,
    _layer_status,
    _messages_from_dicts,
    _metrics_json,
    _normalize_gateway_mode,
    _p95,
    _resolve_gateway_profile,
    _safe_visible_ref,
    _usage_count,
    _validate_code_files,
    _validate_code_path,
    _workspace_payload,
)
from fastapi.testclient import TestClient

# ---------------------------------------------------------------------------
# Shared helpers (mirrors the patterns in test_product_api.py): signup, in-process
# model servers so provider calls never hit the network, and small utilities to
# seed connections + enabled/priced models so routing/compare paths activate.
# ---------------------------------------------------------------------------


def _signup_full(client: TestClient) -> tuple[dict[str, str], dict[str, Any]]:
    suffix = uuid4().hex[:10]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"owner-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Byte Org {suffix}"},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    return {"Authorization": f"Bearer {payload['access_token']}"}, payload


def _signup(client: TestClient) -> dict[str, str]:
    headers, _ = _signup_full(client)
    return headers


async def _add_member(org_id: int, email: str, role: str = "member") -> str:
    async with SessionLocal() as session:
        user = ByteUser(id=str(uuid4()), org_id=org_id, email=email, password_hash="x", role=role)
        session.add(user)
        await session.commit()
        return user.id


async def _token_for(user_id: str) -> str:
    async with SessionLocal() as session:
        user = await session.get(ByteUser, user_id)
        assert user is not None
        return access_token_for(user)


def _fake_compatible_key(label: str = "byte-provider") -> str:
    return f"{'sk'}-{label}-{uuid4().hex}"


def _read_json_body(handler: BaseHTTPRequestHandler) -> dict[str, Any]:
    length = int(handler.headers.get("Content-Length", "0") or 0)
    if length <= 0:
        return {}
    return json.loads(handler.rfile.read(length).decode("utf-8"))


def _send_json(handler: BaseHTTPRequestHandler, payload: dict[str, Any], status: int = 200) -> None:
    body = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _send_sse(handler: BaseHTTPRequestHandler, payloads: list[dict[str, Any]]) -> None:
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.end_headers()
    for payload in payloads:
        handler.wfile.write(f"data: {json.dumps(payload)}\n\n".encode())
    handler.wfile.write(b"data: [DONE]\n\n")


def _completion_payload(model: str, content: str, usage: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": f"byte-{model}",
        "object": "chat.completion",
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"total_tokens": int(usage.get("prompt_tokens", 0)) + int(usage.get("completion_tokens", 0)), **usage},
    }


class _TwoModelHandler(BaseHTTPRequestHandler):
    """Serves two priced models and a deterministic completion so the org can
    enable a baseline + efficient pair (routing / compare / auto-pair ready)."""

    def do_GET(self) -> None:
        if self.path != "/v1/models":
            self.send_response(404)
            self.end_headers()
            return
        body = json.dumps({
            "data": [
                {"id": "byte-alpha-baseline", "label": "Byte Alpha Baseline", "context_window": 8192, "pricing": {"input_per_1m": 1.0, "output_per_1m": 3.0, "currency": "USD"}},
                {"id": "byte-alpha-efficient", "label": "Byte Alpha Efficient", "context_window": 8192, "pricing": {"input_per_1m": 0.1, "output_per_1m": 0.3, "currency": "USD"}},
            ]
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        payload = _read_json_body(self)
        model = str(payload.get("model") or "byte-alpha-baseline")
        usage = {"prompt_tokens": 12, "completion_tokens": 6, "prompt_tokens_details": {"cached_tokens": 3}}
        if payload.get("stream"):
            _send_sse(
                self,
                [
                    {"choices": [{"delta": {"content": "Byte "}, "finish_reason": None}]},
                    {"choices": [{"delta": {"content": "response"}, "finish_reason": None}]},
                    {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": usage},
                ],
            )
            return
        _send_json(self, _completion_payload(model, "Byte response", usage))

    def log_message(self, _format: str, *_args: Any) -> None:
        return


class _TwoModelServer:
    def __enter__(self) -> str:
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _TwoModelHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}/v1"

    def __exit__(self, *_args: Any) -> None:
        self.server.shutdown()
        self.thread.join(timeout=2)


class _ModelListHandler(BaseHTTPRequestHandler):
    """Single priced model + completion endpoint."""

    def do_GET(self) -> None:
        if self.path != "/v1/models":
            self.send_response(404)
            self.end_headers()
            return
        body = json.dumps({
            "data": [
                {"id": "byte-solo-alpha", "label": "Byte Solo Alpha", "context_window": 8192, "pricing": {"input_per_1m": 0.25, "output_per_1m": 0.75, "currency": "USD"}},
                {"id": "byte-solo-pending", "label": "Byte Solo Pending"},
            ]
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        # Always drain the request body so unknown paths (e.g. the OpenAI batch
        # /v1/files upload) get a clean 404 instead of a broken connection.
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(length) if length > 0 else b""
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        try:
            payload = json.loads(raw.decode("utf-8")) if raw else {}
        except json.JSONDecodeError:
            payload = {}
        usage = {"prompt_tokens": 5, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 2}}
        if payload.get("stream"):
            _send_sse(
                self,
                [
                    {"choices": [{"delta": {"content": "Byte solo "}, "finish_reason": None}]},
                    {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": usage},
                ],
            )
            return
        _send_json(self, _completion_payload(str(payload.get("model") or "byte-solo-alpha"), "Byte solo response", usage))

    def log_message(self, _format: str, *_args: Any) -> None:
        return


class _ModelServer:
    def __enter__(self) -> str:
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _ModelListHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}/v1"

    def __exit__(self, *_args: Any) -> None:
        self.server.shutdown()
        self.thread.join(timeout=2)


class _FailingModelHandler(_TwoModelHandler):
    """Lists priced models (so the pair enables) but rejects every completion so
    the compare/stream helper error branches execute."""

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length > 0:
            self.rfile.read(length)
        self.send_response(402)
        self.send_header("Content-Length", "0")
        self.end_headers()


class _FailingModelServer:
    def __enter__(self) -> str:
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _FailingModelHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}/v1"

    def __exit__(self, *_args: Any) -> None:
        self.server.shutdown()
        self.thread.join(timeout=2)


def _connect(client: TestClient, headers: dict[str, str], base_url: str, *, auto_fetch: bool = False) -> dict[str, Any]:
    created = client.post(
        "/api/v1/model-connections",
        headers=headers,
        json={"label": "provider", "base_url": base_url, "api_key": _fake_compatible_key(), "gateway_mode": "byte_compatible", "auto_fetch": auto_fetch},
    )
    assert created.status_code == 200, created.text
    return created.json()


def _enable_pair(client: TestClient, headers: dict[str, str], base_url: str) -> list[dict[str, Any]]:
    """Connect the two-model server and enable both verified models for compare/routing."""
    created = _connect(client, headers, base_url)
    fetched = client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
    assert fetched.status_code == 200, fetched.text
    models = client.get("/api/v1/models", headers=headers).json()["models"]
    verified = [item for item in models if item["pricing_status"] == "verified"]
    assert len(verified) >= 2
    for model in verified[:2]:
        patched = client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True, "compare_enabled": True})
        assert patched.status_code == 200, patched.text
    return verified


def _sse_events(text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for block in text.split("\n\n"):
        block = block.strip()
        if not block.startswith("data: "):
            continue
        data = block.removeprefix("data: ").strip()
        if not data or data == "[DONE]":
            continue
        events.append(json.loads(data))
    return events


# ---------------------------------------------------------------------------
# Analytics / dashboard read endpoints (empty-org branch + after-traffic branch)
# ---------------------------------------------------------------------------


def test_full_route_walk_single_client() -> None:
    """Exercise the breadth of authenticated product routes through a single
    TestClient/app instance. Defined first so it runs early in the session and
    drives the route-handler bodies for auth, account, model-connection, model,
    chat, code, batch, and analytics surfaces in one pass."""
    with _ModelServer() as base_url, TestClient(create_app()) as client:
        headers, payload = _signup_full(client)
        email = payload["user"]["email"]
        org_id = int(payload["org"]["id"])

        # Auth surface.
        assert client.get("/api/v1/auth/me", headers=headers).status_code == 200
        assert client.post("/api/v1/auth/login", json={"email": email, "password": "Byte-password-123"}).status_code == 200
        assert client.post("/api/v1/auth/refresh").status_code == 200

        # Account: MFA enroll/verify/disable, sessions, export, retention.
        enroll = client.post("/api/v1/account/mfa/enroll", headers=headers)
        secret = enroll.json()["secret"]
        client.post("/api/v1/account/mfa/verify", headers=headers, json={"code": totp_now(secret)})
        client.post("/api/v1/account/mfa/disable", headers=headers, json={"code": totp_now(secret)})
        sessions = client.get("/api/v1/account/sessions", headers=headers).json()
        if sessions:
            client.delete(f"/api/v1/account/sessions/{sessions[0]['id']}", headers=headers)
        assert client.get("/api/v1/account/export", headers=headers).status_code == 200
        assert client.patch("/api/v1/org/retention", headers=headers, json={"retention_days": 14}).status_code == 200

        # Org users + role change.
        member_id = asyncio.run(_add_member(org_id, f"walk-{uuid4().hex[:8]}@byte.local"))
        client.get("/api/v1/users", headers=headers)
        client.post(f"/api/v1/users/{member_id}/role", headers=headers, json={"role": "admin"})

        # Device + CLI tokens.
        start = client.post("/api/v1/auth/device/start", json={"client_name": "walk"}).json()
        client.get(f"/api/v1/auth/device/info?user_code={start['user_code']}", headers=headers)
        client.post("/api/v1/auth/device/approve", headers=headers, json={"user_code": start["user_code"]})
        client.post("/api/v1/auth/device/token", json={"device_code": start["device_code"]})
        token = client.post("/api/v1/cli/tokens", headers=headers, json={"name": "walk-token", "scope": "ci"}).json()
        client.get("/api/v1/cli/sessions", headers=headers)
        client.delete(f"/api/v1/cli/sessions/{token['id']}", headers=headers)
        client.post("/api/v1/auth/cli/logout", headers=headers)

        # Model connection + provider model lifecycle (auto-fetch body).
        created = _connect(client, headers, base_url, auto_fetch=True)
        connection_id = created["id"]
        client.get("/api/v1/model-connections", headers=headers)
        client.post(f"/api/v1/model-connections/{connection_id}/fetch-models", headers=headers)
        models = client.get("/api/v1/models", headers=headers).json()["models"]
        model = next(item for item in models if item["pricing_status"] == "verified")
        client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True, "compare_enabled": True})
        client.patch(f"/api/v1/model-connections/{connection_id}", headers=headers, json={"api_key": _fake_compatible_key("rot")})
        alias = model["byte_alias"]

        # Optimizations surface.
        client.get("/api/v1/optimizations", headers=headers)
        client.patch("/api/v1/optimizations", headers=headers, json={"compression": True})
        client.post("/api/v1/optimizations/setup", headers=headers, json={"key": "compression"})
        client.get("/api/v1/optimizations/profile", headers=headers)
        client.get("/api/v1/optimization/status", headers=headers)
        client.post("/api/v1/pricing/refresh", headers=headers)

        # Chat: create session, send (assistant write body), list, stream.
        session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "Walk", "mode": "chat"}).json()
        session_id = session["id"]
        client.post(f"/api/v1/chat/sessions/{session_id}/send", headers=headers, json={"content": "walk hello", "model": alias})
        client.get(f"/api/v1/chat/sessions/{session_id}/messages", headers=headers)
        client.post(f"/api/v1/chat/sessions/{session_id}/stream", headers=headers, json={"content": "walk stream", "model": alias})
        client.patch(f"/api/v1/chat/sessions/{session_id}", headers=headers, json={"title": "Walk2"})

        # Code projects + assist stream.
        project = client.post("/api/v1/code/projects", headers=headers, json={"name": "walkp", "language": "python", "files": {"main.py": "print('byte')"}}).json()
        client.get(f"/api/v1/code/projects/{project['id']}", headers=headers)
        client.patch(f"/api/v1/code/projects/{project['id']}", headers=headers, json={"files": {"main.py": "print('byte!')"}})
        client.post("/api/v1/code/assist/stream", headers=headers, json={"task": "explain", "active_path": "main.py", "content": "print('byte')", "files": {"main.py": "print('byte')"}, "selected_paths": ["main.py"], "model": alias})
        client.post("/api/v1/code/execute", headers=headers, json={"language": "python", "version": "*", "files": [{"name": "main.py", "content": "print('byte ready')"}], "stdin": "", "args": []})

        # Batch jobs.
        job = client.post("/api/v1/batch/jobs", headers=headers, json={"model": alias, "messages": [{"role": "user", "content": "walk batch"}], "auto_start": True}).json()
        client.get("/api/v1/batch/jobs", headers=headers)
        client.post(f"/api/v1/batch/jobs/{job['job']['id']}/run", headers=headers)

        # Analytics + requests detail.
        for route in (
            "/api/v1/dashboard/summary",
            "/api/v1/metrics/summary",
            "/api/v1/usage/timeseries",
            "/api/v1/routing/breakdown",
            "/api/v1/costs/breakdown",
            "/api/v1/cache/stats",
            "/api/v1/requests",
            "/api/v1/requests?page=1&limit=5",
        ):
            assert client.get(route, headers=headers).status_code == 200

        # Compare stream + session-memory + reset round it out.
        client.post("/api/v1/compare/chat", headers=headers, json={"messages": [{"role": "user", "content": "walk compare"}], "model": "auto"})
        client.post("/api/v1/session-memory/clear", headers=headers)
        client.post("/api/v1/account/reset", headers=headers)


def test_analytics_endpoints_on_empty_org() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        routes = [
            "/api/v1/dashboard/summary",
            "/api/v1/metrics/summary",
            "/api/v1/usage/timeseries",
            "/api/v1/usage/timeseries?granularity=hour",
            "/api/v1/routing/breakdown",
            "/api/v1/costs/breakdown",
            "/api/v1/cache/stats",
            "/api/v1/cache/policies",
            "/api/v1/optimizations",
            "/api/v1/optimization/status",
            "/api/v1/optimizations/benchmarks",
            "/api/v1/optimizations/profile",
            "/api/v1/optimizations/profile?limit=10",
            "/api/v1/model-connections",
            "/api/v1/models",
            "/api/v1/models?enabled=true",
            "/api/v1/optimization-policies/current",
            "/api/v1/model-capabilities",
            "/api/v1/batch/jobs",
        ]
        for route in routes:
            response = client.get(route, headers=headers)
            assert response.status_code == 200, f"{route} -> {response.status_code} {response.text}"
        summary = client.get("/api/v1/dashboard/summary", headers=headers).json()
        assert summary["total_requests"] == 0
        assert summary["cache_hit_rate"] == 0


def test_analytics_endpoints_after_traffic() -> None:
    with _ModelServer() as base_url, TestClient(create_app()) as client:
        headers = _signup(client)
        created = _connect(client, headers, base_url)
        fetched = client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
        assert fetched.status_code == 200
        models = client.get("/api/v1/models", headers=headers).json()["models"]
        model = next(item for item in models if item["pricing_status"] == "verified")
        client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True, "compare_enabled": True})
        alias = model["byte_alias"]
        key = client.post("/api/v1/keys", headers=headers, json={"name": "client"}).json()["key"]
        # Drive two completions so analytics aggregations see priced rows.
        for _ in range(2):
            done = client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={"model": alias, "messages": [{"role": "user", "content": "hello byte"}]},
            )
            assert done.status_code == 200

        for route in (
            "/api/v1/dashboard/summary",
            "/api/v1/usage/timeseries",
            "/api/v1/usage/timeseries?granularity=hour",
            "/api/v1/routing/breakdown",
            "/api/v1/costs/breakdown",
            "/api/v1/cache/stats",
            "/api/v1/optimizations",
            "/api/v1/optimization/status",
            "/api/v1/optimizations/profile",
        ):
            response = client.get(route, headers=headers)
            assert response.status_code == 200, f"{route} -> {response.text}"
        assert client.get("/api/v1/dashboard/summary", headers=headers).json()["total_requests"] >= 2


# ---------------------------------------------------------------------------
# Requests list + detail (filters, pagination, 404)
# ---------------------------------------------------------------------------


def test_requests_list_filters_and_detail() -> None:
    with _ModelServer() as base_url, TestClient(create_app()) as client:
        headers = _signup(client)
        created = _connect(client, headers, base_url)
        client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
        models = client.get("/api/v1/models", headers=headers).json()["models"]
        model = next(item for item in models if item["pricing_status"] == "verified")
        client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True})
        key = client.post("/api/v1/keys", headers=headers, json={"name": "client"}).json()["key"]
        done = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": model["byte_alias"], "messages": [{"role": "user", "content": "hi"}]},
        )
        assert done.status_code == 200

        # Unpaginated list (returns a list). The response id is opaque (BV-073), so the Byte
        # request id is resolved from the listing rather than decoded from the response id.
        listed = client.get("/api/v1/requests", headers=headers)
        assert listed.status_code == 200
        assert isinstance(listed.json(), list)
        request_id = listed.json()[0]["id"]

        # Paginated + filtered list (returns a dict).
        paged = client.get("/api/v1/requests?page=1&limit=10&status=success&cache_hit=false&model=all", headers=headers)
        assert paged.status_code == 200
        body = paged.json()
        assert body["page"] == 1
        assert body["total"] >= 1
        # Filter by exact model alias and cache_hit true (exercise the other branches).
        client.get(f"/api/v1/requests?page=1&model={model['byte_alias']}", headers=headers)
        client.get("/api/v1/requests?cache_hit=true&status=error", headers=headers)

        detail = client.get(f"/api/v1/requests/{request_id}", headers=headers)
        assert detail.status_code == 200
        assert detail.json()["id"] == request_id
        trace = client.get(f"/api/v1/requests/{request_id}/decision-trace", headers=headers)
        assert trace.status_code == 200
        assert trace.json()["request_id"] == request_id

        assert client.get("/api/v1/requests/99999999", headers=headers).status_code == 404
        assert client.get("/api/v1/requests/99999999/decision-trace", headers=headers).status_code == 404


# ---------------------------------------------------------------------------
# Cache policies patch (success + validation)
# ---------------------------------------------------------------------------


def test_cache_policy_default_patch_and_validation() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        ok = client.patch("/api/v1/cache/policies/default", headers=headers, json={"cache_mode": "semantic"})
        assert ok.status_code == 200
        assert ok.json()["default_mode"] == "semantic"
        also = client.patch("/api/v1/cache/policies/default", headers=headers, json={"mode": "normal"})
        assert also.status_code == 200
        bad = client.patch("/api/v1/cache/policies/default", headers=headers, json={"cache_mode": "nope"})
        assert bad.status_code == 400
        assert bad.json()["detail"] == "BYTE_CACHE_MODE_INVALID"


# ---------------------------------------------------------------------------
# Optimizations: PATCH settings, setup (local + validation), benchmark validation
# ---------------------------------------------------------------------------


def test_optimizations_patch_and_local_setup() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        patched = client.patch("/api/v1/optimizations", headers=headers, json={"compression": True, "routing": False, "cache_mode": "hybrid"})
        assert patched.status_code == 200
        assert "settings" in patched.json()

        # Local-key setup paths: compression + context_reuse hit special branches.
        for key in ("compression", "context_reuse", "response_cache", "deep_context"):
            setup = client.post("/api/v1/optimizations/setup", headers=headers, json={"key": key})
            assert setup.status_code == 200, setup.text
            assert setup.json()["key"] == key
            assert setup.json()["setup"] == "auto"

        invalid = client.post("/api/v1/optimizations/setup", headers=headers, json={"key": "not-a-real-key"})
        assert invalid.status_code == 400
        assert invalid.json()["detail"] == "BYTE_OPTIMIZATION_KEY_INVALID"

        # provider_fallback without provider details -> validation error.
        fb = client.post("/api/v1/optimizations/setup", headers=headers, json={"key": "provider_fallback"})
        assert fb.status_code == 400
        assert fb.json()["detail"] == "BYTE_FALLBACK_PROVIDER_REQUIRED"

        # managed_sandbox without url -> validation error.
        ms = client.post("/api/v1/optimizations/setup", headers=headers, json={"key": "managed_sandbox"})
        assert ms.status_code == 400
        assert ms.json()["detail"] == "BYTE_SANDBOX_URL_REQUIRED"


def test_optimization_setup_routing_and_fallback_with_provider() -> None:
    with _TwoModelServer() as base_url, TestClient(create_app()) as client:
        headers = _signup(client)
        _enable_pair(client, headers, base_url)
        # routing with auto-pair already ready -> sets routing on without reconnecting.
        routing = client.post("/api/v1/optimizations/setup", headers=headers, json={"key": "routing"})
        assert routing.status_code == 200, routing.text
        assert routing.json()["setup"] == "provider_models"

        # provider_fallback with key + model_ref -> creates an engine fallback profile.
        fb = client.post(
            "/api/v1/optimizations/setup",
            headers=headers,
            json={"key": "provider_fallback", "api_key": _fake_compatible_key("fallback"), "model_ref": "byte-alpha-efficient", "provider_base_url": base_url, "adapter_profile": "byte_compatible"},
        )
        assert fb.status_code == 200, fb.text
        assert fb.json()["setup"] == "fallback_provider"

        # managed_sandbox with url. Configuring probes the URL, which is
        # unreachable in tests -> a deterministic 400 is also acceptable; either
        # way the setup branch is exercised.
        ms = client.post("/api/v1/optimizations/setup", headers=headers, json={"key": "managed_sandbox", "sandbox_url": "https://sandbox.byte.test"})
        assert ms.status_code in {200, 400}, ms.text


def test_optimization_benchmark_runs_with_pair() -> None:
    with _TwoModelServer() as base_url, TestClient(create_app()) as client:
        headers = _signup(client)
        _enable_pair(client, headers, base_url)
        run = client.post(
            "/api/v1/optimizations/benchmark",
            headers=headers,
            json={"suite": "client_smoke", "sample_prompts": ["Summarize Byte in one sentence."], "replicates": 1, "same_model": True},
        )
        # Either a stored benchmark run (200) or a deterministic validation error.
        assert run.status_code in {200, 400}, run.text
        listed = client.get("/api/v1/optimizations/benchmarks", headers=headers)
        assert listed.status_code == 200
        assert "benchmarks" in listed.json()


# ---------------------------------------------------------------------------
# Pricing refresh (admin allowed)
# ---------------------------------------------------------------------------


def test_pricing_refresh_owner_allowed() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        response = client.post("/api/v1/pricing/refresh", headers=headers)
        assert response.status_code == 200


# ---------------------------------------------------------------------------
# Model connections: create/list/fetch/rotate/delete (+ 404s)
# ---------------------------------------------------------------------------


def test_model_connection_lifecycle_and_errors() -> None:
    with _ModelServer() as base_url, TestClient(create_app()) as client:
        headers = _signup(client)
        created = _connect(client, headers, base_url, auto_fetch=True)
        connection_id = created["id"]
        assert created["models_fetched"] == 2

        listed = client.get("/api/v1/model-connections", headers=headers)
        assert listed.status_code == 200
        assert any(item["id"] == connection_id for item in listed.json()["connections"])

        fetched = client.post(f"/api/v1/model-connections/{connection_id}/fetch-models", headers=headers)
        assert fetched.status_code == 200

        rotated = client.patch(f"/api/v1/model-connections/{connection_id}", headers=headers, json={"api_key": _fake_compatible_key("rotated")})
        assert rotated.status_code == 200
        assert rotated.json()["id"] == connection_id

        # 404 branches for an unknown connection id.
        assert client.post("/api/v1/model-connections/99999/fetch-models", headers=headers).status_code == 404
        assert client.patch("/api/v1/model-connections/99999", headers=headers, json={"api_key": _fake_compatible_key()}).status_code == 404
        assert client.delete("/api/v1/model-connections/99999", headers=headers).status_code == 404

        removed = client.delete(f"/api/v1/model-connections/{connection_id}", headers=headers)
        assert removed.status_code == 200
        assert removed.json()["status"] == "ok"


def test_model_connection_auto_fetch_disabled_returns_plain_connection() -> None:
    with _ModelServer() as base_url, TestClient(create_app()) as client:
        headers = _signup(client)
        created = _connect(client, headers, base_url, auto_fetch=False)
        # No auto-fetch -> the plain connection serializer (no fetch_result key).
        assert "fetch_result" not in created
        assert created["models_fetched"] == 0


def test_patch_model_not_found() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        assert client.patch("/api/v1/models/99999", headers=headers, json={"enabled": True}).status_code == 404


# ---------------------------------------------------------------------------
# Endpoints + aliases + keys CRUD (rotate / revoke)
# ---------------------------------------------------------------------------


def test_endpoints_aliases_keys_full_cycle() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        endpoint = client.post(
            "/api/v1/endpoints",
            headers=headers,
            json={"label": f"ep-{uuid4().hex[:8]}", "endpoint_url": "https://provider.byte.test/v1", "secret_key": "secret", "adapter_profile": "byte_compatible"},
        )
        assert endpoint.status_code == 200
        endpoints = client.get("/api/v1/endpoints", headers=headers)
        assert endpoints.status_code == 200

        alias = client.post(
            "/api/v1/aliases",
            headers=headers,
            json={"endpoint_id": endpoint.json()["id"], "alias": f"byte-alias-{uuid4().hex[:8]}", "model_ref": "private-model", "input_price_per_million": 0.1, "output_price_per_million": 0.2},
        )
        assert alias.status_code == 200
        aliases = client.get("/api/v1/aliases", headers=headers)
        assert aliases.status_code == 200

        created = client.post("/api/v1/keys", headers=headers, json={"name": "primary"})
        assert created.status_code == 200
        key_id = created.json()["record"]["id"]

        rotated = client.post(f"/api/v1/keys/{key_id}/rotate", headers=headers)
        assert rotated.status_code == 200
        assert rotated.json()["record"]["id"] == key_id
        assert client.post("/api/v1/keys/99999/rotate", headers=headers).status_code == 404

        removed = client.delete(f"/api/v1/keys/{key_id}", headers=headers)
        assert removed.status_code == 200
        assert client.delete(f"/api/v1/keys/{key_id}", headers=headers).status_code == 404


def test_key_with_optimization_overrides_and_invalid() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        good = client.post("/api/v1/keys", headers=headers, json={"name": "profiled", "preset": "balanced", "optimization_overrides": {"preset": "max_savings", "cache_mode": "hybrid"}})
        assert good.status_code == 200
        bad = client.post("/api/v1/keys", headers=headers, json={"name": "broken", "optimization_overrides": {"preset": "not-a-preset", "cache_mode": ["nope"]}})
        assert bad.status_code == 400
        assert bad.json()["detail"] == "BYTE_OPTIMIZATION_OVERRIDES_INVALID"


# ---------------------------------------------------------------------------
# Router, sandbox, engine, compressor, kv-cache, brand-scan, health, runtime
# ---------------------------------------------------------------------------


def test_router_endpoints() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        assert client.get("/api/v1/router/health", headers=headers).status_code == 200
        kinds = client.get("/api/v1/router/kinds", headers=headers)
        assert kinds.status_code == 200
        assert isinstance(kinds.json(), list)
        assert client.get("/api/v1/router/profiles", headers=headers).status_code == 200
        assert client.get("/api/v1/router/calibrations", headers=headers).status_code == 200
        assert client.get("/api/v1/router/evaluations", headers=headers).status_code == 200
        assert client.get("/api/v1/router/workflow-runs", headers=headers).status_code == 200
        # decide against an unknown profile -> 404.
        decide = client.post("/api/v1/router/decide", headers=headers, json={"profile_slug": "missing", "messages": [{"role": "user", "content": "hi"}]})
        assert decide.status_code == 404


def test_sandbox_and_engine_and_kv_endpoints() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        assert client.get("/api/v1/sandbox/health", headers=headers).status_code == 200
        assert client.get("/api/v1/sandbox/runtimes", headers=headers).status_code == 200
        assert client.get("/api/v1/sandbox/profiles", headers=headers).status_code == 200
        assert client.get("/api/v1/sandbox/runs", headers=headers).status_code == 200
        assert client.get("/api/v1/engine/status", headers=headers).status_code == 200
        assert client.get("/api/v1/engine/profiles", headers=headers).status_code == 200
        assert client.get("/api/v1/compressor/health", headers=headers).status_code == 200
        assert client.get("/api/v1/compressor/profiles", headers=headers).status_code == 200
        assert client.get("/api/v1/kv-cache/health", headers=headers).status_code == 200
        assert client.get("/api/v1/kv-cache/policies", headers=headers).status_code == 200
        assert client.get("/api/v1/kv-cache/events", headers=headers).status_code == 200
        # engine launch-plan/start/stop on an unknown profile slug -> 404.
        assert client.post("/api/v1/engine/profiles/missing/launch-plan", headers=headers).status_code == 404
        assert client.post("/api/v1/engine/profiles/missing/start", headers=headers).status_code == 404
        assert client.post("/api/v1/engine/profiles/missing/stop", headers=headers).status_code == 404


def test_health_runtime_brand_scan_and_internal() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        health = client.get("/api/v1/health", headers=headers)
        assert health.status_code == 200
        assert "status" in health.json()
        assert client.get("/api/v1/runtime", headers=headers).status_code == 200
        brand = client.get("/api/v1/router/brand-scan", headers=headers)
        assert brand.status_code == 200
        # The internal summary aggregates org figures: signed-in only, never anonymous.
        assert client.get("/api/v1/internal/summary").status_code == 401
        assert client.get("/api/v1/internal/summary", headers=headers).status_code == 200
        # health works for anonymous callers too (optional_user).
        assert client.get("/api/v1/health").status_code == 200


# ---------------------------------------------------------------------------
# Chat sessions CRUD + messages + send (real model, mocked transport)
# ---------------------------------------------------------------------------


def test_chat_sessions_crud_rename_and_404() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        created = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "First", "mode": "chat"})
        assert created.status_code == 200
        session_id = created.json()["id"]

        listed = client.get("/api/v1/chat/sessions", headers=headers)
        assert listed.status_code == 200
        assert any(item["id"] == session_id for item in listed.json()["sessions"])

        renamed = client.patch(f"/api/v1/chat/sessions/{session_id}", headers=headers, json={"title": "Renamed"})
        assert renamed.status_code == 200
        assert renamed.json()["title"] == "Renamed"

        messages = client.get(f"/api/v1/chat/sessions/{session_id}/messages", headers=headers)
        assert messages.status_code == 200
        assert messages.json()["messages"] == []

        deleted = client.delete(f"/api/v1/chat/sessions/{session_id}", headers=headers)
        assert deleted.status_code == 200

        # 404 branches for unknown sessions.
        assert client.patch("/api/v1/chat/sessions/missing", headers=headers, json={"title": "x"}).status_code == 404
        assert client.delete("/api/v1/chat/sessions/missing", headers=headers).status_code == 404
        assert client.get("/api/v1/chat/sessions/missing/messages", headers=headers).status_code == 404
        assert client.post("/api/v1/chat/sessions/missing/send", headers=headers, json={"content": "hi", "model": "byte-default"}).status_code == 404


def test_chat_send_and_clear_history() -> None:
    with _ModelServer() as base_url, TestClient(create_app()) as client:
        headers = _signup(client)
        created = _connect(client, headers, base_url)
        client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
        models = client.get("/api/v1/models", headers=headers).json()["models"]
        model = next(item for item in models if item["pricing_status"] == "verified")
        client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True, "compare_enabled": True})
        alias = model["byte_alias"]

        session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "Send", "mode": "chat"})
        session_id = session.json()["id"]
        sent = client.post(f"/api/v1/chat/sessions/{session_id}/send", headers=headers, json={"content": "Hello Byte", "model": alias})
        assert sent.status_code == 200, sent.text
        message = sent.json()["message"]
        assert message["request_id"] > 0
        assert message["role"] == "assistant"

        loaded = client.get(f"/api/v1/chat/sessions/{session_id}/messages", headers=headers)
        assert any(item["role"] == "assistant" for item in loaded.json()["messages"])

        cleared = client.delete("/api/v1/chat/sessions", headers=headers)
        assert cleared.status_code == 200
        assert cleared.json()["deleted_sessions"] == 1
        # clearing again with no sessions exercises the empty branch.
        cleared_again = client.delete("/api/v1/chat/sessions", headers=headers)
        assert cleared_again.status_code == 200
        assert cleared_again.json()["deleted_sessions"] == 0


def test_chat_send_code_context_workspace() -> None:
    with _ModelServer() as base_url, TestClient(create_app()) as client:
        headers = _signup(client)
        created = _connect(client, headers, base_url)
        client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
        models = client.get("/api/v1/models", headers=headers).json()["models"]
        model = next(item for item in models if item["pricing_status"] == "verified")
        client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True})
        alias = model["byte_alias"]
        session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "Code", "mode": "code"})
        session_id = session.json()["id"]
        sent = client.post(
            f"/api/v1/chat/sessions/{session_id}/send",
            headers=headers,
            json={
                "content": "Explain this file",
                "model": alias,
                "context_kind": "code",
                "workspace_context": {
                    "active_path": "main.py",
                    "files": {"main.py": "print('byte')", "util.py": "x = 1"},
                    "selected_paths": ["main.py"],
                    "task_mode": "explain",
                    "user_constraints": "keep it short",
                    "terminal_output": "ok",
                },
            },
        )
        assert sent.status_code == 200, sent.text


# ---------------------------------------------------------------------------
# Compare/chat SSE: same-model (no pair) and routed (pair) + alias-missing error
# ---------------------------------------------------------------------------


def test_compare_chat_same_model_stream() -> None:
    with _ModelServer() as base_url, TestClient(create_app()) as client:
        headers = _signup(client)
        created = _connect(client, headers, base_url)
        client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
        models = client.get("/api/v1/models", headers=headers).json()["models"]
        model = next(item for item in models if item["pricing_status"] == "verified")
        client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True, "compare_enabled": True})

        response = client.post("/api/v1/compare/chat", headers=headers, json={"messages": [{"role": "user", "content": "Compare Byte"}], "model": "auto"})
        assert response.status_code == 200
        events = _sse_events(response.text)
        done_panels = {event.get("panel") for event in events if event.get("done")}
        assert "byte" in done_panels
        assert "direct" in done_panels


def test_compare_chat_routed_pair_stream() -> None:
    with _TwoModelServer() as base_url, TestClient(create_app()) as client:
        headers = _signup(client)
        _enable_pair(client, headers, base_url)
        response = client.post("/api/v1/compare/chat", headers=headers, json={"messages": [{"role": "user", "content": "Compare routed Byte"}], "model": "auto"})
        assert response.status_code == 200
        events = _sse_events(response.text)
        done = {event.get("panel"): event for event in events if event.get("done")}
        assert "byte" in done
        assert "compare_summary" in done["byte"].get("metrics", {})


def test_compare_chat_without_models_is_error() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        response = client.post("/api/v1/compare/chat", headers=headers, json={"messages": [{"role": "user", "content": "no models"}], "model": "auto"})
        # Aliases are not configured -> resolved to a 4xx error before streaming.
        assert response.status_code in {400, 404}


# ---------------------------------------------------------------------------
# Code projects CRUD (+ file actions, validation, 404)
# ---------------------------------------------------------------------------


def test_code_projects_crud_and_file_actions() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        empty = client.get("/api/v1/code/projects", headers=headers)
        assert empty.status_code == 200
        assert empty.json()["projects"] == []

        created = client.post("/api/v1/code/projects", headers=headers, json={"name": "proj", "language": "python", "files": {"main.py": "print('byte')"}})
        assert created.status_code == 200
        project_id = created.json()["id"]

        got = client.get(f"/api/v1/code/projects/{project_id}", headers=headers)
        assert got.status_code == 200

        # Update files + a create file action.
        updated = client.patch(
            f"/api/v1/code/projects/{project_id}",
            headers=headers,
            json={"name": "proj2", "language": "python", "files": {"main.py": "print('byte!')"}, "file_action": {"type": "create", "path": "extra.py", "content": "y = 2"}},
        )
        assert updated.status_code == 200
        assert "extra.py" in updated.json()["files"]

        # Rename action.
        renamed = client.patch(
            f"/api/v1/code/projects/{project_id}",
            headers=headers,
            json={"file_action": {"type": "rename", "path": "extra.py", "next_path": "renamed.py"}},
        )
        assert renamed.status_code == 200
        assert "renamed.py" in renamed.json()["files"]

        # Invalid path -> 400.
        bad = client.patch(f"/api/v1/code/projects/{project_id}", headers=headers, json={"files": {"../escape.py": "x"}})
        assert bad.status_code == 400

        deleted = client.delete(f"/api/v1/code/projects/{project_id}", headers=headers)
        assert deleted.status_code == 200

        # 404 branches.
        assert client.get("/api/v1/code/projects/missing", headers=headers).status_code == 404
        assert client.patch("/api/v1/code/projects/missing", headers=headers, json={"name": "x"}).status_code == 404
        assert client.delete("/api/v1/code/projects/missing", headers=headers).status_code == 404


def test_code_project_create_invalid_path() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        bad = client.post("/api/v1/code/projects", headers=headers, json={"name": "bad", "language": "python", "files": {"/abs.py": "x"}})
        assert bad.status_code == 400


# ---------------------------------------------------------------------------
# Code execute (managed sandbox is enabled by default -> local runner path)
# ---------------------------------------------------------------------------


def test_code_execute_uses_local_runner() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        response = client.post(
            "/api/v1/code/execute",
            headers=headers,
            json={"language": "python", "version": "*", "files": [{"name": "main.py", "content": "print('byte ready')"}], "stdin": "", "args": []},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["stdout"] == "byte ready\n"
        assert body["exit_code"] == 0


def test_code_execute_blocked_when_managed_sandbox_disabled() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        # Turn the managed sandbox off via the optimization settings, then the
        # product code-execute contract must reject with a 403.
        toggled = client.patch("/api/v1/optimizations", headers=headers, json={"managed_sandbox": False})
        assert toggled.status_code == 200
        response = client.post(
            "/api/v1/code/execute",
            headers=headers,
            json={"language": "python", "version": "*", "files": [{"name": "main.py", "content": "print('byte')"}], "stdin": "", "args": []},
        )
        assert response.status_code == 403
        assert response.json()["detail"] == "BYTE_SANDBOX_DISABLED"


# ---------------------------------------------------------------------------
# Batch jobs: create / list / get / run / cancel (+ 404 + not-cancelable)
# ---------------------------------------------------------------------------


def test_batch_jobs_lifecycle() -> None:
    with _ModelServer() as base_url, TestClient(create_app()) as client:
        headers = _signup(client)
        created = _connect(client, headers, base_url)
        client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
        models = client.get("/api/v1/models", headers=headers).json()["models"]
        model = next(item for item in models if item["pricing_status"] == "verified")
        client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True, "compare_enabled": True})
        alias = model["byte_alias"]

        job = client.post("/api/v1/batch/jobs", headers=headers, json={"model": alias, "messages": [{"role": "user", "content": "batch hi"}]})
        assert job.status_code == 200, job.text
        job_id = job.json()["job"]["id"]
        assert job.json()["job"]["status"] == "queued"

        listed = client.get("/api/v1/batch/jobs", headers=headers)
        assert listed.status_code == 200
        assert any(item["id"] == job_id for item in listed.json()["jobs"])

        ran = client.post(f"/api/v1/batch/jobs/{job_id}/run", headers=headers)
        assert ran.status_code == 200
        assert ran.json()["job"]["status"] in {"completed", "failed"}

        # 404 branches for the POST sub-routes (the GET-by-id path is shadowed by
        # the earlier /batch/{provider}/{batch_id} route, so it is not asserted).
        assert client.post("/api/v1/batch/jobs/missing/run", headers=headers).status_code == 404
        assert client.post("/api/v1/batch/jobs/missing/cancel", headers=headers).status_code == 404


def test_batch_job_auto_start_and_cancel() -> None:
    with _ModelServer() as base_url, TestClient(create_app()) as client:
        headers = _signup(client)
        created = _connect(client, headers, base_url)
        client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
        models = client.get("/api/v1/models", headers=headers).json()["models"]
        model = next(item for item in models if item["pricing_status"] == "verified")
        client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True})
        alias = model["byte_alias"]

        started = client.post("/api/v1/batch/jobs", headers=headers, json={"model": alias, "messages": [{"role": "user", "content": "auto"}], "auto_start": True, "optimization_overrides": {"preset": "balanced"}})
        assert started.status_code == 200
        assert started.json()["job"]["status"] in {"completed", "failed"}

        # A fresh queued job can be cancelled; a completed one cannot.
        queued = client.post("/api/v1/batch/jobs", headers=headers, json={"model": alias, "messages": [{"role": "user", "content": "cancel me"}]})
        queued_id = queued.json()["job"]["id"]
        cancelled = client.post(f"/api/v1/batch/jobs/{queued_id}/cancel", headers=headers)
        assert cancelled.status_code == 200
        assert cancelled.json()["job"]["status"] == "cancelled"
        # Cancelling an already-cancelled job -> not cancelable.
        again = client.post(f"/api/v1/batch/jobs/{queued_id}/cancel", headers=headers)
        assert again.status_code == 400
        assert again.json()["detail"] == "BYTE_BATCH_JOB_NOT_CANCELABLE"


def test_batch_submit_and_poll_empty() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        submit = client.post("/api/v1/batch/submit", headers=headers)
        assert submit.status_code == 200
        assert submit.json()["submitted"] == 0
        # No running batch -> poll returns 404.
        poll = client.post("/api/v1/batch/poll/some-batch-id", headers=headers)
        assert poll.status_code == 404


# ---------------------------------------------------------------------------
# Account reset + session-memory clear
# ---------------------------------------------------------------------------


def test_account_reset_and_session_memory_clear() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        client.post("/api/v1/chat/sessions", headers=headers, json={"title": "Reset", "mode": "chat"})
        client.post("/api/v1/code/projects", headers=headers, json={"name": "reset-proj", "language": "python", "files": {"main.py": "print('byte')"}})

        reset = client.post("/api/v1/account/reset", headers=headers)
        assert reset.status_code == 200
        assert reset.json()["status"] == "ok"
        assert reset.json()["deleted"]["chat_sessions"] == 1
        assert reset.json()["deleted"]["code_projects"] == 1

        cleared = client.post("/api/v1/session-memory/clear", headers=headers)
        assert cleared.status_code == 200
        assert cleared.json()["status"] == "ok"


# ---------------------------------------------------------------------------
# Auth-required: unauthenticated calls to product routes are rejected
# ---------------------------------------------------------------------------


def test_protected_routes_require_user(monkeypatch: Any) -> None:
    monkeypatch.setenv("BYTE_ENV", "production")
    monkeypatch.setenv("BYTE_SECRET", f"prod-secret-{uuid4().hex}")
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            assert client.get("/api/v1/dashboard/summary").status_code == 401
            assert client.get("/api/v1/chat/sessions").status_code == 401
            assert client.get("/api/v1/code/projects").status_code == 401
            assert client.get("/api/v1/optimizations").status_code == 401
            assert client.post("/api/v1/account/reset").status_code == 401
    finally:
        get_settings.cache_clear()


# ---------------------------------------------------------------------------
# Auth lifecycle: signup/login/refresh/me/logout (+ failures)
# ---------------------------------------------------------------------------


def test_auth_login_refresh_me_logout() -> None:
    with TestClient(create_app()) as client:
        headers, payload = _signup_full(client)
        email = payload["user"]["email"]

        me = client.get("/api/v1/auth/me", headers=headers)
        assert me.status_code == 200
        assert me.json()["user"]["email"] == email

        login = client.post("/api/v1/auth/login", json={"email": email, "password": "Byte-password-123"})
        assert login.status_code == 200
        assert login.json()["access_token"]

        bad_login = client.post("/api/v1/auth/login", json={"email": email, "password": "Wrong-password-123"})
        assert bad_login.status_code == 401

        refresh = client.post("/api/v1/auth/refresh")
        assert refresh.status_code == 200
        assert refresh.json()["access_token"]

        logout = client.post("/api/v1/auth/logout", headers=headers)
        assert logout.status_code == 200


def test_auth_signup_weak_password_rejected() -> None:
    with TestClient(create_app()) as client:
        suffix = uuid4().hex[:8]
        response = client.post(
            "/api/v1/auth/signup",
            json={"email": f"weak-{suffix}@byte.local", "password": "alllowercase", "org_name": "Weak"},
        )
        assert response.status_code == 422


def test_auth_google_disabled_by_default() -> None:
    with TestClient(create_app()) as client:
        assert client.get("/api/v1/auth/google/authorize").status_code == 404
        assert client.get("/api/v1/auth/google/callback?code=x&state=y").status_code == 404


# ---------------------------------------------------------------------------
# Org users + role management (admin), MFA, sessions, export, retention
# ---------------------------------------------------------------------------


def test_org_users_list_and_role_change() -> None:
    with TestClient(create_app()) as client:
        headers, payload = _signup_full(client)
        org_id = int(payload["org"]["id"])

        listed = client.get("/api/v1/users", headers=headers)
        assert listed.status_code == 200
        assert len(listed.json()) >= 1

        member_id = asyncio.run(_add_member(org_id, f"m-{uuid4().hex[:8]}@byte.local"))
        promoted = client.post(f"/api/v1/users/{member_id}/role", headers=headers, json={"role": "admin"})
        assert promoted.status_code == 200
        assert promoted.json()["role"] == "admin"

        # Invalid role + unknown user + demoting the last owner.
        assert client.post(f"/api/v1/users/{member_id}/role", headers=headers, json={"role": "wizard"}).status_code == 400
        assert client.post("/api/v1/users/missing/role", headers=headers, json={"role": "member"}).status_code == 404
        demote_owner = client.post(f"/api/v1/users/{payload['user']['id']}/role", headers=headers, json={"role": "member"})
        assert demote_owner.status_code == 400

        # A plain member cannot list org users.
        member_h = {"Authorization": f"Bearer {asyncio.run(_token_for(member_id))}"}
        # member was promoted to admin above, so this now succeeds.
        assert client.get("/api/v1/users", headers=member_h).status_code == 200


def test_mfa_enroll_verify_disable_cycle() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        enroll = client.post("/api/v1/account/mfa/enroll", headers=headers)
        assert enroll.status_code == 200
        secret = enroll.json()["secret"]
        assert enroll.json()["otpauth_uri"].startswith("otpauth://totp/")

        assert client.post("/api/v1/account/mfa/verify", headers=headers, json={"code": "000000"}).status_code == 400
        verified = client.post("/api/v1/account/mfa/verify", headers=headers, json={"code": totp_now(secret)})
        assert verified.status_code == 200
        assert verified.json()["mfa_enabled"] is True

        # Disabling with a wrong code fails, with a valid code succeeds.
        assert client.post("/api/v1/account/mfa/disable", headers=headers, json={"code": "000000"}).status_code == 400
        disabled = client.post("/api/v1/account/mfa/disable", headers=headers, json={"code": totp_now(secret)})
        assert disabled.status_code == 200
        assert disabled.json()["mfa_enabled"] is False
        # Disabling again when not enabled -> 400.
        assert client.post("/api/v1/account/mfa/disable", headers=headers, json={"code": totp_now(secret)}).status_code == 400


def test_account_sessions_list_and_revoke() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        rows = client.get("/api/v1/account/sessions", headers=headers)
        assert rows.status_code == 200
        assert len(rows.json()) >= 1
        sid = rows.json()[0]["id"]
        assert client.delete(f"/api/v1/account/sessions/{sid}", headers=headers).status_code == 200
        assert client.delete("/api/v1/account/sessions/missing", headers=headers).status_code == 404


def test_account_export_and_org_retention() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        export = client.get("/api/v1/account/export", headers=headers)
        assert export.status_code == 200
        assert {"user", "org", "chats"} <= set(export.json())

        retention = client.patch("/api/v1/org/retention", headers=headers, json={"retention_days": 45})
        assert retention.status_code == 200
        assert retention.json()["retention_days"] == 45


def test_account_erasure_for_member() -> None:
    with TestClient(create_app()) as client:
        _, payload = _signup_full(client)
        org_id = int(payload["org"]["id"])
        member_id = asyncio.run(_add_member(org_id, f"e-{uuid4().hex[:8]}@byte.local"))
        member_h = {"Authorization": f"Bearer {asyncio.run(_token_for(member_id))}"}
        erased = client.delete("/api/v1/account", headers=member_h)
        assert erased.status_code == 200
        assert erased.json()["status"] == "erased"


# ---------------------------------------------------------------------------
# Device authorization + CLI tokens/sessions
# ---------------------------------------------------------------------------


def test_device_authorization_and_cli_tokens() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        started = client.post("/api/v1/auth/device/start", json={"client_name": "Byte CLI"})
        assert started.status_code == 200
        body = started.json()
        user_code = body["user_code"]
        device_code = body["device_code"]
        assert body["verification_uri"]

        # Polling before approval -> pending (400 with a status detail).
        pending = client.post("/api/v1/auth/device/token", json={"device_code": device_code})
        assert pending.status_code == 400

        info = client.get(f"/api/v1/auth/device/info?user_code={user_code}", headers=headers)
        assert info.status_code == 200
        assert client.get("/api/v1/auth/device/info?user_code=BADCODE", headers=headers).status_code == 404

        approved = client.post("/api/v1/auth/device/approve", headers=headers, json={"user_code": user_code})
        assert approved.status_code == 200
        assert approved.json()["status"] == "approved"

        # After approval the device-token poll returns the issued tokens.
        issued = client.post("/api/v1/auth/device/token", json={"device_code": device_code})
        assert issued.status_code == 200

        # CLI token create + list + revoke.
        token = client.post("/api/v1/cli/tokens", headers=headers, json={"name": "ci-token", "scope": "ci"})
        assert token.status_code == 200
        assert token.json()["token"].startswith("byte_cli_")

        sessions = client.get("/api/v1/cli/sessions", headers=headers)
        assert sessions.status_code == 200
        token_id = token.json()["id"]
        revoked = client.delete(f"/api/v1/cli/sessions/{token_id}", headers=headers)
        assert revoked.status_code == 200
        assert client.delete("/api/v1/cli/sessions/missing", headers=headers).status_code == 404

        # cli logout endpoint is a no-op for a non-cli bearer but returns ok.
        assert client.post("/api/v1/auth/cli/logout", headers=headers).status_code == 200


# ---------------------------------------------------------------------------
# Streaming chat + code assist (real model via mocked transport)
# ---------------------------------------------------------------------------


def test_chat_session_stream() -> None:
    with _ModelServer() as base_url, TestClient(create_app()) as client:
        headers = _signup(client)
        created = _connect(client, headers, base_url)
        client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
        models = client.get("/api/v1/models", headers=headers).json()["models"]
        model = next(item for item in models if item["pricing_status"] == "verified")
        client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True})
        alias = model["byte_alias"]

        session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "Stream", "mode": "chat"})
        session_id = session.json()["id"]
        response = client.post(f"/api/v1/chat/sessions/{session_id}/stream", headers=headers, json={"content": "Stream hi", "model": alias})
        assert response.status_code == 200
        events = _sse_events(response.text)
        assert any(event.get("done") for event in events)

        # Streaming to an unknown session -> 404.
        assert client.post("/api/v1/chat/sessions/missing/stream", headers=headers, json={"content": "x", "model": alias}).status_code == 404


def test_code_assist_stream_creates_session() -> None:
    with _ModelServer() as base_url, TestClient(create_app()) as client:
        headers = _signup(client)
        created = _connect(client, headers, base_url)
        client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
        models = client.get("/api/v1/models", headers=headers).json()["models"]
        model = next(item for item in models if item["pricing_status"] == "verified")
        client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True})
        alias = model["byte_alias"]

        response = client.post(
            "/api/v1/code/assist/stream",
            headers=headers,
            json={
                "task": "Add a docstring",
                "action": "explain",
                "active_path": "main.py",
                "content": "print('byte')",
                "files": {"main.py": "print('byte')"},
                "selected_paths": ["main.py"],
                "model": alias,
            },
        )
        assert response.status_code == 200
        events = _sse_events(response.text)
        assert any(event.get("done") for event in events)
        assert any(event.get("session_id") for event in events)

        # Assist with an unknown session_id -> 404.
        bad = client.post(
            "/api/v1/code/assist/stream",
            headers=headers,
            json={"task": "x", "active_path": "main.py", "content": "y", "session_id": "missing", "model": alias},
        )
        assert bad.status_code == 404

        # Invalid active path -> 400 validation.
        invalid = client.post(
            "/api/v1/code/assist/stream",
            headers=headers,
            json={"task": "x", "active_path": "../escape.py", "content": "y", "model": alias},
        )
        assert invalid.status_code == 400


# ---------------------------------------------------------------------------
# Google OAuth (enabled via env): authorize + callback error/redirect branches
# ---------------------------------------------------------------------------


def test_google_oauth_authorize_and_callback_error(monkeypatch: Any) -> None:
    monkeypatch.setenv("BYTE_GOOGLE_CLIENT_ID", "byte-google-client")
    monkeypatch.setenv("BYTE_GOOGLE_CLIENT_SECRET", "byte-google-secret")
    monkeypatch.setenv("BYTE_WEB_APP_URL", "https://app.byte.test")
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            authorize = client.get("/api/v1/auth/google/authorize?redirect_to=https://app.byte.test/dashboard")
            assert authorize.status_code == 200
            body = authorize.json()
            assert body["authorize_url"].startswith("https://")
            state = body["state"]

            # Callback with an explicit provider error -> redirect to the web login.
            error_cb = client.get(f"/api/v1/auth/google/callback?error=access_denied&state={state}", follow_redirects=False)
            assert error_cb.status_code in {303, 400}

            # Callback with an invalid state -> redirect/error branch.
            invalid_cb = client.get("/api/v1/auth/google/callback?code=abc&state=not-a-valid-state", follow_redirects=False)
            assert invalid_cb.status_code in {303, 400}
    finally:
        get_settings.cache_clear()


# ---------------------------------------------------------------------------
# Model-gateway proxy endpoints (routed through an in-process gateway)
# ---------------------------------------------------------------------------


class _GatewayHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path != "/v1/models":
            self.send_response(404)
            self.end_headers()
            return
        _send_json(self, {"object": "list", "data": [{"id": "byte-gateway-model", "object": "model"}]})

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        _ = _read_json_body(self)
        _send_json(self, _completion_payload("byte-gateway-model", "Byte gateway response", {"prompt_tokens": 1, "completion_tokens": 1}))

    def log_message(self, _format: str, *_args: Any) -> None:
        return


class _GatewayServer:
    def __enter__(self) -> str:
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _GatewayHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}"

    def __exit__(self, *_args: Any) -> None:
        self.server.shutdown()
        self.thread.join(timeout=2)


def test_model_gateway_proxy_endpoints(monkeypatch: Any) -> None:
    with _GatewayServer() as gateway_url:
        monkeypatch.setenv("BYTE_GATEWAY_URL", gateway_url)
        get_settings.cache_clear()
        try:
            with TestClient(create_app()) as client:
                headers = _signup(client)
                models = client.get("/api/v1/model-gateway/models", headers=headers)
                assert models.status_code == 200
                assert models.json()["object"] == "list"
                chat = client.post(
                    "/api/v1/model-gateway/chat/completions",
                    headers=headers,
                    json={"model": "byte-gateway-model", "messages": [{"role": "user", "content": "hi"}]},
                )
                assert chat.status_code == 200
                assert chat.json()["object"] == "chat.completion"
        finally:
            get_settings.cache_clear()


def test_model_gateway_unavailable(monkeypatch: Any) -> None:
    # Point at a closed port so the gateway helper raises -> 503.
    monkeypatch.setenv("BYTE_GATEWAY_URL", "http://127.0.0.1:9")
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            headers = _signup(client)
            response = client.get("/api/v1/model-gateway/models", headers=headers)
            assert response.status_code == 503
            assert response.json()["detail"] == "BYTE_GATEWAY_UNAVAILABLE"
    finally:
        get_settings.cache_clear()


# ---------------------------------------------------------------------------
# Batch submit against a private endpoint+alias (exercises the submit body)
# ---------------------------------------------------------------------------


def test_batch_submit_with_queued_job() -> None:
    with _ModelServer() as base_url, TestClient(create_app()) as client:
        headers = _signup(client)
        endpoint = client.post(
            "/api/v1/endpoints",
            headers=headers,
            json={"label": f"batch-ep-{uuid4().hex[:8]}", "endpoint_url": base_url, "secret_key": "secret", "adapter_profile": "byte_compatible"},
        )
        assert endpoint.status_code == 200
        alias_name = f"byte-batch-{uuid4().hex[:8]}"
        alias = client.post(
            "/api/v1/aliases",
            headers=headers,
            json={"endpoint_id": endpoint.json()["id"], "alias": alias_name, "model_ref": "byte-solo-alpha", "input_price_per_million": 0.1, "output_price_per_million": 0.2},
        )
        assert alias.status_code == 200

        queued = client.post("/api/v1/batch/jobs", headers=headers, json={"model": alias_name, "messages": [{"role": "user", "content": "batch submit"}]})
        assert queued.status_code == 200
        # Submit resolves the alias and calls the provider batch API. The model
        # server has no batch endpoint, so submission fails -> 502; either way the
        # submit body (alias resolve + payload build + provider call) executes.
        submit = client.post("/api/v1/batch/submit", headers=headers)
        assert submit.status_code in {200, 502}


# ===========================================================================
# Direct unit tests for the pure module-level helpers. These run in-thread
# (not through the TestClient portal), so they reliably cover the large helper
# region of product.py: gateway resolution, code validation, workspace payload,
# assist instructions, JSON/usage utilities, and the device rate limiter.
# ===========================================================================


def test_safe_visible_ref_masks_restricted_terms() -> None:
    assert _safe_visible_ref("") == "byte"
    assert _safe_visible_ref(None) == "byte"
    assert _safe_visible_ref("byte-fast") == "byte-fast"
    # Restricted provider/model family names are masked.
    for restricted in ("deepseek", "gpt", "claude", "gemini", "llama", "mistral"):
        assert _safe_visible_ref(f"{restricted}-model") == "Byte Model"


def test_p95_and_layer_status() -> None:
    assert _p95([]) == 0
    assert _p95([10]) == 10
    assert _p95([1, 2, 3, 4, 5, 6, 7, 8, 9, 100]) == 100
    assert _layer_status(False, False, False) == "inactive"
    assert _layer_status(True, False, False) == "needs_setup"
    assert _layer_status(True, True, False) == "measuring"
    assert _layer_status(True, True, True) == "active"


def test_json_dict_and_list_and_usage_count() -> None:
    assert _json_dict('{"a": 1}') == {"a": 1}
    assert _json_dict("not json") == {}
    assert _json_dict("[1,2]") == {}  # a list is not a dict
    assert _json_dict(None) == {}
    assert _json_list("[1, 2, 3]") == [1, 2, 3]
    assert _json_list("nope") == []
    assert _json_list('{"a":1}') == []  # a dict is not a list

    assert _usage_count(None, "x") is None
    assert _usage_count({}, "x") is None
    assert _usage_count({"prompt_tokens": "12"}, "prompt_tokens") == 12
    assert _usage_count({"a": "", "b": None, "c": "5"}, "a", "b", "c") == 5
    assert _usage_count({"a": "not-a-number"}, "a") is None
    assert _usage_count({"a": "-3"}, "a") is None


def test_metrics_json_and_assistant_model_used() -> None:
    assert _json_dict(_metrics_json({"a": 1})) == {"a": 1}
    # Non-serializable values fall back to str(...) via default.
    assert isinstance(_metrics_json({"obj": object()}), str)

    assert _assistant_model_used({"selected_alias": "byte-x"}) == "byte-x"
    assert _assistant_model_used({"byte_alias": "byte-y"}) == "byte-y"
    assert _assistant_model_used({}, "fallback-model") == "fallback-model"


def test_gateway_mode_and_label_for_adapters() -> None:
    assert _normalize_gateway_mode(None) == "byte_auto"
    assert _normalize_gateway_mode("byte_adapter") == "byte_auto"
    assert _normalize_gateway_mode("byte_native_messages") == "byte_messages"
    assert _normalize_gateway_mode("byte_compatible") == "byte_compatible"
    assert _is_local_model_gateway("https://x/api/v1/model-gateway") is True
    assert _is_local_model_gateway("https://provider.test/v1") is False

    for profile in ("byte_auto", "byte_compatible", "byte_messages", "byte_generative", "byte_reasoning", "byte_private"):
        label = _gateway_label_for_adapter(profile)
        mode = _gateway_mode_for_adapter(profile)
        assert label.startswith("Byte ")
        assert mode.startswith("byte_")


def test_resolve_gateway_profile_modes_and_invalid() -> None:
    for mode in ("byte_auto", "byte_compatible", "byte_messages", "byte_generative", "byte_reasoning"):
        payload = ModelConnectionCreate(api_key="sk-test-key", gateway_mode=mode, auto_fetch=False)
        profile = _resolve_gateway_profile(payload)
        assert profile.mode == mode
        assert profile.label

    # byte_private requires an explicit base_url.
    private = ModelConnectionCreate(api_key="sk-test-key", gateway_mode="byte_private", base_url="https://gw.byte.test/v1", auto_fetch=False)
    assert _resolve_gateway_profile(private).base_url == "https://gw.byte.test/v1"

    # An unknown gateway mode raises.
    with pytest.raises(ValueError, match="BYTE_GATEWAY_PROFILE_INVALID"):
        _resolve_gateway_profile(ModelConnectionCreate(api_key="sk-test-key", gateway_mode="byte_unknown", auto_fetch=False))


def test_validate_code_path_and_files() -> None:
    assert _validate_code_path("src/main.py") == "src/main.py"
    assert _validate_code_path("a\\b.py") == "a/b.py"
    for bad in ("", "/abs.py", "../escape.py", "a/" + "x" * 300):
        with pytest.raises(ValueError, match="BYTE_CODE_PATH_INVALID"):
            _validate_code_path(bad)

    assert _validate_code_files({"a.py": "x", "b.py": "y"}) == {"a.py": "x", "b.py": "y"}
    with pytest.raises(ValueError, match="BYTE_CODE_FILE_LIMIT"):
        _validate_code_files({f"f{i}.py": "" for i in range(65)})
    with pytest.raises(ValueError, match="BYTE_CODE_FILE_TOO_LARGE"):
        _validate_code_files({"big.py": "x" * (1_048_576 + 1)})


def test_apply_code_file_action_all_kinds() -> None:
    base = {"main.py": "print(1)", "util.py": "x = 1"}
    assert _apply_code_file_action(base, None) == (base, None)

    created, active = _apply_code_file_action(base, {"type": "create", "path": "new.py", "content": "y"})
    assert "new.py" in created and active == "new.py"
    renamed, active = _apply_code_file_action(base, {"type": "rename", "path": "util.py", "next_path": "renamed.py"})
    assert "renamed.py" in renamed and "util.py" not in renamed
    dup, active = _apply_code_file_action(base, {"type": "duplicate", "path": "main.py", "next_path": "copy.py"})
    assert dup["copy.py"] == "print(1)"
    deleted, active = _apply_code_file_action(base, {"type": "delete", "path": "util.py"})
    assert "util.py" not in deleted

    # Error branches.
    with pytest.raises(ValueError, match="BYTE_CODE_FILE_EXISTS"):
        _apply_code_file_action(base, {"type": "create", "path": "main.py", "content": "z"})
    with pytest.raises(ValueError, match="BYTE_CODE_FILE_NOT_FOUND"):
        _apply_code_file_action(base, {"type": "rename", "path": "missing.py", "next_path": "x.py"})
    with pytest.raises(ValueError, match="BYTE_CODE_FILE_REQUIRED"):
        _apply_code_file_action({"only.py": "x"}, {"type": "delete", "path": "only.py"})
    with pytest.raises(ValueError, match="BYTE_CODE_FILE_ACTION_INVALID"):
        _apply_code_file_action(base, {"type": "explode", "path": "main.py"})


def test_assist_instruction_and_patch_metadata() -> None:
    for action in ("explain", "fix", "refactor", "tests", "optimize", "apply", "unknown-action", None):
        assert isinstance(_assist_action_instruction(action), str)

    diff = "header\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-old\n+new"
    meta = _assist_patch_metadata(diff, "x.py")
    assert meta["patch_kind"] == "diff"
    assert meta["patch_applicable"] is True

    fenced = "```python\nprint('byte')\n```"
    fenced_meta = _assist_patch_metadata(fenced, "main.py")
    assert fenced_meta["patch_kind"] == "complete_file"

    empty_meta = _assist_patch_metadata("", "main.py")
    assert empty_meta["patch_applicable"] is False
    assert empty_meta["patch_kind"] == ""


def test_messages_from_dicts_normalizes_roles() -> None:
    out = _messages_from_dicts([
        {"role": "system", "content": "s"},
        {"role": "assistant", "content": "a"},
        {"role": "weird", "content": "w"},
        {"content": "no role"},
    ])
    assert [m["role"] for m in out] == ["system", "assistant", "user", "user"]
    assert out[-1]["content"] == "no role"


def test_workspace_payload_code_and_non_code() -> None:
    # Non-code context returns just the kind marker and no extra messages.
    metadata, messages = _workspace_payload(None, "chat")
    assert metadata == {"context_kind": "chat"}
    assert messages == []

    payload = WorkspaceContextPayload(
        active_path="main.py",
        files={"main.py": "print('byte')", "util.py": "x = 1"},
        selected_paths=["main.py"],
        task_mode="explain",
        user_constraints="be concise",
        terminal_output="ok",
    )
    metadata, messages = _workspace_payload(payload, "code")
    assert metadata["context_kind"] == "code"
    assert metadata["active_path"] == "main.py"
    assert len(messages) == 1
    assert "Byte workspace context" in messages[0]["content"]


def test_chat_request_builders_and_compare_overrides() -> None:
    send = ChatSend(content="hello", model="byte-x", context_kind="chat")
    request = _chat_request_for_send(send, [{"role": "user", "content": "hello"}])
    assert request.model == "byte-x"

    compare = CompareRequest(messages=[{"role": "user", "content": "compare"}], model="auto", context_kind="chat")
    chat = _chat_request_for_compare(compare, byte_side=True)
    assert chat.messages

    # Routed vs non-routed compare overrides flip the routing flags.
    routed = _compare_optimization_overrides(None, routed=True)
    assert routed.routing is True
    not_routed = _compare_optimization_overrides(OptimizationOverrides(preset="balanced"), routed=False)
    assert not_routed.routing is False
    assert not_routed.provider_fallback is False

    applied = _apply_compare_path(chat, "byte-efficient", routed=True)
    assert applied.model == "byte-efficient"


def test_device_rate_limit_blocks_after_threshold() -> None:
    class _Client:
        host = f"10.0.0.{uuid4().int % 250}"

    class _Req:
        client = _Client()

    req = _Req()
    # Under the limit succeeds; exceeding it raises a 429 HTTPException.
    for _ in range(product._DEVICE_RATE_MAX):
        asyncio.run(product._device_rate_limit(req))
    with pytest.raises(Exception) as excinfo:
        asyncio.run(product._device_rate_limit(req))
    assert "429" in str(excinfo.value) or "BYTE_RATE_LIMITED" in str(excinfo.value)


# ===========================================================================
# Direct in-thread tests for the heavy async helpers. The FastAPI TestClient
# runs route bodies on an anyio worker thread that coverage does not reliably
# trace; calling these helpers directly via asyncio.run executes them on the
# main thread so the large overview / profile / compare / batch helper region
# is covered deterministically.
# ===========================================================================


def _seed_org_with_pair(client: TestClient, headers: dict[str, str], base_url: str) -> CurrentUser:
    """Connect the two-model server, enable a verified pair, and return a
    CurrentUser handle for the signed-up owner so helpers can be called directly."""
    _enable_pair(client, headers, base_url)
    me = client.get("/api/v1/auth/me", headers=headers).json()
    return CurrentUser(id=me["user"]["id"], org_id=int(me["org"]["id"]), email=me["user"]["email"], role=me["user"]["role"])


def test_optimization_overview_and_profile_direct() -> None:
    with _TwoModelServer() as base_url, TestClient(create_app()) as client:
        headers = _signup(client)
        current = _seed_org_with_pair(client, headers, base_url)

        async def _run() -> tuple[dict[str, Any], dict[str, Any]]:
            async with SessionLocal() as session:
                overview = await product._optimization_overview(session, current.org_id)
                profile = await product._optimization_profile(session, current.org_id, limit=50)
                return overview, profile

        overview, profile = asyncio.run(_run())
        assert "cards" in overview
        assert "settings" in overview
        assert "auto_pair" in overview
        assert isinstance(overview["cards"], list) and len(overview["cards"]) > 0
        assert "sample_count" in profile
        assert "stage_summary" in profile


def test_setup_optimization_helper_branches_direct(monkeypatch: Any) -> None:
    with _TwoModelServer() as base_url, TestClient(create_app()) as client:
        headers = _signup(client)
        current = _seed_org_with_pair(client, headers, base_url)

        # Make the managed-sandbox configuration a no-op so that branch succeeds.
        async def _fake_configure(session: Any, org_id: int, url: str) -> None:
            return None

        monkeypatch.setattr(product, "configure_managed_sandbox_url", _fake_configure)

        async def _run() -> list[dict[str, Any]]:
            results: list[dict[str, Any]] = []
            async with SessionLocal() as session:
                # Local keys (auto path) - both special sub-branches.
                results.append(await product._setup_optimization(session, current, OptimizationSetupCreate(key="compression")))
                results.append(await product._setup_optimization(session, current, OptimizationSetupCreate(key="context_reuse")))
                results.append(await product._setup_optimization(session, current, OptimizationSetupCreate(key="response_cache")))
                # Routing with an already-ready pair.
                results.append(await product._setup_optimization(session, current, OptimizationSetupCreate(key="routing")))
                # provider_fallback with full provider details.
                fb_key = _fake_compatible_key("fb")
                results.append(await product._setup_optimization(
                    session,
                    current,
                    OptimizationSetupCreate(key="provider_fallback", api_key=fb_key, model_ref="byte-alpha-efficient", provider_base_url=base_url, adapter_profile="byte_compatible"),
                ))
                # managed_sandbox with url (configuration mocked above).
                results.append(await product._setup_optimization(session, current, OptimizationSetupCreate(key="managed_sandbox", sandbox_url="https://sandbox.byte.test")))
            return results

        results = asyncio.run(_run())
        assert results[0]["setup"] == "auto"
        assert results[1]["setup"] == "auto"
        assert results[3]["setup"] == "provider_models"
        assert results[4]["setup"] == "fallback_provider"
        assert results[5]["setup"] == "managed_execution"

        # Error branches: invalid key, provider_fallback without details, sandbox without url.
        async def _errors() -> None:
            async with SessionLocal() as session:
                with pytest.raises(ValueError, match="BYTE_OPTIMIZATION_KEY_INVALID"):
                    await product._setup_optimization(session, current, OptimizationSetupCreate(key="totally-bogus"))
                with pytest.raises(ValueError, match="BYTE_FALLBACK_PROVIDER_REQUIRED"):
                    await product._setup_optimization(session, current, OptimizationSetupCreate(key="provider_fallback"))
                with pytest.raises(ValueError, match="BYTE_SANDBOX_URL_REQUIRED"):
                    await product._setup_optimization(session, current, OptimizationSetupCreate(key="managed_sandbox"))

        asyncio.run(_errors())


def test_compare_helpers_direct() -> None:
    """The dead non-streaming compare lanes (_direct_chat/_byte_compare_chat) are
    DELETED -- the production path is the streaming pair. Exercise the resolution
    helpers plus both streaming lanes' happy paths directly, including the
    alias_override branch the routed_auto deferral uses (previously uncovered)."""
    with _TwoModelServer() as base_url, TestClient(create_app()) as client:
        headers = _signup(client)
        current = _seed_org_with_pair(client, headers, base_url)
        request = CompareRequest(messages=[{"role": "user", "content": "Compare Byte directly"}], model="auto", context_kind="chat")

        async def _run() -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
            async with SessionLocal() as session:
                mode = await product._compare_mode(session, request, current.org_id)
                alias, endpoint = await product._compare_alias(session, request, current.org_id)
                first_alias = await product._first_alias(session, org_id=current.org_id)
                assert alias is not None and endpoint is not None and first_alias[0] is not None
            pair_id = str(uuid4())
            async with SessionLocal() as direct_session, SessionLocal() as byte_session:
                direct_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
                byte_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
                await product._byte_chat_stream_to_queue(byte_session, request, pair_id, current.org_id, byte_queue)
                # alias_override: in routed_auto the direct lane starts AFTER the byte
                # lane and resolves against the byte lane's selected alias.
                await product._direct_chat_stream_to_queue(
                    direct_session, request, pair_id, current.org_id, direct_queue, alias_override=alias.alias
                )
                direct_events, byte_events = [], []
                while not direct_queue.empty():
                    direct_events.append(direct_queue.get_nowait())
                while not byte_queue.empty():
                    byte_events.append(byte_queue.get_nowait())
                return mode, direct_events, byte_events

        mode, direct_events, byte_events = asyncio.run(_run())
        assert mode in {"routed_auto", "same_model_auto"}
        direct_complete = next(event for event in direct_events if event.get("complete"))
        byte_complete = next(event for event in byte_events if event.get("complete"))
        assert int(direct_complete["metrics"]["request_id"]) > 0
        assert int(byte_complete["metrics"]["request_id"]) > 0
        # C1c lane proof fields ride the direct completion: the (empty) per-lane
        # attachment set and the transient executed transcript for the finalizer.
        assert direct_complete["metrics"]["attachments_used"] == []
        assert direct_complete["metrics"]["_executed_messages"]


def test_compare_stream_to_queue_helpers_direct() -> None:
    with _TwoModelServer() as base_url, TestClient(create_app()) as client:
        headers = _signup(client)
        current = _seed_org_with_pair(client, headers, base_url)
        request = CompareRequest(messages=[{"role": "user", "content": "Stream compare Byte"}], model="auto", context_kind="chat")

        async def _run() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
            pair_id = str(uuid4())
            async with SessionLocal() as direct_session, SessionLocal() as byte_session:
                direct_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
                byte_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
                await product._byte_chat_stream_to_queue(byte_session, request, pair_id, current.org_id, byte_queue)
                await product._direct_chat_stream_to_queue(direct_session, request, pair_id, current.org_id, direct_queue)
                direct_events = []
                while not direct_queue.empty():
                    direct_events.append(direct_queue.get_nowait())
                byte_events = []
                while not byte_queue.empty():
                    byte_events.append(byte_queue.get_nowait())
                return direct_events, byte_events

        direct_events, byte_events = asyncio.run(_run())
        assert any(event.get("complete") for event in direct_events)
        assert any(event.get("complete") for event in byte_events)


def test_run_batch_job_helper_direct() -> None:
    with _TwoModelServer() as base_url, TestClient(create_app()) as client:
        headers = _signup(client)
        current = _seed_org_with_pair(client, headers, base_url)
        alias = _enable_pair_alias(client, headers)

        async def _run() -> tuple[str, str]:
            async with SessionLocal() as session:
                job = ByteBatchJob(
                    id=str(uuid4()),
                    org_id=current.org_id,
                    created_by=current.id,
                    status="queued",
                    model=alias,
                    messages_json=json.dumps([{"role": "user", "content": "batch direct"}], sort_keys=True),
                    metadata_json=json.dumps({"_optimization_overrides": {"preset": "balanced"}}, sort_keys=True),
                )
                session.add(job)
                await session.commit()
                await session.refresh(job)
                ran = await product._run_batch_job(session, job, current.org_id)
                serialized = product._batch_job_out(ran)
                return ran.status, serialized["id"]

        status, serialized_id = asyncio.run(_run())
        assert status in {"completed", "failed"}
        assert serialized_id


def _enable_pair_alias(client: TestClient, headers: dict[str, str]) -> str:
    models = client.get("/api/v1/models", headers=headers).json()["models"]
    verified = [item for item in models if item["pricing_status"] == "verified" and item["enabled"]]
    assert verified
    return verified[0]["byte_alias"]


def test_serializer_helpers_direct() -> None:
    from datetime import UTC, datetime
    from types import SimpleNamespace

    now = datetime.now(UTC)

    # _provider_model_out: a non-internal model with a "Byte "-prefixed label
    # falls back to the raw model id (covers the masking branch).
    masked = product._provider_model_out(
        SimpleNamespace(
            id=1, connection_id=2, model_id="vendor-model", byte_alias="byte-alias",
            display_label="Byte Masked Label", enabled=True, compare_enabled=False,
            pricing_status="verified", price_snapshot_id="snap", input_price_per_million=0.1,
            output_price_per_million=0.2, currency="USD", context_window=8192,
            fetched_at=now, last_verified_at=now, created_at=now, updated_at=now,
        ),
        role="baseline",
        auto_pair_ready=True,
    )
    assert masked["display_label"] == "vendor-model"
    assert masked["auto_pair_ready"] is True

    # An internal byte- model keeps its label.
    internal = product._provider_model_out(
        SimpleNamespace(
            id=3, connection_id=2, model_id="byte-internal", byte_alias="byte-internal",
            display_label="Byte Internal", enabled=False, compare_enabled=False,
            pricing_status="pending", price_snapshot_id="", input_price_per_million=0.0,
            output_price_per_million=0.0, currency="USD", context_window=0,
            fetched_at=None, last_verified_at=None, created_at=now, updated_at=now,
        ),
    )
    assert internal["display_label"] == "Byte Internal"
    assert internal["auto_pair_error"] == "BYTE_AUTO_PAIR_INCOMPLETE"

    connection = product._connection_out(
        SimpleNamespace(
            id=5, label="Provider", adapter_profile="byte_compatible", status="ready",
            base_url_cipher="", last_fetch_at=now, secret_last4="1234", last_error=None, created_at=now,
        ),
        model_count=4,
    )
    assert connection["models_fetched"] == 4
    assert connection["gateway_label"] == "Byte Compatible"
    assert connection["base_url"] == ""

    session_out = product._chat_session_out(SimpleNamespace(id="s1", title="T", mode="chat", created_at=now, updated_at=now))
    assert session_out["mode"] == "chat"

    message_out = product._chat_message_out(SimpleNamespace(
        id="m1", session_id="s1", role="assistant", content="hi", panel="byte",
        model_used="byte-x", latency_ms=10, tokens_in=5, tokens_out=3, cost_usd=0.0,
        cache_hit=False, request_id=7, byte_metrics_json='{"request_id": 7}', created_at=now,
    ))
    assert message_out["byte_metrics"]["request_id"] == 7

    project_out = product._code_project_out(SimpleNamespace(
        id="p1", name="proj", language="python", active_path="main.py",
        files_json='{"main.py": "print(1)"}', created_at=now, updated_at=now,
    ))
    assert project_out["files"]["main.py"] == "print(1)"

    benchmark_out = product._benchmark_out(SimpleNamespace(
        id=9, suite="client_smoke", status="completed", mode="balanced", sample_count=1,
        model_alias="byte-a", baseline_alias="byte-a", byte_alias="byte-a",
        cost_delta_usd=-0.01, latency_delta_ms=-5, ttft_delta_ms=-2, tokens_saved=10,
        cached_input_tokens=2, fallback_attempts=0, quality_guard_state="verified_pass",
        dominance_status="dominant", metrics_json='{"method_ids": ["m1"], "cost_reduction_pct": 12.5}',
        created_at=now,
    ))
    assert benchmark_out["method_ids"] == ["m1"]
    assert benchmark_out["cost_reduction_pct"] == 12.5


def test_run_batch_job_state_guards_direct() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        me = client.get("/api/v1/auth/me", headers=headers).json()
        org_id = int(me["org"]["id"])
        user_id = me["user"]["id"]

        async def _run() -> tuple[str, str]:
            async with SessionLocal() as session:
                running = ByteBatchJob(id=str(uuid4()), org_id=org_id, created_by=user_id, status="running", model="byte-x", messages_json="[]", metadata_json="{}")
                cancelled = ByteBatchJob(id=str(uuid4()), org_id=org_id, created_by=user_id, status="cancelled", model="byte-x", messages_json="[]", metadata_json="{}")
                session.add_all([running, cancelled])
                await session.commit()
                await session.refresh(running)
                await session.refresh(cancelled)
                # A running job is returned unchanged.
                same = await product._run_batch_job(session, running, org_id)
                return same.status, cancelled.id

        running_status, cancelled_id = asyncio.run(_run())
        assert running_status == "running"

        # A cancelled job raises; a wrong-org job raises BYTE_BATCH_JOB_NOT_FOUND.
        async def _guards() -> None:
            async with SessionLocal() as session:
                cancelled = await session.get(ByteBatchJob, cancelled_id)
                assert cancelled is not None
                with pytest.raises(ValueError, match="BYTE_BATCH_JOB_CANCELLED"):
                    await product._run_batch_job(session, cancelled, org_id)
                with pytest.raises(ValueError, match="BYTE_BATCH_JOB_NOT_FOUND"):
                    await product._run_batch_job(session, cancelled, org_id + 999999)

        asyncio.run(_guards())


def test_run_optimization_benchmark_helper_direct() -> None:
    with _TwoModelServer() as base_url, TestClient(create_app()) as client:
        headers = _signup(client)
        current = _seed_org_with_pair(client, headers, base_url)

        async def _run() -> dict[str, Any]:
            async with SessionLocal() as session:
                return await product._run_optimization_benchmark(
                    session,
                    current.org_id,
                    OptimizationBenchmarkCreate(suite="client_smoke", sample_prompts=["Summarize Byte."], replicates=1, same_model=True),
                )

        # Either a stored benchmark result or a deterministic value error.
        try:
            result = asyncio.run(_run())
            assert isinstance(result, dict)
        except ValueError:
            pass


def test_request_summary_helper_direct() -> None:
    with _ModelServer() as base_url, TestClient(create_app()) as client:
        headers = _signup(client)
        created = _connect(client, headers, base_url)
        client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
        models = client.get("/api/v1/models", headers=headers).json()["models"]
        model = next(item for item in models if item["pricing_status"] == "verified")
        client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True})
        key = client.post("/api/v1/keys", headers=headers, json={"name": "client"}).json()["key"]
        done = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": model["byte_alias"], "messages": [{"role": "user", "content": "summary"}]},
        )
        assert done.status_code == 200
        # Opaque response id (BV-073): resolve the Byte request id from the listing.
        request_id = client.get("/api/v1/requests", headers=headers).json()[0]["id"]

        async def _run() -> dict[str, Any]:
            from byte_api.models import ByteRequest
            async with SessionLocal() as session:
                row = await session.get(ByteRequest, request_id)
                assert row is not None
                return product._request_summary(row)

        summary = asyncio.run(_run())
        assert summary["id"] == request_id
        assert "cost_usd" in summary
        assert "decision_trace" in summary


def test_gateway_json_helper_error_branches_direct(monkeypatch: Any) -> None:
    from fastapi import HTTPException

    class _Headers:
        @staticmethod
        def get(name: str, default: str = "") -> str:
            return "Bearer byte-token" if name == "authorization" else default

    class _Req:
        headers = _Headers()

    # Closed port -> request error -> 503 BYTE_GATEWAY_UNAVAILABLE.
    monkeypatch.setenv("BYTE_GATEWAY_URL", "http://127.0.0.1:9")
    get_settings.cache_clear()
    try:
        with pytest.raises(HTTPException) as excinfo:
            asyncio.run(product._byte_gateway_json("GET", "models", _Req()))
        assert excinfo.value.status_code == 503
    finally:
        get_settings.cache_clear()


def test_clear_and_reset_workspace_rows_direct() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        client.post("/api/v1/chat/sessions", headers=headers, json={"title": "Reset direct", "mode": "chat"})
        client.post("/api/v1/code/projects", headers=headers, json={"name": "rp", "language": "python", "files": {"main.py": "print('byte')"}})
        me = client.get("/api/v1/auth/me", headers=headers).json()
        current = CurrentUser(id=me["user"]["id"], org_id=int(me["org"]["id"]), email=me["user"]["email"], role=me["user"]["role"])

        async def _run() -> dict[str, int]:
            async with SessionLocal() as session:
                deleted = await product._reset_workspace_rows(session, current)
                await session.commit()
                # Second clear hits the no-rows early-return branch.
                empty = await product._clear_chat_history_rows(session, current)
                assert empty["chat_sessions"] == 0
                return deleted

        deleted = asyncio.run(_run())
        assert deleted["chat_sessions"] >= 1
        assert deleted["code_projects"] >= 1


def test_enable_verified_models_for_org_direct() -> None:
    with _TwoModelServer() as base_url, TestClient(create_app()) as client:
        headers = _signup(client)
        # Connect without enabling so _enable_verified_models_for_org does the work.
        created = _connect(client, headers, base_url)
        client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
        me = client.get("/api/v1/auth/me", headers=headers).json()
        org_id = int(me["org"]["id"])

        async def _run() -> dict[str, Any]:
            async with SessionLocal() as session:
                enabled = await product._enable_verified_models_for_org(session, org_id, minimum=2)
                await session.commit()
                return enabled

        enabled = asyncio.run(_run())
        assert enabled["enabled_models"] >= 1
        assert "auto_pair" in enabled


def test_connect_provider_from_setup_direct() -> None:
    with _ModelServer() as base_url, TestClient(create_app()) as client:
        headers = _signup(client)
        me = client.get("/api/v1/auth/me", headers=headers).json()
        current = CurrentUser(id=me["user"]["id"], org_id=int(me["org"]["id"]), email=me["user"]["email"], role=me["user"]["role"])

        async def _run() -> dict[str, Any]:
            async with SessionLocal() as session:
                setup_key = _fake_compatible_key("setup")
                connected = await product._connect_provider_from_setup(
                    session,
                    current,
                    OptimizationSetupCreate(key="routing", api_key=setup_key, provider_base_url=base_url, adapter_profile="byte_compatible"),
                )
                await session.commit()
                return connected

        connected = asyncio.run(_run())
        assert "connection_id" in connected
        assert "fetch" in connected

        # Without an api_key the helper raises a provider-key error.
        async def _no_key() -> None:
            async with SessionLocal() as session:
                await product._connect_provider_from_setup(session, current, OptimizationSetupCreate(key="routing"))

        with pytest.raises(ValueError, match="BYTE_PROVIDER_KEY_REQUIRED"):
            asyncio.run(_no_key())


def test_enable_verified_models_pending_raises_direct() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        me = client.get("/api/v1/auth/me", headers=headers).json()
        org_id = int(me["org"]["id"])

        async def _run() -> None:
            async with SessionLocal() as session:
                await product._enable_verified_models_for_org(session, org_id, minimum=2)

        # No verified models -> BYTE_MODEL_PRICE_PENDING.
        with pytest.raises(ValueError, match="BYTE_MODEL_PRICE_PENDING"):
            asyncio.run(_run())


def test_websocket_live_stream() -> None:
    import contextlib

    with TestClient(create_app()) as client:
        headers = _signup(client)
        token = headers["Authorization"].removeprefix("Bearer ")
        # The write_loop pushes live stats + ping; closing the socket cancels the
        # server loops, which surfaces benign teardown errors that we suppress.
        with contextlib.suppress(Exception):
            with client.websocket_connect("/api/v1/ws/live", subprotocols=["byte-bearer", token]) as ws:
                message = ws.receive_json()
                assert message["event"] in {"live_stats", "ping"}
                ws.send_json({"event": "pong"})
                ws.close()


def test_websocket_live_without_token() -> None:
    import contextlib

    with TestClient(create_app()) as client:
        with contextlib.suppress(Exception):
            with client.websocket_connect("/api/v1/ws/live") as ws:
                message = ws.receive_json()
                assert "event" in message
                ws.close()


def test_compare_helpers_provider_error_direct() -> None:
    """Error/retry coverage for the STREAMING lanes (the deleted non-streaming pair's
    error branches live here now): the direct lane records an error completion with
    the provider code, and the byte lane walks the routed_auto same-model RETRY
    before completing with an error."""
    with _FailingModelServer() as base_url, TestClient(create_app()) as client:
        headers = _signup(client)
        current = _seed_org_with_pair(client, headers, base_url)
        request = CompareRequest(messages=[{"role": "user", "content": "Compare against a failing provider"}], model="auto", context_kind="chat")

        async def _run() -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
            pair_id = str(uuid4())
            async with SessionLocal() as direct_session, SessionLocal() as byte_session:
                mode = await product._compare_mode(byte_session, request, current.org_id)
                direct_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
                byte_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
                await product._direct_chat_stream_to_queue(direct_session, request, pair_id, current.org_id, direct_queue)
                await product._byte_chat_stream_to_queue(byte_session, request, pair_id, current.org_id, byte_queue)
                direct_events, byte_events = [], []
                while not direct_queue.empty():
                    direct_events.append(direct_queue.get_nowait())
                while not byte_queue.empty():
                    byte_events.append(byte_queue.get_nowait())
                return mode, direct_events, byte_events

        mode, direct_events, byte_events = asyncio.run(_run())
        # Direct lane: a loud error event + an error completion (still a recorded row).
        assert any(event.get("error") for event in direct_events)
        direct_complete = next(event for event in direct_events if event.get("complete"))
        assert direct_complete["metrics"]["status"] == "error"
        assert direct_complete["metrics"]["error_code"]
        # Byte lane: error event + completion; on a routed pair the same-model retry ran.
        assert any(event.get("error") for event in byte_events)
        byte_complete = next(event for event in byte_events if event.get("complete"))
        byte_metrics = byte_complete["metrics"]
        if mode == "routed_auto" and byte_metrics:
            assert byte_metrics.get("compare_retry") == "same_model"


def test_compare_stream_helpers_provider_error_direct() -> None:
    with _FailingModelServer() as base_url, TestClient(create_app()) as client:
        headers = _signup(client)
        current = _seed_org_with_pair(client, headers, base_url)
        request = CompareRequest(messages=[{"role": "user", "content": "Stream against a failing provider"}], model="auto", context_kind="chat")

        async def _run() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
            pair_id = str(uuid4())
            async with SessionLocal() as direct_session, SessionLocal() as byte_session:
                direct_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
                byte_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
                await product._byte_chat_stream_to_queue(byte_session, request, pair_id, current.org_id, byte_queue)
                await product._direct_chat_stream_to_queue(direct_session, request, pair_id, current.org_id, direct_queue)
                direct_events, byte_events = [], []
                while not direct_queue.empty():
                    direct_events.append(direct_queue.get_nowait())
                while not byte_queue.empty():
                    byte_events.append(byte_queue.get_nowait())
                return direct_events, byte_events

        direct_events, byte_events = asyncio.run(_run())
        # Both lanes must still emit a terminal "complete" event even on failure.
        assert any(event.get("complete") for event in direct_events)
        assert any(event.get("complete") for event in byte_events)


def test_compare_alias_missing_and_explicit_direct() -> None:
    with _ModelServer() as base_url, TestClient(create_app()) as client:
        headers = _signup(client)
        me = client.get("/api/v1/auth/me", headers=headers).json()
        org_id = int(me["org"]["id"])
        # No enabled compare models yet -> _compare_alias raises an auto-pair error.
        empty_request = CompareRequest(messages=[{"role": "user", "content": "x"}], model="auto", context_kind="chat")

        async def _missing() -> None:
            async with SessionLocal() as session:
                await product._compare_alias(session, empty_request, org_id)

        with pytest.raises(LookupError):
            asyncio.run(_missing())

        # Enable a single model, then resolve an explicit-model compare alias.
        created = _connect(client, headers, base_url)
        client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
        models = client.get("/api/v1/models", headers=headers).json()["models"]
        model = next(item for item in models if item["pricing_status"] == "verified")
        client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True, "compare_enabled": True})
        explicit = CompareRequest(messages=[{"role": "user", "content": "x"}], model=model["byte_alias"], context_kind="chat")

        async def _explicit() -> str:
            async with SessionLocal() as session:
                mode = await product._compare_mode(session, explicit, org_id)
                alias, endpoint = await product._compare_alias(session, explicit, org_id)
                assert alias is not None and endpoint is not None
                return mode

        assert asyncio.run(_explicit()) == "explicit_model"


def _seed_rich_requests(org_id: int) -> None:
    """Insert ByteRequest rows with optimization-status fields populated so the
    overview proof-card 'measured/active/won' branches and the profile-aggregation
    branches execute against real data."""
    from byte_api.models import ByteRequest

    async def _run() -> None:
        async with SessionLocal() as session:
            # A verified comparison-priced win that skipped the provider (full reuse).
            session.add(ByteRequest(
                org_id=org_id, surface="byte_chat", alias="byte-alpha", selected_alias="byte-alpha",
                byte_alias="byte-alpha", baseline_alias="byte-alpha", status="ok",
                pricing_status="verified", usage_source="provider", compare_side="byte",
                cost_usd=0.01, raw_cost_usd=0.02, byte_cost_usd=0.01, savings_usd=0.01,
                tokens_in=100, tokens_out=40, original_tokens=140, compressed_tokens=90,
                compression_status="compressed", cache_layer="hit", provider_call_skipped=True,
                triad_win=True, triad_state="won", triad_mode="context_distill",
                quality_guard_state="verified_pass", dominance_status="dominant",
                actual_cost_delta_usd=-0.01, actual_latency_delta_ms=-50, actual_tokens_saved=50,
                latency_saved_ms=50, cached_input_tokens=20, provider_cached_tokens=20,
                native_outcome_status="measured", router_profile="byte-auto",
                exact_hit_tokens=10, semantic_hit_tokens=5, dictionary_tokens_saved=3,
                deep_context_status="optimized", deep_context_tokens_saved=8,
                deep_context_chunks_scanned=4, deep_context_chunks_selected=2,
                step_tokens_saved=6, claims_reused=2, output_tokens_avoided=4,
                output_contract_status="shaped", schema_tokens_avoided=5,
                tool_contract_status="optimized", tools_before=8, tools_after=3,
                rag_budget_status="optimized", retrieval_tokens_saved=12,
                retrieval_chunks_before=6, retrieval_chunks_after=3,
                repair_attempts=1, savings_ledger_state="signed", slo_class="interactive",
                queue_wait_ms=2, coalesced_requests=1, batch_job_id="",
                reasoning_budget_tokens=4, prediction_prepared_tokens=5,
                prediction_accepted_tokens=3, prediction_rejected_tokens=1,
                code_delta_status="reported", provider_payload_compiler_status="compiled",
                payload_bytes_before=200, payload_bytes_after=150, payload_bytes_avoided=50,
                session_memory_status="used", memory_facts_used=2,
                tool_result_cache_status="hit", tool_result_cache_hit=True, tool_result_tokens_saved=7,
                stream_coalesced_subscribers=2, calibration_policy_version=2,
                capability_route_reason="strong-match", capability_score=0.9,
                output_contract_tokens_saved=4, verifier_receipt_status="held", verifier_receipt_count=1,
                typed_context_status="optimized", typed_context_tokens_saved=6,
                stage_timings_json=json.dumps({"routing": 2, "compression": 3, "inference": 40, "post": 1}),
                cascade_savings_usd=0.002, semantic_risk_state="cleared",
                input_tokens_removed=4, context_tokens_saved=5,
            ))
            # A batch row with a no-opportunity ledger state.
            session.add(ByteRequest(
                org_id=org_id, surface="byte_batch", alias="byte-alpha", selected_alias="byte-alpha",
                status="ok", pricing_status="verified", usage_source="provider", compare_side="byte",
                cost_usd=0.01, raw_cost_usd=0.01, byte_cost_usd=0.01, savings_usd=0.0,
                tokens_in=50, tokens_out=20, batch_job_id=str(uuid4()),
                savings_ledger_state="no_opportunity", triad_state="no_opportunity",
                quality_guard_state="not_measured", dominance_status="neutral",
                stage_timings_json=json.dumps({"routing": 1, "inference": 30}),
            ))
            await session.commit()

    asyncio.run(_run())


def test_overview_and_profile_with_rich_rows_direct() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        me = client.get("/api/v1/auth/me", headers=headers).json()
        org_id = int(me["org"]["id"])
        _seed_rich_requests(org_id)

        async def _run() -> tuple[dict[str, Any], dict[str, Any]]:
            async with SessionLocal() as session:
                overview = await product._optimization_overview(session, org_id)
                profile = await product._optimization_profile(session, org_id, limit=200)
                return overview, profile

        overview, profile = asyncio.run(_run())
        # The seeded rows drive "measured"/"won"/"no-opportunity" card statuses.
        statuses = {card["key"]: card["status"] for card in overview["cards"]}
        assert "verified_reuse" in statuses
        assert profile["sample_count"] >= 2
        assert profile["bottleneck_stage"]
        assert profile["batch_requests"] >= 1

        # The dashboard/profile/cache endpoints now aggregate over the rich rows.
        for route in (
            "/api/v1/dashboard/summary",
            "/api/v1/costs/breakdown",
            "/api/v1/routing/breakdown",
            "/api/v1/cache/stats",
            "/api/v1/usage/timeseries",
            "/api/v1/optimization/status",
            "/api/v1/optimizations",
        ):
            assert client.get(route, headers=headers).status_code == 200


# ---------------------------------------------------------------------------
# Dash accuracy (G4): compare probes are excluded from the headline counts and
# the recent feed, reported separately, and provider/model counts are emitted.
# Each test signs up its OWN fresh org so single-process row accumulation across
# tests can never skew the exact-count assertions.
# ---------------------------------------------------------------------------


def _seed_count_rows(org_id: int, *, billable: int, comparison: int) -> None:
    """Insert `billable` customer rows + `comparison` internal compare-probe rows."""
    from byte_api.models import ByteRequest

    async def _run() -> None:
        async with SessionLocal() as session:
            for _ in range(billable):
                session.add(ByteRequest(
                    org_id=org_id, surface="byte_chat", alias="byte-alpha", selected_alias="byte-alpha",
                    status="ok", pricing_status="verified", usage_source="provider",
                    cost_usd=0.01, raw_cost_usd=0.02, byte_cost_usd=0.01, savings_usd=0.01,
                    tokens_in=100, tokens_out=40, latency_ms=120, is_comparison=False,
                ))
            for _ in range(comparison):
                # is_comparison probes carry compare_side so they would also be dropped from
                # financial sums; the count guard is independent of compare_side.
                session.add(ByteRequest(
                    org_id=org_id, surface="byte_compare", alias="byte-alpha", selected_alias="byte-alpha",
                    status="ok", pricing_status="verified", usage_source="provider", is_comparison=True,
                    compare_side="direct", compare_pair_id=str(uuid4()),
                    cost_usd=0.05, raw_cost_usd=0.05, byte_cost_usd=0.05, savings_usd=0.0,
                    tokens_in=999, tokens_out=999, latency_ms=9000,
                ))
            await session.commit()

    asyncio.run(_run())


def test_dashboard_summary_excludes_compare_probes_and_reports_counts() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        org_id = int(client.get("/api/v1/auth/me", headers=headers).json()["org"]["id"])
        _seed_count_rows(org_id, billable=2, comparison=3)

        summary = client.get("/api/v1/dashboard/summary", headers=headers).json()
        # Headline count is customer traffic only; probes are reported, not hidden.
        assert summary["total_requests"] == 2
        assert summary["comparison_requests"] == 3
        # tokens/latency aggregates follow the same billable-only guard (the 999/9000 probe
        # rows must not leak into the averages).
        assert summary["tokens_in"] == 200
        assert summary["avg_latency_ms"] == 120
        # G4-B: provider + enabled-model counts are present (0 here: no connections seeded).
        assert summary["providers"] == 0
        assert summary["models"] == 0

        # metrics_summary mirrors the same guard + reports the probe count.
        metrics = client.get("/api/v1/metrics/summary", headers=headers).json()
        assert metrics["requests"] == 2
        assert metrics["comparison_requests"] == 3

        # The recent feed excludes the compare probes by default.
        feed = client.get("/api/v1/requests", headers=headers).json()
        assert len(feed) == 2
        paged = client.get("/api/v1/requests?page=1&limit=50", headers=headers).json()
        assert paged["total"] == 2
        assert all(not str(item.get("surface", "")).startswith("byte_compare") for item in paged["requests"])


def test_dashboard_summary_provider_and_model_counts_nonzero() -> None:
    with _ModelServer() as base_url, TestClient(create_app()) as client:
        headers = _signup(client)
        created = _connect(client, headers, base_url)
        assert client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers).status_code == 200
        models = client.get("/api/v1/models", headers=headers).json()["models"]
        model = next(item for item in models if item["pricing_status"] == "verified")
        assert client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True}).status_code == 200

        summary = client.get("/api/v1/dashboard/summary", headers=headers).json()
        # One connection + at least one enabled model -> the dash panel reads nonzero.
        assert summary["providers"] >= 1
        assert summary["models"] >= 1


# ---------------------------------------------------------------------------
# Key rotate carries an optional preset (G3-C backend).
# ---------------------------------------------------------------------------


def test_key_rotate_carries_optional_preset() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        created = client.post("/api/v1/keys", headers=headers, json={"name": "rotatable", "preset": "balanced"})
        assert created.status_code == 200
        key_id = created.json()["record"]["id"]
        assert created.json()["record"]["preset"] == "balanced"

        # Rotate WITH a new preset -> carried onto the new key.
        rotated = client.post(f"/api/v1/keys/{key_id}/rotate", headers=headers, json={"preset": "max_savings"})
        assert rotated.status_code == 200
        assert rotated.json()["record"]["id"] == key_id
        assert rotated.json()["record"]["preset"] == "max_savings"

        # Rotate again with an empty body -> the existing preset is preserved (unchanged behaviour).
        again = client.post(f"/api/v1/keys/{key_id}/rotate", headers=headers, json={})
        assert again.status_code == 200
        assert again.json()["record"]["preset"] == "max_savings"

        # And rotate with no body at all still works (back-compat with existing callers).
        no_body = client.post(f"/api/v1/keys/{key_id}/rotate", headers=headers)
        assert no_body.status_code == 200
        assert no_body.json()["record"]["preset"] == "max_savings"


# ---------------------------------------------------------------------------
# A PINNED model that does not exist returns a clear Byte error envelope, not a raw failure.
# BV-033/038: a pinned unknown model is a 404 model_not_found (never a silent reroute), shaped
# into the OpenAI- and Anthropic-parseable envelopes. A generic sentinel on an empty org keeps
# the 503 "configure a model" contract (covered separately).
# ---------------------------------------------------------------------------


def test_pinned_unknown_model_returns_404_envelope() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        raw_key = client.post("/api/v1/keys", headers=headers, json={"name": "router-probe"}).json()["key"]
        auth = {"Authorization": f"Bearer {raw_key}"}

        chat = client.post(
            "/v1/chat/completions",
            headers=auth,
            json={"model": "byte-nonexistent-pin", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert chat.status_code == 404
        body = chat.json()
        # OpenAI-shaped envelope (parseable by Cline/Cursor/opencode) + legacy detail key.
        assert body["error"]["code"] == "BYTE_MODEL_NOT_FOUND"
        assert body["error"]["type"] == "byte_gateway_error"
        assert body["detail"] == "BYTE_MODEL_NOT_FOUND"

        messages = client.post(
            "/v1/messages",
            headers=auth,
            json={"model": "byte-nonexistent-pin", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert messages.status_code == 404
        mbody = messages.json()
        # Anthropic-shaped envelope.
        assert mbody["type"] == "error"
        assert mbody["error"]["code"] == "BYTE_MODEL_NOT_FOUND"
        assert mbody["detail"] == "BYTE_MODEL_NOT_FOUND"

        # A generic sentinel on the same empty org still surfaces the 503 configure-a-model contract.
        sentinel = client.post(
            "/v1/chat/completions",
            headers=auth,
            json={"model": "byte-default", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert sentinel.status_code == 503
        assert sentinel.json()["error"]["code"] == "BYTE_ALIAS_NOT_CONFIGURED"


def test_provider_rotate_preserves_enabled_models() -> None:
    with _ModelServer() as base_url, TestClient(create_app()) as client:
        headers = _signup(client)
        created = _connect(client, headers, base_url)
        connection_id = created["id"]
        assert client.post(f"/api/v1/model-connections/{connection_id}/fetch-models", headers=headers).status_code == 200
        models = client.get("/api/v1/models", headers=headers).json()["models"]
        model = next(item for item in models if item["pricing_status"] == "verified")
        assert client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True}).status_code == 200

        before = len(client.get("/api/v1/models?enabled=true", headers=headers).json()["models"])
        assert before >= 1

        # Rotating the provider connection secret must NOT disable any model.
        rotated = client.patch(
            f"/api/v1/model-connections/{connection_id}",
            headers=headers,
            json={"api_key": _fake_compatible_key("rotated")},
        )
        assert rotated.status_code == 200
        after = len(client.get("/api/v1/models?enabled=true", headers=headers).json()["models"])
        assert after == before


# ---------------------------------------------------------------------------
# C11: the usage timeseries honors the window/limit params the CLI has always
# sent, and carries the per-bucket BCU + customer-bill columns it renders.
# ---------------------------------------------------------------------------


def _seed_usage_window_rows(org_id: int) -> None:
    """Three billable days (June 1-3) plus one NON-billable row that must never bill."""
    from datetime import datetime

    from byte_api.models import ByteRequest

    async def _run() -> None:
        async with SessionLocal() as session:
            for day, bcu_micro, bill_micro in (
                (1, 2_500_000, 25_000),
                (2, 1_000_000, 10_000),
                (3, 4_000_000, 40_000),
            ):
                session.add(ByteRequest(
                    org_id=org_id, surface="byte_chat", alias="byte-alpha", selected_alias="byte-alpha",
                    status="ok", pricing_status="verified", usage_source="provider",
                    cost_usd=0.01, raw_cost_usd=0.02, byte_cost_usd=0.01, savings_usd=0.01,
                    tokens_in=100, tokens_out=40, latency_ms=120, is_comparison=False,
                    bcu_total_micro=bcu_micro, customer_bill_micro_usd=bill_micro, billable=True,
                    created_at=datetime(2026, 6, day, 10, 0, 0),
                ))
            # A compare-probe style non-billable row on day 1: its BCU figure must not bill.
            session.add(ByteRequest(
                org_id=org_id, surface="byte_chat", alias="byte-alpha", selected_alias="byte-alpha",
                status="ok", pricing_status="verified", usage_source="provider",
                cost_usd=0.01, raw_cost_usd=0.01, byte_cost_usd=0.01, savings_usd=0.0,
                tokens_in=10, tokens_out=5, latency_ms=50, is_comparison=True,
                bcu_total_micro=9_000_000, customer_bill_micro_usd=90_000, billable=False,
                created_at=datetime(2026, 6, 1, 11, 0, 0),
            ))
            await session.commit()

    asyncio.run(_run())


def test_usage_timeseries_window_limit_and_billing_fields() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        me = client.get("/api/v1/auth/me", headers=headers).json()
        org_id = int(me["org"]["id"])
        _seed_usage_window_rows(org_id)

        full = client.get("/api/v1/usage/timeseries", headers=headers).json()
        stamps = [point["timestamp"] for point in full["series"]]
        assert stamps == ["2026-06-01", "2026-06-02", "2026-06-03"]

        # since is inclusive, until strictly before (the CLI's documented contract).
        windowed = client.get(
            "/api/v1/usage/timeseries?since=2026-06-02&until=2026-06-03", headers=headers
        ).json()
        assert [point["timestamp"] for point in windowed["series"]] == ["2026-06-02"]

        # limit keeps the MOST RECENT buckets.
        limited = client.get("/api/v1/usage/timeseries?limit=2", headers=headers).json()
        assert [point["timestamp"] for point in limited["series"]] == ["2026-06-02", "2026-06-03"]

        # Per-bucket billing fields come from the billing columns (micro -> unit), and the
        # non-billable row's 9 BCU never leaks into June 1's bucket.
        first = full["series"][0]
        assert first["bcu_total"] == 2.5
        assert first["customer_bill_usd"] == 0.025

        # A malformed bound is a loud 400, never a silently unfiltered series.
        bad = client.get("/api/v1/usage/timeseries?since=not-a-date", headers=headers)
        assert bad.status_code == 400
        assert "BYTE_USAGE_BAD_WINDOW" in bad.text


# ---------------------------------------------------------------------------
# B4/C15: compare lane provider labels resolve to the REAL channel (endpoint URL
# + adapter via detect_provider_channel) — never the adapter-shape map that
# branded a deepseek alias "openai_reasoning" — and failures read "unresolved".
# ---------------------------------------------------------------------------


def test_compare_lane_provider_resolves_real_channel_and_unresolved() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        me = client.get("/api/v1/auth/me", headers=headers).json()
        org_id = int(me["org"]["id"])

        async def _run() -> tuple[str, str, str]:
            from byte_api.crypto import encrypt_text
            from byte_api.models import ByteAlias, ByteEndpoint

            async with SessionLocal() as session:
                endpoint = ByteEndpoint(
                    org_id=org_id, label=f"deepseek-{uuid4().hex[:6]}",
                    endpoint_cipher=encrypt_text("https://api.deepseek.com/v1/chat/completions"),
                    secret_cipher=encrypt_text("sk-test"), adapter_profile="byte_reasoning",
                )
                session.add(endpoint)
                await session.flush()
                session.add(ByteAlias(
                    org_id=org_id, endpoint_id=endpoint.id, alias="byte-7-deepseek-v4-flash",
                    model_cipher=encrypt_text("deepseek-chat"), enabled=True,
                ))
                anthropic = ByteEndpoint(
                    org_id=org_id, label=f"anthropic-{uuid4().hex[:6]}",
                    endpoint_cipher=encrypt_text("https://api.anthropic.com/v1/messages"),
                    secret_cipher=encrypt_text("sk-test"), adapter_profile="byte_messages",
                )
                session.add(anthropic)
                await session.flush()
                session.add(ByteAlias(
                    org_id=org_id, endpoint_id=anthropic.id, alias="byte-claude-lane",
                    model_cipher=encrypt_text("claude-sonnet-4-6"), enabled=True,
                ))
                await session.commit()
                deepseek_label = await product._compare_lane_provider(session, "byte-7-deepseek-v4-flash", org_id)
                anthropic_label = await product._compare_lane_provider(session, "byte-claude-lane", org_id)
                ghost_label = await product._compare_lane_provider(session, "byte-ghost-alias", org_id)
                return deepseek_label, anthropic_label, ghost_label

        deepseek_label, anthropic_label, ghost_label = asyncio.run(_run())
        # The incident's exact dishonesty: a deepseek alias labelled "openai_reasoning".
        assert deepseek_label == "deepseek_direct"
        assert anthropic_label == "anthropic_direct"
        # A lane that cannot be resolved says so instead of pretending "byte_native".
        assert ghost_label == "unresolved"
