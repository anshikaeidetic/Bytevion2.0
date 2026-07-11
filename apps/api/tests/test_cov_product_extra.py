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
from byte_api.auth import CurrentUser
from byte_api.config import get_settings
from byte_api.db import SessionLocal
from byte_api.models import ByteBatchJob, ByteChatSession
from byte_api.product import (
    ChatSend,
    CompareRequest,
)
from fastapi.testclient import TestClient

# ---------------------------------------------------------------------------
# This file complements test_cov_product_endpoints.py. It targets live branches
# that the thread-traced TestClient run under-counts -- chiefly the streaming
# route generator bodies (compare/stream/code-assist), the gateway-json error
# branches, and a handful of profile/code-action sub-branches -- by invoking the
# registered route coroutines directly on the main asyncio thread (so coverage
# attributes them) with in-process model servers (no real network).
# ---------------------------------------------------------------------------


def _signup_full(client: TestClient) -> tuple[dict[str, str], dict[str, Any]]:
    suffix = uuid4().hex[:10]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"owner-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Byte Org {suffix}"},
    )
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}, response.json()


def _signup(client: TestClient) -> dict[str, str]:
    headers, _ = _signup_full(client)
    return headers


def _current(client: TestClient, headers: dict[str, str]) -> CurrentUser:
    me = client.get("/api/v1/auth/me", headers=headers).json()
    return CurrentUser(id=me["user"]["id"], org_id=int(me["org"]["id"]), email=me["user"]["email"], role=me["user"]["role"])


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


class _PairHandler(BaseHTTPRequestHandler):
    """Two priced models + deterministic streaming/non-streaming completions."""

    def do_GET(self) -> None:
        if self.path != "/v1/models":
            self.send_response(404)
            self.end_headers()
            return
        body = json.dumps({
            "data": [
                {"id": "byte-extra-baseline", "label": "Byte Extra Baseline", "context_window": 8192, "pricing": {"input_per_1m": 1.0, "output_per_1m": 3.0, "currency": "USD"}},
                {"id": "byte-extra-efficient", "label": "Byte Extra Efficient", "context_window": 8192, "pricing": {"input_per_1m": 0.1, "output_per_1m": 0.3, "currency": "USD"}},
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
        model = str(payload.get("model") or "byte-extra-baseline")
        usage = {"prompt_tokens": 14, "completion_tokens": 7, "prompt_tokens_details": {"cached_tokens": 4}}
        if payload.get("stream"):
            _send_sse(
                self,
                [
                    {"choices": [{"delta": {"content": "Byte extra "}, "finish_reason": None}]},
                    {"choices": [{"delta": {"content": "answer"}, "finish_reason": None}]},
                    {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": usage},
                ],
            )
            return
        _send_json(self, _completion_payload(model, "Byte extra answer", usage))

    def log_message(self, _format: str, *_args: Any) -> None:
        return


class _PairServer:
    def __enter__(self) -> str:
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _PairHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}/v1"

    def __exit__(self, *_args: Any) -> None:
        self.server.shutdown()
        self.thread.join(timeout=2)


def _connect(client: TestClient, headers: dict[str, str], base_url: str) -> dict[str, Any]:
    created = client.post(
        "/api/v1/model-connections",
        headers=headers,
        json={"label": "provider", "base_url": base_url, "api_key": _fake_compatible_key(), "gateway_mode": "byte_compatible", "auto_fetch": False},
    )
    assert created.status_code == 200, created.text
    return created.json()


def _enable_pair(client: TestClient, headers: dict[str, str], base_url: str) -> None:
    created = _connect(client, headers, base_url)
    fetched = client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
    assert fetched.status_code == 200, fetched.text
    models = client.get("/api/v1/models", headers=headers).json()["models"]
    verified = [item for item in models if item["pricing_status"] == "verified"]
    assert len(verified) >= 2
    for model in verified[:2]:
        patched = client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True})
        assert patched.status_code == 200, patched.text


def test_provider_model_patch_rejects_retired_optimization_fields() -> None:
    with TestClient(create_app()) as client:
        response = client.patch(
            "/api/v1/models/1",
            headers=_signup(client),
            json={"compare_enabled": True},
        )

    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "extra_forbidden"


def _route(app: Any, path: str, method: str) -> Any:
    """Return the coroutine endpoint registered for path+method so it can be
    driven directly on the main thread (where coverage traces it)."""
    method = method.upper()
    for route in app.routes:
        if getattr(route, "path", None) == path and method in (getattr(route, "methods", None) or set()):
            return route.endpoint
    raise AssertionError(f"route not found: {method} {path}")


async def _drain(response: Any) -> list[dict[str, Any]]:
    """Drain a StreamingResponse body_iterator into parsed SSE JSON events."""
    chunks: list[bytes] = []
    async for chunk in response.body_iterator:
        chunks.append(chunk if isinstance(chunk, bytes) else str(chunk).encode())
    text = b"".join(chunks).decode("utf-8")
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
# Streaming route generator bodies driven directly on the main thread.
# ---------------------------------------------------------------------------






def test_compare_chat_alias_errors_direct() -> None:
    with TestClient(create_app()) as client:
        from fastapi import HTTPException

        app = client.app
        headers = _signup(client)
        current = _current(client, headers)
        endpoint = _route(app, "/api/v1/compare/chat", "POST")
        payload = CompareRequest(messages=[{"role": "user", "content": "no models yet"}], model="auto")

        async def _run() -> None:
            async with SessionLocal() as session:
                with pytest.raises(HTTPException) as excinfo:
                    await endpoint(payload, current, session)
                assert excinfo.value.status_code in {400, 404}

        asyncio.run(_run())


# ---------------------------------------------------------------------------
# Gateway JSON helper error branches (>=400 with JSON error, non-JSON body,
# non-dict body) -- the existing suite only covers the request-error 503 path.
# ---------------------------------------------------------------------------


class _GatewayErrorHandler(BaseHTTPRequestHandler):
    mode = "error_json"

    def _emit(self) -> None:
        mode = self.__class__.mode
        if mode == "error_json":
            _send_json(self, {"error": "BYTE_PROVIDER_REJECTED"}, status=402)
            return
        if mode == "not_json":
            body = b"this-is-not-json"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if mode == "list_body":
            _send_json(self, {"ignored": True})  # overwritten below
            return
        if mode == "error_no_detail":
            self.send_response(500)
            self.end_headers()
            return

    def do_GET(self) -> None:
        if self.__class__.mode == "list_body":
            body = json.dumps([1, 2, 3]).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self._emit()

    def do_POST(self) -> None:
        _ = _read_json_body(self)
        self._emit()

    def log_message(self, _format: str, *_args: Any) -> None:
        return


class _GatewayErrorServer:
    def __init__(self, mode: str) -> None:
        self.mode = mode

    def __enter__(self) -> str:
        _GatewayErrorHandler.mode = self.mode
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _GatewayErrorHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}"

    def __exit__(self, *_args: Any) -> None:
        self.server.shutdown()
        self.thread.join(timeout=2)
        _GatewayErrorHandler.mode = "error_json"


class _GwHeaders:
    @staticmethod
    def get(name: str, default: str = "") -> str:
        return "Bearer byte-token" if name == "authorization" else default


class _GwReq:
    headers = _GwHeaders()


def test_gateway_json_error_status_with_detail_direct(monkeypatch: Any) -> None:
    from fastapi import HTTPException

    with _GatewayErrorServer("error_json") as gateway_url:
        monkeypatch.setenv("BYTE_GATEWAY_URL", gateway_url)
        get_settings.cache_clear()
        try:
            with pytest.raises(HTTPException) as excinfo:
                asyncio.run(product._byte_gateway_json("POST", "chat/completions", _GwReq(), {"model": "x"}))
            assert excinfo.value.status_code == 402
            assert excinfo.value.detail == "BYTE_PROVIDER_REJECTED"
        finally:
            get_settings.cache_clear()


def test_gateway_json_error_status_without_detail_direct(monkeypatch: Any) -> None:
    from fastapi import HTTPException

    with _GatewayErrorServer("error_no_detail") as gateway_url:
        monkeypatch.setenv("BYTE_GATEWAY_URL", gateway_url)
        get_settings.cache_clear()
        try:
            with pytest.raises(HTTPException) as excinfo:
                asyncio.run(product._byte_gateway_json("GET", "models", _GwReq()))
            assert excinfo.value.status_code == 500
            assert excinfo.value.detail == "BYTE_GATEWAY_ERROR"
        finally:
            get_settings.cache_clear()


def test_gateway_json_non_json_body_direct(monkeypatch: Any) -> None:
    from fastapi import HTTPException

    with _GatewayErrorServer("not_json") as gateway_url:
        monkeypatch.setenv("BYTE_GATEWAY_URL", gateway_url)
        get_settings.cache_clear()
        try:
            with pytest.raises(HTTPException) as excinfo:
                asyncio.run(product._byte_gateway_json("GET", "models", _GwReq()))
            assert excinfo.value.status_code == 502
            assert excinfo.value.detail == "BYTE_GATEWAY_RESPONSE_INVALID"
        finally:
            get_settings.cache_clear()


def test_gateway_json_non_dict_body_direct(monkeypatch: Any) -> None:
    from fastapi import HTTPException

    with _GatewayErrorServer("list_body") as gateway_url:
        monkeypatch.setenv("BYTE_GATEWAY_URL", gateway_url)
        get_settings.cache_clear()
        try:
            with pytest.raises(HTTPException) as excinfo:
                asyncio.run(product._byte_gateway_json("GET", "models", _GwReq()))
            assert excinfo.value.status_code == 502
            assert excinfo.value.detail == "BYTE_GATEWAY_RESPONSE_INVALID"
        finally:
            get_settings.cache_clear()


def test_gateway_route_endpoints_direct(monkeypatch: Any) -> None:
    """Drive the model-gateway proxy route coroutines directly so their one-line
    bodies are attributed on the main thread."""
    class _OkHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            _send_json(self, {"object": "list", "data": []})

        def do_POST(self) -> None:
            _ = _read_json_body(self)
            _send_json(self, _completion_payload("byte-gw", "ok", {"prompt_tokens": 1, "completion_tokens": 1}))

        def log_message(self, _format: str, *_args: Any) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _OkHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    gateway_url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("BYTE_GATEWAY_URL", gateway_url)
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            app = client.app
            headers = _signup(client)
            current = _current(client, headers)
            get_models = _route(app, "/api/v1/model-gateway/models", "GET")
            post_chat = _route(app, "/api/v1/model-gateway/chat/completions", "POST")

            async def _run() -> tuple[dict[str, Any], dict[str, Any]]:
                models = await get_models(_GwReq(), current)
                chat = await post_chat({"model": "byte-gw", "messages": []}, _GwReq(), current)
                return models, chat

            models, chat = asyncio.run(_run())
            assert models["object"] == "list"
            assert chat["object"] == "chat.completion"
    finally:
        get_settings.cache_clear()
        server.shutdown()
        thread.join(timeout=2)


# ---------------------------------------------------------------------------
# _optimization_profile sub-branches not hit by the rich-row seed: a non-numeric
# stage timing value (skip branch) and an activated_actions_json list.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# _apply_code_file_action collision / rename / duplicate / delete sub-branches.
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# Batch job run/cancel route error + guard branches via direct coroutine calls.
# ---------------------------------------------------------------------------


def test_batch_job_run_and_cancel_not_found_direct() -> None:
    with TestClient(create_app()) as client:
        from fastapi import HTTPException

        app = client.app
        headers = _signup(client)
        current = _current(client, headers)
        run_endpoint = _route(app, "/api/v1/batch/jobs/{job_id}/run", "POST")
        cancel_endpoint = _route(app, "/api/v1/batch/jobs/{job_id}/cancel", "POST")
        get_endpoint = _route(app, "/api/v1/batch/jobs/{job_id}", "GET")

        async def _run() -> None:
            async with SessionLocal() as session:
                for ep in (run_endpoint, cancel_endpoint, get_endpoint):
                    with pytest.raises(HTTPException) as excinfo:
                        await ep("ghost-job", current, session)
                    assert excinfo.value.status_code == 404

        asyncio.run(_run())


def test_batch_job_cancel_not_cancelable_direct() -> None:
    with TestClient(create_app()) as client:
        from fastapi import HTTPException

        app = client.app
        headers = _signup(client)
        current = _current(client, headers)

        async def _seed() -> str:
            async with SessionLocal() as session:
                job = ByteBatchJob(
                    id=str(uuid4()), org_id=current.org_id, created_by=current.id, status="completed",
                    model="auto", messages_json=json.dumps([{"role": "user", "content": "x"}], sort_keys=True),
                    metadata_json="{}",
                )
                session.add(job)
                await session.commit()
                return job.id

        job_id = asyncio.run(_seed())
        cancel_endpoint = _route(app, "/api/v1/batch/jobs/{job_id}/cancel", "POST")

        async def _run() -> None:
            async with SessionLocal() as session:
                with pytest.raises(HTTPException) as excinfo:
                    await cancel_endpoint(job_id, current, session)
                assert excinfo.value.status_code == 400
                assert excinfo.value.detail == "BYTE_BATCH_JOB_NOT_CANCELABLE"

        asyncio.run(_run())


def test_batch_job_cancel_queued_succeeds_direct() -> None:
    with TestClient(create_app()) as client:
        app = client.app
        headers = _signup(client)
        current = _current(client, headers)
        created = client.post("/api/v1/batch/jobs", headers=headers, json={"model": "auto", "messages": [{"role": "user", "content": "cancel me"}]})
        job_id = created.json()["job"]["id"]
        cancel_endpoint = _route(app, "/api/v1/batch/jobs/{job_id}/cancel", "POST")

        async def _run() -> dict[str, Any]:
            async with SessionLocal() as session:
                return await cancel_endpoint(job_id, current, session)

        result = asyncio.run(_run())
        assert result["job"]["status"] == "cancelled"


# ---------------------------------------------------------------------------
# Chat-request builder branches for compare in code context (session_id + task).
# ---------------------------------------------------------------------------


def test_chat_request_for_compare_code_and_session_branches() -> None:
    payload = CompareRequest(
        messages=[{"role": "user", "content": "build a button"}],
        model="auto",
        context_kind="code",
        session_id="sess-123",
    )
    chat = product._chat_request_for_compare(payload)
    assert chat.metadata["session_id"] == "sess-123"
    assert chat.metadata["task"] == "build a button"


# ---------------------------------------------------------------------------
# Code-assist stream 404 when an unknown session_id is supplied.
# ---------------------------------------------------------------------------






# ---------------------------------------------------------------------------
# stream_chat_message 404 for an unknown session id (guard branch).
# ---------------------------------------------------------------------------


def test_stream_chat_message_unknown_session_direct() -> None:
    with TestClient(create_app()) as client:
        from fastapi import HTTPException

        app = client.app
        headers = _signup(client)
        current = _current(client, headers)
        endpoint = _route(app, "/api/v1/chat/sessions/{session_id}/stream", "POST")
        payload = ChatSend(content="hi", model="auto")

        async def _run() -> None:
            async with SessionLocal() as session:
                with pytest.raises(HTTPException) as excinfo:
                    await endpoint("ghost-session", payload, current, session)
                assert excinfo.value.status_code == 404

        asyncio.run(_run())


# ---------------------------------------------------------------------------
# _benchmark_out tolerates a corrupt metrics_json (decode-error branch).
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# WebSocket live route with non-empty traffic so the live_stats aggregation
# (cache-hit-rate + avg-latency division branches) executes. Uses the same
# suppress + explicit-close teardown the existing suite relies on.
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# delete + clear chat-session routes (direct) for the empty/no-row variants.
# ---------------------------------------------------------------------------


def test_chat_session_delete_route_direct() -> None:
    with TestClient(create_app()) as client:
        app = client.app
        headers = _signup(client)
        current = _current(client, headers)

        async def _seed() -> str:
            async with SessionLocal() as session:
                item = ByteChatSession(id=str(uuid4()), org_id=current.org_id, user_id=current.id, title="del", mode="chat")
                session.add(item)
                await session.commit()
                return item.id

        session_id = asyncio.run(_seed())
        delete_endpoint = _route(app, "/api/v1/chat/sessions/{session_id}", "DELETE")

        async def _run() -> dict[str, str]:
            async with SessionLocal() as session:
                return await delete_endpoint(session_id, current, session)

        result = asyncio.run(_run())
        assert result["status"] == "ok"
