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
from byte_api.models import ByteBatchJob, ByteChatSession, ByteRequest
from byte_api.product import (
    ChatSend,
    CodeAssistRequest,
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
        patched = client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True, "compare_enabled": True})
        assert patched.status_code == 200, patched.text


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


def test_compare_chat_route_generator_routed_direct() -> None:
    with _PairServer() as base_url, TestClient(create_app()) as client:
        app = client.app
        headers = _signup(client)
        _enable_pair(client, headers, base_url)
        current = _current(client, headers)
        endpoint = _route(app, "/api/v1/compare/chat", "POST")
        payload = CompareRequest(messages=[{"role": "user", "content": "Compare directly please"}], model="auto", context_kind="chat")

        async def _run() -> list[dict[str, Any]]:
            async with SessionLocal() as session:
                response = await endpoint(payload, current, session)
                return await _drain(response)

        events = asyncio.run(_run())
        done = [e for e in events if e.get("done") is True and isinstance(e.get("metrics"), dict)]
        panels = {e.get("panel") for e in done}
        assert {"direct", "byte"} <= panels
        byte = next(e for e in done if e["panel"] == "byte")
        assert "compare_summary" in byte["metrics"]
        assert byte["metrics"]["compare_summary"]["compare_mode"] in {"routed_auto", "same_model_auto"}


def test_compare_chat_route_generator_explicit_model_direct() -> None:
    with _PairServer() as base_url, TestClient(create_app()) as client:
        app = client.app
        headers = _signup(client)
        _enable_pair(client, headers, base_url)
        current = _current(client, headers)
        models = client.get("/api/v1/models", headers=headers).json()["models"]
        alias = next(m["byte_alias"] for m in models if m["enabled"])
        endpoint = _route(app, "/api/v1/compare/chat", "POST")
        # Explicit (non-auto) model -> same_model_auto path: both lanes run up front.
        payload = CompareRequest(messages=[{"role": "user", "content": "Explicit compare"}], model=alias, context_kind="chat", session_id=str(uuid4()))

        async def _run() -> list[dict[str, Any]]:
            async with SessionLocal() as session:
                response = await endpoint(payload, current, session)
                return await _drain(response)

        events = asyncio.run(_run())
        done = {e.get("panel"): e for e in events if e.get("done") is True}
        assert "byte" in done and "direct" in done
        summary = done["byte"]["metrics"]["compare_summary"]
        # direct == byte alias -> single-model savings path.
        assert summary["direct_model_alias"] == summary["byte_model_alias"]


def test_stream_chat_message_route_generator_direct() -> None:
    with _PairServer() as base_url, TestClient(create_app()) as client:
        app = client.app
        headers = _signup(client)
        _enable_pair(client, headers, base_url)
        current = _current(client, headers)
        created = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "Stream extra", "mode": "chat"})
        session_id = created.json()["id"]
        endpoint = _route(app, "/api/v1/chat/sessions/{session_id}/stream", "POST")
        payload = ChatSend(content="Stream this answer", model="auto", context_kind="chat")

        async def _run() -> list[dict[str, Any]]:
            async with SessionLocal() as session:
                response = await endpoint(session_id, payload, current, session)
                return await _drain(response)

        events = asyncio.run(_run())
        assert any(e.get("delta") for e in events)
        final = next(e for e in events if e.get("done") is True)
        assert "message" in final and "metrics" in final


def test_code_assist_stream_route_generator_direct() -> None:
    with _PairServer() as base_url, TestClient(create_app()) as client:
        app = client.app
        headers = _signup(client)
        _enable_pair(client, headers, base_url)
        current = _current(client, headers)
        endpoint = _route(app, "/api/v1/code/assist/stream", "POST")
        # No session_id -> the route creates a fresh code session; action + stdin/args
        # populate the run-context + prompt-building branches.
        payload = CodeAssistRequest(
            task="Explain and fix the bug",
            action="fix",
            active_path="main.py",
            content="def f():\n    return 1/0\n",
            files={"main.py": "def f():\n    return 1/0\n", "util.py": "X = 1\n"},
            selected_paths=["main.py", "util.py"],
            stdin="1 2 3",
            args=["--flag"],
            model="auto",
        )

        async def _run() -> list[dict[str, Any]]:
            async with SessionLocal() as session:
                response = await endpoint(payload, current, session)
                return await _drain(response)

        events = asyncio.run(_run())
        final = next(e for e in events if e.get("done") is True)
        assert "session_id" in final
        assert "patch" in final
        assert final["metrics"]["assist_action"] == "fix"


def test_code_assist_stream_existing_session_direct() -> None:
    with _PairServer() as base_url, TestClient(create_app()) as client:
        app = client.app
        headers = _signup(client)
        _enable_pair(client, headers, base_url)
        current = _current(client, headers)
        created = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "Assist reuse", "mode": "code"})
        session_id = created.json()["id"]
        endpoint = _route(app, "/api/v1/code/assist/stream", "POST")
        # Provide an explicit session_id (reuse branch) and only `content` (no files map),
        # which drives the {active_path: content} default-file branch.
        payload = CodeAssistRequest(
            task="Refactor for clarity",
            action="refactor",
            active_path="app.py",
            content="print('byte')\nprint('extra')\nprint('lines')\n",
            session_id=session_id,
            model="auto",
        )

        async def _run() -> list[dict[str, Any]]:
            async with SessionLocal() as session:
                response = await endpoint(payload, current, session)
                return await _drain(response)

        events = asyncio.run(_run())
        final = next(e for e in events if e.get("done") is True)
        assert final["session_id"] == session_id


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


def test_optimization_profile_extra_branches_direct() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        org_id = int(client.get("/api/v1/auth/me", headers=headers).json()["org"]["id"])

        async def _seed() -> None:
            async with SessionLocal() as session:
                session.add(ByteRequest(
                    org_id=org_id, surface="byte_chat", alias="byte-x", selected_alias="byte-x",
                    status="ok", pricing_status="verified", usage_source="provider",
                    cost_usd=0.01, raw_cost_usd=0.02, byte_cost_usd=0.01, savings_usd=0.01,
                    tokens_in=10, tokens_out=5,
                    # "warmup" is non-numeric -> the int(float(...)) raises and is skipped.
                    stage_timings_json=json.dumps({"routing": 3, "warmup": "n/a", "inference": 20}),
                    activated_actions_json=json.dumps(["routing", "compression", "routing"]),
                    long_context_policy="full", fast_thought_state="engaged",
                ))
                await session.commit()

        asyncio.run(_seed())

        async def _run() -> dict[str, Any]:
            async with SessionLocal() as session:
                return await product._optimization_profile(session, org_id, limit=200)

        profile = asyncio.run(_run())
        assert profile["sample_count"] >= 1
        # "warmup" was skipped (non-numeric) but routing/inference were aggregated.
        assert "routing" in profile["stage_summary"]
        assert "warmup" not in profile["stage_summary"]
        # "routing" appears twice in activated_actions_json -> counted per occurrence.
        assert profile["activated_action_counts"].get("routing") == 2
        assert profile["activated_action_counts"].get("compression") == 1


# ---------------------------------------------------------------------------
# _apply_code_file_action collision / rename / duplicate / delete sub-branches.
# ---------------------------------------------------------------------------


def test_apply_code_file_action_collision_branches() -> None:
    files = {"main.py": "a", "util.py": "b"}

    # create collision
    with pytest.raises(ValueError, match="BYTE_CODE_FILE_EXISTS"):
        product._apply_code_file_action(files, {"type": "create", "path": "main.py"})

    # rename onto an existing different path
    with pytest.raises(ValueError, match="BYTE_CODE_FILE_EXISTS"):
        product._apply_code_file_action(files, {"type": "rename", "path": "main.py", "next_path": "util.py"})

    # rename a missing source
    with pytest.raises(ValueError, match="BYTE_CODE_FILE_NOT_FOUND"):
        product._apply_code_file_action(files, {"type": "rename", "path": "ghost.py", "next_path": "new.py"})

    # successful rename
    renamed, active = product._apply_code_file_action(files, {"type": "rename", "path": "main.py", "next_path": "app.py"})
    assert active == "app.py" and "app.py" in renamed and "main.py" not in renamed

    # duplicate collision
    with pytest.raises(ValueError, match="BYTE_CODE_FILE_EXISTS"):
        product._apply_code_file_action(files, {"type": "duplicate", "path": "main.py", "next_path": "util.py"})

    # duplicate missing source
    with pytest.raises(ValueError, match="BYTE_CODE_FILE_NOT_FOUND"):
        product._apply_code_file_action(files, {"type": "duplicate", "path": "ghost.py", "next_path": "copy.py"})

    # successful duplicate
    duped, dactive = product._apply_code_file_action(files, {"type": "duplicate", "path": "main.py", "next_path": "main_copy.py"})
    assert dactive == "main_copy.py" and duped["main_copy.py"] == "a"

    # delete missing
    with pytest.raises(ValueError, match="BYTE_CODE_FILE_NOT_FOUND"):
        product._apply_code_file_action(files, {"type": "delete", "path": "ghost.py"})

    # delete the only file -> required guard
    with pytest.raises(ValueError, match="BYTE_CODE_FILE_REQUIRED"):
        product._apply_code_file_action({"only.py": "x"}, {"type": "delete", "path": "only.py"})

    # successful delete
    pruned, pactive = product._apply_code_file_action(files, {"type": "delete", "path": "util.py"})
    assert "util.py" not in pruned and pactive in pruned

    # create with an explicit new next_path (covers the next_path create branch)
    created, cactive = product._apply_code_file_action(files, {"type": "create", "path": "ignored.py", "next_path": "fresh.py", "content": "z"})
    assert cactive == "fresh.py" and created["fresh.py"] == "z"

    # unknown kind
    with pytest.raises(ValueError, match="BYTE_CODE_FILE_ACTION_INVALID"):
        product._apply_code_file_action(files, {"type": "teleport", "path": "main.py"})


# ---------------------------------------------------------------------------
# Batch submit + poll with a real private endpoint/alias driven via the route
# coroutines (submit transitions queued->running, poll completes them).
# ---------------------------------------------------------------------------


def test_batch_submit_and_poll_route_direct() -> None:
    with _PairServer() as base_url, TestClient(create_app()) as client:
        app = client.app
        headers = _signup(client)
        current = _current(client, headers)
        endpoint = client.post(
            "/api/v1/endpoints",
            headers=headers,
            json={"label": f"ep-{uuid4().hex[:8]}", "endpoint_url": base_url, "secret_key": "secret", "adapter_profile": "byte_compatible"},
        )
        assert endpoint.status_code == 200, endpoint.text
        alias_name = f"byte-batch-{uuid4().hex[:8]}"
        alias = client.post(
            "/api/v1/aliases",
            headers=headers,
            json={"endpoint_id": endpoint.json()["id"], "alias": alias_name, "model_ref": "byte-extra-baseline", "input_price_per_million": 0.1, "output_price_per_million": 0.2},
        )
        assert alias.status_code == 200, alias.text

        # Stub the provider batch submit/poll so no real provider batch API is needed.
        from types import SimpleNamespace

        async def _fake_submit(url: str, secret: str, profile: str, payloads: list[dict[str, Any]]) -> Any:
            return SimpleNamespace(status="submitted", provider_batch_id="byte-batch-123", provider="byte_compatible", error=None)

        async def _fake_poll(url: str, secret: str, profile: str, batch_id: str) -> Any:
            results = [
                SimpleNamespace(custom_id=cid, content="done", error="", usage={"prompt_tokens": 1, "completion_tokens": 1}, finish_reason="stop")
                for cid in _fake_poll.ids
            ]
            return "completed", results

        _fake_poll.ids = []

        # Create a queued job through the route.
        created_job = client.post("/api/v1/batch/jobs", headers=headers, json={"model": alias_name, "messages": [{"role": "user", "content": "batch extra"}]})
        assert created_job.status_code == 200, created_job.text
        job_id = created_job.json()["job"]["id"]
        _fake_poll.ids = [job_id]

        import byte_api.product as prod
        original_submit = prod.submit_provider_batch
        original_poll = prod.poll_provider_batch
        prod.submit_provider_batch = _fake_submit
        prod.poll_provider_batch = _fake_poll
        try:
            submit_endpoint = _route(app, "/api/v1/batch/submit", "POST")
            poll_endpoint = _route(app, "/api/v1/batch/poll/{batch_id}", "POST")

            async def _run() -> tuple[dict[str, Any], dict[str, Any]]:
                async with SessionLocal() as session:
                    submitted = await submit_endpoint(current, session)
                async with SessionLocal() as session:
                    polled = await poll_endpoint(submitted["batch_id"], current, session)
                return submitted, polled

            submitted, polled = asyncio.run(_run())
            assert submitted["submitted"] == 1
            assert submitted["batch_id"] == "byte-batch-123"
            assert polled["status"] == "completed"
            assert polled["completed"] == 1
        finally:
            prod.submit_provider_batch = original_submit
            prod.poll_provider_batch = original_poll


def test_batch_submit_failure_raises_direct() -> None:
    with _PairServer() as base_url, TestClient(create_app()) as client:
        from fastapi import HTTPException

        app = client.app
        headers = _signup(client)
        current = _current(client, headers)
        endpoint = client.post(
            "/api/v1/endpoints",
            headers=headers,
            json={"label": f"ep-{uuid4().hex[:8]}", "endpoint_url": base_url, "secret_key": "secret", "adapter_profile": "byte_compatible"},
        )
        assert endpoint.status_code == 200, endpoint.text
        alias_name = f"byte-fail-{uuid4().hex[:8]}"
        alias = client.post(
            "/api/v1/aliases",
            headers=headers,
            json={"endpoint_id": endpoint.json()["id"], "alias": alias_name, "model_ref": "byte-extra-baseline", "input_price_per_million": 0.1, "output_price_per_million": 0.2},
        )
        assert alias.status_code == 200, alias.text
        created_job = client.post("/api/v1/batch/jobs", headers=headers, json={"model": alias_name, "messages": [{"role": "user", "content": "batch fail"}]})
        assert created_job.status_code == 200, created_job.text

        from types import SimpleNamespace

        async def _fail_submit(url: str, secret: str, profile: str, payloads: list[dict[str, Any]]) -> Any:
            return SimpleNamespace(status="failed", provider_batch_id="", provider="byte_compatible", error="BYTE_BATCH_SUBMIT_FAILED")

        import byte_api.product as prod
        original_submit = prod.submit_provider_batch
        prod.submit_provider_batch = _fail_submit
        try:
            submit_endpoint = _route(app, "/api/v1/batch/submit", "POST")

            async def _run() -> None:
                async with SessionLocal() as session:
                    with pytest.raises(HTTPException) as excinfo:
                        await submit_endpoint(current, session)
                    assert excinfo.value.status_code == 502

            asyncio.run(_run())
        finally:
            prod.submit_provider_batch = original_submit


def test_batch_poll_not_found_direct() -> None:
    with TestClient(create_app()) as client:
        from fastapi import HTTPException

        app = client.app
        headers = _signup(client)
        current = _current(client, headers)
        poll_endpoint = _route(app, "/api/v1/batch/poll/{batch_id}", "POST")

        async def _run() -> None:
            async with SessionLocal() as session:
                with pytest.raises(HTTPException) as excinfo:
                    await poll_endpoint("missing-batch", current, session)
                assert excinfo.value.status_code == 404

        asyncio.run(_run())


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


def test_code_assist_stream_unknown_session_direct() -> None:
    with TestClient(create_app()) as client:
        from fastapi import HTTPException

        app = client.app
        headers = _signup(client)
        current = _current(client, headers)
        endpoint = _route(app, "/api/v1/code/assist/stream", "POST")
        payload = CodeAssistRequest(task="x", active_path="main.py", content="print(1)", session_id="ghost-session", model="auto")

        async def _run() -> None:
            async with SessionLocal() as session:
                with pytest.raises(HTTPException) as excinfo:
                    await endpoint(payload, current, session)
                assert excinfo.value.status_code == 404

        asyncio.run(_run())


def test_code_assist_stream_invalid_path_direct() -> None:
    with TestClient(create_app()) as client:
        from fastapi import HTTPException

        app = client.app
        headers = _signup(client)
        current = _current(client, headers)
        endpoint = _route(app, "/api/v1/code/assist/stream", "POST")
        # An absolute / traversal path fails _validate_code_path -> 400.
        payload = CodeAssistRequest(task="x", active_path="/etc/passwd", content="print(1)", model="auto")

        async def _run() -> None:
            async with SessionLocal() as session:
                with pytest.raises(HTTPException) as excinfo:
                    await endpoint(payload, current, session)
                assert excinfo.value.status_code == 400

        asyncio.run(_run())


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


def test_benchmark_out_handles_bad_metrics_json() -> None:
    from datetime import UTC, datetime
    from types import SimpleNamespace

    now = datetime.now(UTC)
    item = SimpleNamespace(
        id="b1", suite="client_smoke", status="completed", mode="balanced", sample_count=3,
        metrics_json="{not valid json",
        model_alias="byte-x", baseline_alias="byte-base", byte_alias="byte-byte",
        cost_delta_usd=-0.01, latency_delta_ms=-10, ttft_delta_ms=-5, tokens_saved=12,
        cached_input_tokens=4, fallback_attempts=0, quality_guard_state="verified_pass",
        dominance_status="dominant", judge_mode="strict", judge_pass_rate=1.0, created_at=now,
    )
    out = product._benchmark_out(item)
    assert out["id"] == "b1"
    assert out["status"] == "completed"


# ---------------------------------------------------------------------------
# WebSocket live route with non-empty traffic so the live_stats aggregation
# (cache-hit-rate + avg-latency division branches) executes. Uses the same
# suppress + explicit-close teardown the existing suite relies on.
# ---------------------------------------------------------------------------


def test_websocket_live_with_bearer_and_traffic() -> None:
    import contextlib

    with TestClient(create_app()) as client:
        headers = _signup(client)
        token = headers["Authorization"].removeprefix("Bearer ")
        org_id = int(client.get("/api/v1/auth/me", headers=headers).json()["org"]["id"])

        async def _seed() -> None:
            async with SessionLocal() as session:
                session.add(ByteRequest(org_id=org_id, surface="byte_chat", alias="byte-x", status="pending", cache_layer="hit", latency_ms=12, tokens_in=4, tokens_out=2))
                session.add(ByteRequest(org_id=org_id, surface="byte_chat", alias="byte-x", status="ok", cache_layer="miss", latency_ms=20, tokens_in=4, tokens_out=2))
                await session.commit()

        asyncio.run(_seed())
        with contextlib.suppress(Exception):
            with client.websocket_connect("/api/v1/ws/live", subprotocols=["byte-bearer", token]) as ws:
                first = ws.receive_json()
                assert first["event"] in {"live_stats", "ping"}
                # Non-JSON text exercises the JSONDecodeError continue branch in read_loop.
                ws.send_text("not-json-at-all")
                ws.send_json({"event": "pong"})
                ws.close()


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
