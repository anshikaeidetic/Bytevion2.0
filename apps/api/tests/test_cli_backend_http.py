"""HTTP-surface backend fixes from the v0.6.0 CLI run-through.

P1-D truncation honesty (chat/completions + messages stop_reason + byte_truncated),
P1-I connection visibility (base_url on the connection response), P1-J dedup-by-default
(re-posting the same connection returns the existing one tagged replayed). Driven through
the live FastAPI app + an in-process mock provider (matching test_cov_services.py).
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any
from uuid import uuid4

from byte_api.app import create_app
from byte_api.db import engine, init_db
from fastapi.testclient import TestClient


def _read_body(handler: BaseHTTPRequestHandler) -> dict[str, Any]:
    length = int(handler.headers.get("Content-Length") or 0)
    raw = handler.rfile.read(length) if length else b"{}"
    try:
        return json.loads(raw.decode() or "{}")
    except Exception:
        return {}


def _send(handler: BaseHTTPRequestHandler, body: dict[str, Any]) -> None:
    payload = json.dumps(body).encode()
    handler.send_response(200)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(payload)))
    handler.end_headers()
    handler.wfile.write(payload)


def _send_sse(handler: BaseHTTPRequestHandler, payloads: list[dict[str, Any]]) -> None:
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.end_headers()
    for payload in payloads:
        handler.wfile.write(f"data: {json.dumps(payload)}\n\n".encode())
    handler.wfile.write(b"data: [DONE]\n\n")


class _TruncatingHandler(BaseHTTPRequestHandler):
    """Mock provider that reports a budget-truncated completion (finish_reason length)."""

    def do_GET(self) -> None:
        if self.path != "/v1/models":
            self.send_response(404)
            self.end_headers()
            return
        _send(self, {"data": [{"id": "byte-trunc-model", "label": "Byte Trunc Model", "context_window": 8192, "pricing": {"input_per_1m": 0.25, "output_per_1m": 0.75, "currency": "USD"}}]})

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        payload = _read_body(self)
        usage = {"prompt_tokens": 8, "completion_tokens": 64}
        if payload.get("stream"):
            _send_sse(self, [
                {"choices": [{"delta": {"content": "partial answer that gets "}, "finish_reason": None}]},
                {"choices": [{"delta": {"content": "cut off"}, "finish_reason": "length"}], "usage": usage},
            ])
            return
        _send(self, {
            "id": "byte-trunc",
            "object": "chat.completion",
            "model": str(payload.get("model") or "byte-trunc-model"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "partial answer that gets cut off"}, "finish_reason": "length"}],
            "usage": {"total_tokens": 72, **usage},
        })

    def log_message(self, *_args: Any) -> None:
        return


class _CleanHandler(_TruncatingHandler):
    """Mock provider that reports a clean stop."""

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        payload = _read_body(self)
        usage = {"prompt_tokens": 8, "completion_tokens": 5}
        _send(self, {
            "id": "byte-clean",
            "object": "chat.completion",
            "model": str(payload.get("model") or "byte-trunc-model"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "complete answer"}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 13, **usage},
        })


class _ServerOf:
    def __init__(self, handler_cls: type[BaseHTTPRequestHandler]) -> None:
        self._handler_cls = handler_cls

    def __enter__(self) -> str:
        self.server = HTTPServer(("127.0.0.1", 0), self._handler_cls)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}/v1"

    def __exit__(self, *_args: Any) -> None:
        self.server.shutdown()
        self.thread.join(timeout=2)


def _signup(client: TestClient) -> dict[str, str]:
    suffix = uuid4().hex[:10]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"http-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Byte Http {suffix}"},
    )
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def _enable_model(client: TestClient, headers: dict[str, str], base_url: str) -> str:
    created = client.post(
        "/api/v1/model-connections",
        headers=headers,
        json={"label": "http provider", "base_url": base_url, "api_key": f"sk-http-{uuid4().hex}", "gateway_mode": "byte_compatible", "auto_fetch": False},
    )
    assert created.status_code == 200, created.text
    fetched = client.post(f"/api/v1/model-connections/{created.json()['id']}/fetch-models", headers=headers)
    assert fetched.status_code == 200, fetched.text
    models = client.get("/api/v1/models", headers=headers).json()["models"]
    model = next(item for item in models if item["pricing_status"] == "verified")
    enabled = client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True})
    assert enabled.status_code == 200, enabled.text
    return model["byte_alias"]


def _api_key(client: TestClient, headers: dict[str, str]) -> str:
    return client.post("/api/v1/keys", headers=headers, json={"name": "fix-key"}).json()["key"]


# ---------------------------------------------------------------------------
# P1-D truncation honesty
# ---------------------------------------------------------------------------


def test_truncated_chat_completion_reports_length() -> None:
    with _ServerOf(_TruncatingHandler) as base_url, TestClient(create_app()) as client:
        headers = _signup(client)
        alias_name = _enable_model(client, headers, base_url)
        key = _api_key(client, headers)
        resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": alias_name, "messages": [{"role": "user", "content": "write a very long essay"}], "max_tokens": 64},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["choices"][0]["finish_reason"] == "length"
        assert body["usage"].get("byte_truncated") is True


def test_truncated_messages_reports_max_tokens() -> None:
    with _ServerOf(_TruncatingHandler) as base_url, TestClient(create_app()) as client:
        headers = _signup(client)
        alias_name = _enable_model(client, headers, base_url)
        key = _api_key(client, headers)
        resp = client.post(
            "/v1/messages",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": alias_name, "max_tokens": 64, "messages": [{"role": "user", "content": "write a very long essay"}]},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["stop_reason"] == "max_tokens"
        assert body["usage"].get("byte_truncated") is True


def test_clean_stop_is_unchanged() -> None:
    with _ServerOf(_CleanHandler) as base_url, TestClient(create_app()) as client:
        headers = _signup(client)
        alias_name = _enable_model(client, headers, base_url)
        key = _api_key(client, headers)
        resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": alias_name, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 64},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["choices"][0]["finish_reason"] == "stop"
        assert "byte_truncated" not in body["usage"]


# ---------------------------------------------------------------------------
# P1-I connection visibility (base_url)
# ---------------------------------------------------------------------------


def test_connection_response_includes_base_url() -> None:
    with _ServerOf(_CleanHandler) as base_url, TestClient(create_app()) as client:
        headers = _signup(client)
        created = client.post(
            "/api/v1/model-connections",
            headers=headers,
            json={"label": "vis provider", "base_url": base_url, "api_key": f"sk-vis-{uuid4().hex}", "gateway_mode": "byte_compatible", "auto_fetch": False},
        )
        assert created.status_code == 200, created.text
        body = created.json()
        assert body.get("base_url") == base_url
        assert "gateway_mode" in body
        # And on the list surface (providers show reads this list).
        listed = client.get("/api/v1/model-connections", headers=headers).json()
        rows = listed if isinstance(listed, list) else listed.get("connections") or listed.get("model_connections") or []
        assert any(row.get("base_url") == base_url for row in rows)


# ---------------------------------------------------------------------------
# P1-J dedup by default
# ---------------------------------------------------------------------------


def test_duplicate_connection_is_deduped_by_default() -> None:
    with _ServerOf(_CleanHandler) as base_url, TestClient(create_app()) as client:
        headers = _signup(client)
        api_key = f"sk-dup-{uuid4().hex}"
        first = client.post(
            "/api/v1/model-connections",
            headers=headers,
            json={"label": "dup provider", "base_url": base_url, "api_key": api_key, "gateway_mode": "byte_compatible", "auto_fetch": False},
        )
        assert first.status_code == 200, first.text
        first_id = first.json()["id"]
        second = client.post(
            "/api/v1/model-connections",
            headers=headers,
            json={"label": "dup provider", "base_url": base_url, "api_key": api_key, "gateway_mode": "byte_compatible", "auto_fetch": False},
        )
        assert second.status_code == 200, second.text
        second_body = second.json()
        # Same fingerprint -> the existing connection, tagged replayed, NO new row / alias suffix bump.
        assert second_body["id"] == first_id
        assert second_body.get("replayed") is True
        listed = client.get("/api/v1/model-connections", headers=headers).json()
        rows = listed if isinstance(listed, list) else listed.get("connections") or listed.get("model_connections") or []
        assert len(rows) == 1


def test_distinct_base_urls_create_two_connections() -> None:
    with _ServerOf(_CleanHandler) as base_url_a, _ServerOf(_CleanHandler) as base_url_b, TestClient(create_app()) as client:
        headers = _signup(client)
        a = client.post(
            "/api/v1/model-connections",
            headers=headers,
            json={"label": "prov a", "base_url": base_url_a, "api_key": f"sk-a-{uuid4().hex}", "gateway_mode": "byte_compatible", "auto_fetch": False},
        )
        b = client.post(
            "/api/v1/model-connections",
            headers=headers,
            json={"label": "prov b", "base_url": base_url_b, "api_key": f"sk-b-{uuid4().hex}", "gateway_mode": "byte_compatible", "auto_fetch": False},
        )
        assert a.status_code == 200 and b.status_code == 200
        assert a.json()["id"] != b.json()["id"]
        assert b.json().get("replayed") is not True
        listed = client.get("/api/v1/model-connections", headers=headers).json()
        rows = listed if isinstance(listed, list) else listed.get("connections") or listed.get("model_connections") or []
        assert len(rows) == 2
