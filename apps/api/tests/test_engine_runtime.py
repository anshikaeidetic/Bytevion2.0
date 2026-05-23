from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar
from uuid import uuid4

from byte_api.app import create_app
from byte_api.config import get_settings
from byte_router import scan_brand
from fastapi.testclient import TestClient


def _signup(client: TestClient) -> dict[str, str]:
    suffix = uuid4().hex[:10]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"engine-{suffix}@byte.test", "password": "Byte-password-123", "org_name": f"Byte Engine {suffix}"},
    )
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


class _GatewayHandler(BaseHTTPRequestHandler):
    captured: ClassVar[list[dict[str, Any]]] = []

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length)
        payload = json.loads(raw.decode("utf-8"))
        self.__class__.captured.append(payload)
        if payload.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"Byte "},"finish_reason":null}]}\n\n')
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"stream"},"finish_reason":null}]}\n\n')
            self.wfile.write(b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":2,"completion_tokens":2}}\n\n')
            self.wfile.write(b"data: [DONE]\n\n")
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(
            json.dumps(
                {
                    "id": "byte-answer",
                    "object": "chat.completion",
                    "model": str(payload.get("model") or "byte-runtime"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Byte answer"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4, "prompt_tokens_details": {"cached_tokens": 1}},
                }
            ).encode("utf-8")
        )

    def log_message(self, format: str, *args: object) -> None:
        return


def _server() -> tuple[ThreadingHTTPServer, str]:
    _GatewayHandler.captured = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _GatewayHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_port}"


def _reset_settings() -> None:
    get_settings.cache_clear()


def test_provider_fallback_status_does_not_expose_private_provider_ref(monkeypatch) -> None:
    private_ref = "private-byte-provider-ref"
    private_secret = "private-byte-provider-secret"
    profile_slug = "byte-default-env"
    monkeypatch.setenv("BYTE_PROVIDER_FALLBACK_SLUG", profile_slug)
    monkeypatch.setenv("BYTE_PROVIDER_FALLBACK_MODEL_REF", private_ref)
    monkeypatch.setenv("BYTE_PROVIDER_FALLBACK_API_KEY", private_secret)
    monkeypatch.setenv("BYTE_PROVIDER_FALLBACK_ALIAS", "byte-default")
    monkeypatch.setenv("BYTE_PROVIDER_FALLBACK_BASE_URL", "https://provider.example.test/v1")
    _reset_settings()
    try:
        with TestClient(create_app()) as client:
            status = client.get("/api/v1/engine/status")
            assert status.status_code == 200
            assert status.json()["slug"] == profile_slug
            assert status.json()["alias"] == "byte-default"
            assert status.json()["plan_kind"] == "native_provider_fallback"
            assert status.json()["model_state"] == "configured"
            assert private_ref not in status.text
            assert private_secret not in status.text

            aliases = client.get("/api/v1/aliases")
            assert aliases.status_code == 200
            assert any(item["alias"] == "byte-default" for item in aliases.json())
            assert private_ref not in aliases.text
            assert private_secret not in aliases.text

            started = client.post("/api/v1/engine/start")
            assert started.status_code == 200
            assert started.json()["managed"] is False
            assert started.json()["status"] == "ready"
    finally:
        _reset_settings()


def test_engine_status_bootstraps_authenticated_provider_alias() -> None:
    alias_name = f"byte-engine-{uuid4().hex[:10]}"
    private_model = f"private-model-{uuid4().hex}"
    private_secret = f"private-secret-{uuid4().hex}"
    with TestClient(create_app()) as client:
        headers = _signup(client)
        endpoint = client.post(
            "/api/v1/endpoints",
            headers=headers,
            json={"label": f"endpoint-{alias_name}", "endpoint_url": "https://provider.byte.test/v1", "secret_key": private_secret, "adapter_profile": "byte_compatible"},
        )
        assert endpoint.status_code == 200
        alias = client.post(
            "/api/v1/aliases",
            headers=headers,
            json={"endpoint_id": endpoint.json()["id"], "alias": alias_name, "model_ref": private_model, "input_price_per_million": 0.02, "output_price_per_million": 0.04},
        )
        assert alias.status_code == 200

        status = client.get("/api/v1/engine/status", headers=headers)
        assert status.status_code == 200
        assert status.json()["status"] == "ready"
        assert status.json()["ready"] is True
        assert status.json()["alias"] == alias_name
        assert status.json()["model_state"] == "configured"
        assert private_model not in status.text
        assert private_secret not in status.text

        health = client.get("/api/v1/health", headers=headers)
        assert health.status_code == 200
        assert health.json()["engine_status"] == "ready"
        assert health.json()["details"]["engine"]["status"] == "ready"
        runtime = client.get("/api/v1/runtime", headers=headers)
        assert runtime.status_code == 200
        assert runtime.json()["engine"]["status"] == "ready"
        assert runtime.json()["engine"]["alias"] == alias_name

        profiles = client.get("/api/v1/engine/profiles", headers=headers)
        assert profiles.status_code == 200
        assert any(item["alias"] == alias_name and item["ready"] for item in profiles.json())
        started = client.post("/api/v1/engine/start", headers=headers)
        assert started.status_code == 200
        assert started.json()["status"] == "ready"


def test_engine_without_model_access_reports_actionable_setup_state() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        status = client.get("/api/v1/engine/status", headers=headers)
        assert status.status_code == 200
        body = status.json()
        assert body["status"] == "needs_model"
        assert body["configured"] is False
        assert body["ready"] is False
        assert body["last_error"] == "BYTE_MODEL_ACCESS_REQUIRED"

        profiles = client.get("/api/v1/engine/profiles", headers=headers)
        assert profiles.status_code == 200
        assert profiles.json() == []

        started = client.post("/api/v1/engine/start", headers=headers)
        assert started.status_code == 200
        assert started.json()["status"] == "needs_model"

        health = client.get("/api/v1/health", headers=headers)
        assert health.status_code == 200
        assert health.json()["status"] == "ready"
        assert health.json()["engine_status"] == "ready"
        assert health.json()["details"]["engine"]["status"] == "needs_model"


def test_chat_payload_forwards_byte_generation_fields(monkeypatch) -> None:
    server, url = _server()
    _reset_settings()
    try:
        with TestClient(create_app()) as client:
            endpoint = client.post("/api/v1/endpoints", json={"label": "engine-payload", "endpoint_url": f"{url}/v1", "secret_key": "byte-secret"})
            assert endpoint.status_code == 200
            alias = client.post("/api/v1/aliases", json={"endpoint_id": endpoint.json()["id"], "alias": "byte-payload", "model_ref": "byte-runtime"})
            assert alias.status_code == 200

            response = client.post(
                "/api/v1/chat/complete",
                json={
                    "model": "byte-payload",
                    "messages": [{"role": "user", "content": "Return a Byte trace."}],
                    "temperature": 0.2,
                    "max_tokens": 32,
                    "top_p": 0.8,
                    "stop": ["END"],
                    "response_format": {"type": "json_object"},
                    "tools": [{"type": "function", "function": {"name": "byte_tool"}}],
                    "tool_choice": "auto",
                    "metadata": {"byte_surface": "test"},
                    "store": True,
                },
            )
            assert response.status_code == 200
            assert response.json()["content"] == "Byte answer"
            metrics = response.json()["byte"]["metrics"]
            assert metrics["native_outcome_status"] == "measured"
            assert metrics["provider_cache_state"] in {"partial_cache_signal", "strong_cache_signal"}
            assert metrics["cached_input_tokens"] == 1
            assert "dominance_status" in metrics
            captured = _GatewayHandler.captured[-1]
            assert captured["model"] == "byte-runtime"
            assert captured["top_p"] == 0.8
            assert captured["stop"] == ["END"]
            assert captured["response_format"] == {"type": "json_object"}
            assert captured["tools"][0]["function"]["name"] == "byte_tool"
            assert captured["tool_choice"] == "auto"
            # With store=True set, metadata flows through; without store OpenAI
            # would 400 so the adapter drops it (see native_adapters._chat_payload).
            assert captured["metadata"]["byte_surface"] == "test"
            assert isinstance(captured["metadata"].get("byte_prefix_cache_key"), str)
            assert captured["metadata"]["byte_prefix_cache_key"]
            requests = client.get("/api/v1/requests")
            assert requests.status_code == 200
            assert requests.json()[0]["native_outcome_status"] == "measured"
            assert "dominance_status" in requests.json()[0]
    finally:
        server.shutdown()
        server.server_close()
        _reset_settings()


def test_compatible_stream_passthrough_records_request() -> None:
    server, url = _server()
    _reset_settings()
    try:
        with TestClient(create_app()) as client:
            endpoint = client.post("/api/v1/endpoints", json={"label": "engine-stream", "endpoint_url": f"{url}/v1", "secret_key": "byte-secret"})
            assert endpoint.status_code == 200
            alias = client.post("/api/v1/aliases", json={"endpoint_id": endpoint.json()["id"], "alias": "byte-stream", "model_ref": "byte-runtime"})
            assert alias.status_code == 200
            key = client.post("/api/v1/keys", json={"name": "stream"}).json()["key"]

            with client.stream("POST", "/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json={"model": "byte-stream", "stream": True, "messages": [{"role": "user", "content": "Stream a Byte trace."}]}) as response:
                assert response.status_code == 200
                body = "".join(response.iter_text())
            assert "byte" in body
            assert _GatewayHandler.captured[-1]["stream"] is True

            requests = client.get("/api/v1/requests")
            assert requests.status_code == 200
            assert requests.json()[0]["alias"] == "byte-stream"
            assert requests.json()[0]["status"] == "ok"
    finally:
        server.shutdown()
        server.server_close()
        _reset_settings()


def test_root_brand_gate_allows_private_legal_notice_only() -> None:
    terms = [
        "cla" + "ude",
        "chat" + "g" + "p" + "t",
        "g" + "p" + "t",
        "gem" + "ini",
        "ll" + "ama",
        "mis" + "tral",
        "gr" + "ok",
        "anth" + "ropic",
        "op" + "en" + "ai",
        "goo" + "gle deep" + "mind",
        "meta " + "ai",
        "x" + "ai",
        "deep" + "seek",
        "co" + "here",
        "ali" + "baba " + "q" + "wen",
        "q" + "w" + "en",
    ]
    os.environ["BYTE_BRAND_DENYLIST"] = ",".join(terms)
    try:
        root = Path(__file__).resolve().parents[3]
        result = scan_brand(root)
        assert result["ok"], result["findings"]
    finally:
        os.environ.pop("BYTE_BRAND_DENYLIST", None)
