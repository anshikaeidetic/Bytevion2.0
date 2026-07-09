from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import byte_api.services as services
from byte_api.app import _apply_key_profile, create_app
from byte_api.schemas import ChatRequest, OptimizationOverrides
from byte_api.services import anthropic_to_chat_request
from fastapi.testclient import TestClient


def _signup(client: TestClient) -> dict[str, str]:
    suffix = uuid4().hex[:10]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"cli-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"CLI Org {suffix}"},
    )
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def _create_key(client: TestClient, headers: dict[str, str], name: str = "cli", preset: str | None = None) -> dict[str, Any]:
    body: dict[str, Any] = {"name": name}
    if preset:
        body["preset"] = preset
    response = client.post("/api/v1/keys", json=body, headers=headers)
    assert response.status_code == 200, response.text
    return response.json()


def test_device_code_flow_issues_usable_cli_token() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        start = client.post("/api/v1/auth/device/start", json={"client_name": "byte-cli@test"})
        assert start.status_code == 200, start.text
        data = start.json()
        assert data["device_code"].startswith("byte_dc_")
        assert data["verification_uri"].endswith("/onboarding")

        pending = client.post("/api/v1/auth/device/token", json={"device_code": data["device_code"]})
        assert pending.status_code == 400 and pending.json()["detail"] == "authorization_pending"

        # fast second poll while pending -> slow_down
        slow = client.post("/api/v1/auth/device/token", json={"device_code": data["device_code"]})
        assert slow.status_code == 400 and slow.json()["detail"] == "slow_down"

        approve = client.post("/api/v1/auth/device/approve", json={"user_code": data["user_code"].lower()}, headers=headers)
        assert approve.status_code == 200 and approve.json()["status"] == "approved"

        token_resp = client.post("/api/v1/auth/device/token", json={"device_code": data["device_code"]})
        assert token_resp.status_code == 200, token_resp.text
        cli_token = token_resp.json()["access_token"]
        assert cli_token.startswith("byte_cli_")

        cli_headers = {"Authorization": f"Bearer {cli_token}"}
        me = client.get("/api/v1/auth/me", headers=cli_headers)
        assert me.status_code == 200, me.text

        # a second approved poll within the replay window returns the same CLI token
        # idempotently instead of reporting expired_token.
        again = client.post("/api/v1/auth/device/token", json={"device_code": data["device_code"]})
        assert again.status_code == 200, again.text
        assert again.json()["access_token"] == cli_token


def test_cli_sessions_listing_logout_and_ci_token() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        start = client.post("/api/v1/auth/device/start", json={"client_name": "host"}).json()
        client.post("/api/v1/auth/device/approve", json={"user_code": start["user_code"]}, headers=headers)
        cli_token = client.post("/api/v1/auth/device/token", json={"device_code": start["device_code"]}).json()["access_token"]
        cli_headers = {"Authorization": f"Bearer {cli_token}"}

        sessions = client.get("/api/v1/cli/sessions", headers=cli_headers)
        assert sessions.status_code == 200 and len(sessions.json()) == 1

        ci = client.post("/api/v1/cli/tokens", json={"name": "ci", "scope": "ci"}, headers=cli_headers)
        assert ci.status_code == 200 and ci.json()["token"].startswith("byte_cli_")
        assert ci.json()["expires_at"] is None  # ci tokens are non-expiring

        logout = client.post("/api/v1/auth/cli/logout", headers=cli_headers)
        assert logout.status_code == 200
        revoked = client.get("/api/v1/auth/me", headers=cli_headers)
        assert revoked.status_code == 401

        bad = client.post("/api/v1/auth/device/token", json={"device_code": "byte_dc_missing"})
        assert bad.status_code == 400 and bad.json()["detail"] == "expired_token"


def test_messages_endpoint_auth_and_error_shapes() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        byte_key = _create_key(client, headers)["key"]
        body = {"model": "byte-default", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}

        assert client.post("/v1/messages", json=body).status_code == 401  # no auth

        # x-api-key (Anthropic SDK style) authenticates; no provider configured -> 503
        via_x = client.post("/v1/messages", json=body, headers={"x-api-key": byte_key})
        assert via_x.status_code == 503 and via_x.json()["detail"] == "BYTE_ALIAS_NOT_CONFIGURED"
        # Error body is Anthropic-shaped so SDK clients can parse it, with detail retained.
        via_x_body = via_x.json()
        assert via_x_body["type"] == "error" and via_x_body["error"]["message"] == "BYTE_ALIAS_NOT_CONFIGURED"

        # The OpenAI-compatible surface returns an OpenAI-shaped error object (so Cline,
        # Cursor, opencode and litellm can parse it) while retaining the legacy detail key.
        oai = client.post("/v1/chat/completions", json=body, headers={"x-api-key": byte_key})
        assert oai.status_code == 503
        oai_body = oai.json()
        assert oai_body["detail"] == "BYTE_ALIAS_NOT_CONFIGURED"
        assert oai_body["error"]["message"] == "BYTE_ALIAS_NOT_CONFIGURED"
        assert oai_body["error"]["type"] == "byte_gateway_error" and oai_body["error"]["code"] == "BYTE_ALIAS_NOT_CONFIGURED"

        # Authorization bearer (Claude Code ANTHROPIC_AUTH_TOKEN style) authenticates too
        via_bearer = client.post("/v1/messages", json=body, headers={"Authorization": f"Bearer {byte_key}"})
        assert via_bearer.status_code == 503

        empty = client.post("/v1/messages", json={"model": "m", "messages": []}, headers={"x-api-key": byte_key})
        assert empty.status_code == 400 and empty.json()["detail"] == "BYTE_MESSAGES_EMPTY"

        stream = client.post("/v1/messages", json={**body, "stream": True}, headers={"x-api-key": byte_key})
        assert stream.status_code == 200
        assert "event: message_start" in stream.text and "event: error" in stream.text


def test_anthropic_translator_flattens_blocks_and_system() -> None:
    req = anthropic_to_chat_request(
        {
            "model": "m",
            "max_tokens": 10,
            "system": "be brief",
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "text", "text": "there"}]},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": [{"type": "tool_result", "content": [{"type": "text", "text": "42"}]}]},
            ],
            "stop_sequences": ["STOP"],
        }
    )
    assert req.messages[0].role == "system" and req.messages[0].content == "be brief"
    assert "hi" in req.messages[1].content and "there" in req.messages[1].content
    assert req.messages[2].content == "ok"
    assert "42" in req.messages[3].content
    assert req.max_tokens == 10 and req.stop == ["STOP"]

    try:
        anthropic_to_chat_request({"model": "m", "messages": []})
    except ValueError as exc:
        assert str(exc) == "BYTE_MESSAGES_EMPTY"
    else:  # pragma: no cover - guard
        raise AssertionError("empty messages should raise")


def test_messages_stream_emits_ordered_anthropic_events(monkeypatch: Any) -> None:
    async def fake_events(session: Any, request: ChatRequest, surface: str, org_id: int | None = None):
        yield {"delta": "Hello"}
        yield {"delta": " world"}
        yield {"done": True, "metrics": {"tokens_in": 5, "tokens_out": 2, "request_id": 7}}

    monkeypatch.setattr(services, "execute_chat_stream_events", fake_events)

    async def collect() -> str:
        req = ChatRequest(model="m", messages=[{"role": "user", "content": "hi"}], stream=True)
        chunks = [chunk.decode() async for chunk in services.execute_messages_stream(None, req)]
        return "".join(chunks)

    text = asyncio.run(collect())
    order = [
        "event: message_start",
        "event: content_block_start",
        "text_delta",
        "event: content_block_stop",
        "event: message_delta",
        "event: message_stop",
    ]
    last = -1
    for token in order:
        idx = text.find(token, last + 1)
        assert idx > last, (token, text)
        last = idx
    assert "Hello" in text and "world" in text and '"output_tokens": 2' in text


def test_key_preset_create_and_rotate() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        created = _create_key(client, headers, name="coding", preset="lowest_latency")
        assert created["record"]["preset"] == "lowest_latency"
        assert created["key"].startswith("byte_sk_live_")
        key_id = created["record"]["id"]

        listing = client.get("/api/v1/keys", headers=headers).json()
        assert any(k["id"] == key_id and k["preset"] == "lowest_latency" for k in listing)

        rotated = client.post(f"/api/v1/keys/{key_id}/rotate", json={}, headers=headers)
        assert rotated.status_code == 200
        assert rotated.json()["key"].startswith("byte_sk_live_")
        assert rotated.json()["key"] != created["key"]
        assert rotated.json()["record"]["preset"] == "lowest_latency"


def test_key_create_rejects_invalid_overrides() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        bad = client.post(
            "/api/v1/keys",
            json={"name": "bad", "optimization_overrides": {"compression": "notabool"}},
            headers=headers,
        )
        assert bad.status_code == 400 and bad.json()["detail"] == "BYTE_OPTIMIZATION_OVERRIDES_INVALID"


def test_apply_key_profile_precedence() -> None:
    # preset-only key
    req = ChatRequest(model="m", messages=[{"role": "user", "content": "hi"}])
    _apply_key_profile(req, SimpleNamespace(preset="max_savings", optimization_overrides_json=""))
    assert req.optimization_overrides is not None and req.optimization_overrides.preset == "max_savings"

    # full overrides JSON
    req2 = ChatRequest(model="m", messages=[{"role": "user", "content": "hi"}])
    _apply_key_profile(req2, SimpleNamespace(preset="balanced", optimization_overrides_json='{"preset":"lowest_latency","compression":false}'))
    assert req2.optimization_overrides.preset == "lowest_latency" and req2.optimization_overrides.compression is False

    # explicit per-request override is preserved
    req3 = ChatRequest(model="m", messages=[{"role": "user", "content": "hi"}], optimization_overrides=OptimizationOverrides(preset="reliability_first"))
    _apply_key_profile(req3, SimpleNamespace(preset="max_savings", optimization_overrides_json=""))
    assert req3.optimization_overrides.preset == "reliability_first"

    # no profile -> stays None
    req4 = ChatRequest(model="m", messages=[{"role": "user", "content": "hi"}])
    _apply_key_profile(req4, SimpleNamespace(preset=None, optimization_overrides_json=""))
    assert req4.optimization_overrides is None


def test_provider_secret_rotate_updates_last4() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        created = client.post(
            "/api/v1/model-connections",
            json={"api_key": "sk-old-provider-aaaa", "gateway_mode": "byte_compatible", "auto_fetch": False, "label": "Prov"},
            headers=headers,
        )
        assert created.status_code == 200, created.text
        conn_id = created.json()["id"]
        assert created.json()["secret_last4"] == "aaaa"

        rotated = client.patch(f"/api/v1/model-connections/{conn_id}", json={"api_key": "sk-new-provider-9999"}, headers=headers)
        assert rotated.status_code == 200 and rotated.json()["secret_last4"] == "9999"
