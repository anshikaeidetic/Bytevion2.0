"""Round-1 QA campaign regression tests (one per confirmed backend finding).

BYTE-QA-0101/0201  pinned model honored + chat-capability filter on every auto selection
BYTE-QA-1202       /api/v1/internal/summary requires auth and scopes to the caller org
BYTE-QA-0801       per-BCU rate resolves from BytePlan.bcu_tier, not the plan slug string
BYTE-QA-0501       a tool-call response with empty text passes the quality gate end to end
BYTE-QA-0901       router profile create resolves against the authenticated org; list is scoped
BYTE-QA-0701       plan --execute works with the plan_hash and the IR exposes a numeric plan_id
BYTE-QA-1201       the missing-account login path burns the same hash work as a wrong password
BYTE-QA-0401       mcp add --upsert updates the existing server in place

Driven through the live FastAPI app + an in-process mock provider, matching the
test_cli_backend_http recipe. The mock serves one chat model and one much cheaper
embedding-only model so any unfiltered lowest-cost selection is visibly wrong.
"""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any
from uuid import uuid4

from byte_api import crypto as byte_crypto
from byte_api import services as svc
from byte_api.app import create_app
from byte_api.config import get_settings
from byte_api.db import SessionLocal
from byte_api.models import BytePlan, ByteRequest
from byte_api.provider_capabilities import is_non_chat_model
from byte_api.schemas import ChatRequest
from fastapi.testclient import TestClient
from sqlalchemy import select

CHAT_MODEL = "byte-mock-chat-1"
EMBED_MODEL = "byte-mock-embed-1"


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


class _ChatPlusEmbedHandler(BaseHTTPRequestHandler):
    """One chat model (expensive) and one embedding-only model (10x cheaper).

    Any cost-ranked selection with no modality filter picks the embedding model, so the
    response content names the model that actually served and makes a wrong route visible.
    A tool-bearing request to the chat model answers with a tool call and NO text, the
    shape that used to fail the quality gate and lose the tool call on the non-stream path.
    """

    def do_GET(self) -> None:
        if self.path != "/v1/models":
            self.send_response(404)
            self.end_headers()
            return
        _send(self, {
            "data": [
                {"id": CHAT_MODEL, "label": "Byte Mock Chat", "pricing": {"input_per_1m": 1.0, "output_per_1m": 3.0, "currency": "USD"}},
                {"id": EMBED_MODEL, "label": "Byte Mock Embed", "pricing": {"input_per_1m": 0.01, "output_per_1m": 0.03, "currency": "USD"}},
            ]
        })

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        payload = _read_body(self)
        model = str(payload.get("model") or "")
        usage = {"prompt_tokens": 16, "completion_tokens": 8}
        if payload.get("tools"):
            _send(self, {
                "id": "byte-mock-tool",
                "object": "chat.completion",
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "edit", "arguments": "{\"path\": \"a.txt\", \"newString\": \"x{}y\"}"},
                        }],
                    },
                    "finish_reason": "tool_calls",
                }],
                "usage": {"total_tokens": 24, **usage},
            })
            return
        _send(self, {
            "id": "byte-mock-chat",
            "object": "chat.completion",
            "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": f"served:{model}"}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 24, **usage},
        })

    def log_message(self, *_args: Any) -> None:
        return


class _MockProvider:
    def __enter__(self) -> str:
        self.server = HTTPServer(("127.0.0.1", 0), _ChatPlusEmbedHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}/v1"

    def __exit__(self, *_args: Any) -> None:
        self.server.shutdown()
        self.thread.join(timeout=2)


def _signup(client: TestClient) -> tuple[dict[str, str], dict[str, Any]]:
    suffix = uuid4().hex[:10]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"qa1-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"QA Round1 {suffix}"},
    )
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}, response.json()


def _enable_models(client: TestClient, headers: dict[str, str], base_url: str) -> dict[str, str]:
    created = client.post(
        "/api/v1/model-connections",
        headers=headers,
        json={"label": f"qa1 provider {uuid4().hex[:6]}", "base_url": base_url, "api_key": f"sk-qa1-{uuid4().hex}", "gateway_mode": "byte_compatible", "auto_fetch": False},
    )
    assert created.status_code == 200, created.text
    fetched = client.post(f"/api/v1/model-connections/{created.json()['id']}/fetch-models", headers=headers)
    assert fetched.status_code == 200, fetched.text
    aliases: dict[str, str] = {}
    for model in client.get("/api/v1/models", headers=headers).json()["models"]:
        if model["model_id"] in (CHAT_MODEL, EMBED_MODEL):
            enabled = client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True})
            assert enabled.status_code == 200, enabled.text
            aliases[model["model_id"]] = model["byte_alias"]
    assert set(aliases) == {CHAT_MODEL, EMBED_MODEL}
    return aliases


def _api_key(client: TestClient, headers: dict[str, str]) -> str:
    return client.post("/api/v1/keys", headers=headers, json={"name": "qa1-key"}).json()["key"]


async def _latest_request(org_id: int) -> ByteRequest:
    async with SessionLocal() as session:
        result = await session.execute(select(ByteRequest).where(ByteRequest.org_id == org_id).order_by(ByteRequest.id.desc()).limit(1))
        return result.scalar_one()


# ---------------------------------------------------------------------------
# BYTE-QA-0101: a pinned model name is a contract, never silently rerouted
# ---------------------------------------------------------------------------

def test_pinned_chat_alias_is_served_exactly_and_never_savings_rerouted() -> None:
    with _MockProvider() as base_url, TestClient(create_app()) as client:
        headers, auth = _signup(client)
        aliases = _enable_models(client, headers, base_url)
        key = _api_key(client, headers)
        chat_alias = aliases[CHAT_MODEL]

        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": chat_alias, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["model"] == chat_alias
        assert body["choices"][0]["message"]["content"] == f"served:{CHAT_MODEL}"

        latest = asyncio.run(_latest_request(auth["org"]["id"]))
        assert latest.byte_alias == chat_alias
        assert latest.router_profile != "byte-alias-savings"


# ---------------------------------------------------------------------------
# BYTE-QA-0201: every auto selection is restricted to chat-capable models
# ---------------------------------------------------------------------------

def test_auto_routing_never_selects_a_non_chat_model() -> None:
    for ref in (EMBED_MODEL, "text-embedding-3-small", "embed-english-v3.0", "nomic-embed-text-v1.5", "voyage-3-large"):
        assert is_non_chat_model(ref), ref
    for ref in (CHAT_MODEL, "byte-2-model-cc1b3e875d"):
        assert not is_non_chat_model(ref), ref

    with _MockProvider() as base_url, TestClient(create_app()) as client:
        headers, _auth = _signup(client)
        _enable_models(client, headers, base_url)
        key = _api_key(client, headers)

        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": "auto", "messages": [{"role": "user", "content": "route me"}]},
        )
        assert response.status_code == 200, response.text
        # The embedding model is 10x cheaper, so an unfiltered lowest-cost pick would serve
        # it; the chat-capability filter must keep auto traffic on the chat model.
        assert response.json()["choices"][0]["message"]["content"] == f"served:{CHAT_MODEL}"


# ---------------------------------------------------------------------------
# BYTE-QA-1202: internal summary is signed-in only and org-scoped
# ---------------------------------------------------------------------------

def test_internal_summary_requires_auth_and_scopes_to_caller_org() -> None:
    with _MockProvider() as base_url, TestClient(create_app()) as client:
        anon = client.get("/api/v1/internal/summary")
        assert anon.status_code == 401

        headers_a, _auth_a = _signup(client)
        headers_b, _auth_b = _signup(client)
        aliases = _enable_models(client, headers_a, base_url)
        key_a = _api_key(client, headers_a)
        chat = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key_a}"},
            json={"model": aliases[CHAT_MODEL], "messages": [{"role": "user", "content": "one request for org A"}]},
        )
        assert chat.status_code == 200, chat.text

        summary_a = client.get("/api/v1/internal/summary", headers=headers_a)
        summary_b = client.get("/api/v1/internal/summary", headers=headers_b)
        assert summary_a.status_code == 200 and summary_b.status_code == 200
        assert summary_a.json()["requests"] == 1
        assert summary_a.json()["aliases"] == 2
        # Org B sees ONLY its own (empty) figures, never org A traffic or revenue.
        assert summary_b.json()["requests"] == 0
        assert summary_b.json()["aliases"] == 0
        assert summary_b.json()["revenue"].get("customer_bill_micro_usd", 0) == 0


# ---------------------------------------------------------------------------
# BYTE-QA-0801: the contracted BytePlan.bcu_tier drives the per-BCU rate
# ---------------------------------------------------------------------------

def test_bcu_rate_uses_plan_bcu_tier_over_slug() -> None:
    with TestClient(create_app()) as client:
        headers, auth = _signup(client)

        # Repro A: a custom-slug plan contracted at the growth tier bills 0.008, not list 0.010.
        created = client.post(
            "/api/v1/billing/plans",
            headers=headers,
            json={"slug": "qa-managed-custom", "bcu_tier": "growth", "provider_mode": "managed", "platform_fee_micro_usd": 500000},
        )
        assert created.status_code == 200, created.text
        assert created.json()["bcu_tier"] == "growth"
        subscribed = client.post("/api/v1/billing/subscribe", headers=headers, json={"plan_slug": "qa-managed-custom"})
        assert subscribed.status_code == 200, subscribed.text
        card = client.get("/api/v1/billing/rate-card", headers=headers)
        assert card.status_code == 200, card.text
        assert card.json()["tier"] == "growth"
        assert card.json()["per_bcu_usd"] == 0.008

        # Repro B: the stored tier wins over the slug map ("growth" slug, enterprise contract).
        org_id = int(auth["org"]["id"])

        async def _resolve_overridden_slug() -> dict[str, Any]:
            async with SessionLocal() as session:
                plan = (await session.execute(select(BytePlan).where(BytePlan.slug == "growth"))).scalar_one_or_none()
                if plan is None:
                    plan = BytePlan(slug="growth", name="growth")
                    session.add(plan)
                plan.bcu_tier = "enterprise"
                plan.status = "active"
                await session.commit()
                return await svc._resolve_bcu_rate_card(session, org_id, "growth")

        rate_card = asyncio.run(_resolve_overridden_slug())
        assert rate_card["tier"] == "enterprise"
        assert float(rate_card["rate_usd"]) == 0.006

        # A cold slug with no plan row still falls back to the slug map (never undercharged).
        async def _resolve_cold() -> dict[str, Any]:
            async with SessionLocal() as session:
                return await svc._resolve_bcu_rate_card(session, org_id, f"missing-{uuid4().hex[:8]}")

        cold = asyncio.run(_resolve_cold())
        assert cold["tier"] == "list"
        assert float(cold["rate_usd"]) == 0.010


# ---------------------------------------------------------------------------
# BYTE-QA-0501: a tool-only response passes the gate and keeps its tool call
# ---------------------------------------------------------------------------

def test_non_stream_tool_call_passes_quality_gate_end_to_end() -> None:
    request = ChatRequest(model="m", messages=[{"role": "user", "content": "edit the file"}])
    tool_calls = [{"id": "call_1", "type": "function", "function": {"name": "edit", "arguments": "{}"}}]
    held = svc.byte_quality_gate_v2(
        request=request, content="", intent_class="tool", status="ok", finish_reason="tool_calls",
        required_terms_preserved=True, enabled=True, tool_calls=tool_calls,
    )
    assert held["state"] == "quality_held"
    empty = svc.byte_quality_gate_v2(
        request=request, content="", intent_class="tool", status="ok", finish_reason="stop",
        required_terms_preserved=True, enabled=True,
    )
    assert empty["state"] == "failed_guard"

    with _MockProvider() as base_url, TestClient(create_app()) as client:
        headers, auth = _signup(client)
        aliases = _enable_models(client, headers, base_url)
        key = _api_key(client, headers)
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": aliases[CHAT_MODEL],
                "messages": [{"role": "user", "content": "please edit now"}],
                "tools": [{"type": "function", "function": {"name": "edit", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "newString": {"type": "string"}}}}}],
                "tool_choice": "auto",
            },
        )
        assert response.status_code == 200, response.text
        choice = response.json()["choices"][0]
        returned = choice["message"].get("tool_calls") or []
        assert returned and returned[0]["function"]["name"] == "edit"
        assert json.loads(returned[0]["function"]["arguments"])["newString"] == "x{}y"
        assert choice["finish_reason"] == "tool_calls"

        latest = asyncio.run(_latest_request(auth["org"]["id"]))
        assert latest.quality_guard_state == "quality_held"


# ---------------------------------------------------------------------------
# BYTE-QA-0901: router profiles bind to the authenticated org
# ---------------------------------------------------------------------------

def test_router_profile_create_resolves_authenticated_org_and_list_is_scoped() -> None:
    with _MockProvider() as base_url, TestClient(create_app()) as client:
        headers_first, _first = _signup(client)
        headers, _auth = _signup(client)
        aliases = _enable_models(client, headers, base_url)
        slug = f"qa1-router-{uuid4().hex[:8]}"

        created = client.post(
            "/api/v1/router/profiles",
            headers=headers,
            json={
                "slug": slug,
                "label": "QA Round1 Router",
                "router_kind": "byte_matrix",
                "efficient_alias": aliases[EMBED_MODEL],
                "strong_alias": aliases[CHAT_MODEL],
                "threshold": 0.5,
            },
        )
        assert created.status_code == 200, created.text

        own = client.get("/api/v1/router/profiles", headers=headers)
        assert any(item["slug"] == slug for item in own.json())
        other = client.get("/api/v1/router/profiles", headers=headers_first)
        assert not any(item["slug"] == slug for item in other.json())

        decided = client.post(
            "/api/v1/router/decide",
            headers=headers_first,
            json={"profile_slug": slug, "messages": [{"role": "user", "content": "probe"}]},
        )
        assert decided.status_code == 404


# ---------------------------------------------------------------------------
# BYTE-QA-0701: the execute route accepts both IR identifiers
# ---------------------------------------------------------------------------

def test_plan_execute_accepts_plan_hash_and_ir_exposes_plan_id(monkeypatch: Any) -> None:
    monkeypatch.setenv("BYTE_WORKLOAD_PLANNER", "1")
    get_settings.cache_clear()
    try:
        with _MockProvider() as base_url, TestClient(create_app()) as client:
            headers, auth = _signup(client)
            _enable_models(client, headers, base_url)
            org_id = int(auth["org"]["id"])

            ir = client.post("/api/v1/plan", headers=headers, json={"task": "Summarize the request flow"})
            assert ir.status_code == 200, ir.text
            plan_ir = ir.json()
            assert isinstance(plan_ir.get("plan_id"), int) and plan_ir["plan_id"] > 0
            assert len(plan_ir["plan_hash"]) == 64

            by_hash = client.post(f"/api/v1/plan/{plan_ir['plan_hash']}/execute", headers=headers)
            assert by_hash.status_code == 200, by_hash.text
            assert by_hash.json()["status"] == "executed"
            assert by_hash.json()["plan_id"] == plan_ir["plan_id"]

            by_id = client.post(f"/api/v1/plan/{plan_ir['plan_id']}/execute", headers=headers)
            assert by_id.status_code == 200, by_id.text

            garbage = client.post("/api/v1/plan/not-a-plan-ref/execute", headers=headers)
            assert garbage.status_code == 404
            assert garbage.json()["detail"] == "BYTE_WORKLOAD_PLAN_NOT_FOUND"

            async def _service_by_hash() -> dict[str, Any]:
                async with SessionLocal() as session:
                    return await svc.execute_workload_plan(session, org_id, plan_ir["plan_hash"])

            assert asyncio.run(_service_by_hash())["status"] == "executed"
    finally:
        get_settings.cache_clear()


# ---------------------------------------------------------------------------
# BYTE-QA-1201: both 401 login paths burn the same hashing work
# ---------------------------------------------------------------------------

def test_login_timing_equalizer_runs_on_unknown_email(monkeypatch: Any) -> None:
    calls: list[str] = []
    real = byte_crypto.equalize_password_timing

    def _spy(password: str) -> None:
        calls.append(password)
        real(password)

    import byte_api.auth as byte_auth

    monkeypatch.setattr(byte_auth, "equalize_password_timing", _spy)
    with TestClient(create_app()) as client:
        headers, auth = _signup(client)
        known_email = auth["user"]["email"]

        unknown = client.post("/api/v1/auth/login", json={"email": f"nobody-{uuid4().hex[:8]}@byte.local", "password": "Wrong-password-123"})
        assert unknown.status_code == 401
        assert len(calls) == 1

        wrong = client.post("/api/v1/auth/login", json={"email": known_email, "password": "Wrong-password-123"})
        assert wrong.status_code == 401
        # The known-account path runs the real verification, not the equalizer.
        assert len(calls) == 1
        assert unknown.json() == wrong.json()

    # The equalizer itself verifies against a real stored-format hash, computed once.
    real("probe")
    assert str(byte_crypto._TIMING_EQUALIZER_HASH or "").startswith("pbkdf2_sha256$")


# ---------------------------------------------------------------------------
# BYTE-QA-0401: mcp add --upsert updates the server in place
# ---------------------------------------------------------------------------

def test_mcp_add_upsert_updates_in_place() -> None:
    with TestClient(create_app()) as client:
        headers, _auth = _signup(client)
        name = f"qa1-mcp-{uuid4().hex[:8]}"

        first = client.post("/api/v1/mcp/servers", headers=headers, json={"name": name, "url": "https://mcp.one.test/rpc"})
        assert first.status_code == 200, first.text
        server_id = first.json()["id"]

        collision = client.post("/api/v1/mcp/servers", headers=headers, json={"name": name, "url": "https://mcp.two.test/rpc"})
        assert collision.status_code == 400
        assert collision.json()["detail"] == "BYTE_MCP_SERVER_EXISTS"

        upserted = client.post(
            "/api/v1/mcp/servers",
            headers=headers,
            json={"name": name, "url": "https://mcp.two.test/rpc", "headers": {"x-key": "v2"}, "upsert": True},
        )
        assert upserted.status_code == 200, upserted.text
        assert upserted.json()["updated"] is True
        assert upserted.json()["id"] == server_id
        assert upserted.json()["url"] == "https://mcp.two.test/rpc"

        servers = client.get("/api/v1/mcp/servers", headers=headers).json()["servers"]
        rows = [row for row in servers if row["name"] == name]
        assert len(rows) == 1
        assert rows[0]["url"] == "https://mcp.two.test/rpc"
