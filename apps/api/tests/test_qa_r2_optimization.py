"""Round-2 deep-QA regression tests for the optimization stack.

BYTE-R2-O1-01  an errored upstream (5xx, no output) bills the customer 0
BYTE-R2-O1-02  the provider fallback never selects an embedding-only model for chat
BYTE-R2-O2-01  tool_result_cache places a bound result after its assistant turn, never an orphan
BYTE-R2-O2-02  session-memory compaction never starts the kept window on an orphan tool turn
BYTE-R2-P0B    the outbound normalizer guarantees a provider never sees an orphan tool turn
BYTE-R2-P1-01  build_work_identity is bounded, so a multi-MB prompt cannot pin a worker
BYTE-R2-ISO    a gateway router selector resolves only the caller org's profile
BYTE-R2-ATTR   a router decision row is attributed to the caller org, not org 1
BYTE-B9/B10    a stream that produced partial output then errored bills the PARTIAL tokens under
               the cancelled SKU (a no-output errored stream still bills zero); every
               full-response reuse lane (route_exact and friends) meters under the reuse SKU
BYTE-D9        the payload compiler's synthetic tokens_avoided never enters token_delta

The pure-helper tests lock the message-pairing and work-identity fixes without a provider; the
HTTP tests drive the real execute path against an in-process mock that bills/validates like a
strict provider.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any
from uuid import uuid4

import byte_api.services as services
from byte_api.app import create_app
from byte_api.byte_utils import approx_tokens, normalize_tool_message_pairing, safe_tail_window
from byte_api.db import SessionLocal, engine, init_db
from byte_api.models import ByteRequest, ByteRouterDecision, ByteUsageLedger, Organization
from byte_api.native_adapters import ByteNativeDelta, _chat_payload
from byte_api.schemas import ChatRequest
from byte_triad.engine import build_work_identity
from fastapi.testclient import TestClient
from sqlalchemy import select

CHAT_MODEL = "byte-mock-chat-1"
STRONG_MODEL = "byte-mock-strong-1"
EMBED_MODEL = "byte-mock-embed-1"


# ---------------------------------------------------------------------------
# Pure helpers (no HTTP): the message-pairing and work-identity guarantees
# ---------------------------------------------------------------------------

def test_normalizer_drops_orphan_tool_turn() -> None:
    # The exact shape both O2 manglers produced: a tool turn with no preceding assistant tool_calls.
    out = normalize_tool_message_pairing([
        {"role": "tool", "tool_call_id": "c1", "content": "leaked"},
        {"role": "user", "content": "hi"},
    ])
    assert out == [{"role": "user", "content": "hi"}]


def test_normalizer_passes_well_paired_transcript() -> None:
    paired = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "r"},
        {"role": "assistant", "content": "done"},
    ]
    out = normalize_tool_message_pairing(paired)
    assert [m["role"] for m in out] == ["user", "assistant", "tool", "assistant"]
    assert out[2]["tool_call_id"] == "c1"


def test_normalizer_canonicalizes_replayed_stream_tool_calls() -> None:
    out = normalize_tool_message_pairing([
        {
            "role": "assistant",
            "tool_calls": [{
                "index": 0,
                "id": 7,
                "function": {"name": "run_commands", "arguments": {"commands": ["Get-Date"]}},
            }],
        },
        {"role": "tool", "tool_call_id": "7", "content": "ok"},
    ])

    call = out[0]["tool_calls"][0]
    assert call == {
        "id": "7",
        "type": "function",
        "function": {"name": "run_commands", "arguments": '{"commands":["Get-Date"]}'},
    }
    assert out[0]["content"] is None


def test_normalizer_keeps_parallel_calls_together_and_trims_unanswered() -> None:
    parallel = [
        {"role": "assistant", "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}},
            {"id": "b", "type": "function", "function": {"name": "g", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "a", "content": "ra"},
        {"role": "tool", "tool_call_id": "b", "content": "rb"},
        {"role": "user", "content": "go"},
    ]
    assert [m["role"] for m in normalize_tool_message_pairing(parallel)] == ["assistant", "tool", "tool", "user"]
    # An assistant turn whose second call is never answered keeps only the answered call.
    half = normalize_tool_message_pairing([
        {"role": "assistant", "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}},
            {"id": "b", "type": "function", "function": {"name": "g", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "a", "content": "ra"},
        {"role": "user", "content": "x"},
    ])
    assert [c["id"] for c in half[0]["tool_calls"]] == ["a"]


def test_normalizer_strips_unanswered_assistant_keeping_text_else_drops() -> None:
    # No answers at all: an assistant turn that still has text keeps the text (tool_calls stripped),
    # and a content-less assistant tool_calls turn with no answers is dropped entirely.
    kept = normalize_tool_message_pairing([
        {"role": "assistant", "content": "let me check", "tool_calls": [{"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "user", "content": "x"},
    ])
    assert kept[0] == {"role": "assistant", "content": "let me check"}
    assert "tool_calls" not in kept[0]
    dropped = normalize_tool_message_pairing([
        {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "user", "content": "x"},
    ])
    assert dropped == [{"role": "user", "content": "x"}]


def test_normalizer_and_window_edge_cases() -> None:
    assert normalize_tool_message_pairing([]) == []
    assert normalize_tool_message_pairing(None) == []
    # safe_tail_window: window >= len returns the whole list; window <= 0 returns the whole list.
    body = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    assert safe_tail_window(body, 5) == body
    assert safe_tail_window(body, 0) == body


def test_chat_payload_backstop_strips_orphan_before_provider() -> None:
    # The universal seam: every OpenAI-dialect call flows through _chat_payload. An orphan tool
    # turn reaching it (from any future or current layer) must be gone in the built body.
    body = _chat_payload({
        "model_ref": "m",
        "messages": [
            {"role": "tool", "tool_call_id": "x", "content": "orphan"},
            {"role": "user", "content": "hi"},
        ],
    })
    assert all(m.get("role") != "tool" for m in body["messages"])


def test_safe_tail_window_never_starts_on_a_tool_turn() -> None:
    body = [
        {"role": "user", "content": "u1"},
        {"role": "assistant", "tool_calls": [{"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c", "content": "r"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "a2"},
        {"role": "user", "content": "u3"},
        {"role": "assistant", "content": "a3"},
    ]
    # A naive [-4:] would start on the tool turn (index 3 is the tool); the safe window backs up
    # to include the assistant tool_calls turn that opened it.
    win = safe_tail_window(body, 4)
    assert win[0]["role"] != "tool"
    assert normalize_tool_message_pairing(win) == win  # already provider-valid


def test_build_work_identity_is_bounded_and_stable() -> None:
    # A multi-MB prompt must not pin the worker: bounded scan completes fast.
    big = "byte work " * 600_000  # ~6 MB
    started = time.perf_counter()
    identity = build_work_identity(
        messages=[{"role": "user", "content": big}],
        intent_class="planning", output_contract="", alias_name="a", model_ref="m",
    )
    elapsed = time.perf_counter() - started
    assert elapsed < 6.0, f"build_work_identity took {elapsed:.1f}s on ~6MB (bound regressed)"
    assert identity["work_class_hash"]
    # A sub-cap prompt is processed verbatim, so its hash is identical regardless of the cap path.
    small = "fix the parser in app.py and add a test"
    h1 = build_work_identity(messages=[{"role": "user", "content": small}], intent_class="code", output_contract="", alias_name="a", model_ref="m")["work_class_hash"]
    h2 = build_work_identity(messages=[{"role": "user", "content": small}], intent_class="code", output_contract="", alias_name="a", model_ref="m")["work_class_hash"]
    assert h1 == h2


# ---------------------------------------------------------------------------
# HTTP path: mock provider that bills / serves like a real upstream
# ---------------------------------------------------------------------------

def _read(handler: BaseHTTPRequestHandler) -> dict[str, Any]:
    length = int(handler.headers.get("Content-Length") or 0)
    raw = handler.rfile.read(length) if length else b""
    try:
        return json.loads(raw.decode("utf-8-sig") or "{}")
    except Exception:
        return {}


def _send(handler: BaseHTTPRequestHandler, code: int, body: dict[str, Any]) -> None:
    payload = json.dumps(body).encode()
    handler.send_response(code)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(payload)))
    handler.end_headers()
    handler.wfile.write(payload)


class _Handler(BaseHTTPRequestHandler):
    """Chat (expensive) + embedding (cheap) models; [ERR500] in the prompt forces a 500."""

    def log_message(self, *_a: Any) -> None:
        return

    def do_GET(self) -> None:
        if self.path != "/v1/models":
            self.send_response(404)
            self.end_headers()
            return
        _send(self, 200, {"data": [
            {"id": CHAT_MODEL, "label": "Chat", "pricing": {"input_per_1m": 1.0, "output_per_1m": 3.0, "currency": "USD"}},
            {"id": STRONG_MODEL, "label": "Strong", "pricing": {"input_per_1m": 2.5, "output_per_1m": 7.5, "currency": "USD"}},
            {"id": EMBED_MODEL, "label": "Embed", "pricing": {"input_per_1m": 0.01, "output_per_1m": 0.03, "currency": "USD"}},
        ]})

    def do_POST(self) -> None:
        if self.path == "/v1/embeddings":
            _send(self, 200, {"object": "list", "model": EMBED_MODEL, "data": [{"object": "embedding", "index": 0, "embedding": [0.1] * 8}], "usage": {"prompt_tokens": 1, "total_tokens": 1}})
            return
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        body = _read(self)
        text = ""
        for m in body.get("messages") or []:
            if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str):
                text = m["content"]
        if "[ERR500]" in text:
            _send(self, 500, {"error": {"message": "qa-boom", "type": "server_error"}})
            return
        _send(self, 200, {
            "id": "qa", "object": "chat.completion", "model": str(body.get("model") or CHAT_MODEL),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": f"served:{body.get('model')}"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 16, "completion_tokens": 6, "total_tokens": 22},
        })


class _Mock:
    def __enter__(self) -> str:
        self.server = HTTPServer(("127.0.0.1", 0), _Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}/v1"

    def __exit__(self, *_a: Any) -> None:
        self.server.shutdown()
        self.thread.join(timeout=2)


def _signup(client: TestClient, slug: str) -> tuple[dict[str, str], dict[str, Any]]:
    suffix = uuid4().hex[:10]
    r = client.post("/api/v1/auth/signup", json={"email": f"{slug}-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"R2 {slug} {suffix}"})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}, r.json()


def _enable(client: TestClient, headers: dict[str, str], base_url: str, model_ids: tuple[str, ...] = (CHAT_MODEL, EMBED_MODEL)) -> dict[str, str]:
    created = client.post("/api/v1/model-connections", headers=headers, json={"label": f"c{uuid4().hex[:6]}", "base_url": base_url, "api_key": f"sk-{uuid4().hex}", "gateway_mode": "byte_compatible", "auto_fetch": False})
    assert created.status_code == 200, created.text
    assert client.post(f"/api/v1/model-connections/{created.json()['id']}/fetch-models", headers=headers).status_code == 200
    aliases: dict[str, str] = {}
    for m in client.get("/api/v1/models", headers=headers).json()["models"]:
        if m["model_id"] in model_ids:
            assert client.patch(f"/api/v1/models/{m['id']}", headers=headers, json={"enabled": True}).status_code == 200
            aliases[m["model_id"]] = m["byte_alias"]
    return aliases


def _key(client: TestClient, headers: dict[str, str]) -> str:
    return client.post("/api/v1/keys", headers=headers, json={"name": "r2"}).json()["key"]


async def _latest(org_id: int) -> ByteRequest:
    async with SessionLocal() as session:
        return (await session.execute(select(ByteRequest).where(ByteRequest.org_id == org_id).order_by(ByteRequest.id.desc()).limit(1))).scalar_one()


def test_errored_request_bills_zero() -> None:
    with _Mock() as base_url, TestClient(create_app()) as client:
        headers, auth = _signup(client, "err")
        aliases = _enable(client, headers, base_url)
        key = _key(client, headers)
        resp = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json={"model": aliases[CHAT_MODEL], "messages": [{"role": "user", "content": "[ERR500] do the thing"}]})
        assert resp.status_code >= 500
        latest = asyncio.run(_latest(auth["org"]["id"]))
        assert latest.status == "error"
        # A failed request that produced no output must bill nothing, despite estimated input tokens.
        assert int(latest.customer_bill_micro_usd or 0) == 0
        assert int(latest.bcu_total_micro or 0) == 0


def test_unknown_router_profile_is_404() -> None:
    with _Mock() as base_url, TestClient(create_app()) as client:
        headers, _auth = _signup(client, "rp")
        _enable(client, headers, base_url)
        key = _key(client, headers)
        resp = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json={"model": "byte-router/does-not-exist", "messages": [{"role": "user", "content": "hi"}]})
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "BYTE_ROUTER_PROFILE_NOT_FOUND"


def test_gateway_router_selector_is_org_scoped() -> None:
    with _Mock() as base_url, TestClient(create_app()) as client:
        # Org A owns a private profile; org B must not be able to resolve it via the gateway.
        headers_a, _a = _signup(client, "ra")
        aliases_a = _enable(client, headers_a, base_url)
        slug = f"r2-secret-{uuid4().hex[:8]}"
        created = client.post("/api/v1/router/profiles", headers=headers_a, json={"slug": slug, "label": "A secret", "router_kind": "byte_matrix", "efficient_alias": aliases_a[EMBED_MODEL], "strong_alias": aliases_a[CHAT_MODEL], "threshold": 0.5})
        assert created.status_code == 200, created.text

        headers_b, _b = _signup(client, "rb")
        _enable(client, headers_b, base_url)
        key_b = _key(client, headers_b)
        # Org B asks for org A's private profile slug: it must 404, not resolve A's profile.
        resp = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key_b}"}, json={"model": f"byte-router/{slug}", "messages": [{"role": "user", "content": "probe"}]})
        assert resp.status_code == 404, resp.text


def test_router_decision_attributed_to_caller_org() -> None:
    with _Mock() as base_url, TestClient(create_app()) as client:
        headers, auth = _signup(client, "attr")
        org_id = int(auth["org"]["id"])
        # Two CHAT models so the auto pair forms (the embed model is filtered out of routing).
        _enable(client, headers, base_url, model_ids=(CHAT_MODEL, STRONG_MODEL))
        key = _key(client, headers)
        # Drive an auto-routed request, which records a ByteRouterDecision.
        assert client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json={"model": "auto", "messages": [{"role": "user", "content": "route this please"}]}).status_code == 200

        async def _decisions_for(o: int) -> int:
            async with SessionLocal() as session:
                return len((await session.execute(select(ByteRouterDecision).where(ByteRouterDecision.org_id == o))).scalars().all())

        # The decision belongs to THIS org, not the seed org (org 1) it was previously misattributed to.
        assert asyncio.run(_decisions_for(org_id)) >= 1


def test_provider_fallback_never_selects_embed_for_chat() -> None:
    async def _run() -> dict[str, Any]:
        async with SessionLocal() as session:
            from byte_api.engine_wiring import ensure_provider_fallback_from_enabled_alias
            from byte_api.models import Organization
            from byte_api.services import create_alias, create_endpoint
            # A FRESH org: ensure_org() returns the process's first org, whose alias pool other
            # test modules in the same run may have seeded with cheaper chat models — making the
            # equality assertion below order-dependent. The invariant under test (never select an
            # embedding-only alias) needs a pool this test fully owns.
            org = Organization(name=f"r2fb-org-{uuid4().hex[:8]}")
            session.add(org)
            await session.commit()
            await session.refresh(org)
            ep = await create_endpoint(session, f"r2fb-{uuid4().hex[:6]}", "http://127.0.0.1:9/v1", "secret", "byte_compatible", org_id=org.id)
            # The embedding model is the CHEAPEST enabled alias, so a price-only fallback selector
            # would pick it; the chat model is pricier.
            await create_alias(session, ep.id, f"embed-{uuid4().hex[:6]}", "text-embedding-3-large", 0.01, 0.0, org_id=org.id)
            chat_alias = f"chat-{uuid4().hex[:6]}"
            await create_alias(session, ep.id, chat_alias, "gpt-4o-mini", 1.0, 3.0, org_id=org.id)
            profile = await ensure_provider_fallback_from_enabled_alias(session, org.id)
            return {"auto_alias": getattr(profile, "auto_alias", ""), "chat_alias": chat_alias}

    out = asyncio.run(_run())
    # The fallback must land on a chat-capable model, never the cheaper embedding alias.
    assert out["auto_alias"] == out["chat_alias"], out


# ---------------------------------------------------------------------------
# B9/B10 — stream partial-output billing under the cancelled SKU
# ---------------------------------------------------------------------------

async def _latest_ledger(org_id: int) -> ByteUsageLedger | None:
    async with SessionLocal() as session:
        return (await session.execute(
            select(ByteUsageLedger).where(ByteUsageLedger.org_id == org_id).order_by(ByteUsageLedger.id.desc()).limit(1)
        )).scalars().first()


def test_stream_partial_output_then_error_bills_partial_tokens(monkeypatch: Any) -> None:
    """B9 regression: a provider stream that yielded real deltas and then DIED (no usage frame)
    used to bill ZERO — tokens_out only counted on status=="ok" and nothing ever wrote
    cancelled_output_tokens, so the request fell into the errored-no-tokens zero meter. The
    provider generated and billed those partial tokens; they now bill under the cancelled SKU."""
    parts = ["Byte partial answer chunk one ", "and chunk two before the cut"]

    async def _partial_then_die(payload: dict[str, Any], timeout_seconds: float):
        for piece in parts:
            yield ByteNativeDelta(delta=piece)
        raise RuntimeError("provider connection dropped mid-stream")

    monkeypatch.setattr(services, "native_stream", _partial_then_die)
    with _Mock() as base_url, TestClient(create_app()) as client:
        headers, auth = _signup(client, "spb")
        aliases = _enable(client, headers, base_url)
        key = _key(client, headers)
        resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": aliases[CHAT_MODEL], "messages": [{"role": "user", "content": "stream the deploy summary"}], "stream": True},
        )
        assert resp.status_code == 200  # SSE transport; the error rides in a frame
        latest = asyncio.run(_latest(auth["org"]["id"]))
        assert latest.status == "error"
        # The PARTIAL output actually generated is accounted (approx over the joined deltas).
        assert int(latest.cancelled_output_tokens or 0) == approx_tokens("".join(parts))
        assert int(latest.cancelled_output_tokens or 0) > 0
        # ...and billed: the request meters as a cancelled stream, not an errored zero.
        assert int(latest.bcu_total_micro or 0) > 0
        assert int(latest.customer_bill_micro_usd or 0) > 0
        breakdown = json.loads(latest.bcu_breakdown_json or "{}")
        assert "optimization_output" in breakdown, breakdown
        ledger = asyncio.run(_latest_ledger(auth["org"]["id"]))
        assert ledger is not None
        assert ledger.request_type == "cancelled"


def test_stream_error_with_no_output_still_bills_zero(monkeypatch: Any) -> None:
    # Regression guard for the other half of B9: an errored stream that produced NO output must
    # keep billing zero (the partial-billing path must not invent tokens for an empty stream).
    async def _die_immediately(payload: dict[str, Any], timeout_seconds: float):
        raise RuntimeError("provider refused the stream")
        yield  # pragma: no cover - generator marker

    monkeypatch.setattr(services, "native_stream", _die_immediately)
    with _Mock() as base_url, TestClient(create_app()) as client:
        headers, auth = _signup(client, "sez")
        aliases = _enable(client, headers, base_url)
        key = _key(client, headers)
        resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": aliases[CHAT_MODEL], "messages": [{"role": "user", "content": "stream the empty failure"}], "stream": True},
        )
        assert resp.status_code == 200
        latest = asyncio.run(_latest(auth["org"]["id"]))
        assert latest.status == "error"
        assert int(latest.cancelled_output_tokens or 0) == 0
        assert int(latest.bcu_total_micro or 0) == 0
        assert int(latest.customer_bill_micro_usd or 0) == 0


# ---------------------------------------------------------------------------
# B10 kind-widening + D9 — the metrics finalizer's metering surface (direct call)
# ---------------------------------------------------------------------------

async def _seed_finalizer_org(session: Any) -> tuple[int, Any]:
    """A fresh org + legacy-priced alias so _record_chat_metrics can be driven directly."""
    from byte_api.services import create_alias, create_endpoint

    org = Organization(name=f"r2fin-org-{uuid4().hex[:8]}")
    session.add(org)
    await session.commit()
    await session.refresh(org)
    ep = await create_endpoint(session, f"r2fin-{uuid4().hex[:6]}", "https://r2fin-host.invalid/v1", "secret", "byte_compatible", org_id=org.id)
    alias = await create_alias(session, ep.id, f"r2fin-{uuid4().hex[:6]}", "private-model", 1.0, 3.0, org_id=org.id)
    return int(org.id), alias


def test_route_exact_full_reuse_meters_under_the_reuse_sku() -> None:
    """B10 regression: the _full_reuse kind set covered only the DB "exact"/"semantic" lanes, so a
    route-cache serve (provider call equally skipped) metered as a plain "normal" request — paying
    a route premium instead of the reuse BCU (gateway + cache-read on the reused tokens)."""

    async def _run() -> tuple[ByteRequest, ByteUsageLedger | None]:
        await engine.dispose()
        await init_db()
        async with SessionLocal() as session:
            org_id, alias = await _seed_finalizer_org(session)
            request = ChatRequest(model="auto", messages=[{"role": "user", "content": "What is the rollback window for the deploy pipeline?"}])
            optimizations: dict[str, Any] = {
                "provider_call_skipped": True,
                "response_reuse": {
                    "status": "hit",
                    "kind": "route_exact",
                    "reason": "route-scoped response reuse",
                    "content": "The rollback window is thirty minutes.",
                    "prompt_tokens": 400,
                    "completion_tokens": 120,
                    "similarity": 1.0,
                    "reuse_count": 1,
                },
            }
            await services._record_chat_metrics(
                session,
                request=request,
                requested_model="auto",
                alias=alias,
                decision=None,
                surface="byte",
                latency_ms=12,
                tokens_out=0,
                status="ok",
                error_code="",
                compression={},
                kv_cache={},
                usage=None,
                org_id=org_id,
                optimizations=optimizations,
                output_content="The rollback window is thirty minutes.",
            )
            row = (await session.execute(
                select(ByteRequest).where(ByteRequest.org_id == org_id).order_by(ByteRequest.id.desc()).limit(1)
            )).scalars().one()
            ledger = (await session.execute(
                select(ByteUsageLedger).where(ByteUsageLedger.org_id == org_id).order_by(ByteUsageLedger.id.desc()).limit(1)
            )).scalars().first()
            return row, ledger

    row, ledger = asyncio.run(_run())
    assert ledger is not None
    # The reuse SKU: the served answer bills as a cache-READ on the reused tokens, never as a
    # routed generation. The old kind set let this row meter request_type=="normal".
    assert ledger.request_type == "reuse"
    assert ledger.route_class == "none"
    breakdown = json.loads(row.bcu_breakdown_json or "{}")
    assert "cache_read" in breakdown, breakdown
    assert "optimization_output" not in breakdown
    assert not any(k.startswith("route_") for k in breakdown)


def test_payload_compiler_synthetic_tokens_stay_out_of_token_delta() -> None:
    """D9 regression: provider_payload_compiler's tokens_avoided is a SYNTHETIC figure (the
    byte-size delta vs a generic body that is never actually sent, divided by 4). It used to be
    folded into token_delta, which could flip the dominance verdict — and the savings derived from
    it — on fictional tokens. It stays reported in its OWN field only."""

    async def _run() -> ByteRequest:
        await engine.dispose()
        await init_db()
        async with SessionLocal() as session:
            org_id, alias = await _seed_finalizer_org(session)
            request = ChatRequest(model=alias.alias, messages=[{"role": "user", "content": "Summarize the deploy checklist for the payments service."}])
            optimizations: dict[str, Any] = {
                "provider_payload_compiler_metrics": {
                    "status": "compiled",
                    "bytes_before": 4000,
                    "bytes_after": 892,
                    "bytes_avoided": 3108,
                    "tokens_avoided": 777,
                },
            }
            await services._record_chat_metrics(
                session,
                request=request,
                requested_model=alias.alias,
                alias=alias,
                decision=None,
                surface="byte",
                latency_ms=25,
                tokens_out=50,
                status="ok",
                error_code="",
                compression={},
                kv_cache={},
                usage={"prompt_tokens": 100, "completion_tokens": 50},
                org_id=org_id,
                optimizations=optimizations,
                output_content="The checklist has four verified steps.",
            )
            return (await session.execute(
                select(ByteRequest).where(ByteRequest.org_id == org_id).order_by(ByteRequest.id.desc()).limit(1)
            )).scalars().one()

    row = asyncio.run(_run())
    # Still reported as informational telemetry in its own column...
    assert int(row.payload_tokens_avoided or 0) == 777
    # ...but NEVER as a savings token: nothing else saved tokens on this request, so a token_delta
    # of 777 here could only have come from the compiler's synthetic figure.
    assert int(row.token_delta or 0) == 0
