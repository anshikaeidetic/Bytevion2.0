"""Routing-core honesty guards (Lane B commit 2).

* Fix 8 / E2 — preset-true auto routing: ``reliability_first`` pins the STRONG baseline as a live
  routed decision (precision lane, decision row recorded, no quote/floor dependency) instead of
  falling through the savings floor to the cheapest alias with routing_status=inactive; ``manual``
  routes like balanced (verified floor, org toggles rule). Explicitly pinned aliases stay pinned.
* E5 — provider arbitrage can never select a non-chat twin: unconditional candidate drop + a
  post-rebind recheck.
* E16 — the arbitrage context-window gate holds on the SELECTED channel's window alone (an unknown
  incumbent window no longer bypasses the gate) and estimates tokens via estimated_prompt_tokens.
* E7 — the workload planner resolves router profiles org-scoped (selector + dry-run route).
* E8 — the channel-health EWMA write keys the REAL endpoint URL, not the adapter-profile default.
* E9 — a fallback-engine profile whose alias pool emptied is disabled instead of serving a stale
  snapshot; the ladder skips candidates on the just-failed host and never silently relabels a
  fallback result that cannot be attributed.
"""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import byte_api.services as services
import pytest
from byte_api.app import create_app
from byte_api.config import get_settings
from byte_api.crypto import encrypt_text
from byte_api.db import SessionLocal, init_db
from byte_api.engine_wiring import ensure_provider_fallback_from_enabled_alias
from byte_api.models import (
    ByteEngineProfile,
    ByteModelConnection,
    ByteProviderModel,
    ByteRouterDecision,
    Organization,
)
from byte_api.schemas import ChatRequest
from byte_api.services import create_alias, create_endpoint, decide_auto_route
from fastapi.testclient import TestClient
from sqlalchemy import select

CHAT_MODEL = "byte-mock-chat-1"
STRONG_MODEL = "byte-mock-strong-1"

_PIN_PROMPT = "summarize the incident review notes into three actionable follow-ups"


# ---------------------------------------------------------------------------
# Shared seeding
# ---------------------------------------------------------------------------

async def _seed_org(session: Any) -> int:
    org = Organization(name=f"rcg-org-{uuid4().hex[:8]}")
    session.add(org)
    await session.commit()
    await session.refresh(org)
    return int(org.id)


def _patch_pair(monkeypatch: pytest.MonkeyPatch, *, quotes_raise: bool = False) -> None:
    eff = SimpleNamespace(alias="cheap")
    strong = SimpleNamespace(alias="strong")

    async def fake_pair(_session: Any, _org_id: int, **_kw: Any) -> dict[str, Any]:
        return {"ready": True, "efficiency_alias": eff, "baseline_alias": strong}

    async def fake_quote(_session: Any, _tin: int, _tout: int, alias: Any) -> dict[str, Any]:
        if quotes_raise:
            raise LookupError("BYTE_QUOTE_MUST_NOT_BE_CONSULTED")
        return {"cost_usd": 0.10 if alias.alias == "strong" else 0.01}

    monkeypatch.setattr(services, "auto_pair_status", fake_pair)
    monkeypatch.setattr(services, "billing_quote_for_alias", fake_quote)


# ---------------------------------------------------------------------------
# Fix 8 — decide_auto_route unit level
# ---------------------------------------------------------------------------

def test_reliability_first_pins_strong_baseline_without_quote_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    """The quality pin must serve the STRONG baseline as a live routed decision. Quotes raise here
    on purpose: the pin must not depend on pricing (the old path quoted first, raised the 1.0 floor,
    and the caller's fallback served the CHEAPEST alias — the preset's exact inversion)."""
    monkeypatch.setenv("BYTE_ROUTER_LEARNED_MODE", "off")
    monkeypatch.setenv("BYTE_ROUTER_BANDIT_MODE", "off")
    get_settings.cache_clear()
    _patch_pair(monkeypatch, quotes_raise=True)

    async def run() -> tuple[Any, dict[str, Any], list[ByteRouterDecision]]:
        await init_db()
        async with SessionLocal() as session:
            org_id = await _seed_org(session)
            trace: dict[str, Any] = {}
            decision = await decide_auto_route(
                session, org_id, _PIN_PROMPT, "byte_chat", preset="reliability_first",
                intent_class="analysis", risk_state="eligible", policy_trace=trace,
            )
            rows = (await session.execute(
                select(ByteRouterDecision).where(ByteRouterDecision.org_id == org_id)
            )).scalars().all()
            return decision, trace, rows

    decision, trace, rows = asyncio.run(run())
    get_settings.cache_clear()
    assert decision.selected_alias == "strong"
    assert decision.selected_lane == "precision"
    # The decision is RECORDED (a live routed decision, so routing_status stays active at the
    # caller and the cascade-escalation edge + quality fallback stay armed).
    assert int(decision.decision_id or 0) > 0
    assert len(rows) == 1
    assert rows[0].selected_alias == "strong"
    assert rows[0].selected_lane == "precision"
    assert trace.get("selected_policy") == "precision"
    assert trace.get("selected_reason") == "reliability_first_baseline_pin"


def test_manual_preset_routes_like_balanced(monkeypatch: pytest.MonkeyPatch) -> None:
    # The old poisoned floor (1.0) raised BYTE_AUTO_PAIR_SAVINGS_FLOOR for EVERY manual request,
    # so the caller served the cheapest alias with routing_status=inactive. manual now routes
    # through the verified floor like balanced; the org's per-layer toggles rule.
    monkeypatch.setenv("BYTE_ROUTER_LEARNED_MODE", "off")
    monkeypatch.setenv("BYTE_ROUTER_BANDIT_MODE", "off")
    get_settings.cache_clear()
    _patch_pair(monkeypatch)

    async def run() -> Any:
        await init_db()
        async with SessionLocal() as session:
            org_id = await _seed_org(session)
            return await decide_auto_route(
                session, org_id, _PIN_PROMPT, "byte_chat", preset="manual",
                intent_class="analysis", risk_state="eligible",
            )

    decision = asyncio.run(run())  # old code: LookupError(BYTE_AUTO_PAIR_SAVINGS_FLOOR)
    get_settings.cache_clear()
    assert decision.selected_alias in {"cheap", "strong"}
    assert decision.selected_lane in {"efficiency", "precision"}


# ---------------------------------------------------------------------------
# Fix 8 — execute path (mock provider)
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
        ]})

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        body = _read(self)
        _send(self, 200, {
            "id": "rcg", "object": "chat.completion", "model": str(body.get("model") or CHAT_MODEL),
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
    r = client.post("/api/v1/auth/signup", json={"email": f"{slug}-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"RCG {slug} {suffix}"})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}, r.json()


def _enable(client: TestClient, headers: dict[str, str], base_url: str) -> dict[str, str]:
    created = client.post("/api/v1/model-connections", headers=headers, json={"label": f"c{uuid4().hex[:6]}", "base_url": base_url, "api_key": f"sk-{uuid4().hex}", "gateway_mode": "byte_compatible", "auto_fetch": False})
    assert created.status_code == 200, created.text
    assert client.post(f"/api/v1/model-connections/{created.json()['id']}/fetch-models", headers=headers).status_code == 200
    aliases: dict[str, str] = {}
    for m in client.get("/api/v1/models", headers=headers).json()["models"]:
        if m["model_id"] in (CHAT_MODEL, STRONG_MODEL):
            assert client.patch(f"/api/v1/models/{m['id']}", headers=headers, json={"enabled": True}).status_code == 200
            aliases[m["model_id"]] = m["byte_alias"]
    return aliases


def _key(client: TestClient, headers: dict[str, str]) -> str:
    return client.post("/api/v1/keys", headers=headers, json={"name": "rcg"}).json()["key"]


def test_reliability_first_auto_serves_strong_baseline_end_to_end() -> None:
    with _Mock() as base_url, TestClient(create_app()) as client:
        headers, auth = _signup(client, "rf")
        org_id = int(auth["org"]["id"])
        _enable(client, headers, base_url)
        key = _key(client, headers)
        resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "route this with the quality pin please"}],
                "optimization_overrides": {"preset": "reliability_first"},
            },
        )
        assert resp.status_code == 200, resp.text
        # The STRONG (priciest) baseline serves — the old floor sent this to the CHEAPEST model.
        assert f"served:{STRONG_MODEL}" in resp.json()["choices"][0]["message"]["content"]

        async def _decision_rows() -> list[ByteRouterDecision]:
            async with SessionLocal() as session:
                return (await session.execute(
                    select(ByteRouterDecision).where(ByteRouterDecision.org_id == org_id)
                )).scalars().all()

        rows = asyncio.run(_decision_rows())
        assert rows, "the quality pin must record a live routed decision"
        assert all(row.selected_lane == "precision" for row in rows)


def test_explicit_alias_stays_pinned_under_reliability_first() -> None:
    # Regression guard: the preset branch lives INSIDE auto routing. An explicitly pinned model
    # must still serve exactly that model — never get re-routed to the strong baseline.
    with _Mock() as base_url, TestClient(create_app()) as client:
        headers, _auth = _signup(client, "pin")
        aliases = _enable(client, headers, base_url)
        key = _key(client, headers)
        resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": aliases[CHAT_MODEL],
                "messages": [{"role": "user", "content": "answer on exactly the pinned model"}],
                "optimization_overrides": {"preset": "reliability_first"},
            },
        )
        assert resp.status_code == 200, resp.text
        assert f"served:{CHAT_MODEL}" in resp.json()["choices"][0]["message"]["content"]


# ---------------------------------------------------------------------------
# E5 — arbitrage candidates never include non-chat models
# ---------------------------------------------------------------------------

def test_arbitrage_candidates_drop_non_chat_models() -> None:
    async def run() -> set[str]:
        await init_db()
        async with SessionLocal() as session:
            org_id = await _seed_org(session)
            ep = await create_endpoint(session, f"arb-{uuid4().hex[:6]}", "https://arb-host.invalid/v1", "secret", "byte_compatible", org_id=org_id)
            await create_alias(session, ep.id, "arb-chat", "byte-mock-chat-3", 1.0, 2.0, org_id=org_id)
            # A speech twin sharing the chat model's name stem and an embeddings model: both
            # non-chat, both must never enter the candidate set.
            await create_alias(session, ep.id, "arb-tts-twin", "byte-mock-chat-3-tts", 0.1, 0.2, org_id=org_id)
            await create_alias(session, ep.id, "arb-embed", "byte-mock-embed-3", 0.01, 0.0, org_id=org_id)
            candidates = await services._arbitrage_alias_candidates(session, org_id)
            return {str(c["alias"]) for c in candidates}

    names = asyncio.run(run())
    assert "arb-chat" in names
    assert "arb-tts-twin" not in names
    assert "arb-embed" not in names


# ---------------------------------------------------------------------------
# E16 — the context gate holds on the SELECTED channel's window alone
# ---------------------------------------------------------------------------

async def _seed_priced_alias_with_window(
    session: Any, org_id: int, *, alias_name: str, model_ref: str, price: float, context_window: int
) -> None:
    endpoint = services.ByteEndpoint(
        org_id=org_id,
        label=f"ep-{uuid4().hex[:6]}",
        endpoint_cipher=encrypt_text(f"https://{alias_name}.invalid/v1"),
        secret_cipher=encrypt_text("rcg-secret"),
        adapter_profile="byte_compatible",
        status="ready",
        secret_last4="cret",
    )
    session.add(endpoint)
    await session.flush()
    alias = services.ByteAlias(
        org_id=org_id,
        endpoint_id=endpoint.id,
        alias=alias_name,
        model_cipher=encrypt_text(model_ref),
        input_price_per_million=price,
        output_price_per_million=price,
        enabled=True,
    )
    session.add(alias)
    await session.flush()
    connection = ByteModelConnection(
        org_id=org_id,
        created_by="",
        endpoint_id=endpoint.id,
        label=f"conn-{uuid4().hex[:6]}",
        base_url_cipher=encrypt_text(f"https://{alias_name}.invalid/v1"),
        secret_cipher=encrypt_text("rcg-secret"),
        adapter_profile="byte_compatible",
        status="ready",
        secret_last4="cret",
    )
    session.add(connection)
    await session.flush()
    session.add(ByteProviderModel(
        org_id=org_id,
        connection_id=connection.id,
        alias_id=alias.id,
        model_id=model_ref,
        byte_alias=alias_name,
        display_label=alias_name,
        enabled=True,
        compare_enabled=True,
        pricing_status="verified",
        price_snapshot_id="snap",
        input_price_per_million=price,
        output_price_per_million=price,
        currency="USD",
        context_window=context_window,
    ))
    await session.commit()


def test_arbitrage_context_gate_holds_on_selected_window_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """An oversized request must never be moved onto a too-small twin just because the INCUMBENT's
    window is unknown (0). The gate keys on the selected channel's window alone."""
    monkeypatch.setenv("BYTE_PROVIDER_ARBITRAGE_VIABILITY_ENABLED", "0")
    get_settings.cache_clear()

    async def run() -> tuple[str, dict[str, Any]]:
        await init_db()
        async with SessionLocal() as session:
            org_id = await _seed_org(session)
            model_ref = "byte-mock-ctx-model"
            # Incumbent: pricey, UNKNOWN window (0). Twin: 90% cheaper, tiny window (50 tokens).
            await _seed_priced_alias_with_window(session, org_id, alias_name="ctx-incumbent", model_ref=model_ref, price=10.0, context_window=0)
            await _seed_priced_alias_with_window(session, org_id, alias_name="ctx-twin", model_ref=model_ref, price=1.0, context_window=50)
            prompt = "review the deployment checklist carefully and respond with detail " * 20  # ~330 tokens
            request = ChatRequest(model="ctx-incumbent", messages=[{"role": "user", "content": prompt}])
            _decision, _requested, alias, _payload, _compression, _kv, optimizations = await services.prepare_chat_payload(
                session, request, "byte", org_id=org_id
            )
            return str(alias.alias), dict(optimizations.get("provider_arbitrage_metrics") or {})

    served_alias, metrics = asyncio.run(run())
    get_settings.cache_clear()
    # Old code: incumbent window unknown -> gate bypassed -> rebound onto the 50-token twin.
    assert served_alias == "ctx-incumbent"
    assert metrics.get("status") == "held_context_window"


def test_arbitrage_still_moves_when_request_fits_selected_window(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BYTE_PROVIDER_ARBITRAGE_VIABILITY_ENABLED", "0")
    get_settings.cache_clear()

    async def run() -> str:
        await init_db()
        async with SessionLocal() as session:
            org_id = await _seed_org(session)
            model_ref = "byte-mock-fit-model"
            await _seed_priced_alias_with_window(session, org_id, alias_name="fit-incumbent", model_ref=model_ref, price=10.0, context_window=0)
            await _seed_priced_alias_with_window(session, org_id, alias_name="fit-twin", model_ref=model_ref, price=1.0, context_window=200_000)
            request = ChatRequest(model="fit-incumbent", messages=[{"role": "user", "content": "short prompt that fits everywhere"}])
            _decision, _requested, alias, _payload, _compression, _kv, optimizations = await services.prepare_chat_payload(
                session, request, "byte", org_id=org_id
            )
            assert bool(optimizations.get("provider_arbitrage_applied")) is True
            return str(alias.alias)

    served_alias = asyncio.run(run())
    get_settings.cache_clear()
    assert served_alias == "fit-twin"


# ---------------------------------------------------------------------------
# E7 — workload-planner profile resolution is org-scoped
# ---------------------------------------------------------------------------

def test_plan_profile_selector_is_org_scoped() -> None:
    async def run() -> tuple[Any, Any]:
        await init_db()
        async with SessionLocal() as session:
            org_a = await _seed_org(session)
            org_b = await _seed_org(session)
            ep = await create_endpoint(session, f"plan-{uuid4().hex[:6]}", "https://plan-host.invalid/v1", "secret", "byte_compatible", org_id=org_a)
            await create_alias(session, ep.id, "plan-eff", "byte-mock-chat-4", 1.0, 2.0, org_id=org_a)
            await create_alias(session, ep.id, "plan-strong", "byte-mock-strong-4", 5.0, 9.0, org_id=org_a)
            slug = f"plan-secret-{uuid4().hex[:8]}"
            await services.create_router_profile(
                session, slug=slug, label="A private", router_kind="byte_matrix",
                efficient_alias="plan-eff", strong_alias="plan-strong", threshold=0.5,
                artifact_ref="", artifact_config={}, org_id=org_a,
            )
            own = await services._resolve_plan_profile(session, org_a, model=f"byte-router/{slug}")
            foreign = await services._resolve_plan_profile(session, org_b, model=f"byte-router/{slug}")
            return own, foreign

    own, foreign = asyncio.run(run())
    assert own is not None and own.slug.startswith("plan-secret-")
    # Org B asking for org A's private profile slug resolves NOTHING (the old unscoped lookup
    # handed org B org A's aliases/threshold/learned model to steer its plan).
    assert foreign is None


# ---------------------------------------------------------------------------
# E8 — channel-health write keyed by the real endpoint URL
# ---------------------------------------------------------------------------

def test_capability_observation_records_real_channel(monkeypatch: pytest.MonkeyPatch) -> None:
    """E8 regression: the EWMA write must key the channel from the REAL endpoint URL — the same key
    the viability READ derives from the candidate's endpoint_url. A managed-platform host (the
    'aiplatform' URL family) reached through an OpenAI-shape connection is the skew case: the read
    keys it by host, while the old empty-URL write bucketed it under the adapter profile's default
    channel, cross-contaminating both EWMAs."""
    captured: list[tuple[str, str]] = []

    def fake_record(canonical: str, channel: str, _latency: float, _ok: bool, *, ttft_ms: Any = None, scope_id: Any = None) -> None:
        captured.append((canonical, channel))

    import byte_api.arbitrage_health as arb_health

    monkeypatch.setattr(arb_health, "record_channel_outcome", fake_record)
    endpoint_url = "https://region-aiplatform.host.invalid/v1"

    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            org_id = await _seed_org(session)
            ep = await create_endpoint(session, f"ch-{uuid4().hex[:6]}", endpoint_url, "secret", "byte_compatible", org_id=org_id)
            alias = await create_alias(session, ep.id, "ch-alias", "byte-mock-chat-5", 1.0, 2.0, org_id=org_id)
            await services._update_capability_observation(
                session,
                org_id=org_id,
                alias=alias,
                model_ref="byte-mock-chat-5",
                adapter_profile="byte_compatible",
                latency_ms=120,
                ttft_ms=30,
                cost_usd=0.001,
                status="ok",
                quality_guard_state="quality_held",
                reason="test",
                endpoint_url=endpoint_url,
            )
            await session.commit()

    asyncio.run(run())
    assert captured, "channel outcome must be recorded"
    from byte_provider_arbitrage.engine import detect_provider_channel

    # Write key == the read path's key for the same candidate (URL-derived), and != the old
    # empty-URL default bucket.
    read_key = detect_provider_channel(endpoint_url, "byte_compatible")
    old_write_key = detect_provider_channel("", "byte_compatible")
    assert captured[0][1] == read_key
    assert read_key != old_write_key


# ---------------------------------------------------------------------------
# E9 — stale fallback profile + same-host skip + honest attribution
# ---------------------------------------------------------------------------

def test_fallback_profile_disabled_when_alias_pool_empties() -> None:
    async def run() -> tuple[Any, Any, Any]:
        await init_db()
        async with SessionLocal() as session:
            org_id = await _seed_org(session)
            ep = await create_endpoint(session, f"fb-{uuid4().hex[:6]}", "https://fb-host.invalid/v1", "secret", "byte_compatible", org_id=org_id)
            alias = await create_alias(session, ep.id, "fb-alias", "byte-mock-chat-6", 1.0, 2.0, org_id=org_id)
            profile = await ensure_provider_fallback_from_enabled_alias(session, org_id)
            assert profile is not None and profile.enabled
            # Operator disables the only eligible alias: the persisted profile still carries its
            # snapshot ciphers, so without the fix the ladder keeps serving the disabled model.
            alias.enabled = False
            await session.commit()
            again = await ensure_provider_fallback_from_enabled_alias(session, org_id)
            stale = (await session.execute(
                select(ByteEngineProfile).where(ByteEngineProfile.org_id == org_id)
            )).scalars().first()
            ladder = await services._ready_provider_fallbacks(session, org_id, "some-other-alias")
            return again, stale, ladder

    again, stale, ladder = asyncio.run(run())
    assert again is None
    assert stale is not None
    assert stale.enabled is False
    assert stale.status == "disabled"
    assert ladder == []


def test_fallback_ladder_skips_same_host_candidates() -> None:
    async def run() -> tuple[list[str], list[str]]:
        await init_db()
        async with SessionLocal() as session:
            org_id = await _seed_org(session)
            ep = await create_endpoint(session, f"sh-{uuid4().hex[:6]}", "https://downed-host.invalid/v1", "secret", "byte_compatible", org_id=org_id)
            await create_alias(session, ep.id, "sh-alias", "byte-mock-chat-7", 1.0, 2.0, org_id=org_id)
            same_host = [
                str(config["alias"])
                for _p, config in await services._ready_provider_fallbacks(
                    session, org_id, "primary-alias", failed_endpoint_url="https://downed-host.invalid/v1"
                )
            ]
            other_host = [
                str(config["alias"])
                for _p, config in await services._ready_provider_fallbacks(
                    session, org_id, "primary-alias", failed_endpoint_url="https://healthy-host.invalid/v1"
                )
            ]
            return same_host, other_host

    same_host, other_host = asyncio.run(run())
    # The only candidate lives on the host that just failed: retrying it is no fallback at all.
    assert same_host == []
    assert other_host == ["sh-alias"]


def test_unresolvable_fallback_alias_is_stamped_not_silently_relabelled() -> None:
    async def run() -> tuple[Any, dict[str, Any]]:
        await init_db()
        async with SessionLocal() as session:
            org_id = await _seed_org(session)
            ep = await create_endpoint(session, f"attr-{uuid4().hex[:6]}", "https://attr-host.invalid/v1", "secret", "byte_compatible", org_id=org_id)
            original = await create_alias(session, ep.id, "attr-original", "byte-mock-chat-8", 1.0, 2.0, org_id=org_id)
            fallback: dict[str, Any] = {"attempts": 1, "alias": "attr-gone", "reason": "x", "status": "used"}
            resolved = await services._alias_for_optional_fallback(session, "attr-gone", org_id, original, fallback)
            return resolved.alias == original.alias, fallback

    relabelled_to_original, fallback = asyncio.run(run())
    assert relabelled_to_original  # billing still needs a real alias row...
    # ...but the relabel is LOUD: telemetry carries the truth about what actually served.
    assert fallback["alias_attribution"] == "fallback_alias_unresolved"
    assert fallback["unresolved_alias"] == "attr-gone"
