"""Fix 3 (E1) — work-class threading from build_work_identity to the decision row and baseline.

The Wave-1 baseline used to be dead in production: ``record_router_decision`` read
``decision.evidence.work_class_hash`` but the real ByteDecision never had an ``evidence`` field, so
every ByteRouterDecision row stored "" and ``_incumbent_route_counts`` never accrued — the baseline
mixture stayed degenerate-priciest forever and routing savings were systematically overstated.

The fix threads the hash explicitly: build_work_identity additionally returns an alias-invariant
``route_class_hash``; prepare stamps it on ``optimizations``; the metrics finalizer backfills the
recorded decision row by ``decision_id`` (only-fills-empty) and keys the baseline mixture on it.

These tests prove the chain end-to-end with the REAL ByteDecision production shape (no fabricated
``evidence``): (a) a completed model:"auto" request leaves a decision row with a NON-EMPTY
work_class_hash; (b) identical prompts share ONE alias-invariant class regardless of served lane
(plus the byte_triad unit: different alias/model inputs hash equal, different intents differ);
(c) ``_incumbent_route_counts`` returns non-empty for that org+hash once requests completed.
"""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any
from uuid import uuid4

import byte_api.services as services
from byte_api.app import create_app
from byte_api.db import SessionLocal
from byte_api.models import ByteRouterDecision
from byte_triad.engine import build_work_identity
from fastapi.testclient import TestClient
from sqlalchemy import select

CHAT_MODEL = "byte-mock-chat-1"
STRONG_MODEL = "byte-mock-strong-1"

_PROMPT = "summarize the incident review notes into three actionable follow-ups"


# ---------------------------------------------------------------------------
# byte_triad unit: the route class is alias-invariant, intent-sensitive
# ---------------------------------------------------------------------------

def test_route_class_hash_is_alias_invariant_work_class_hash_is_not() -> None:
    messages = [{"role": "user", "content": _PROMPT}]
    first = build_work_identity(messages=messages, intent_class="analysis", output_contract="", alias_name="alias-a", model_ref="model-ref-a")
    second = build_work_identity(messages=messages, intent_class="analysis", output_contract="", alias_name="alias-b", model_ref="model-ref-b")
    # The ROUTE class survives rerouting: different alias/model inputs hash to the same class.
    assert first["route_class_hash"]
    assert first["route_class_hash"] == second["route_class_hash"]
    # The triad's alias-scoped work_class_hash is intentionally untouched by the fix (its
    # ByteTriadLedger/ByteWorkClaim consumers key per-alias), so the two hashes must differ.
    assert first["work_class_hash"] != second["work_class_hash"]
    assert first["route_class_hash"] != first["work_class_hash"]


def test_route_class_hash_differs_across_intents() -> None:
    messages = [{"role": "user", "content": _PROMPT}]
    analysis = build_work_identity(messages=messages, intent_class="analysis", output_contract="", alias_name="alias-a", model_ref="model-ref-a")
    code = build_work_identity(messages=messages, intent_class="code", output_contract="", alias_name="alias-a", model_ref="model-ref-a")
    assert analysis["route_class_hash"] != code["route_class_hash"]


# ---------------------------------------------------------------------------
# HTTP path: mock provider (the qa-r2 harness shape)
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
            "id": "wct", "object": "chat.completion", "model": str(body.get("model") or CHAT_MODEL),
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
    r = client.post("/api/v1/auth/signup", json={"email": f"{slug}-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"WCT {slug} {suffix}"})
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
    return client.post("/api/v1/keys", headers=headers, json={"name": "wct"}).json()["key"]


def test_auto_decision_rows_backfilled_and_incumbent_counts_accrue() -> None:
    with _Mock() as base_url, TestClient(create_app()) as client:
        headers, auth = _signup(client, "fill")
        org_id = int(auth["org"]["id"])
        _enable(client, headers, base_url)
        key = _key(client, headers)
        # Reuse OFF so the repeated identical prompt takes the FULL execute path each time: a
        # fast-path exact hit returns before build_work_identity computes the hash, which would
        # leave that request's decision row legitimately unbackfilled.
        assert client.patch("/api/v1/optimizations", headers=headers, json={"verified_reuse": False}).status_code == 200

        def _post(overrides: dict[str, Any] | None) -> None:
            body: dict[str, Any] = {"model": "auto", "messages": [{"role": "user", "content": _PROMPT}]}
            if overrides:
                body["optimization_overrides"] = overrides
            resp = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=body)
            assert resp.status_code == 200, resp.text

        # Two quality-pinned requests (deterministic PRECISION lane -> the incumbent counter's
        # lane filter counts them) plus one default-preset request (whatever lane it serves).
        _post({"preset": "reliability_first"})
        _post({"preset": "reliability_first"})
        _post(None)

        async def _evidence() -> tuple[list[ByteRouterDecision], dict[str, int]]:
            async with SessionLocal() as session:
                rows = list((await session.execute(
                    select(ByteRouterDecision).where(ByteRouterDecision.org_id == org_id).order_by(ByteRouterDecision.id.asc())
                )).scalars().all())
                hashes = [str(row.work_class_hash or "") for row in rows]
                counts = await services._incumbent_route_counts(session, org_id, hashes[0]) if hashes and hashes[0] else {}
                return rows, counts

        rows, counts = asyncio.run(_evidence())
        assert len(rows) >= 3, "each auto request must record a decision row"
        # (a) The metrics-time backfill filled the row the decision-time caller recorded with "".
        assert all(str(row.work_class_hash or "") for row in rows), [row.work_class_hash for row in rows]
        # (b) Identical prompts share ONE alias-invariant route class regardless of served lane
        # (the default-preset request may have served the efficiency lane; its class is the same).
        assert len({str(row.work_class_hash) for row in rows}) == 1
        # (c) The baseline's empirical mixture key finally accrues: the org's own incumbent
        # (non-efficiency) lane history for this class is non-empty.
        assert counts, "incumbent route counts never accrued for the request's work class"
        assert sum(counts.values()) >= 2
