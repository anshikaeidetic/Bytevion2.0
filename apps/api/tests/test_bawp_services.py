"""DB-backed tests for the BAWP orchestrator (byte_api.services plan surface).

Covers the mandated cases:
  * persist=False writes ZERO ByteRouterDecision rows (the BLOCKING-1 CI gate) + the persist=True
    control writes exactly one.
  * end-to-end `plan` over a SEEDED ByteTriadLedger -> a calibrated plan IR with the contract keys.
  * `--execute` reconciliation by request_id (BLOCKING-4) through the live chat pipeline.

The pure cost-model invariants (single cache discount, absolute baseline, never-worse) are unit-tested
in test_byte_planner_engine.py; here we verify the DB wiring + the IR contract end to end.
"""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any
from uuid import uuid4

import byte_api.services as svc
import pytest
from byte_api.app import create_app
from byte_api.db import SessionLocal, engine, init_db
from byte_api.models import ByteRouterDecision, ByteTriadLedger, ByteWorkloadPlan
from byte_triad.engine import build_work_identity
from fastapi.testclient import TestClient
from sqlalchemy import func, select


@pytest.fixture(scope="module", autouse=True)
def _ensure_schema() -> None:
    asyncio.run(init_db())


@pytest.fixture(autouse=True)
def _fresh_engine_pool() -> None:
    asyncio.run(engine.dispose())


async def _seed_org_with_pair(session: Any) -> tuple[int, str, str]:
    """An org with a priced efficiency + strong alias and a router profile over the pair. Returns
    (org_id, efficiency_alias, strong_alias)."""
    org = await svc.ensure_org(session)
    endpoint = await svc.create_endpoint(session, f"bawp-ep-{uuid4().hex[:6]}", "https://bawp.test/v1", "secret", "byte_compatible", org_id=org.id)
    eff = f"bawp-eff-{uuid4().hex[:6]}"
    strong = f"bawp-strong-{uuid4().hex[:6]}"
    await svc.create_alias(session, endpoint.id, eff, "eff-model", 0.1, 0.2, org_id=org.id)
    await svc.create_alias(session, endpoint.id, strong, "strong-model", 1.0, 2.0, org_id=org.id)
    await svc.create_router_profile(
        session, slug=f"bawp-router-{uuid4().hex[:6]}", label="BAWP Router", router_kind="byte_matrix",
        efficient_alias=eff, strong_alias=strong, threshold=0.5, artifact_ref="", artifact_config={},
    )
    return int(org.id), eff, strong


# ---------------------------------------------------------------------------
# BLOCKING-1 CI gate: persist=False writes ZERO ByteRouterDecision rows
# ---------------------------------------------------------------------------


def test_decide_route_persist_false_writes_zero_router_rows() -> None:
    async def _run() -> dict[str, Any]:
        async with SessionLocal() as session:
            org_id, _eff, _strong = await _seed_org_with_pair(session)
            profile = (await session.execute(
                select(svc.ByteRouterProfile).where(svc.ByteRouterProfile.org_id == org_id).order_by(svc.ByteRouterProfile.id.desc())
            )).scalars().first()
            before = (await session.execute(
                select(func.count()).select_from(ByteRouterDecision).where(ByteRouterDecision.org_id == org_id)
            )).scalar_one()
            # The planner path: persist=False.
            decision = await svc.decide_route(session, profile.slug, "optimize the build pipeline latency", surface="byte_plan_dry_run", persist=False)
            after_dry = (await session.execute(
                select(func.count()).select_from(ByteRouterDecision).where(ByteRouterDecision.org_id == org_id)
            )).scalar_one()
            # Control: a normal persisted decision writes exactly one row.
            await svc.decide_route(session, profile.slug, "optimize the build pipeline latency", surface="byte_workbench")
            after_persist = (await session.execute(
                select(func.count()).select_from(ByteRouterDecision).where(ByteRouterDecision.org_id == org_id)
            )).scalar_one()
            return {
                "before": int(before), "after_dry": int(after_dry), "after_persist": int(after_persist),
                "decision_id": int(getattr(decision, "decision_id", -1)),
                "selected_alias": str(getattr(decision, "selected_alias", "")),
            }

    out = asyncio.run(_run())
    # The dry-run added ZERO rows.
    assert out["after_dry"] == out["before"]
    # The persisted control added exactly one.
    assert out["after_persist"] == out["before"] + 1
    # persist=False returns a decision_id of 0 (no row) but a real selection.
    assert out["decision_id"] == 0
    assert out["selected_alias"]


# ---------------------------------------------------------------------------
# end-to-end plan over a seeded ByteTriadLedger
# ---------------------------------------------------------------------------


def _seed_ledger_rows(session: Any, org_id: int, alias: str, work_class_hash: str, n: int) -> None:
    for _ in range(n):
        session.add(ByteTriadLedger(
            org_id=org_id, request_id=0, alias=alias, surface="byte",
            triad_state="candidate", triad_mode="section_delta", triad_win=True,
            work_class_hash=work_class_hash,
            projected_cost_delta_usd=-0.003, projected_latency_delta_ms=-80, projected_tokens_saved=60,
            actual_cost_delta_usd=-0.004, actual_latency_delta_ms=-90, actual_tokens_saved=70,
        ))


def test_plan_end_to_end_over_seeded_ledger_is_calibrated() -> None:
    async def _run() -> dict[str, Any]:
        async with SessionLocal() as session:
            org_id, eff, _strong = await _seed_org_with_pair(session)
            task = "Add request id propagation to the gateway"
            # Compute the work_class_hash the orchestrator's cold estimate will produce for a single
            # route node (intent_class "planning", same alias the cheapest pick resolves to). The
            # cheapest enabled alias is the efficiency alias (priced lowest).
            identity = build_work_identity(
                messages=[{"role": "user", "content": task}],
                intent_class="planning", output_contract="", alias_name=eff, model_ref=eff,
            )
            wch = str(identity.get("work_class_hash") or "")
            _seed_ledger_rows(session, org_id, eff, wch, 8)
            await session.commit()
            ir = await svc.build_workload_plan(session, org_id, task=task)
            # The plan row was persisted.
            plan = (await session.execute(
                select(ByteWorkloadPlan).where(ByteWorkloadPlan.org_id == org_id, ByteWorkloadPlan.plan_hash == ir["plan_hash"])
            )).scalar_one_or_none()
            return {"ir": ir, "persisted": plan is not None, "wch": wch}

    out = asyncio.run(_run())
    ir = out["ir"]
    # IR contract: exact key set at the top level. plan_id is the numeric identifier the
    # execute route accepts (alongside the plan_hash), exposed so --execute works end to end.
    expected_keys = {
        "plan_id", "plan_hash", "status", "cost_model_source", "min_evidence_n", "projected_cost_usd",
        "projected_latency_ms", "projected_tokens_saved", "baseline_cost_usd", "baseline_latency_ms",
        "dominance_status", "plan_signature", "nodes",
    }
    assert set(ir.keys()) == expected_keys
    assert isinstance(ir["plan_id"], int) and ir["plan_id"] > 0
    assert out["persisted"] is True
    # Single-step task -> at least one node, each with the node-IR contract keys.
    assert len(ir["nodes"]) >= 1
    node_keys = {
        "node_id", "depends_on", "kind", "work_class_hash", "selected_alias", "selected_lane",
        "layer_plan", "projected_cost_delta_usd", "projected_latency_delta_ms",
        "cache_hit_probability", "evidence_n", "cost_model_source",
    }
    assert set(ir["nodes"][0].keys()) == node_keys
    # The node matching the seeded work_class_hash is calibrated (>= floor of 5).
    matched = [n for n in ir["nodes"] if n["work_class_hash"] == out["wch"]]
    assert matched, "expected a node keyed by the seeded work_class_hash"
    assert matched[0]["cost_model_source"] == "calibrated"
    assert matched[0]["evidence_n"] >= 5
    # The signature is a byte_attest envelope.
    sig = ir["plan_signature"]
    assert isinstance(sig, dict) and sig.get("signature") and sig.get("payload_sha256")
    assert sig.get("schema_version") == svc.BYTE_WORKLOAD_PLAN_SCHEMA


def test_plan_signature_verifies_with_byte_attest() -> None:
    from byte_api.byte_attest import verify_for_org

    async def _run() -> tuple[int, dict[str, Any]]:
        async with SessionLocal() as session:
            org_id, _eff, _strong = await _seed_org_with_pair(session)
            ir = await svc.build_workload_plan(session, org_id, task="Cache the embedding lookups")
            return org_id, ir

    org_id, ir = asyncio.run(_run())
    ok, reason = verify_for_org(org_id, ir["plan_signature"])
    assert ok is True, reason
    # Tamper with the signed payload -> verification fails.
    tampered = dict(ir["plan_signature"])
    tampered_payload = dict(tampered["payload"])
    tampered_payload["projected_cost_usd"] = float(tampered_payload.get("projected_cost_usd", 0.0)) - 999.0
    tampered["payload"] = tampered_payload
    bad, _ = verify_for_org(org_id, tampered)
    assert bad is False


def test_plan_hash_is_reproducible_across_two_builds() -> None:
    async def _run() -> tuple[str, str]:
        async with SessionLocal() as session:
            org_id, _eff, _strong = await _seed_org_with_pair(session)
            task = "Refactor the auth module across all files and run the tests"
            ir1 = await svc.build_workload_plan(session, org_id, task=task)
            ir2 = await svc.build_workload_plan(session, org_id, task=task)
            return ir1["plan_hash"], ir2["plan_hash"]

    h1, h2 = asyncio.run(_run())
    assert h1 == h2


# ---------------------------------------------------------------------------
# --execute reconciliation by request_id (BLOCKING-4) over the live pipeline
# ---------------------------------------------------------------------------


def _read_body(handler: BaseHTTPRequestHandler) -> dict[str, Any]:
    length = int(handler.headers.get("Content-Length", "0") or 0)
    if length <= 0:
        return {}
    return json.loads(handler.rfile.read(length).decode("utf-8"))


def _send(handler: BaseHTTPRequestHandler, payload: dict[str, Any], status: int = 200) -> None:
    body = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path != "/v1/models":
            self.send_response(404)
            self.end_headers()
            return
        _send(self, {"data": [{"id": "bawp-model", "label": "BAWP Model", "context_window": 8192, "pricing": {"input_per_1m": 0.25, "output_per_1m": 0.75, "currency": "USD"}}]})

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        payload = _read_body(self)
        usage = {"prompt_tokens": 8, "completion_tokens": 5}
        _send(self, {
            "id": "bawp-c",
            "object": "chat.completion",
            "model": str(payload.get("model") or "bawp-model"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "The deterministic result is stable across runs and is complete."}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 13, **usage},
        })

    def log_message(self, *_args: Any) -> None:
        return


class _Server:
    def __enter__(self) -> str:
        self.server = HTTPServer(("127.0.0.1", 0), _Handler)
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
        json={"email": f"bawp-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"BAWP {suffix}"},
    )
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}, response.json()


def _enable_model(client: TestClient, headers: dict[str, str], base_url: str) -> str:
    created = client.post(
        "/api/v1/model-connections",
        headers=headers,
        json={"label": "bawp provider", "base_url": base_url, "api_key": f"sk-bawp-{uuid4().hex}", "gateway_mode": "byte_compatible", "auto_fetch": False},
    )
    assert created.status_code == 200, created.text
    fetched = client.post(f"/api/v1/model-connections/{created.json()['id']}/fetch-models", headers=headers)
    assert fetched.status_code == 200, fetched.text
    models = client.get("/api/v1/models", headers=headers).json()["models"]
    model = next(item for item in models if item["pricing_status"] == "verified")
    enabled = client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True, "compare_enabled": True})
    assert enabled.status_code == 200, enabled.text
    return str(model["byte_alias"])


def test_plan_execute_reconciles_by_request_id() -> None:
    with _Server() as base_url, TestClient(create_app()) as client:
        headers, payload = _signup(client)
        org_id = int(payload["org"]["id"])
        _enable_model(client, headers, base_url)

        async def _drive() -> dict[str, Any]:
            async with SessionLocal() as session:
                ir = await svc.build_workload_plan(session, org_id, task="Summarize the request flow")
                plan = (await session.execute(
                    select(ByteWorkloadPlan).where(ByteWorkloadPlan.org_id == org_id, ByteWorkloadPlan.plan_hash == ir["plan_hash"])
                )).scalar_one()
                executed = await svc.execute_workload_plan(session, org_id, int(plan.id))
                # The execution wrote real ByteTriadLedger rows with non-zero request_ids.
                ledger_count = (await session.execute(
                    select(func.count()).select_from(ByteTriadLedger).where(ByteTriadLedger.org_id == org_id, ByteTriadLedger.request_id > 0)
                )).scalar_one()
                return {"executed": executed, "ledger_count": int(ledger_count)}

        out = asyncio.run(_drive())
        executed = out["executed"]
        assert executed["status"] == "executed"
        assert len(executed["nodes"]) >= 1
        for node in executed["nodes"]:
            # BLOCKING-4: every node reconciled by request_id, with actual delta fields present.
            assert node["reconciled_by"] == "request_id"
            assert "actual_cost_delta_usd" in node
            assert "actual_latency_delta_ms" in node
        # At least one real request was executed and recorded in the ledger.
        assert out["ledger_count"] >= 1


def test_plan_endpoints_404_when_flag_disabled() -> None:
    # Default-OFF: the flag is unset in the test env, so the plan endpoints 404 (feature-off).
    with _Server() as base_url, TestClient(create_app()) as client:
        headers, _payload = _signup(client)
        _enable_model(client, headers, base_url)
        resp = client.post("/api/v1/plan", headers=headers, json={"task": "do a thing"})
        assert resp.status_code == 404
        assert resp.json()["detail"] == "BYTE_WORKLOAD_PLANNER_DISABLED"
