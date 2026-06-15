"""Toggle integrity — every optimization switch gates real behavior (commit B-5).

Execute-path regression tests for the toggle/gate fixes: each test fails on the pre-fix code
because the toggle was decorative (the layer ran regardless), the env was dead (read by nothing),
or the metric lied (dead branch / phantom losses). House pattern: TestClient through the real
execute path with services.native_complete stubbed; services.get_settings.cache_clear() after
every env change.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import byte_api.services as services
import byte_rag
import pytest
from byte_api.app import create_app
from byte_api.db import SessionLocal
from byte_api.models import (
    ByteAdaptiveTempModel,
    ByteCacheThreshold,
    ByteRequest,
    ByteRouterModel,
    ByteTriadValueModel,
    Organization,
)
from byte_api.native_adapters import ByteNativeResult
from fastapi.testclient import TestClient
from sqlalchemy import select

ROOT = Path(__file__).resolve().parents[3]


def _signup(client: TestClient, tag: str) -> dict[str, str]:
    suffix = uuid4().hex[:8]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"{tag}-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Byte {tag} {suffix}"},
    )
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def _create_alias(client: TestClient, headers: dict[str, str], alias_name: str, *, model_ref: str = "private-model", adapter: str = "byte_compatible") -> None:
    endpoint = client.post(
        "/api/v1/endpoints",
        headers=headers,
        json={"label": f"endpoint-{alias_name}", "endpoint_url": f"https://provider-{alias_name}.byte.test/v1", "secret_key": "secret", "adapter_profile": adapter},
    )
    assert endpoint.status_code == 200
    alias = client.post(
        "/api/v1/aliases",
        headers=headers,
        json={"endpoint_id": endpoint.json()["id"], "alias": alias_name, "model_ref": model_ref, "input_price_per_million": 3.0, "output_price_per_million": 15.0},
    )
    assert alias.status_code == 200


def _api_key(client: TestClient, headers: dict[str, str]) -> str:
    return client.post("/api/v1/keys", headers=headers, json={"name": "toggle-gates"}).json()["key"]


def _latest_detail(client: TestClient, headers: dict[str, str]) -> dict[str, Any]:
    listing = client.get("/api/v1/requests", headers=headers).json()
    rows = listing if isinstance(listing, list) else listing.get("requests", [])
    assert rows, "no recorded requests"
    return client.get(f"/api/v1/requests/{rows[0]['id']}", headers=headers).json()


def _capture_provider(captured: list[dict[str, Any]], content: str = "Byte answered the workspace question with ledger evidence.") -> Any:
    async def complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        captured.append(dict(payload))
        return ByteNativeResult(content=content, usage={"prompt_tokens": 30, "completion_tokens": 18}, finish_reason="stop")

    return complete


_DB_READY = False


def _ensure_db() -> None:
    """Create the schema once for tests that talk to the DB without booting the app."""
    global _DB_READY
    if not _DB_READY:
        from byte_api.db import init_db

        asyncio.run(init_db())
        _DB_READY = True


# Pads a prompt past the simple cache-first fast path's 96-token ceiling (the fast path strips
# the work-graph/verifier/governor layers for trivial prompts, which is correct behavior but not
# what these layer-gating tests exercise). The filler is intent-neutral.
_PROMPT_PAD = (
    " The reconciliation context covers the ledger group entries recorded across every region and "
    "billing period in the workspace, including the signed totals, the channel splits, the per-request "
    "rows, the carry-over balances, the settlement windows, the adjustment notes, and the audit trail "
    "references kept for each ledger group under review this cycle."
)


def _long_prompt(text: str) -> str:
    return text + _PROMPT_PAD


# ---------------------------------------------------------------------------
# E15 + Fix 5 CFN + D8 — the prod task definition carries the new operator envs
# and the retired deep-context env is gone everywhere.
# ---------------------------------------------------------------------------

def test_cloudformation_pins_new_operator_envs() -> None:
    cfn = (ROOT / "deploy" / "aws" / "cloudformation.yml").read_text(encoding="utf-8")
    # E15: the self-consistency MASTER env joins the (already-active) learned mode.
    assert "BYTE_SELF_CONSISTENCY_ENABLED" in cfn
    # Fix 5: R4 is armed in prod (the ONNX model shipped but the mode stayed hybrid).
    assert "BYTE_RAG_RERANKER_MODE" in cfn
    assert "cross_encoder" in cfn
    # D8: the deep-context layer is retired; its env is deleted, not pinned.
    assert "BYTE_DEEP_CONTEXT_ENABLED" not in cfn
    config_src = (ROOT / "apps" / "api" / "byte_api" / "config.py").read_text(encoding="utf-8")
    assert "BYTE_DEEP_CONTEXT_ENABLED" not in config_src


# ---------------------------------------------------------------------------
# B15 — the two terminal verifier-receipt states differ.
# ---------------------------------------------------------------------------

def test_verifier_receipt_status_distinguishes_structural_hold() -> None:
    structural = [
        {"type": "json_schema", "passed": True, "score": 1.0},
        {"type": "required_terms", "passed": True, "score": 1.0},
    ]
    generic = [{"type": "required_terms", "passed": True, "score": 1.0}]
    assert services._verifier_receipt_status(structural) == "held"
    # Old code returned "held" for BOTH branches, claiming structural-contract confidence
    # (dominance credits +0.12 for "held") that a generic-only pass never earned.
    assert services._verifier_receipt_status(generic) == "passed_basic"
    assert services._verifier_receipt_status([]) == "not_measured"
    assert services._verifier_receipt_status([{"type": "code_shape", "passed": False}]) == "needs_review"


# ---------------------------------------------------------------------------
# B7 + D8 — the env kill-switches are real operator ceilings on the snapshot.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("env_name", "flag_key"),
    [
        ("BYTE_WORK_GRAPH_ENABLED", "work_graph"),
        ("BYTE_ANSWER_CHANGE_DETECTOR_ENABLED", "answer_change_detector"),
        ("BYTE_DETERMINISTIC_VERIFIER_ENABLED", "deterministic_verifier"),
        ("BYTE_TYPED_CONTEXT_ENABLED", "typed_context"),
    ],
)
def test_env_kill_switches_force_flags_off(monkeypatch: Any, env_name: str, flag_key: str) -> None:
    _ensure_db()

    async def flags_for(env_value: str | None) -> dict[str, Any]:
        if env_value is None:
            monkeypatch.delenv(env_name, raising=False)
        else:
            monkeypatch.setenv(env_name, env_value)
        services.get_settings.cache_clear()
        async with SessionLocal() as session:
            org = await services.ensure_org(session)
            row = await services.ensure_optimization_settings(session, org.id)
            return services.optimization_flags(row)

    try:
        assert asyncio.run(flags_for(None))[flag_key] is True, "default env leaves the org column ruling"
        # Old code: the env was parsed but read by NOTHING — flag stayed True with env=0.
        assert asyncio.run(flags_for("0"))[flag_key] is False
        assert asyncio.run(flags_for("1"))[flag_key] is True
    finally:
        monkeypatch.delenv(env_name, raising=False)
        services.get_settings.cache_clear()


# ---------------------------------------------------------------------------
# B4 — the reasoning_governor toggle gates the payload mutation itself.
# ---------------------------------------------------------------------------

def test_reasoning_governor_toggle_gates_payload_mutation(monkeypatch: Any) -> None:
    captured: list[dict[str, Any]] = []
    monkeypatch.setattr(services, "native_complete", _capture_provider(captured))
    with TestClient(create_app()) as client:
        headers = _signup(client, "rgov")
        alias_name = f"byte-rgov-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name, model_ref="gpt-5-mini")
        key = _api_key(client, headers)
        # The reuse lanes would serve phase 2 from phase 1's stored answer (semantic match) and
        # leave the captured provider payload stale — turn them off so every phase hits the stub.
        assert client.patch("/api/v1/optimizations", headers=headers, json={"verified_reuse": False}).status_code == 200

        def body(phase: str) -> dict[str, Any]:
            return {"model": alias_name, "messages": [{"role": "user", "content": _long_prompt(f"Explain how the gateway reconciles ledger entries across regions for {phase}.")}]}

        on = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=body("the first pass"))
        assert on.status_code == 200
        assert "reasoning_effort" in captured[-1], "toggle on: the governor emits the effort tier (today's behavior)"

        patched = client.patch("/api/v1/optimizations", headers=headers, json={"reasoning_governor": False})
        assert patched.status_code == 200
        off = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=body("the second pass"))
        assert off.status_code == 200
        # Old code ran govern_reasoning_payload unconditionally (the toggle gated only a metrics
        # no-op block), so the payload still carried a governor-written reasoning_effort.
        assert "reasoning_effort" not in captured[-1]
        assert "thinking_budget" not in captured[-1]


# ---------------------------------------------------------------------------
# E10 — the adaptive-temperature BAND is gated; only the safety clamp is not.
# ---------------------------------------------------------------------------

def test_adaptive_temperature_band_gated_safety_clamp_unconditional(monkeypatch: Any) -> None:
    captured: list[dict[str, Any]] = []
    monkeypatch.setattr(services, "native_complete", _capture_provider(captured))
    # P2-4 (D18): the band mutates ONLY in env mode "active" — the default "shadow"
    # is log-only now (it used to mutate under shadow).
    monkeypatch.setenv("BYTE_ADAPTIVE_TEMPERATURE_MODE", "active")
    services.get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            headers = _signup(client, "atemp")
            alias_name = f"byte-atemp-{uuid4().hex[:8]}"
            _create_alias(client, headers, alias_name)
            key = _api_key(client, headers)
            # Reuse lanes off: a semantic match would serve later phases from phase 1's answer and
            # the captured provider payload would be stale.
            assert client.patch("/api/v1/optimizations", headers=headers, json={"verified_reuse": False}).status_code == 200

            def creative(phase: str, temperature: float) -> dict[str, Any]:
                return {"model": alias_name, "messages": [{"role": "user", "content": f"Compose a story for the ledger keeper of the old workspace, chapter {phase}."}], "temperature": temperature}

            on = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=creative("one", 0.2))
            assert on.status_code == 200
            assert captured[-1]["temperature"] == pytest.approx(0.7), "active mode: the creative floor raises 0.2 (the band)"

            assert client.patch("/api/v1/optimizations", headers=headers, json={"adaptive_temperature": False}).status_code == 200
            off = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=creative("two", 0.2))
            assert off.status_code == 200
            # Old code ran the band unconditionally: a deliberate 0.2 on a creative prompt was
            # floor-raised to 0.7 even with the toggle off.
            assert captured[-1]["temperature"] == pytest.approx(0.2)

            # The provider-max SAFETY clamp survives the gate (it removes a guaranteed 4xx).
            clamped = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=creative("three", 3.0))
            assert clamped.status_code == 200
            assert captured[-1]["temperature"] == pytest.approx(2.0)

            # SHADOW (org back on) is log-only: the deliberate 0.2 survives untouched.
            assert client.patch("/api/v1/optimizations", headers=headers, json={"adaptive_temperature": True}).status_code == 200
            monkeypatch.setenv("BYTE_ADAPTIVE_TEMPERATURE_MODE", "shadow")
            services.get_settings.cache_clear()
            shadow = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=creative("four", 0.2))
            assert shadow.status_code == 200
            assert captured[-1]["temperature"] == pytest.approx(0.2)
    finally:
        monkeypatch.delenv("BYTE_ADAPTIVE_TEMPERATURE_MODE", raising=False)
        services.get_settings.cache_clear()


# ---------------------------------------------------------------------------
# B5 — PATCHing the contract columns gates the enforcing proof layers.
# ---------------------------------------------------------------------------

def test_tool_contract_patch_gates_catalog_compression(monkeypatch: Any) -> None:
    captured: list[dict[str, Any]] = []
    monkeypatch.setattr(services, "native_complete", _capture_provider(captured))
    monkeypatch.setenv("BYTE_AGENTIC_TOOL_CARVEOUT", "0")
    # Toolspace (now default 'active') defers the catalog instead of narrowing it; turn it off so the
    # legacy tool_contract compression layer this toggle gates is the path under test.
    monkeypatch.setenv("BYTE_TOOLSPACE_MODE", "off")
    services.get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            headers = _signup(client, "tcontract")
            alias_name = f"byte-tcontract-{uuid4().hex[:8]}"
            _create_alias(client, headers, alias_name)
            key = _api_key(client, headers)
            tools = [
                {"type": "function", "function": {"name": f"lookup_{index}", "description": "refund billing policy search" if index < 3 else "unrelated helper"}}
                for index in range(12)
            ]
            payload = {
                "model": alias_name,
                "messages": [{"role": "user", "content": "Use the refund billing policy lookup for the workspace."}],
                "tools": tools,
                "tool_choice": "auto",
            }

            first = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=payload)
            assert first.status_code == 200
            assert len(captured[-1].get("tools") or []) < 12, "gate on: the catalog is compressed"

            assert client.patch("/api/v1/optimizations", headers=headers, json={"tool_contract": False}).status_code == 200
            second = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=payload)
            assert second.status_code == 200
            # Old code: tool_contract_enabled was decorative (enforcement read only the proof
            # field tool_contract_gate_enabled), so the catalog was STILL compressed here.
            assert len(captured[-1].get("tools") or []) == 12
            detail = _latest_detail(client, headers)
            assert detail["tool_contract_status"] == "disabled"
    finally:
        monkeypatch.delenv("BYTE_AGENTIC_TOOL_CARVEOUT", raising=False)
        services.get_settings.cache_clear()


def test_output_contract_patch_mirrors_output_bound_column() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client, "ocontract")
        down = client.patch("/api/v1/optimizations", headers=headers, json={"output_contract": False})
        assert down.status_code == 200
        # Old code left output_bound_enabled True — the enforcing read — so the org's
        # output_contract toggle never reached the layer.
        assert down.json()["settings"]["output_bound"] is False
        up = client.patch("/api/v1/optimizations", headers=headers, json={"output_contract": True})
        assert up.status_code == 200
        assert up.json()["settings"]["output_bound"] is True


# ---------------------------------------------------------------------------
# B11 — deterministic_verifier verifies on its own toggle (no work-graph required).
# ---------------------------------------------------------------------------

def test_deterministic_verifier_runs_standalone(monkeypatch: Any) -> None:
    captured: list[dict[str, Any]] = []
    monkeypatch.setattr(services, "native_complete", _capture_provider(captured, content="The reconciliation total is 12.5 units across the ledger groups."))
    with TestClient(create_app()) as client:
        headers = _signup(client, "verifier")
        alias_name = f"byte-verifier-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        key = _api_key(client, headers)
        # section_reuse + work_graph OFF, deterministic_verifier stays ON.
        patched = client.patch("/api/v1/optimizations", headers=headers, json={"work_graph": False})
        assert patched.status_code == 200
        body = patched.json()["settings"]
        assert body["work_graph"] is False and body["section_reuse"] is False
        assert body["deterministic_verifier"] is True

        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": alias_name, "messages": [{"role": "user", "content": _long_prompt("Summarize the reconciliation total for the ledger groups.")}]},
        )
        assert response.status_code == 200
        detail = _latest_detail(client, headers)
        # Old code required work_graph at every verification call site, so a verifier-only org
        # was stuck at an empty/not_checked verification_status forever.
        assert detail["verification_status"] == "verified"


# ---------------------------------------------------------------------------
# B3 — the rag budget controller DELIVERS evidence on every path.
# ---------------------------------------------------------------------------

def test_rag_within_budget_injects_chunks_verbatim(monkeypatch: Any) -> None:
    captured: list[dict[str, Any]] = []
    monkeypatch.setattr(services, "native_complete", _capture_provider(captured))
    with TestClient(create_app()) as client:
        headers = _signup(client, "ragwb")
        alias_name = f"byte-ragwb-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        key = _api_key(client, headers)
        marker = f"BYTE-EVIDENCE-{uuid4().hex[:8]}"
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": alias_name,
                "messages": [{"role": "user", "content": "Answer using the workspace retrieval evidence."}],
                "metadata": {"retrieval_chunks": [{"id": "c1", "source": "ledger", "text": f"The {marker} policy applies to every refund."}]},
            },
        )
        assert response.status_code == 200
        sent = "\n".join(str(m.get("content") or "") for m in (captured[-1].get("messages") or []))
        # Old code returned the messages untouched on the within-budget path, so the chunk
        # NEVER reached the provider exactly when it fit the budget.
        assert marker in sent
        detail = _latest_detail(client, headers)
        assert detail["rag_budget_status"] == "injected"
        assert detail["retrieval_tokens_saved"] == 0, "plain delivery books no savings"


def test_rag_disabled_still_delivers_raw_chunks(monkeypatch: Any) -> None:
    captured: list[dict[str, Any]] = []
    monkeypatch.setattr(services, "native_complete", _capture_provider(captured))
    with TestClient(create_app()) as client:
        headers = _signup(client, "ragoff")
        alias_name = f"byte-ragoff-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        key = _api_key(client, headers)
        assert client.patch("/api/v1/optimizations", headers=headers, json={"rag_budget_controller": False}).status_code == 200
        marker = f"BYTE-EVIDENCE-{uuid4().hex[:8]}"
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": alias_name,
                "messages": [{"role": "user", "content": "Answer using the workspace retrieval evidence."}],
                "metadata": {"retrieval_chunks": [{"id": "c1", "source": "ledger", "text": f"The {marker} policy applies to every refund."}]},
            },
        )
        assert response.status_code == 200
        sent = "\n".join(str(m.get("content") or "") for m in (captured[-1].get("messages") or []))
        # Old code dropped the evidence entirely when the controller was off.
        assert marker in sent
        detail = _latest_detail(client, headers)
        assert detail["rag_budget_status"] == "disabled"
        assert detail["retrieval_tokens_saved"] == 0


# ---------------------------------------------------------------------------
# B1 — adaptive calibration: not_measured is neutral; org-enabled columns are
# exempt from auto-disable unless quality_guard measured a real loss.
# ---------------------------------------------------------------------------

def test_adaptive_calibration_unmeasured_outcomes_keep_org_layers() -> None:
    _ensure_db()

    async def run() -> dict[str, Any]:
        async with SessionLocal() as session:
            org = await services.ensure_org(session)
            alias_name = f"cal-{uuid4().hex[:6]}"
            # A quality_guard-off org: every outcome scores not_measured (old code: a LOSS each
            # time -> the action's policy row hit "disabled" at request 2).
            for _ in range(3):
                await services._update_adaptive_policy(
                    session, org_id=org.id, alias_name=alias_name, intent_class="analysis",
                    activated_actions=["context_distill"], triad_win=False, triad_state="candidate",
                    cost_delta_usd=0.0, latency_delta_ms=0, quality_guard_state="not_measured",
                )
            optimizations: dict[str, Any] = {"context_distill": True, "quality_guard": False, "adaptive_calibration": True}
            await services._apply_adaptive_policy(
                session, org_id=org.id, alias_name=alias_name, intent_class="analysis",
                optimizations=optimizations, explicit_overrides=set(),
            )
            return optimizations

    optimizations = asyncio.run(run())
    assert optimizations["context_distill"] is True, "3 unmeasured requests must not strip an org-enabled layer"
    assert (optimizations["adaptive_policy"] or {}).get("disabled_actions") == []


def test_adaptive_calibration_genuine_failed_guard_still_disables() -> None:
    _ensure_db()

    async def run() -> dict[str, Any]:
        async with SessionLocal() as session:
            org = await services.ensure_org(session)
            alias_name = f"cal-loss-{uuid4().hex[:6]}"
            for _ in range(2):
                await services._update_adaptive_policy(
                    session, org_id=org.id, alias_name=alias_name, intent_class="analysis",
                    activated_actions=["context_distill"], triad_win=False, triad_state="candidate",
                    cost_delta_usd=0.0, latency_delta_ms=0, quality_guard_state="failed_guard",
                )
            optimizations: dict[str, Any] = {"context_distill": True, "quality_guard": True, "adaptive_calibration": True}
            await services._apply_adaptive_policy(
                session, org_id=org.id, alias_name=alias_name, intent_class="analysis",
                optimizations=optimizations, explicit_overrides=set(),
            )
            return optimizations

    optimizations = asyncio.run(run())
    assert optimizations["context_distill"] is False, "real measured regressions still disable the action"
    assert "context_distill" in (optimizations["adaptive_policy"] or {}).get("disabled_actions", [])


# ---------------------------------------------------------------------------
# Fix 5 (services half) — eff_mode: env ceiling, org CE opt-out demotes, the
# learned model promotes ONLY the lexical family and FUSES with the CE.
# ---------------------------------------------------------------------------

def _trained_reranker_payload() -> str:
    from byte_rag.learned import serialize, train_relevance_model
    examples = []
    for _ in range(6):
        examples.append({"features": {"bm25_score": 5.0, "bm25_rank_norm": 1.0}, "label": 1, "weight": 1.0})
        examples.append({"features": {"bm25_score": 0.0, "bm25_rank_norm": 0.0}, "label": 0, "weight": 1.0})
    return serialize(train_relevance_model(examples, org_id=1, version=1))


def test_reranker_eff_mode_fuses_cross_encoder_with_learned(monkeypatch: Any) -> None:
    import byte_rag.cross_encoder as ce

    captured_payloads: list[dict[str, Any]] = []
    monkeypatch.setattr(services, "native_complete", _capture_provider(captured_payloads))
    serialized = _trained_reranker_payload()

    async def fake_load(session: Any, org_id: int, kind: str = "byte_rag_rerank") -> str:
        return serialized

    monkeypatch.setattr(services, "_load_reranker_model", fake_load)
    monkeypatch.setattr(ce, "available", lambda: True)
    monkeypatch.setattr(ce, "score_pairs", lambda query, texts: [0.9 if "refund" in text else 0.1 for text in texts])

    rerank_calls: list[dict[str, Any]] = []
    real_rerank = byte_rag.rerank_chunks

    def spy(query: str, chunks: list[dict[str, Any]], **kwargs: Any) -> Any:
        ranked, metrics = real_rerank(query, chunks, **kwargs)
        # Keep the metrics dict by REFERENCE: services stamps eff_mode onto this same object
        # right after rerank_chunks returns, and the test asserts that stamp.
        rerank_calls.append({"mode": kwargs.get("mode"), "metrics": metrics})
        return ranked, metrics

    monkeypatch.setattr(byte_rag, "rerank_chunks", spy)
    monkeypatch.setenv("BYTE_RAG_RERANKER_MODE", "cross_encoder")
    services.get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            headers = _signup(client, "rrk")
            alias_name = f"byte-rrk-{uuid4().hex[:8]}"
            _create_alias(client, headers, alias_name)
            key = _api_key(client, headers)
            # Reuse lanes off so the second phase reranks again instead of serving the cache.
            assert client.patch("/api/v1/optimizations", headers=headers, json={"verified_reuse": False}).status_code == 200
            chunks = [
                {"id": f"c{index}", "source": "billing", "text": ("refund escalation billing policy evidence " * 20) if index < 3 else ("unrelated marketing copy " * 20)}
                for index in range(10)
            ]

            def payload_for(phase: str) -> dict[str, Any]:
                # Unique prompt per phase so the second request is never a cache hit.
                return {
                    "model": alias_name,
                    "messages": [{"role": "user", "content": f"Use the refund billing policy evidence to answer the {phase} escalation question."}],
                    "metadata": {"retrieval_chunks": chunks, "rag_max_chunks": 3, "rag_token_budget": 600},
                }

            first = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=payload_for("first"))
            assert first.status_code == 200
            assert rerank_calls, "the reranker must run"
            # Old code rewrote cross_encoder -> "learned" the moment a model promoted, REPLACING
            # the CE instead of fusing both; the backend then never reported the combined fusion.
            assert rerank_calls[-1]["mode"] == "cross_encoder"
            assert rerank_calls[-1]["metrics"]["backend"] == "rrf_cross_encoder_learned"
            assert rerank_calls[-1]["metrics"]["eff_mode"] == "cross_encoder"

            # Org CE opt-out demotes to the lexical family; the learned model then promotes it.
            assert client.patch("/api/v1/optimizations", headers=headers, json={"rag_cross_encoder": False}).status_code == 200
            second = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=payload_for("second"))
            assert second.status_code == 200
            assert rerank_calls[-1]["mode"] == "learned"
            assert rerank_calls[-1]["metrics"]["backend"] == "rrf_learned"
            assert rerank_calls[-1]["metrics"]["eff_mode"] == "learned"
    finally:
        monkeypatch.delenv("BYTE_RAG_RERANKER_MODE", raising=False)
        services.get_settings.cache_clear()


# ---------------------------------------------------------------------------
# E13 — the scheduled retrain covers router / triad / adaptive-temperature.
# ---------------------------------------------------------------------------

def test_retrain_learned_models_covers_router_triad_temperature(monkeypatch: Any) -> None:
    _ensure_db()
    monkeypatch.setenv("BYTE_ROUTER_LEARNED_MIN_TRAIN", "10")
    services.get_settings.cache_clear()

    async def run() -> tuple[int, dict[str, Any], int, int, int]:
        async with SessionLocal() as session:
            # Hermetic org: the seed org (#1) accumulates ByteCacheThreshold rows from earlier
            # suite tests, and re-seeding the same (org, intent, risk) keys collides on the
            # unique constraint. A fresh org keeps this test's telemetry premise self-contained.
            org = Organization(name=f"Retrain {uuid4().hex[:8]}", slug=f"retrain-{uuid4().hex[:8]}")
            session.add(org)
            await session.flush()
            feature_json = json.dumps({"score_matrix": 0.6, "prompt_tokens": 120.0})
            evidence = {
                "prompt_tokens": 900, "expected_output_tokens": 400, "approx_output_tokens": 1200,
                "existing_verified_claims": 0, "cache_hit_probability": 0.5, "verifier_coverage": 1.0,
                "context_pressure_score": 0.2, "learned_overhead_ms": 4, "avg_price_per_million": 4.0,
            }
            for index in range(30):
                session.add(ByteRequest(
                    org_id=org.id, surface="byte", alias="retrain-alias", status="ok",
                    is_comparison=True, compare_side="byte", router_feature_json=feature_json,
                    dominance_status="regressed" if index % 2 else "dominant",
                    quality_gate_state="failed_guard" if index % 2 else "quality_held",
                    quality_guard_score=0.8,
                    triad_mode="output_bound", triad_state="won",
                    triad_evidence_json=json.dumps(evidence),
                    actual_tokens_saved=200 + index, generated_output_tokens=600, tokens_out=600,
                ))
            for intent in ("structured_output", "short_answer", "explanation"):
                session.add(ByteCacheThreshold(org_id=org.id, intent_class=intent, risk_state="eligible", threshold=0.88, token_delta_cap=0.35, sample_count=12))
            await session.commit()
            summary = await services.retrain_learned_models(session)
            router_rows = len((await session.execute(select(ByteRouterModel).where(ByteRouterModel.org_id == org.id))).scalars().all())
            triad_rows = len((await session.execute(select(ByteTriadValueModel).where(ByteTriadValueModel.org_id == org.id))).scalars().all())
            temp_rows = len((await session.execute(select(ByteAdaptiveTempModel).where(ByteAdaptiveTempModel.org_id == org.id))).scalars().all())
            return org.id, summary, router_rows, triad_rows, temp_rows

    try:
        org_id, summary, router_rows, triad_rows, temp_rows = asyncio.run(run())
    finally:
        monkeypatch.delenv("BYTE_ROUTER_LEARNED_MIN_TRAIN", raising=False)
        services.get_settings.cache_clear()
    entry = next((item for item in summary["orgs"] if int(item.get("org_id") or 0) == org_id), None)
    assert entry is not None, "the org with telemetry must be retrained"
    # Old code retrained compressor/reranker only: no router/triad/temperature keys, no rows.
    assert entry.get("router") in {"active", "shadow"}
    assert entry.get("triad") in {"active", "shadow"}
    assert entry.get("adaptive_temperature") in {"active", "shadow"}
    assert router_rows >= 1
    assert triad_rows >= 1
    assert temp_rows >= 1


# ---------------------------------------------------------------------------
# Fix 7 — the stream interceptor is an org toggle gating all four effect sites.
# ---------------------------------------------------------------------------

def test_stream_interceptor_patch_roundtrip_and_org_card(monkeypatch: Any) -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client, "sicard")
        overview = client.get("/api/v1/optimizations", headers=headers).json()
        assert overview["settings"]["stream_interceptor"] is True
        card = next((item for item in overview["layers"] if item.get("key") == "stream_interceptor"), None)
        assert card is not None
        # Old code badged the card managed_by=platform (PATCH rejected the key entirely).
        assert card.get("managed_by") != "platform"
        down = client.patch("/api/v1/optimizations", headers=headers, json={"stream_interceptor": False})
        assert down.status_code == 200
        assert down.json()["settings"]["stream_interceptor"] is False
        up = client.patch("/api/v1/optimizations", headers=headers, json={"stream_interceptor": True})
        assert up.status_code == 200
        assert up.json()["settings"]["stream_interceptor"] is True


def test_interceptor_stop_sequences_respect_org_toggle() -> None:
    # P2-1/D3: structural stop injection is retired outright — a bare "}" stop
    # halted the provider at the FIRST closing brace of any nested object, so a
    # nested response_format answer came back truncated. Armed or off, the
    # provider payload is never given interceptor stops; JSON now ends client-side
    # via the verified-parse close only.
    armed_payload: dict[str, Any] = {"messages": []}
    armed_opt = {"has_response_format": True, "intent_class": "structured_output", "stream_interceptor": True}
    services._apply_interceptor_stop_sequences(armed_payload, armed_opt)
    assert "stop" not in armed_payload

    off_payload: dict[str, Any] = {"messages": []}
    off_opt = {"has_response_format": True, "intent_class": "structured_output", "stream_interceptor": False}
    services._apply_interceptor_stop_sequences(off_payload, off_opt)
    assert "stop" not in off_payload


def _json_tail_stream() -> Any:
    # P2-1: the filler cut now needs a known budget + an end-of-budget match, so the
    # toggle test exercises the one instant cut that remains: a VERIFIED-PARSE JSON
    # close. The trailing junk after the closed root is what an armed interceptor cuts.
    from byte_api.native_adapters import ByteNativeDelta

    async def _gen(payload: dict[str, Any], timeout_seconds: float) -> Any:
        yield ByteNativeDelta(delta=json.dumps({
            "report": "The Byte gateway reconciles the savings ledger entries and the channel splits",
            "regions": ["us", "eu", "in"],
            "rows_checked": 4096,
            "consistent": True,
            "notes": "signed totals match the per-request rows exactly across every billing period",
        }))
        yield ByteNativeDelta(delta=" BYTE-TAIL-MARKER trailing junk an armed interceptor must cut. ")
        yield ByteNativeDelta(usage={"prompt_tokens": 12, "completion_tokens": 60}, finish_reason="stop", done=True)

    return _gen


def test_stream_interceptor_org_toggle_disarms_stream(monkeypatch: Any) -> None:
    monkeypatch.setattr(services, "native_stream", _json_tail_stream())
    with TestClient(create_app()) as client:
        headers = _signup(client, "sistream")
        alias_name = f"byte-sistream-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        key = _api_key(client, headers)
        # Reuse lanes off so the disarmed phase streams from the provider, not from phase 1's
        # stored (terminated) answer.
        assert client.patch("/api/v1/optimizations", headers=headers, json={"verified_reuse": False}).status_code == 200

        def body(phase: str) -> dict[str, Any]:
            return {
                "model": alias_name,
                "messages": [{"role": "user", "content": f"Summarize the {phase} ledger as JSON."}],
                "stream": True,
                "response_format": {"type": "json_object"},
            }

        armed = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=body("primary"))
        assert armed.status_code == 200
        assert "BYTE-TAIL-MARKER" not in armed.text, "armed: the post-JSON junk tail is cut"
        detail = _latest_detail(client, headers)
        # Fix 7 latent gap: the card's seen predicate reads the persisted early_close_status
        # (the old predicate read a column that does not exist on ByteRequest).
        assert detail["early_close_status"] == "terminated"

        assert client.patch("/api/v1/optimizations", headers=headers, json={"stream_interceptor": False}).status_code == 200
        disarmed = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=body("secondary"))
        assert disarmed.status_code == 200
        # Old code had no org toggle: the stream was still terminated here.
        assert "BYTE-TAIL-MARKER" in disarmed.text
        detail = _latest_detail(client, headers)
        assert detail["early_close_status"] == "completed"


def test_output_contract_injection_respects_org_toggle(monkeypatch: Any) -> None:
    """P2-2 (D4): the org's output_contract_compiler column gates the INJECTION, not
    just the cap. Old code injected the [Output format] contract regardless of the
    org's setting (env-gated only)."""
    from byte_api.native_adapters import ByteNativeResult

    captured: list[dict[str, Any]] = []

    async def fake_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        captured.append(payload)
        return ByteNativeResult(content="def fixed():\n    return 42", usage={"prompt_tokens": 9, "completion_tokens": 6}, finish_reason="stop")

    monkeypatch.setattr(services, "native_complete", fake_complete)
    with TestClient(create_app()) as client:
        headers = _signup(client, "cgate")
        alias_name = f"byte-cgate-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        key = _api_key(client, headers)
        assert client.patch("/api/v1/optimizations", headers=headers, json={"verified_reuse": False}).status_code == 200

        def body(phase: str) -> dict[str, Any]:
            return {"model": alias_name, "messages": [{"role": "user", "content": f"Fix the bug in this {phase} function: def f(): return None"}]}

        on = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=body("primary"))
        assert on.status_code == 200, on.text
        blob_on = "\n".join(str(m.get("content") or "") for m in (captured[-1].get("messages") or []))
        assert "[Output format]" in blob_on

        assert client.patch("/api/v1/optimizations", headers=headers, json={"output_contract_compiler": False}).status_code == 200
        captured.clear()
        off = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=body("secondary"))
        assert off.status_code == 200, off.text
        assert captured, "disabled phase made no provider call"
        blob_off = "\n".join(str(m.get("content") or "") for m in (captured[-1].get("messages") or []))
        assert "[Output format]" not in blob_off
