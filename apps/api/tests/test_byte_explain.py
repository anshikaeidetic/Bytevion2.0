from __future__ import annotations

from typing import Any
from uuid import uuid4

import byte_api.services as services
from byte_api.app import create_app
from byte_api.native_adapters import ByteNativeResult
from byte_api.request_metrics import build_layer_attribution, reconcile_layer_residual
from fastapi.testclient import TestClient


def test_reconcile_layer_residual_math_balances() -> None:
    # attributed + unattributed == measured, exactly, for any split.
    deltas = [0.4, 0.1, 0.25, 0.05]
    residual = reconcile_layer_residual(deltas, 0.9)
    assert residual["attributed_total_usd"] == 0.8
    assert residual["measured_total_usd"] == 0.9
    assert abs(residual["unattributed_usd"] - 0.1) < 1e-9
    assert abs((residual["attributed_total_usd"] + residual["unattributed_usd"]) - residual["measured_total_usd"]) < 1e-9


def test_reconcile_layer_residual_never_forces_full_attribution() -> None:
    # When layers under-explain the meter, the honest gap is positive.
    under = reconcile_layer_residual([0.1, 0.1], 0.5)
    assert under["attributed_total_usd"] == 0.2
    assert under["unattributed_usd"] == 0.3
    # When layers over-claim, the residual goes negative (we never clamp to 0).
    over = reconcile_layer_residual([0.4, 0.4], 0.5)
    assert over["attributed_total_usd"] == 0.8
    assert over["unattributed_usd"] == -0.3
    # Tolerates junk entries by treating them as zero.
    mixed = reconcile_layer_residual([0.2, None, "bad", True], 0.2)
    assert mixed["attributed_total_usd"] == 0.2
    assert mixed["unattributed_usd"] == 0.0


def test_build_layer_attribution_shapes_rows_and_filters_inert() -> None:
    context: dict[str, Any] = {
        "provider_call_skipped": True,
        "billing_summary": {"cache_savings_usd": 0.012},
        "triad_mode": "section_reuse",
        "reused_output_tokens": 55,
        "retrieval_tokens_saved": 12,
        "rag_budget_status": "optimized",
        "queue_wait_ms": 8,
        "slo_metrics": {"status": "active", "stream_subscribers": 2},
        "optimizations": {"gateway_slo_scheduler": True},
    }
    rows = build_layer_attribution(context)
    by_label = {row["label"]: row for row in rows}
    # Every row carries the full CLI contract shape plus the back-compat aliases.
    for row in rows:
        assert set(row) >= {"label", "status", "cost_delta_usd", "latency_delta_ms", "tokens_delta", "layer", "savings_usd"}
        assert row["layer"] == row["label"]
        assert row["savings_usd"] == row["cost_delta_usd"]
    # A USD-cost layer lands on cost_delta_usd.
    assert by_label["verified_reuse"]["cost_delta_usd"] == 0.012
    # A token-saving layer lands on tokens_delta, not cost.
    assert by_label["rag_budget_controller"]["tokens_delta"] == 12
    assert by_label["rag_budget_controller"]["cost_delta_usd"] == 0.0
    # The SLO layer's queue wait lands on latency_delta_ms.
    assert by_label["gateway_slo_scheduler"]["latency_delta_ms"] == 8
    # Inert (disabled/skipped) layers are dropped from the default forensic view.
    assert "provider_arbitrage" not in by_label
    # include_inert returns the full set including the dropped ones.
    full = {row["label"] for row in build_layer_attribution(context, include_inert=True)}
    assert "provider_arbitrage" in full


def test_layer_attribution_types_units_and_informational_figures() -> None:
    # B11/B13: the layer map mixed units and synthetic figures into one numeric axis.
    # Typed rows fix that: arbitrage's percent rides the pct axis (never USD), spend/
    # size/rollup figures are flagged informational (never "acted"), and an idle
    # interceptor "completed" maps to no_early_close and stays inert.
    context: dict[str, Any] = {
        "optimizations": {
            "provider_arbitrage_metrics": {"status": "arbitraged"},
            "provider_arbitrage_savings_pct": 12.5,
            "stream_interceptor_metrics": {"status": "completed"},
            "prefix_immutability_metrics": {"status": "stable", "stable_tokens": 800},
        },
        "reasoning_governor": {"budget_tokens": 1500},
        "provider_payload_compiler": {"status": "compiled", "tokens_avoided": 2045},
    }
    rows = build_layer_attribution(context)
    by_label = {row["label"]: row for row in rows}
    arbitrage = by_label["provider_arbitrage"]
    assert arbitrage["unit"] == "pct"
    assert arbitrage["pct_delta"] == 12.5
    # The unit bug routed the percent into the USD axis; it must stay off it now.
    assert arbitrage["cost_delta_usd"] == 0.0
    assert arbitrage["informational"] is True
    # An idle interceptor ENDED a stream; it did not act on the answer.
    assert "stream_interceptor" not in by_label
    full = {row["label"]: row for row in build_layer_attribution(context, include_inert=True)}
    assert full["stream_interceptor"]["status"] == "no_early_close"
    # A real termination carries its reason on the card (P2-1).
    terminated = build_layer_attribution(
        {"optimizations": {"stream_interceptor_metrics": {"status": "terminated", "termination_reason": "json_structure_complete"}}},
        include_inert=True,
    )
    interceptor_row = next(row for row in terminated if row["label"] == "stream_interceptor")
    assert interceptor_row["status"] == "terminated:json_structure_complete"
    # Reasoning is SPEND surfaced once (intelligence row), informational, typed.
    assert full["reasoning_intelligence"]["unit"] == "tokens_spend"
    assert full["reasoning_intelligence"]["informational"] is True
    assert full["reasoning_intelligence"]["tokens_delta"] == 1500
    assert full["reasoning_budget_gate"]["tokens_delta"] == 0
    # The payload compiler's bytes/4 figure and the governor rollup never read as acted.
    assert full["provider_payload_compiler"]["informational"] is True
    assert "provider_payload_compiler" not in by_label
    assert full["single_model_governor"]["informational"] is True
    # The stable-prefix figure is a SIZE, not savings.
    prefix = by_label["prefix_immutability"]
    assert prefix["unit"] == "size"
    assert prefix["informational"] is True


def _signup(client: TestClient) -> dict[str, str]:
    suffix = uuid4().hex[:8]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"explain-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Byte Explain {suffix}"},
    )
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def _create_alias(client: TestClient, headers: dict[str, str], alias_name: str) -> None:
    endpoint = client.post(
        "/api/v1/endpoints",
        headers=headers,
        json={"label": f"endpoint-{alias_name}", "endpoint_url": "https://provider.byte.test/v1", "secret_key": "secret", "adapter_profile": "byte_compatible"},
    )
    assert endpoint.status_code == 200
    alias = client.post(
        "/api/v1/aliases",
        headers=headers,
        json={"endpoint_id": endpoint.json()["id"], "alias": alias_name, "model_ref": "private-model", "input_price_per_million": 0.2, "output_price_per_million": 0.6},
    )
    assert alias.status_code == 200


def test_request_detail_exposes_explain_fields(monkeypatch: Any) -> None:
    async def fake_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        messages = payload.get("messages") or []
        prompt_tokens = max(8, sum(len(str(item.get("content") or "").split()) for item in messages))
        return ByteNativeResult(
            content="Byte explain forensic summary preserves the answer while attributing the per-layer cost.",
            usage={"prompt_tokens": prompt_tokens, "completion_tokens": 9, "prompt_tokens_details": {"cached_tokens": 2}},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", fake_complete)
    with TestClient(create_app()) as client:
        headers = _signup(client)
        alias_name = f"byte-explain-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        key = client.post("/api/v1/keys", headers=headers, json={"name": "explain"}).json()["key"]
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": alias_name,
                "messages": [{"role": "user", "content": "Summarize the Byte explain forensic and attribute the per-layer cost."}],
                "optimization_overrides": {"preset": "max_savings"},
            },
        )
        assert response.status_code == 200
        # The OpenAI response id is now opaque (BV-073), so resolve the Byte request id the way
        # the CLI explain flow does -- from the request listing -- rather than decoding the id.
        listing = client.get("/api/v1/requests", headers=headers).json()
        rows = listing if isinstance(listing, list) else listing.get("requests", [])
        assert rows, "expected at least one recorded request"
        request_id = rows[0]["id"]
        detail = client.get(f"/api/v1/requests/{request_id}", headers=headers).json()

        # All the contract field NAMES the CLI explain reads are present.
        for field in (
            "decision_trace_json",
            "stage_timings_json",
            "layers",
            "residual",
            "finish_reason",
            "byte_truncated",
            "tools_before",
            "tools_after",
            "selected_alias",
            "route_confidence",
        ):
            assert field in detail, f"missing {field}"

        assert isinstance(detail["decision_trace_json"], dict)
        assert isinstance(detail["stage_timings_json"], dict)
        assert isinstance(detail["layers"], list)
        for row in detail["layers"]:
            assert {"label", "status", "cost_delta_usd", "latency_delta_ms", "tokens_delta"} <= set(row)
            # Back-compat aliases kept for the existing web detail panel.
            assert row["layer"] == row["label"]
            assert row["savings_usd"] == row["cost_delta_usd"]

        residual = detail["residual"]
        assert {"attributed_total_usd", "measured_total_usd", "unattributed_usd"} == set(residual)
        # attributed + unattributed == measured, exactly.
        assert abs((residual["attributed_total_usd"] + residual["unattributed_usd"]) - residual["measured_total_usd"]) < 1e-9

        assert detail["byte_truncated"] is False
        assert isinstance(detail["tools_before"], int)
        assert isinstance(detail["tools_after"], int)
        assert isinstance(detail["route_confidence"], float)
