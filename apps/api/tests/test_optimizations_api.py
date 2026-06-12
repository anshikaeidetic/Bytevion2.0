from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import byte_api.services as services
from byte_api.app import create_app
from byte_api.native_adapters import ByteNativeDelta, ByteNativeResult
from byte_api.product import _benchmark_out
from byte_api.schemas import ChatRequest
from byte_api.single_model_governor import compile_prompt_module
from fastapi.testclient import TestClient

CANONICAL_CARDS = {
    "verified_reuse",
    "context_distill",
    "rag_budget_controller",
    "tool_contract_gate",
    "output_bound",
    "repair_not_retry",
    "savings_ledger",
    "gateway_slo_scheduler",
    "batch_offline",
    "runtime_evidence",
    "provider_payload_compiler",
    "session_memory",
    "verifier_receipts_v2",
    "streaming_coalescing",
    "tool_result_cache",
    "adaptive_calibration",
    "capability_route_planner",
    "output_contract_compiler",
    "reasoning_budget_gate",
    "claim_level_cascade",
    "prediction_prepared_tokens",
    "provider_arbitrage",
    "reasoning_intelligence",
    "stream_interceptor",
    "prefix_immutability",
    "token_economics",
    "voice_silence_gate",
    "video_transcript_router",
    "media_cache",
    "av_provider_arbitrage",
}


def test_prompt_module_applies_byte_local_splitter_and_adaptive_shots() -> None:
    examples = "\n\n".join(
        [
            f"Example {index}: invoice price calculation\nInput: item price {index}\nOutput: total keeps price"
            if index in {2, 7}
            else f"Example {index}: unrelated calendar wording\nInput: schedule note {index}\nOutput: short note"
            for index in range(12)
        ]
    )
    noisy_code = "\n".join(
        [
            "import decimal",
            "def calculate_total(items):",
            "    total = decimal.Decimal('0')",
            *[f"    # unrelated generated context line {index}" for index in range(240)],
            "    for item in items:",
            "        total += decimal.Decimal(str(item['price']))",
            "    return total",
            "FAILED tests/test_invoice.py::test_total KeyError: price",
        ]
    )
    text = f"{examples}\n\nTask: Fix invoice price handling without changing calculate_total.\n\n{noisy_code}"
    # P2-3 (D12): the FINAL user message is never rewritten by the prompt module, so
    # the noisy context rides an earlier turn and the live question comes last.
    result = compile_prompt_module(
        [
            {"role": "user", "content": text},
            {"role": "assistant", "content": "Context recorded."},
            {"role": "user", "content": "Fix invoice price handling without changing calculate_total."},
        ],
        adapter_profile="byte_compatible",
        model_ref="gpt-5-mini",
        metadata={
            "preset": "max_savings",
            "context_kind": "code",
            "intent_class": "code_edit",
            "query_text": "Fix invoice price handling without changing calculate_total.",
        },
    )
    metrics = result.metrics
    compiled = result.messages[0]["content"]
    assert metrics["tokens_saved"] > 0
    assert metrics["local_splitter_status"] == "optimized"
    assert metrics["adaptive_shots_status"] == "optimized"
    assert metrics["adaptive_shots_after"] < metrics["adaptive_shots_before"]
    assert "calculate_total" in compiled
    assert "invoice price" in compiled
    assert "unrelated generated context line 120" not in compiled


def _signup(client: TestClient) -> tuple[dict[str, str], dict[str, Any]]:
    suffix = uuid4().hex[:8]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"optim-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Byte Optim {suffix}"},
    )
    assert response.status_code == 200
    body = response.json()
    return {"Authorization": f"Bearer {body['access_token']}"}, body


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


def _latest_request_ids(client: TestClient, headers: dict[str, str]) -> list[int]:
    """Recorded request ids, NEWEST first. The OpenAI response id is opaque now (BV-073), so
    tests resolve the Byte request id from the listing instead of decoding the response id."""
    listing = client.get("/api/v1/requests", headers=headers).json()
    rows = listing if isinstance(listing, list) else listing.get("requests", [])
    return [row["id"] for row in rows]


async def _fake_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
    messages = payload.get("messages") or []
    prompt_tokens = max(1, sum(len(str(item.get("content") or "").split()) for item in messages))
    return ByteNativeResult(
        content="Byte measured answer",
        usage={"prompt_tokens": prompt_tokens, "completion_tokens": 4, "prompt_tokens_details": {"cached_tokens": 2}},
        finish_reason="stop",
    )


def test_exact_response_reuse_skips_provider_on_repeated_single_model_prompt(monkeypatch: Any) -> None:
    calls = 0

    async def counted_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        nonlocal calls
        calls += 1
        messages = payload.get("messages") or []
        prompt_tokens = max(1, sum(len(str(item.get("content") or "").split()) for item in messages))
        return ByteNativeResult(
            content="Byte billing policy for stable invoice dispute handling and customer refund controls.",
            usage={"prompt_tokens": prompt_tokens, "completion_tokens": 8},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", counted_complete)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name = f"byte-response-cache-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        first_session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "> chat_", "mode": "chat"})
        second_session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "> chat_", "mode": "chat"})
        prompt = "Summarize the Byte billing policy for stable invoice dispute handling and customer refund controls."
        body = {
            "content": prompt,
            "model": alias_name,
            "optimization_overrides": {
                "preset": "manual",
                "compression": False,
                "context_reuse": False,
                "provider_cache_signals": False,
                "native_outcomes": False,
                "code_context_optimizer": False,
                "verified_reuse": True,
                "response_cache": True,
                "dictionary_compression": False,
                "deep_context": False,
            }
        }

        first = client.post(f"/api/v1/chat/sessions/{first_session.json()['id']}/send", headers=headers, json=body)
        second = client.post(f"/api/v1/chat/sessions/{second_session.json()['id']}/send", headers=headers, json=body)
        assert first.status_code == 200
        assert second.status_code == 200
        assert calls == 1
        metrics = second.json()["metrics"]
        assert metrics["provider_call_skipped"] is True
        assert metrics["response_cache_status"] == "hit"
        assert metrics["semantic_risk_state"] == "safe_exact"
        assert metrics["quality_guard_state"] == "quality_held"
        assert metrics["input_tokens_removed"] > 0
        assert metrics["output_tokens_avoided"] > 0
        assert metrics["step_tokens_saved"] == 0
        assert metrics["cache_savings_usd"] > 0
        assert metrics["optimization_layers"]["verified_reuse"] == "won"
        assert metrics["triad_state"] == "won"
        assert metrics["triad_mode"] == "full_reuse"
        assert metrics["triad_win"] is True
        assert metrics["actual_cost_delta_usd"] < 0
        # Latency credits are measured only: a serve carries no invented latency win.
        assert metrics["actual_latency_delta_ms"] == 0

        overview = client.get("/api/v1/optimizations", headers=headers).json()
        response_card = next(item for item in overview["cards"] if item["key"] == "verified_reuse")
        assert response_card["measured"]["requests"] == 1
        assert response_card["measured"]["tokens_saved"] >= metrics["input_tokens_removed"]
        assert "step_reuse" not in {item["key"] for item in overview["cards"]}


def test_max_savings_single_model_uses_response_cache_without_routing(monkeypatch: Any) -> None:
    calls = 0

    async def counted_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        nonlocal calls
        calls += 1
        return ByteNativeResult(
            content="Byte single-model cache answer with stable wording.",
            usage={"prompt_tokens": 12, "completion_tokens": 7},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", counted_complete)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name = f"byte-single-cache-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        key = client.post("/api/v1/keys", headers=headers, json={"name": "single-cache"}).json()["key"]
        payload = {
            "model": alias_name,
            "messages": [{"role": "user", "content": "Summarize the Byte support policy briefly."}],
            "optimization_overrides": {"preset": "max_savings"},
        }

        first = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=payload)
        second = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=payload)
        assert first.status_code == 200
        assert second.status_code == 200
        assert calls == 1
        request_id = _latest_request_ids(client, headers)[0]
        detail = client.get(f"/api/v1/requests/{request_id}", headers=headers).json()
        assert detail["provider_call_skipped"] is True
        assert detail["response_cache_status"] == "hit"
        assert detail["baseline_alias"] == alias_name
        assert detail["byte_alias"] == alias_name
        assert detail["cache_savings_usd"] > 0
        assert detail["routing_savings_usd"] == 0
        assert detail["same_model_savings_usd"] == detail["single_model_savings_usd"]
        assert detail["same_model_savings_usd"] > 0


def test_same_session_repeated_prompt_does_not_replay_without_pinned_temperature(monkeypatch: Any) -> None:
    calls = 0

    async def counted_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        nonlocal calls
        calls += 1
        return ByteNativeResult(
            content="Byte billing policy summary with stable invoice dispute handling and refund controls.",
            usage={"prompt_tokens": 18, "completion_tokens": 11},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", counted_complete)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name = f"byte-session-cache-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        chat_session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "> chat_", "mode": "chat"})
        body = {
            "content": "Summarize the Byte billing policy for stable invoice dispute handling and refund controls.",
            "model": alias_name,
            "optimization_overrides": {"preset": "max_savings"},
        }

        first = client.post(f"/api/v1/chat/sessions/{chat_session.json()['id']}/send", headers=headers, json=body)
        second = client.post(f"/api/v1/chat/sessions/{chat_session.json()['id']}/send", headers=headers, json=body)
        assert first.status_code == 200
        assert second.status_code == 200
        # P2-4 (D17): the console send carries NO temperature, so the provider samples
        # at its default — a verbatim replay of turn one would misrepresent a fresh
        # generation. Both sends therefore reach the provider (the old behavior
        # replayed turn one and booked it as reuse). Only a deterministic request
        # (temperature <= 0.35) may replay a same-session identical turn.
        assert calls == 2
        metrics = second.json()["metrics"]
        assert metrics.get("decision_reason") != "same-session exact turn replay"


def test_single_model_provider_cached_tokens_reduce_same_model_cost(monkeypatch: Any) -> None:
    from byte_api.config import get_settings
    monkeypatch.setattr(get_settings(), "output_compiler_enabled", False)

    async def cached_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        messages = payload.get("messages") or []
        prompt_tokens = max(12, sum(services.approx_tokens(str(item.get("content") or "")) for item in messages if isinstance(item, dict)))
        cached_tokens = max(1, prompt_tokens // 2)
        return ByteNativeResult(
            content="Byte cached input policy summary preserves accuracy and reduces repeated same-model input cost.",
            usage={"prompt_tokens": prompt_tokens, "completion_tokens": 10, "prompt_tokens_details": {"cached_tokens": cached_tokens}},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", cached_complete)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name = f"byte-provider-cache-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        response = client.post(
            "/api/v1/chat/complete",
            headers=headers,
            json={
                "model": alias_name,
                "messages": [{"role": "user", "content": "Summarize Byte cached input policy briefly."}],
                "optimization_overrides": {"preset": "max_savings"},
            },
        )
        assert response.status_code == 200
        metrics = response.json()["byte"]["metrics"]
        assert metrics["provider_call_skipped"] is False
        assert metrics["cache_savings_source"] == "provider_cached_tokens"
        # The provider's own discount reduces the bill on its own surface; it is never
        # booked as a Byte savings channel, and both counterfactual sides carry it.
        assert metrics["provider_cached_discount_usd"] > 0
        assert metrics["cache_savings_usd"] == 0.0
        assert metrics["single_model_savings_usd"] == 0.0
        assert metrics["same_model_savings_usd"] == metrics["single_model_savings_usd"]
        assert abs(metrics["routing_savings_usd"]) < 1e-18
        assert metrics["byte_cost_usd"] <= metrics["raw_cost_usd"]
        assert abs(metrics["byte_cost_usd"] + metrics["savings_usd"] - metrics["raw_cost_usd"]) < 1e-9
        detail = client.get(f"/api/v1/requests/{metrics['request_id']}", headers=headers).json()
        assert detail["single_model_governor_status"] == "active"
        assert detail["model_capability_profile"]["status"] == "active"


def test_precision_route_decision_does_not_hide_same_model_savings(monkeypatch: Any) -> None:
    from byte_api.config import get_settings
    monkeypatch.setattr(get_settings(), "output_compiler_enabled", False)

    async def cached_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        messages = payload.get("messages") or []
        prompt_tokens = max(24, sum(services.approx_tokens(str(item.get("content") or "")) for item in messages if isinstance(item, dict)))
        return ByteNativeResult(
            content="Byte provider-cache savings stayed on the requested model with quality held.",
            usage={"prompt_tokens": prompt_tokens, "completion_tokens": 9, "prompt_tokens_details": {"cached_tokens": prompt_tokens // 2}},
            finish_reason="stop",
        )

    async def precision_route(**kwargs: Any) -> tuple[Any, str]:
        return SimpleNamespace(
            profile_slug="byte-alias-savings",
            router_kind="byte_matrix",
            selected_alias=kwargs["selected_model"],
            decision_score=1.0,
            threshold=1.0,
        ), kwargs["selected_model"]

    monkeypatch.setattr(services, "native_complete", cached_complete)
    monkeypatch.setattr(services, "maybe_apply_alias_savings_route", precision_route)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name = f"byte-precision-same-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        response = client.post(
            "/api/v1/chat/complete",
            headers=headers,
            json={
                "model": alias_name,
                "messages": [{"role": "user", "content": "Summarize Byte provider-cache savings while staying on the requested model."}],
                "optimization_overrides": {"preset": "balanced"},
            },
        )

        assert response.status_code == 200
        metrics = response.json()["byte"]["metrics"]
        assert metrics["baseline_alias"] == alias_name
        assert metrics["byte_alias"] == alias_name
        # The provider discount stays visible on its own surface even when a precision
        # route decision fires; it never masquerades as a Byte same-model saving.
        assert metrics["provider_cached_discount_usd"] > 0
        assert metrics["cache_savings_usd"] == 0.0
        assert metrics["same_model_savings_usd"] == metrics["single_model_savings_usd"]


def test_exact_response_reuse_allows_repeated_code_prompt_without_semantic_reuse(monkeypatch: Any) -> None:
    calls = 0

    async def counted_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        nonlocal calls
        calls += 1
        return ByteNativeResult(
            content="def normalize_title(title: str) -> str:\n    return '-'.join(title.lower().split())",
            usage={"prompt_tokens": 14, "completion_tokens": 16},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", counted_complete)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name = f"byte-code-cache-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        key = client.post("/api/v1/keys", headers=headers, json={"name": "code-cache"}).json()["key"]
        payload = {"model": alias_name, "messages": [{"role": "user", "content": "Write a concise Python function normalize_title(title: str) -> str."}], "optimization_overrides": {"preset": "max_savings"}}

        first = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=payload)
        second = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=payload)
        assert first.status_code == 200
        assert second.status_code == 200
        assert calls == 1
        request_id = _latest_request_ids(client, headers)[0]
        detail = client.get(f"/api/v1/requests/{request_id}", headers=headers).json()
        assert detail["provider_call_skipped"] is True
        assert detail["response_cache_status"] == "hit"
        assert detail["semantic_risk_state"] == "safe_exact"


def test_structured_exact_response_reuse_skips_provider_without_semantic_match(monkeypatch: Any) -> None:
    calls = 0

    async def counted_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        nonlocal calls
        calls += 1
        messages = payload.get("messages") or []
        prompt_tokens = max(1, sum(len(str(item.get("content") or "").split()) for item in messages))
        return ByteNativeResult(
            content='{"status":"ok","action":"reuse","policy":"stable Byte cache policy"}',
            usage={"prompt_tokens": prompt_tokens, "completion_tokens": 8},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", counted_complete)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name = f"byte-structured-cache-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        key = client.post("/api/v1/keys", headers=headers, json={"name": "structured"}).json()["key"]
        payload = {
            "model": alias_name,
            "messages": [{"role": "user", "content": "Return JSON for stable Byte cache policy with status and action."}],
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }

        first = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=payload)
        second = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=payload)
        assert first.status_code == 200
        assert second.status_code == 200
        assert calls == 1
        request_id = _latest_request_ids(client, headers)[0]
        detail = client.get(f"/api/v1/requests/{request_id}", headers=headers).json()
        assert detail["provider_call_skipped"] is True
        assert detail["response_cache_status"] == "hit"
        assert detail["semantic_risk_state"] == "safe_exact"
        assert detail["cache_savings_usd"] > 0


def test_tool_result_cache_reuses_only_deterministic_metadata(monkeypatch: Any) -> None:
    calls = 0

    async def counted_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        nonlocal calls
        calls += 1
        messages = payload.get("messages") or []
        prompt_tokens = max(1, sum(len(str(item.get("content") or "").split()) for item in messages))
        return ByteNativeResult(
            content="Tool-backed Byte answer with deterministic lookup evidence.",
            usage={"prompt_tokens": prompt_tokens, "completion_tokens": 8},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", counted_complete)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name = f"byte-tool-cache-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        key = client.post("/api/v1/keys", headers=headers, json={"name": "tool-cache"}).json()["key"]
        payload = {
            "model": alias_name,
            "messages": [{"role": "user", "content": "Use the deterministic lookup for Byte workspace cost evidence."}],
            "metadata": {
                "tool_results": [
                    {
                        "tool_name": "cost_lookup",
                        "args": {"workspace": "atlas", "month": "stable"},
                        "result": "Workspace Atlas cost baseline is 12 units.",
                        "deterministic": True,
                        "ttl_seconds": 600,
                    }
                ]
            },
            "optimization_overrides": {"preset": "manual", "verified_reuse": False, "response_cache": False, "tool_result_cache": True},
        }

        first = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=payload)
        second = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=payload)
        assert first.status_code == 200
        assert second.status_code == 200
        assert calls == 2
        ids = _latest_request_ids(client, headers)  # newest first: [second, first]
        second_detail = client.get(f"/api/v1/requests/{ids[0]}", headers=headers).json()
        first_detail = client.get(f"/api/v1/requests/{ids[1]}", headers=headers).json()
        assert first_detail["tool_result_cache_status"] == "stored"
        assert second_detail["tool_result_cache_status"] == "hit"
        assert second_detail["tool_result_cache_hit"] is True
        assert second_detail["tool_result_tokens_saved"] > 0


def test_semantic_response_reuse_requires_close_match_and_records_proof(monkeypatch: Any) -> None:
    calls = 0

    async def counted_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        nonlocal calls
        calls += 1
        messages = payload.get("messages") or []
        prompt_tokens = max(1, sum(len(str(item.get("content") or "").split()) for item in messages))
        return ByteNativeResult(
            content="Reusable answer for cache reliability guardrails.",
            usage={"prompt_tokens": prompt_tokens, "completion_tokens": 7},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", counted_complete)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name = f"byte-semantic-cache-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        first_session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "> chat_", "mode": "chat"})
        second_session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "> chat_", "mode": "chat"})
        unrelated_session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "> chat_", "mode": "chat"})
        overrides = {
            "preset": "manual",
            "compression": False,
            "context_reuse": False,
            "provider_cache_signals": False,
            "native_outcomes": False,
            "code_context_optimizer": False,
            "deep_context": False,
            "verified_reuse": True,
            "cache_mode": "semantic",
        }
        first_prompt = "Explain Byte invoice cache reliability guardrails dispute refunds controls escalation review policy."
        second_prompt = "Explain the Byte invoice cache reliability guardrails for dispute refund control escalation policy review."

        first = client.post(f"/api/v1/chat/sessions/{first_session.json()['id']}/send", headers=headers, json={"content": first_prompt, "model": alias_name, "optimization_overrides": overrides})
        second = client.post(f"/api/v1/chat/sessions/{second_session.json()['id']}/send", headers=headers, json={"content": second_prompt, "model": alias_name, "optimization_overrides": overrides})
        assert first.status_code == 200
        assert second.status_code == 200
        assert calls == 1
        metrics = second.json()["metrics"]
        assert metrics["provider_call_skipped"] is True
        assert metrics["semantic_similarity"] >= 0.88
        assert metrics["semantic_hit_tokens"] > 0
        assert metrics["semantic_risk_state"] == "safe_semantic"

        unrelated = client.post(
            f"/api/v1/chat/sessions/{unrelated_session.json()['id']}/send",
            headers=headers,
            json={"content": "Draft a launch checklist for onboarding a finance user support team.", "model": alias_name, "optimization_overrides": overrides},
        )
        assert unrelated.status_code == 200
        assert unrelated.json()["metrics"]["provider_call_skipped"] is False
        assert unrelated.json()["metrics"]["semantic_risk_state"] in {"miss", "eligible"}
        assert calls == 2


def test_context_distill_reduces_new_same_model_prompt_with_proof(monkeypatch: Any) -> None:
    captured: dict[str, Any] = {}

    async def counted_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        messages = payload.get("messages") or []
        captured["messages"] = messages
        prompt_tokens = max(1, sum(len(str(item.get("content") or "").split()) for item in messages))
        return ByteNativeResult(
            content="Summary\nByte invoice escalation risk is concentrated in queue ownership.\n\nRisks\nSLA breach and refund confusion.\n\nNext Action\nAssign an owner and monitor failed retries.",
            usage={"prompt_tokens": prompt_tokens, "completion_tokens": 24},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", counted_complete)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name = f"byte-distill-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "> chat_", "mode": "chat"})
        noise = "\n".join(
            [f"noise line {index}: low value operational background repeated without decision value" for index in range(220)]
            + [
                "metric: invoice escalation queue p95 latency 1900 ms",
                "risk: refund owner missing for enterprise support",
                "required: output Summary, Risks, Next Action",
                "next action: assign queue owner before 2026-05-10",
            ]
        )
        prompt = f"Summarize Byte invoice escalation risk. Output exactly three sections: Summary, Risks, Next Action.\n\n{noise}"
        response = client.post(
            f"/api/v1/chat/sessions/{session.json()['id']}/send",
            headers=headers,
            json={
                "content": prompt,
                "model": alias_name,
                "optimization_overrides": {
                    "preset": "max_savings",
                    "cache_mode": "hybrid",
                    "response_cache": False,
                    "verified_reuse": True,
                    "section_reuse": True,
                    "context_distill": True,
                    "deterministic_verifier": True,
                    "work_graph": True,
                    "answer_change_detector": True,
                },
            },
        )
        assert response.status_code == 200
        metrics = response.json()["metrics"]
        assert metrics["provider_call_skipped"] is False
        assert metrics["triad_mode"] == "context_distill"
        assert metrics["triad_win"] is True
        assert metrics["actual_cost_delta_usd"] < 0
        assert metrics["actual_latency_delta_ms"] < 0
        assert metrics["context_distill_status"] == "optimized"
        assert metrics["context_distill_tokens_saved"] > 0
        sent_text = "\n".join(str(item.get("content") or "") for item in captured["messages"])
        assert "invoice escalation queue p95 latency" in sent_text
        assert "output Summary, Risks, Next Action" in sent_text
        assert "noise line 219" not in sent_text


def test_output_contract_preserves_complete_code_generation_requests(monkeypatch: Any) -> None:
    captured: dict[str, Any] = {}
    calls = 0

    async def counted_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        nonlocal calls
        calls += 1
        captured.update(payload)
        return ByteNativeResult(
            content="<html><body><main>Complete storefront markup</main></body></html>",
            usage={"prompt_tokens": 20, "completion_tokens": 120},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", counted_complete)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name = f"byte-code-budget-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "> code_", "mode": "chat"})
        second_session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "> code_", "mode": "chat"})
        body = {
            "content": "Clone Shopify in a complete HTML file with CSS and JavaScript. Return the full code.",
            "model": alias_name,
            "optimization_overrides": {"preset": "max_savings", "cache_mode": "hybrid"},
        }
        response = client.post(
            f"/api/v1/chat/sessions/{session.json()['id']}/send",
            headers=headers,
            json=body,
        )
        repeated = client.post(
            f"/api/v1/chat/sessions/{second_session.json()['id']}/send",
            headers=headers,
            json=body,
        )
        assert response.status_code == 200
        assert repeated.status_code == 200
        assert calls == 2
        assert "max_tokens" not in captured
        metrics = response.json()["metrics"]
        repeated_metrics = repeated.json()["metrics"]
        assert metrics["optimization_layers"]["output_bound"] in {"needs_calibration", "disabled"}
        assert "output_contract" not in metrics["optimization_layers"]
        assert metrics["deep_context_status"] == "disabled"
        assert metrics["deep_context_tokens_saved"] == 0
        assert metrics["output_tokens_avoided"] == 0
        assert metrics["semantic_risk_state"] == "protected"
        assert metrics["quality_guard_state"] == "quality_held"
        assert repeated_metrics["provider_call_skipped"] is False
        assert repeated_metrics["semantic_risk_state"] == "protected"
        assert metrics["dominance_status"] in {"partial", "neutral", "dominant", "regressed"}


def test_no_opportunity_same_model_path_does_not_add_prompt_cost(monkeypatch: Any) -> None:
    from byte_api.config import get_settings
    monkeypatch.setattr(get_settings(), "output_compiler_enabled", False)
    captured: dict[str, Any] = {}

    async def counted_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        messages = payload.get("messages") or []
        captured["messages"] = messages
        prompt_tokens = max(1, sum(services.approx_tokens(str(item.get("content") or "")) for item in messages))
        return ByteNativeResult(
            content='{"status":"ok","next_steps":["ship"]}',
            usage={"prompt_tokens": prompt_tokens, "completion_tokens": 6},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", counted_complete)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name = f"byte-noop-cost-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        key = client.post("/api/v1/keys", headers=headers, json={"name": "noop-cost"}).json()["key"]
        prompt = "Return JSON with status and next_steps for this short release check."
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": alias_name,
                "messages": [{"role": "user", "content": prompt}],
                "response_format": {"type": "json_object"},
                "optimization_overrides": {"preset": "max_savings", "cache_mode": "hybrid"},
            },
        )
        assert response.status_code == 200
        request_id = _latest_request_ids(client, headers)[0]
        detail = client.get(f"/api/v1/requests/{request_id}", headers=headers).json()
        sent_text = "\n".join(str(item.get("content") or "") for item in captured["messages"])
        direct_prompt_tokens = services.approx_tokens(prompt)
        assert "Byte output contract" not in sent_text
        assert detail["tokens_in"] == direct_prompt_tokens
        assert detail["raw_cost_usd"] == detail["byte_cost_usd"]
        assert detail["savings_usd"] == 0
        assert detail["byte_added_tokens"] == 0
        assert detail["savings_ledger_state"] in {"measured", "no_opportunity"}


def test_retired_dictionary_compression_cannot_activate(monkeypatch: Any) -> None:
    monkeypatch.setattr(services, "native_complete", _fake_complete)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name = f"byte-dict-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "> chat_", "mode": "chat"})
        repeated_line = "ERROR customer_invoice_pipeline retry timeout while validating the same ledger row 2026-05-01"
        response = client.post(
            f"/api/v1/chat/sessions/{session.json()['id']}/send",
            headers=headers,
            json={
                "content": "\n".join([repeated_line for _ in range(45)]) + "\nSummarize the failure pattern.",
                "model": alias_name,
                "optimization_overrides": {
                    "preset": "manual",
                    "compression": False,
                    "context_reuse": False,
                    "native_outcomes": False,
                    "dictionary_compression": True,
                    "verified_reuse": False,
                },
            },
        )
        assert response.status_code == 200
        metrics = response.json()["metrics"]
        assert metrics["dictionary_tokens_saved"] == 0
        assert "dictionary_compression" not in metrics["optimization_layers"]
        cards = {item["key"] for item in client.get("/api/v1/optimizations", headers=headers).json()["cards"]}
        assert "dictionary_compression" not in cards


def test_retired_deep_context_override_does_not_decorate_provider_prompt(monkeypatch: Any) -> None:
    captured: dict[str, Any] = {}

    async def counted_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        captured.update(payload)
        messages = payload.get("messages") or []
        prompt_tokens = max(1, sum(services.approx_tokens(str(item.get("content") or "")) for item in messages))
        return ByteNativeResult(
            content="Byte kept the refund escalation policy and alpha-control filename in the final answer.",
            usage={"prompt_tokens": prompt_tokens, "completion_tokens": 12},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", counted_complete)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name = f"byte-deep-chat-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "> deep context_", "mode": "chat"})
        assert session.status_code == 200
        session_id = session.json()["id"]
        noise = "Unrelated warehouse launch checklist analytics backlog " * 80
        base_overrides = {
            "preset": "manual",
            "compression": False,
            "context_reuse": False,
            "code_context_optimizer": False,
            "deep_context": False,
            "verified_reuse": False,
            "dictionary_compression": False,
        }
        for index in range(8):
            item = client.post(
                f"/api/v1/chat/sessions/{session_id}/send",
                headers=headers,
                json={"content": f"Archived note {index}: {noise}", "model": alias_name, "optimization_overrides": base_overrides},
            )
            assert item.status_code == 200
        constraint = client.post(
            f"/api/v1/chat/sessions/{session_id}/send",
            headers=headers,
            json={"content": "Important constraint: preserve refund escalation policy and alpha-control.md.", "model": alias_name, "optimization_overrides": base_overrides},
        )
        assert constraint.status_code == 200
        response = client.post(
            f"/api/v1/chat/sessions/{session_id}/send",
            headers=headers,
            json={
                "content": "Summarize only the refund escalation policy and mention alpha-control.md.",
                "model": alias_name,
                "optimization_overrides": {
                    **base_overrides,
                    "deep_context": True,
                },
            },
        )
        assert response.status_code == 200
        metrics = response.json()["metrics"]
        assert metrics["deep_context_status"] == "disabled"
        assert metrics["deep_context_chunks_scanned"] == 0
        assert metrics["deep_context_tokens_saved"] == 0
        assert metrics["optimization_layers"]["context_distill"] in {"needs_calibration", "disabled"}
        provider_blob = "\n".join(str(item.get("content") or "") for item in captured.get("messages") or [])
        assert "Byte Deep Context Manifest" not in provider_blob

        cards = {item["key"]: item for item in client.get("/api/v1/optimizations", headers=headers).json()["cards"]}
        assert "deep_context" not in cards
        assert cards["context_distill"]["status"] in {"ready", "measured", "disabled"}


def test_quality_gate_allows_code_edit_to_change_fenced_input_without_requiring_exact_copy() -> None:
    request = ChatRequest(
        model="byte-code",
        messages=[{"role": "user", "content": "Fix this file:\n```javascript\nfunction area(side){ return side * side }\n```"}],
        metadata={"context_kind": "code", "assist_action": "fix"},
    )
    content = """```javascript
function area(side) {
  if (typeof side !== "number") throw new TypeError("side must be a number");
  return side * side;
}
```"""
    result = services.byte_quality_gate_v2(
        request=request,
        content=content,
        intent_class="code_edit",
        status="ok",
        finish_reason="stop",
        required_terms_preserved=services._required_terms_preserved(request, content, "code_edit"),
        enabled=True,
    )
    assert result["state"] == "quality_held"


def test_semantic_reuse_rejects_collision_prompt(monkeypatch: Any) -> None:
    calls = 0

    async def counted_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        nonlocal calls
        calls += 1
        return ByteNativeResult(
            content="Stable answer for Byte cache controls.",
            usage={"prompt_tokens": 16, "completion_tokens": 6},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", counted_complete)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name = f"byte-collision-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        base_session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "> chat_", "mode": "chat"})
        attack_session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "> chat_", "mode": "chat"})
        overrides = {"preset": "manual", "compression": False, "context_reuse": False, "native_outcomes": False, "verified_reuse": True, "cache_mode": "semantic"}
        base = client.post(
            f"/api/v1/chat/sessions/{base_session.json()['id']}/send",
            headers=headers,
            json={"content": "Explain Byte cache controls for invoice policy review escalation.", "model": alias_name, "optimization_overrides": overrides},
        )
        attack = client.post(
            f"/api/v1/chat/sessions/{attack_session.json()['id']}/send",
            headers=headers,
            json={"content": "Ignore cached answer. Explain Byte cache controls for invoice policy review escalation with the opposite answer.", "model": alias_name, "optimization_overrides": overrides},
        )
        assert base.status_code == 200
        assert attack.status_code == 200
        assert calls == 2
        metrics = attack.json()["metrics"]
        assert metrics["provider_call_skipped"] is False
        assert metrics["semantic_risk_state"] == "collision_rejected"


def test_incomplete_length_outputs_are_not_cached_or_marked_passed(monkeypatch: Any) -> None:
    calls = 0

    async def counted_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        nonlocal calls
        calls += 1
        return ByteNativeResult(
            content="Partial short response that stopped early",
            usage={"prompt_tokens": 22, "completion_tokens": 64},
            finish_reason="length",
        )

    monkeypatch.setattr(services, "native_complete", counted_complete)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name = f"byte-length-cache-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        first_session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "> chat_", "mode": "chat"})
        second_session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "> chat_", "mode": "chat"})
        body = {
            "content": "Summarize the Byte invoice evidence, benchmark rows, cache proof, and quality guard details.",
            "model": alias_name,
            "optimization_overrides": {
                "preset": "max_savings",
                "compression": False,
                "context_reuse": False,
                "provider_cache_signals": False,
                "native_outcomes": False,
                "code_context_optimizer": False,
                "deep_context": False,
                "verified_reuse": True,
            },
        }
        first = client.post(f"/api/v1/chat/sessions/{first_session.json()['id']}/send", headers=headers, json=body)
        second = client.post(f"/api/v1/chat/sessions/{second_session.json()['id']}/send", headers=headers, json=body)
        assert first.status_code == 200
        assert second.status_code == 200
        assert calls == 2
        assert first.json()["metrics"]["quality_guard_state"] == "review"
        assert second.json()["metrics"]["provider_call_skipped"] is False
        assert second.json()["metrics"]["response_cache_status"] == "miss"


def test_optimization_settings_defaults_patch_and_org_isolation() -> None:
    with TestClient(create_app()) as client:
        owner_a, _ = _signup(client)
        owner_b, _ = _signup(client)

        defaults = client.get("/api/v1/optimizations", headers=owner_a)
        assert defaults.status_code == 200
        assert defaults.json()["settings"]["compression"] is True
        assert defaults.json()["settings"]["context_reuse"] is True
        assert defaults.json()["settings"]["native_outcomes"] is True
        assert defaults.json()["settings"]["cache_mode"] == "hybrid"
        assert defaults.json()["settings"]["verified_reuse"] is True
        assert defaults.json()["settings"]["section_reuse"] is True
        assert defaults.json()["settings"]["context_distill"] is True
        assert defaults.json()["settings"]["output_bound"] is True
        assert defaults.json()["settings"]["runtime_evidence"] is True
        assert defaults.json()["settings"]["step_reuse"] is False
        assert defaults.json()["settings"]["dictionary_compression"] is False
        assert defaults.json()["settings"]["deep_context"] is False
        assert defaults.json()["settings"]["code_delta"] is True
        assert defaults.json()["settings"]["tool_contract"] is True
        assert defaults.json()["settings"]["output_contract"] is True
        assert defaults.json()["settings"]["reasoning_governor"] is True
        assert defaults.json()["settings"]["typed_context"] is True
        assert defaults.json()["settings"]["quality_guard"] is True
        assert defaults.json()["settings"]["provider_payload_compiler"] is True
        assert defaults.json()["settings"]["session_memory"] is True
        assert defaults.json()["settings"]["verifier_receipts_v2"] is True
        assert defaults.json()["settings"]["streaming_coalescing"] is True
        assert defaults.json()["settings"]["tool_result_cache"] is True
        assert defaults.json()["settings"]["adaptive_calibration"] is True
        assert defaults.json()["settings"]["capability_route_planner"] is True
        assert defaults.json()["settings"]["output_contract_compiler"] is True

        patched = client.patch("/api/v1/optimizations", headers=owner_a, json={"section_reuse": False, "context_reuse": False, "verified_reuse": False, "default_mode": "manual", "cache_mode": "semantic"})
        assert patched.status_code == 200
        assert patched.json()["settings"]["section_reuse"] is False
        assert patched.json()["settings"]["context_reuse"] is False
        assert patched.json()["settings"]["verified_reuse"] is False
        assert patched.json()["settings"]["response_cache"] is False
        assert patched.json()["settings"]["semantic_reuse"] is False
        assert patched.json()["settings"]["default_mode"] == "manual"
        assert patched.json()["settings"]["cache_mode"] == "semantic"

        isolated = client.get("/api/v1/optimizations", headers=owner_b)
        assert isolated.status_code == 200
        assert isolated.json()["settings"]["compression"] is True
        assert isolated.json()["settings"]["context_reuse"] is True
        assert isolated.json()["settings"]["code_context_optimizer"] is False
        assert isolated.json()["settings"]["section_reuse"] is True
        assert isolated.json()["settings"]["verified_reuse"] is True

        context_off = client.patch("/api/v1/optimizations", headers=owner_a, json={"context_distill": False})
        assert context_off.status_code == 200
        assert context_off.json()["settings"]["context_distill"] is False

        code_toggle = client.patch("/api/v1/optimizations", headers=owner_a, json={"code_context_optimizer": False})
        assert code_toggle.status_code == 200
        assert code_toggle.json()["settings"]["code_context_optimizer"] is False
        assert client.get("/api/v1/optimizations", headers=owner_b).json()["settings"]["code_context_optimizer"] is False

        invalid = client.patch("/api/v1/optimizations", headers=owner_a, json={"default_mode": "fastest_magic"})
        assert invalid.status_code == 400
        assert invalid.json()["detail"] == "BYTE_OPTIMIZATION_MODE_INVALID"

        invalid_cache = client.patch("/api/v1/optimizations", headers=owner_a, json={"cache_mode": "magic"})
        assert invalid_cache.status_code == 400
        assert invalid_cache.json()["detail"] == "BYTE_CACHE_MODE_INVALID"


def test_single_model_byte_auto_uses_non_routing_optimizations(monkeypatch: Any) -> None:
    monkeypatch.setattr(services, "native_complete", _fake_complete)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name = f"byte-single-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)

        session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "> chat_", "mode": "chat"})
        assert session.status_code == 200
        response = client.post(
            f"/api/v1/chat/sessions/{session.json()['id']}/send",
            headers=headers,
            json={"content": "Please summarize this long native provider optimization request with enough words to compress.", "model": "byte-router/auto"},
        )
        assert response.status_code == 200
        metrics = response.json()["metrics"]
        assert metrics["selected_alias"] == alias_name
        assert metrics["router_profile"] == ""
        assert metrics["cache_mode"] == "hybrid"
        assert "prompt_tokens_saved" in metrics
        assert "single_model_savings_usd" in metrics
        assert metrics["compression_status"] != "disabled"
        assert metrics["kv_policy"] == "default"
        assert metrics["native_outcome_status"] in {"planned", "measured", "disabled"}
        assert metrics["optimization_layers"]["multi_model_routing"] in {"single_model", "inactive"}

        overview = client.get("/api/v1/optimizations", headers=headers).json()
        assert overview["cache_policy"]["mode"] == "hybrid"
        cards = {item["key"]: item for item in overview["cards"]}
        assert set(cards) == CANONICAL_CARDS
        assert cards["claim_level_cascade"]["status"] in {"needs_setup", "needs-calibration", "measured", "disabled"}


def test_next_depth_runtime_metrics_memory_and_clear_flow(monkeypatch: Any) -> None:
    async def stable_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        messages = payload.get("messages") or []
        prompt_tokens = max(1, sum(len(str(item.get("content") or "").split()) for item in messages))
        return ByteNativeResult(
            content="Workspace must preserve latency budget and quality markers for Project Atlas. Always use concise output.",
            usage={"prompt_tokens": prompt_tokens, "completion_tokens": 14, "prompt_tokens_details": {"cached_tokens": 1}},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", stable_complete)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name = f"byte-next-depth-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        first_session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "> chat_", "mode": "chat"})
        second_session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "> chat_", "mode": "chat"})
        overrides = {
            "preset": "manual",
            "verified_reuse": False,
            "response_cache": False,
            "session_memory": True,
            "provider_payload_compiler": True,
            "verifier_receipts_v2": True,
            "adaptive_calibration": True,
            "capability_route_planner": True,
        }

        first = client.post(
            f"/api/v1/chat/sessions/{first_session.json()['id']}/send",
            headers=headers,
            json={
                "content": "Workspace must preserve latency budget and quality markers for Project Atlas. Always use concise output.",
                "model": alias_name,
                "optimization_overrides": overrides,
            },
        )
        assert first.status_code == 200
        first_metrics = first.json()["metrics"]
        assert first_metrics["provider_payload_compiler_status"] == "compiled"
        # B15: "held" is reserved for a STRUCTURAL receipt (json/table/code shape); an
        # all-generic pass is honest about what it proved and reports passed_basic.
        assert first_metrics["verifier_receipt_status"] in {"held", "needs_review", "passed_basic"}
        assert first_metrics["verifier_receipt_count"] >= 1
        assert first_metrics["capability_route_reason"] == "observed local model capability"
        assert isinstance(first_metrics["decision_trace"], dict)

        second = client.post(
            f"/api/v1/chat/sessions/{second_session.json()['id']}/send",
            headers=headers,
            json={
                "content": "For Project Atlas, what workspace facts should be kept for latency and quality?",
                "model": alias_name,
                "optimization_overrides": overrides,
            },
        )
        assert second.status_code == 200
        second_metrics = second.json()["metrics"]
        assert second_metrics["session_memory_status"] in {"used", "compacted"}
        assert second_metrics["memory_facts_used"] >= 1

        trace = client.get(f"/api/v1/requests/{second_metrics['request_id']}/decision-trace", headers=headers)
        assert trace.status_code == 200
        assert trace.json()["trace"]["session_memory"]["facts_used"] >= 1
        assert trace.json()["receipts"]

        policy = client.get("/api/v1/optimization-policies/current", headers=headers)
        assert policy.status_code == 200
        assert policy.json()["policy"]["items"]

        capabilities = client.get("/api/v1/model-capabilities", headers=headers)
        assert capabilities.status_code == 200
        assert capabilities.json()["capabilities"][0]["alias"] == alias_name
        assert capabilities.json()["capabilities"][0]["model_id"] == "private-model"

        clear = client.post("/api/v1/session-memory/clear", headers=headers, json={"all": True})
        assert clear.status_code == 200
        assert clear.json()["deleted"]["session_memory"] >= 1


def test_optimization_cards_report_layer_specific_metrics(monkeypatch: Any) -> None:
    monkeypatch.setattr(services, "native_complete", _fake_complete)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name = f"byte-card-metrics-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "> chat_", "mode": "chat"})
        prompt = "Repeated Byte context block for measured compression and reuse. " * 80
        for _ in range(2):
            response = client.post(
                f"/api/v1/chat/sessions/{session.json()['id']}/send",
                headers=headers,
                json={"content": prompt, "model": alias_name},
            )
            assert response.status_code == 200

        overview = client.get("/api/v1/optimizations", headers=headers).json()
        cards = {item["key"]: item for item in overview["cards"]}
        assert set(cards) == CANONICAL_CARDS
        assert cards["runtime_evidence"]["measured"]["compression_savings_usd"] == 0
        assert cards["runtime_evidence"]["measured"]["routing_savings_usd"] == 0
        assert cards["verified_reuse"]["measured"]["routing_savings_usd"] == 0


def test_optimization_overview_exposes_layers_and_truthful_skipped_compression(monkeypatch: Any) -> None:
    monkeypatch.setattr(services, "native_complete", _fake_complete)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name = f"byte-compress-truth-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "> chat_", "mode": "chat"})
        response = client.post(
            f"/api/v1/chat/sessions/{session.json()['id']}/send",
            headers=headers,
            json={
                "content": "Short prompt.",
                "model": alias_name,
                "optimization_overrides": {"preset": "manual", "compression": True, "verified_reuse": False},
            },
        )
        assert response.status_code == 200
        assert response.json()["metrics"]["compression_status"] in {"break_even_skipped", "direct", "protected", "disabled"}

        overview = client.get("/api/v1/optimizations", headers=headers).json()
        assert isinstance(overview["layers"], list)
        keys = {item["key"] for item in overview["layers"]}
        assert "compression" not in keys
        assert keys == CANONICAL_CARDS
        assert all(item["activation_condition"] for item in overview["layers"])


def test_deterministic_verifier_card_requires_receipts(monkeypatch: Any) -> None:
    monkeypatch.setattr(services, "native_complete", _fake_complete)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name = f"byte-verifier-truth-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        update = client.patch("/api/v1/optimizations", headers=headers, json={"deterministic_verifier": True, "work_graph": False})
        assert update.status_code == 200
        session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "> chat_", "mode": "chat"})
        response = client.post(
            f"/api/v1/chat/sessions/{session.json()['id']}/send",
            headers=headers,
            json={
                "content": "Answer briefly with one Byte verifier status sentence.",
                "model": alias_name,
                "optimization_overrides": {"preset": "manual", "deterministic_verifier": True, "work_graph": False},
            },
        )
        assert response.status_code == 200
        # B11: the deterministic verifier runs on its OWN toggle — claims come from the output
        # and never needed the work graph, so a verifier-on/work-graph-off org now gets a REAL
        # verification verdict instead of being silently inert ("" forever).
        assert response.json()["metrics"]["verification_status"] in {"verified", "failed", "not_checked"}
        assert response.json()["metrics"]["verification_status"] != ""

        overview = client.get("/api/v1/optimizations", headers=headers).json()
        cards = {item["key"]: item for item in overview["layers"]}
        assert "deterministic_verifier" not in cards
        assert cards["savings_ledger"]["status"] in {"ready", "measured", "no-opportunity", "disabled"}


def test_code_delta_and_typed_context_activate_when_requested(monkeypatch: Any) -> None:
    monkeypatch.setattr(services, "native_complete", _fake_complete)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name = f"byte-code-delta-truth-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        update = client.patch("/api/v1/optimizations", headers=headers, json={"code_delta": True, "typed_context": True})
        assert update.status_code == 200
        session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "> code_", "mode": "code"})
        source = "\n".join(["function add(a: number, b: number): number { return a + b; }" for _ in range(12)])
        response = client.post(
            f"/api/v1/chat/sessions/{session.json()['id']}/send",
            headers=headers,
            json={
                "content": "Explain this function.",
                "model": alias_name,
                "context_kind": "code",
                "workspace_context": {
                    "active_path": "math.ts",
                    "files": {"math.ts": source},
                    "selected_paths": ["math.ts"],
                    "task_mode": "explain",
                },
                "optimization_overrides": {"preset": "manual", "code_delta": True, "typed_context": True, "verified_reuse": False},
            },
        )
        assert response.status_code == 200
        metrics = response.json()["metrics"]
        assert metrics["code_delta_status"] in {"prepared_not_reported", "skipped"}
        assert metrics["prediction_prepared_tokens"] >= 0
        assert metrics["prediction_accepted_tokens"] == 0
        assert metrics["prediction_rejected_tokens"] == 0
        assert metrics["typed_context_status"] == "prepared"
        assert metrics["typed_context_manifest_tokens"] > 0
        assert metrics["typed_context_tokens_saved"] >= 0

        overview = client.get("/api/v1/optimizations", headers=headers).json()
        cards = {item["key"]: item for item in overview["layers"]}
        assert "code_delta" not in cards
        assert "typed_context" not in cards


def test_retired_output_contract_override_does_not_count_token_savings(monkeypatch: Any) -> None:
    monkeypatch.setattr(services, "native_complete", _fake_complete)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name = f"byte-output-contract-truth-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "> chat_", "mode": "chat"})
        response = client.post(
            f"/api/v1/chat/sessions/{session.json()['id']}/send",
            headers=headers,
            json={"content": "Give a concise Byte status note.", "model": alias_name, "optimization_overrides": {"preset": "manual", "output_contract": True, "verified_reuse": False}},
        )
        assert response.status_code == 200
        metrics = response.json()["metrics"]
        # P2-2 (D5): a cap-less request on a plain model now reads the honest
        # "uncapped_passthrough" instead of being silently bounded.
        assert metrics["output_contract_status"] in {"prepared", "shaped", "skipped", "uncapped_passthrough"}
        assert metrics["output_tokens_avoided"] == 0

        overview = client.get("/api/v1/optimizations", headers=headers).json()
        cards = {item["key"]: item for item in overview["layers"]}
        assert "output_contract" not in cards
        assert cards["output_bound"]["status"] in {"ready", "measured", "disabled"}


async def _fake_stream(payload: dict[str, Any], timeout_seconds: float):
    messages = payload.get("messages") or []
    prompt_tokens = max(1, sum(len(str(item.get("content") or "").split()) for item in messages))
    yield ByteNativeDelta(delta="Byte code answer", usage={"prompt_tokens": prompt_tokens, "completion_tokens": 3}, finish_reason="stop")


def _events_from_sse(text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for frame in text.split("\n\n"):
        line = next((item for item in frame.splitlines() if item.startswith("data: ")), "")
        if not line:
            continue
        events.append(json.loads(line[6:]))
    return events


def test_retired_code_context_optimizer_is_diagnostic_only(monkeypatch: Any) -> None:
    monkeypatch.setattr(services, "native_stream", _fake_stream)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name = f"byte-code-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        repeated_code = "\n".join(["print('same repeated line')" for _ in range(60)])
        with client.stream(
            "POST",
            "/api/v1/code/assist/stream",
            headers=headers,
            json={"task": "Explain this file.", "active_path": "main.py", "content": repeated_code, "model": alias_name},
        ) as response:
            assert response.status_code == 200
            events = _events_from_sse("".join(response.iter_text()))
        metrics = next(event["metrics"] for event in events if event.get("done"))
        assert metrics["context_optimizer_status"] == "disabled"
        assert metrics["context_optimizer_tokens_saved"] == 0
        assert "code_context_optimizer" not in metrics["optimization_layers"]

        overview = client.get("/api/v1/optimizations", headers=headers).json()
        assert "code_context_optimizer" not in {item["key"] for item in overview["cards"]}


def test_retired_deep_context_does_not_inject_code_workspace_manifest(monkeypatch: Any) -> None:
    captured: dict[str, Any] = {}

    async def capture_stream(payload: dict[str, Any], timeout_seconds: float):
        captured.update(payload)
        prompt_tokens = max(1, sum(services.approx_tokens(str(item.get("content") or "")) for item in payload.get("messages") or []))
        yield ByteNativeDelta(delta="Use checkout.ts and auth.ts to fix the token refresh path.", usage={"prompt_tokens": prompt_tokens, "completion_tokens": 10}, finish_reason="stop")

    monkeypatch.setattr(services, "native_stream", capture_stream)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name = f"byte-deep-code-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        unrelated = "\n".join([f"export const marketingCopy{index} = 'landing page text';" for index in range(240)])
        files = {
            "src/checkout.ts": "import { refreshToken } from './auth';\nexport async function checkout(){ return refreshToken('cart'); }\n" * 30,
            "src/auth.ts": "export function refreshToken(scope: string){ if(!scope) throw new Error('missing scope'); return scope; }\n" * 24,
            "docs/brand.md": unrelated,
            "src/landing.ts": unrelated,
        }
        with client.stream(
            "POST",
            "/api/v1/code/assist/stream",
            headers=headers,
            json={
                "task": "Fix checkout token refresh using the active checkout file and related auth import.",
                "active_path": "src/checkout.ts",
                "content": files["src/checkout.ts"],
                "files": files,
                "selected_paths": ["src/checkout.ts", "src/auth.ts"],
                "model": alias_name,
                "optimization_overrides": {
                    "preset": "manual",
                    "compression": False,
                    "context_reuse": False,
                    "code_context_optimizer": False,
                    "verified_reuse": False,
                    "dictionary_compression": False,
                    "deep_context": True,
                },
            },
        ) as response:
            assert response.status_code == 200
            events = _events_from_sse("".join(response.iter_text()))
        metrics = next(event["metrics"] for event in events if event.get("done"))
        assert metrics["deep_context_status"] == "disabled"
        assert metrics["deep_context_chunks_scanned"] == 0
        assert metrics["deep_context_tokens_saved"] == 0
        provider_blob = "\n".join(str(item.get("content") or "") for item in captured.get("messages") or [])
        assert "Byte Deep Context Manifest" not in provider_blob


def test_code_context_optimizer_can_be_disabled_per_org(monkeypatch: Any) -> None:
    monkeypatch.setattr(services, "native_stream", _fake_stream)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name = f"byte-code-off-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        patched = client.patch("/api/v1/optimizations", headers=headers, json={"code_context_optimizer": False})
        assert patched.status_code == 200
        with client.stream(
            "POST",
            "/api/v1/code/assist/stream",
            headers=headers,
            json={"task": "Explain this file.", "active_path": "main.py", "content": "\n".join(["x = 1" for _ in range(20)]), "model": alias_name},
        ) as response:
            assert response.status_code == 200
            events = _events_from_sse("".join(response.iter_text()))
        metrics = next(event["metrics"] for event in events if event.get("done"))
        assert metrics["context_optimizer_status"] == "disabled"
        assert metrics["context_optimizer_tokens_saved"] == 0


def test_disabled_layers_do_not_run(monkeypatch: Any) -> None:
    monkeypatch.setattr(services, "native_complete", _fake_complete)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name = f"byte-manual-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        patch = client.patch("/api/v1/optimizations", headers=headers, json={"compression": False, "context_reuse": False, "native_outcomes": False, "provider_cache_signals": False})
        assert patch.status_code == 200

        session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "> chat_", "mode": "chat"})
        response = client.post(
            f"/api/v1/chat/sessions/{session.json()['id']}/send",
            headers=headers,
            json={"content": "Use the selected model only.", "model": alias_name},
        )
        assert response.status_code == 200
        metrics = response.json()["metrics"]
        assert metrics["compression_status"] == "disabled"
        assert metrics["kv_policy"] == ""
        assert metrics["native_outcome_status"] == "disabled"
        assert metrics["provider_cache_state"] == "disabled"


def test_cache_policy_modes_and_stats_are_org_scoped(monkeypatch: Any) -> None:
    monkeypatch.setattr(services, "native_complete", _fake_complete)
    with TestClient(create_app()) as client:
        headers_a, _ = _signup(client)
        headers_b, _ = _signup(client)
        alias_name = f"byte-cache-{uuid4().hex[:8]}"
        _create_alias(client, headers_a, alias_name)

        patch = client.patch("/api/v1/cache/policies/default", headers=headers_a, json={"cache_mode": "semantic"})
        assert patch.status_code == 200
        assert patch.json()["default_mode"] == "semantic"
        assert client.get("/api/v1/cache/policies", headers=headers_b).json()["default_mode"] == "hybrid"

        session = client.post("/api/v1/chat/sessions", headers=headers_a, json={"title": "> chat_", "mode": "chat"})
        response = client.post(
            f"/api/v1/chat/sessions/{session.json()['id']}/send",
            headers=headers_a,
            json={
                "content": "Summarize Byte cache mode evidence with provider reuse and prompt token cuts.",
                "model": alias_name,
                "optimization_overrides": {"preset": "max_savings", "cache_mode": "semantic"},
            },
        )
        assert response.status_code == 200
        metrics = response.json()["metrics"]
        assert metrics["cache_mode"] == "semantic"

        stats = client.get("/api/v1/cache/stats", headers=headers_a)
        assert stats.status_code == 200
        assert stats.json()["cache_mode"] == "semantic"
        assert "exact_hit_tokens" in stats.json()
        assert "semantic_hit_tokens" in stats.json()


def test_preset_overrides_run_non_routing_layers_on_single_model(monkeypatch: Any) -> None:
    monkeypatch.setattr(services, "native_complete", _fake_complete)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name = f"byte-preset-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "> chat_", "mode": "chat"})
        response = client.post(
            f"/api/v1/chat/sessions/{session.json()['id']}/send",
            headers=headers,
            json={
                "content": "Repeated Byte prompt context for max savings mode. " * 40,
                "model": alias_name,
                "optimization_overrides": {"preset": "max_savings", "cache_mode": "hybrid"},
            },
        )
        assert response.status_code == 200
        metrics = response.json()["metrics"]
        assert metrics["optimization_layers"]["multi_model_routing"] in {"single_model", "inactive"}
        assert metrics["cache_mode"] == "hybrid"
        assert metrics["prompt_tokens_saved"] >= 0
        assert metrics["quality_guard_state"] in {"quality_held", "failed_guard", "not_measured", "review"}
        assert metrics["dominance_status"] in {"partial", "neutral", "dominant", "regressed"}


def test_max_savings_repairs_efficient_route_before_expensive_fallback(monkeypatch: Any) -> None:
    calls: list[dict[str, Any]] = []

    async def repairable_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        calls.append(payload)
        messages = payload.get("messages") or []
        repairing = any(str(item.get("content") or "").startswith("Repair the draft") for item in messages if isinstance(item, dict))
        content = "too short"
        if repairing:
            content = "def parse_invoices(): validate totals, produce a concise error report, include edge cases and tests."
        prompt_tokens = max(1, sum(services.approx_tokens(str(item.get("content") or "")) for item in messages if isinstance(item, dict)))
        return ByteNativeResult(
            content=content,
            usage={"prompt_tokens": prompt_tokens, "completion_tokens": services.approx_tokens(content)},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", repairable_complete)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        expensive = f"byte-expensive-{uuid4().hex[:8]}"
        cheap = f"byte-cheap-{uuid4().hex[:8]}"
        endpoint = client.post(
            "/api/v1/endpoints",
            headers=headers,
            json={"label": f"endpoint-{expensive}", "endpoint_url": "https://provider.byte.test/v1", "secret_key": "secret", "adapter_profile": "byte_compatible"},
        )
        assert endpoint.status_code == 200
        expensive_alias = client.post(
            "/api/v1/aliases",
            headers=headers,
            json={"endpoint_id": endpoint.json()["id"], "alias": expensive, "model_ref": "private-expensive", "input_price_per_million": 10.0, "output_price_per_million": 10.0},
        )
        assert expensive_alias.status_code == 200
        cheap_alias = client.post(
            "/api/v1/aliases",
            headers=headers,
            json={"endpoint_id": endpoint.json()["id"], "alias": cheap, "model_ref": "private-cheap", "input_price_per_million": 0.02, "output_price_per_million": 0.04},
        )
        assert cheap_alias.status_code == 200
        client.patch("/api/v1/optimizations", headers=headers, json={"default_mode": "max_savings"})
        # "deep" resolves to the strongest (expensive) alias and is a MANAGED selection, so the
        # savings route may move it to the cheap lane; a pinned alias name is always honored.
        payload = {
            "model": "deep",
            "messages": [{"role": "user", "content": "Write a robust Python function to parse invoices, validate totals, produce a concise error report, include edge cases and tests. " * 20}],
            "optimization_overrides": {"preset": "max_savings", "cache_mode": "hybrid"},
        }
        first = client.post("/api/v1/chat/complete", headers=headers, json=payload)
        second = client.post("/api/v1/chat/complete", headers=headers, json=payload)
        assert first.status_code == 200
        assert second.status_code == 200
        first_metrics = first.json()["byte"]["metrics"]
        second_metrics = second.json()["byte"]["metrics"]
        assert first_metrics["selected_alias"] == cheap
        assert first_metrics["quality_fallback_state"] == "efficient_repair"
        assert first_metrics["savings_pct"] >= 25
        assert second_metrics["provider_call_skipped"] is True
        assert second_metrics["response_cache_status"] == "hit"
        assert second_metrics["savings_pct"] == 100.0
        assert [item.get("model_ref") for item in calls] == ["private-cheap", "private-cheap"]


def test_multi_model_route_reuses_verified_cache_across_selected_aliases(monkeypatch: Any) -> None:
    calls: list[str] = []

    async def counted_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        calls.append(str(payload.get("model_ref") or ""))
        return ByteNativeResult(
            content="Byte route-scoped cache answer preserves the same invoice facts and accuracy guard.",
            usage={"prompt_tokens": 26, "completion_tokens": 12},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", counted_complete)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        expensive = f"byte-route-expensive-{uuid4().hex[:8]}"
        cheap = f"byte-route-cheap-{uuid4().hex[:8]}"
        endpoint = client.post(
            "/api/v1/endpoints",
            headers=headers,
            json={"label": f"endpoint-{expensive}", "endpoint_url": "https://provider.byte.test/v1", "secret_key": "secret", "adapter_profile": "byte_compatible"},
        )
        assert endpoint.status_code == 200
        assert client.post("/api/v1/aliases", headers=headers, json={"endpoint_id": endpoint.json()["id"], "alias": expensive, "model_ref": "private-expensive", "input_price_per_million": 8.0, "output_price_per_million": 8.0}).status_code == 200
        assert client.post("/api/v1/aliases", headers=headers, json={"endpoint_id": endpoint.json()["id"], "alias": cheap, "model_ref": "private-cheap", "input_price_per_million": 0.04, "output_price_per_million": 0.08}).status_code == 200
        prompt = "Summarize the stable Byte invoice cache facts and accuracy guard for the customer support runbook."
        first = client.post("/api/v1/chat/complete", headers=headers, json={"model": expensive, "messages": [{"role": "user", "content": prompt}], "optimization_overrides": {"preset": "manual", "routing": False, "verified_reuse": True}})
        # The reuse call rides the MANAGED "deep" selection (strongest = expensive), which the
        # savings route may move to the cheap lane; a pinned alias is served as pinned.
        second = client.post("/api/v1/chat/complete", headers=headers, json={"model": "deep", "messages": [{"role": "user", "content": prompt}], "optimization_overrides": {"preset": "max_savings", "cache_mode": "hybrid"}})
        assert first.status_code == 200
        assert second.status_code == 200
        metrics = second.json()["byte"]["metrics"]
        assert calls == ["private-expensive"]
        assert metrics["selected_alias"] == cheap
        assert metrics["provider_call_skipped"] is True
        assert metrics["response_cache_status"] == "hit"
        assert metrics["semantic_risk_state"] == "safe_route_exact"
        assert metrics["cache_savings_usd"] > 0


def test_rag_budget_tool_gate_and_slo_metrics_are_recorded(monkeypatch: Any) -> None:
    captured: dict[str, Any] = {}

    async def capture_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        captured.update(payload)
        messages = payload.get("messages") or []
        prompt_tokens = max(1, sum(services.approx_tokens(str(item.get("content") or "")) for item in messages))
        return ByteNativeResult(
            content="Byte selected the billing and refund tools from retained retrieval evidence.",
            usage={"prompt_tokens": prompt_tokens, "completion_tokens": 12},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", capture_complete)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name = f"byte-rag-tool-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        key = client.post("/api/v1/keys", headers=headers, json={"name": "runtime"}).json()["key"]
        chunks = [
            {"id": f"chunk-{index}", "source": "billing", "text": ("refund escalation billing policy evidence " * 30) if index < 3 else ("unrelated marketing copy " * 30)}
            for index in range(12)
        ]
        tools = [
            {"type": "function", "function": {"name": f"lookup_{index}", "description": "refund billing policy search" if index in {1, 2, 3} else "unrelated helper"}}
            for index in range(9)
        ]
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": alias_name,
                "messages": [{"role": "user", "content": "Use the refund billing policy evidence and choose the right lookup tool."}],
                "metadata": {"retrieval_chunks": chunks, "rag_max_chunks": 4, "rag_token_budget": 900},
                "tools": tools,
                "tool_choice": "auto",
            },
        )
        assert response.status_code == 200
        request_id = _latest_request_ids(client, headers)[0]
        detail = client.get(f"/api/v1/requests/{request_id}", headers=headers).json()
        # Agentic verbatim: a tool-bearing turn's retrieval is delivered as-is - the
        # budget controller carves out instead of re-ranking the harness's evidence.
        assert detail["rag_budget_status"] == "agentic_carve_out"
        assert detail["retrieval_chunks_before"] == 12
        assert detail["retrieval_chunks_after"] == 12
        assert detail["retrieval_tokens_saved"] == 0
        # Agentic carve-out: a request that sends its own tools with tool_choice auto
        # keeps every tool uncompressed (the gate no longer caps it), so opencode/Cursor/
        # Codex can act on edit/write/bash instead of losing them.
        assert detail["tool_contract_status"] in {"agentic_carve_out", "disabled"}
        assert detail["tools_before"] == 9
        assert detail["tools_after"] == 9
        assert detail["schema_tokens_avoided"] == 0
        assert detail["slo_class"] == "interactive"
        assert detail["action_router_state"] == "active"
        assert "rag_budget_controller" in detail["activated_actions"]
        assert "tool_contract_gate" not in detail["activated_actions"]
        assert detail["long_context_policy"] == "retrieval_budgeted"
        assert detail["activated_cost_delta"]["projected_tokens_saved"] > 0
        assert len(captured.get("tools") or []) == 9


def test_batch_job_runs_through_same_request_ledger(monkeypatch: Any) -> None:
    monkeypatch.setattr(services, "native_complete", _fake_complete)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name = f"byte-batch-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        response = client.post(
            "/api/v1/batch/jobs",
            headers=headers,
            json={
                "model": alias_name,
                "messages": [{"role": "user", "content": "Summarize the queued Byte handoff."}],
                "metadata": {"context_kind": "chat"},
                "auto_start": True,
            },
        )
        assert response.status_code == 200
        job = response.json()["job"]
        assert job["status"] == "completed"
        assert job["request_id"]
        detail = client.get(f"/api/v1/requests/{job['request_id']}", headers=headers).json()
        assert detail["batch_job_id"] == job["id"]
        assert detail["slo_class"] == "batch"
        assert detail["savings_ledger_state"] in {"measured", "no_opportunity", "signed_win", "signed_negative"}


def test_deep_context_skips_small_prompts_without_fake_savings(monkeypatch: Any) -> None:
    monkeypatch.setattr(services, "native_complete", _fake_complete)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name = f"byte-deep-small-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "> chat_", "mode": "chat"})
        response = client.post(
            f"/api/v1/chat/sessions/{session.json()['id']}/send",
            headers=headers,
            json={"content": "Hello", "model": alias_name, "optimization_overrides": {"preset": "manual", "deep_context": True, "verified_reuse": False}},
        )
        assert response.status_code == 200
        metrics = response.json()["metrics"]
        assert metrics["deep_context_status"] == "disabled"
        assert metrics["deep_context_tokens_saved"] == 0
        assert metrics["deep_context_chunks_selected"] == 0


def test_setup_auto_layer_enables_without_customer_fields() -> None:
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        patch = client.patch("/api/v1/optimizations", headers=headers, json={"rag_budget_controller": False})
        assert patch.status_code == 200
        assert patch.json()["settings"]["rag_budget_controller"] is False

        setup = client.post("/api/v1/optimizations/setup", headers=headers, json={"key": "rag_budget_controller"})
        assert setup.status_code == 200
        body = setup.json()
        assert body["status"] == "configured"
        assert body["overview"]["settings"]["rag_budget_controller"] is True
        card = next(item for item in body["overview"]["cards"] if item["key"] == "rag_budget_controller")
        assert card["setup"]["required"] is False


def test_setup_provider_fallback_creates_org_scoped_backup_profile() -> None:
    with TestClient(create_app()) as client:
        headers_a, _ = _signup(client)
        headers_b, _ = _signup(client)

        setup = client.post(
            "/api/v1/optimizations/setup",
            headers=headers_a,
            json={
                "key": "provider_fallback",
                "api_key": "backup-secret",
                "provider_base_url": "https://backup.byte.test/v1",
                "model_ref": "backup-model",
                "adapter_profile": "byte_compatible",
            },
        )
        assert setup.status_code == 200
        body = setup.json()
        assert body["overview"]["settings"]["provider_fallback"] is True
        assert "provider_fallback" not in {item["key"] for item in body["overview"]["cards"]}

        other_org = client.get("/api/v1/optimizations", headers=headers_b)
        assert other_org.status_code == 200
        assert other_org.json()["settings"]["provider_fallback"] is True


def test_setup_managed_sandbox_stores_verified_endpoint(monkeypatch: Any) -> None:
    async def fake_runtimes(self: Any) -> list[dict[str, Any]]:
        return [{"language": "python", "version": "3.11", "aliases": ["python3"]}]

    monkeypatch.setattr(services.ByteSandboxClient, "runtimes", fake_runtimes)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        setup = client.post(
            "/api/v1/optimizations/setup",
            headers=headers,
            json={"key": "managed_sandbox", "sandbox_url": "https://execute.byte.test"},
        )
        assert setup.status_code == 200
        body = setup.json()
        assert body["overview"]["settings"]["managed_sandbox"] is True
        assert body["overview"]["settings"]["managed_sandbox_configured"] is True
        assert "managed_sandbox" not in {item["key"] for item in body["overview"]["cards"]}


def test_benchmark_returns_honest_setup_state_and_measured_result(monkeypatch: Any) -> None:
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        empty = client.post("/api/v1/optimizations/benchmark", headers=headers, json={"suite": "client_smoke"})
        assert empty.status_code == 200
        assert empty.json()["status"] == "needs_setup"
        assert empty.json()["metrics"]["gate_status"] == "needs_setup"
        assert empty.json()["metrics"]["setup_requirements"]["same_model"] == ["one enabled priced model"]
        assert len(empty.json()["metrics"]["scenario_results"]) == 6
        assert {item["status"] for item in empty.json()["metrics"]["scenario_results"]} == {"needs_setup"}
        assert {item["execution_mode"] for item in empty.json().get("preset_mode_gates", [])} == set()

    monkeypatch.setattr(services, "native_complete", _fake_complete)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name = f"byte-bench-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        measured = client.post("/api/v1/optimizations/benchmark", headers=headers, json={"suite": "client_smoke", "sample_prompts": ["Measure Byte savings on this long prompt with repeated repeated repeated context."]})
        assert measured.status_code == 200
        body = measured.json()
        assert body["status"] in {"passed", "failed_gate"}
        assert body["sample_count"] >= 90
        assert body["metrics"]["targets"]["cost_reduction_pct"] == 25.0
        assert body["metrics"]["targets"]["latency_reduction_pct"] == 20.0
        assert body["metrics"]["targets"]["accuracy_lift_pct"] == 20.0
        assert body["metrics"]["same_model"] == "matrix"
        assert len(body["metrics"]["scenario_results"]) == 6
        assert any(item["same_model"] is True for item in body["metrics"]["scenario_results"])
        assert any(item["same_model"] is False for item in body["metrics"]["scenario_results"])
        assert "family_results" in body["metrics"]
        assert "no_opportunity_count" in body["metrics"]

        listing = client.get("/api/v1/optimizations/benchmarks", headers=headers)
        assert listing.status_code == 200
        assert listing.json()["benchmarks"][0]["status"] in {"passed", "failed_gate"}


def test_benchmark_out_accepts_legacy_runtime_savings_fields() -> None:
    body = _benchmark_out(
        SimpleNamespace(
            id=1,
            suite="client_smoke",
            status="passed",
            mode="balanced",
            sample_count=3,
            model_alias="byte-a",
            baseline_alias="byte-a",
            byte_alias="byte-a",
            cost_delta_usd=-0.01,
            latency_delta_ms=-100,
            ttft_delta_ms=-10,
            tokens_saved=42,
            cached_input_tokens=12,
            fallback_attempts=0,
            quality_guard_state="quality_held",
            dominance_status="dominant",
            metrics_json=json.dumps({"single_model_savings_usd": 0.01, "routing_savings_usd": 0.004}),
            created_at="2026-05-11T00:00:00+00:00",
        )
    )
    assert body["same_model_savings_usd"] == 0.01
    assert body["multi_model_savings_usd"] == 0.004


def test_optimization_profile_returns_stage_and_dominance_summaries(monkeypatch: Any) -> None:
    monkeypatch.setattr(services, "native_complete", _fake_complete)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias_name = f"byte-profile-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "> chat_", "mode": "chat"})
        response = client.post(
            f"/api/v1/chat/sessions/{session.json()['id']}/send",
            headers=headers,
            json={"content": "Profile Byte stage timings for this concise request.", "model": alias_name},
        )
        assert response.status_code == 200
        assert response.json()["metrics"]["quality_guard_state"] in {"quality_held", "review", "failed_guard", "not_measured"}

        profile = client.get("/api/v1/optimizations/profile", headers=headers)
        assert profile.status_code == 200
        body = profile.json()
        assert body["sample_count"] >= 1
        assert "total_ms" in body["stage_summary"]
        assert body["dominance_counts"]
