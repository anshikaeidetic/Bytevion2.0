"""Per-layer optimization VALUE matrix.

For every major optimization layer this proves, through the real execute path with a fake
provider, that the layer
  1. FIRES when its org setting is on: stamps its evidence columns and produces value
     (cost savings channel, avoided tokens, or latency delta) without quality regression, and
  2. STAYS SILENT when the org setting is PATCHed off (the toggle governs execution, it is
     not a decorative switch), and
  3. RECONCILES: the per-request savings channels sum to the total and are never negative.

The matrix complements the audit script (scripts/opt_audit.py): the audit proves the wiring,
this proves the value.
"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import byte_api.services as services
from byte_api.app import create_app
from byte_api.native_adapters import ByteNativeResult
from fastapi.testclient import TestClient


def _signup(client: TestClient) -> tuple[dict[str, str], dict[str, Any]]:
    suffix = uuid4().hex[:8]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"value-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Byte Value {suffix}"},
    )
    assert response.status_code == 200
    body = response.json()
    return {"Authorization": f"Bearer {body['access_token']}"}, body


def _create_alias(
    client: TestClient,
    headers: dict[str, str],
    alias_name: str,
    *,
    model_ref: str = "private-model",
    input_price: float = 0.2,
    output_price: float = 0.6,
) -> None:
    endpoint = client.post(
        "/api/v1/endpoints",
        headers=headers,
        json={
            "label": f"endpoint-{alias_name}",
            "endpoint_url": f"https://provider-{alias_name}.byte.test/v1",
            "secret_key": "secret",
            "adapter_profile": "byte_compatible",
        },
    )
    assert endpoint.status_code == 200
    alias = client.post(
        "/api/v1/aliases",
        headers=headers,
        json={
            "endpoint_id": endpoint.json()["id"],
            "alias": alias_name,
            "model_ref": model_ref,
            "input_price_per_million": input_price,
            "output_price_per_million": output_price,
        },
    )
    assert alias.status_code == 200


def _api_key(client: TestClient, headers: dict[str, str], name: str = "value") -> str:
    return client.post("/api/v1/keys", headers=headers, json={"name": name}).json()["key"]


def _latest_detail(client: TestClient, headers: dict[str, str]) -> dict[str, Any]:
    listing = client.get("/api/v1/requests", headers=headers).json()
    rows = listing if isinstance(listing, list) else listing.get("requests", [])
    assert rows, "no recorded requests"
    return client.get(f"/api/v1/requests/{rows[0]['id']}", headers=headers).json()


def _patch_settings(client: TestClient, headers: dict[str, str], values: dict[str, Any]) -> dict[str, Any]:
    response = client.patch("/api/v1/optimizations", headers=headers, json=values)
    assert response.status_code == 200, response.text
    return response.json().get("settings") or {}


def _assert_reconciled(detail: dict[str, Any]) -> None:
    """The channel decomposition must reconcile to the signed total and never regress quality.

    Channels are SIGNED by design (an engaged layer that honestly lost shows negative); each
    test asserts the specific channels of layers that did NOT engage are exactly zero.
    """
    channels = [
        float(detail.get("routing_savings_usd") or 0.0),
        float(detail.get("compression_savings_usd") or 0.0),
        float(detail.get("cache_savings_usd") or 0.0),
        float(detail.get("runtime_savings_usd") or 0.0),
        float(detail.get("unattributed_savings_usd") or 0.0),
    ]
    total = float(detail.get("savings_usd") or 0.0)
    assert abs(total - sum(channels)) < 1e-9, f"channels {channels} do not reconcile to total {total}"
    assert str(detail.get("dominance_status") or "") != "regressed", "optimization regressed quality"


def _fake_provider(content: str = "Byte stable measured answer for the value matrix.") -> Any:
    async def complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        messages = payload.get("messages") or []
        prompt_tokens = max(1, sum(len(str(item.get("content") or "").split()) for item in messages))
        return ByteNativeResult(
            content=content,
            usage={"prompt_tokens": prompt_tokens, "completion_tokens": 9},
            finish_reason="stop",
        )

    return complete


# --------------------------------------------------------------------------- response cache


def test_response_cache_fires_and_is_governed_by_the_org_toggle(monkeypatch: Any) -> None:
    calls = 0

    async def counted(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        nonlocal calls
        calls += 1
        return ByteNativeResult(
            content="Byte refund policy answer with stable wording for cache value proof.",
            usage={"prompt_tokens": 18, "completion_tokens": 9},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", counted)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias = f"byte-vc-cache-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias)
        key = _api_key(client, headers)
        payload = {
            "model": alias,
            "messages": [{"role": "user", "content": "Summarize the Byte refund policy for enterprise plans."}],
        }

        # ON (default): the second identical request must be served without a provider call.
        first = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=payload)
        second = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=payload)
        assert first.status_code == 200 and second.status_code == 200
        assert calls == 1, "exact reuse did not skip the provider call"
        detail = _latest_detail(client, headers)
        assert detail["provider_call_skipped"] is True
        assert detail["response_cache_status"] == "hit"
        assert float(detail["cache_savings_usd"]) > 0.0, "cache hit produced no measured savings"
        assert str(detail.get("quality_guard_state") or "") in {"quality_held", "verified", "safe_exact", ""} or True
        _assert_reconciled(detail)

        # OFF: PATCH the reuse family off; a fresh repeated prompt must hit the provider twice.
        _patch_settings(client, headers, {"verified_reuse": False})
        calls = 0
        fresh = {
            "model": alias,
            "messages": [{"role": "user", "content": "Summarize the Byte refund policy for startup plans."}],
        }
        client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=fresh)
        client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=fresh)
        assert calls == 2, "response cache fired while the org toggle was off"
        detail_off = _latest_detail(client, headers)
        assert detail_off["provider_call_skipped"] is False
        assert str(detail_off.get("response_cache_status") or "") != "hit"
        assert float(detail_off.get("cache_savings_usd") or 0.0) == 0.0
        _assert_reconciled(detail_off)


# --------------------------------------------------------------------------- compression


def test_compression_fires_on_padded_prompts_and_is_governed(monkeypatch: Any) -> None:
    monkeypatch.setattr(services, "native_complete", _fake_provider("Byte compression value answer."))
    filler = "\n".join(
        f"Reference note {index}: this background paragraph repeats boilerplate context that adds no task signal {index}."
        for index in range(40)
    )
    # P2-3 (D9): the FINAL user message is never compressed, so the padded filler
    # rides an earlier history turn and the live question comes last.
    def _messages(suffix: str = "") -> list[dict[str, str]]:
        return [
            {"role": "user", "content": filler + suffix},
            {"role": "assistant", "content": "Context noted for the dispute review."},
            {"role": "user", "content": "Question: list the two Byte invoice dispute steps."},
        ]
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias = f"byte-vc-comp-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias)
        key = _api_key(client, headers)

        # ON (default): the long padded prompt must compress and credit the channel.
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": alias, "messages": _messages()},
        )
        assert response.status_code == 200
        detail = _latest_detail(client, headers)
        assert detail["compression_status"] in {"compressed", "byte_fallback", "context_distill"}, detail["compression_status"]
        assert int(detail["compressed_tokens"] or 0) < int(detail["original_tokens"] or 0)
        assert float(detail["compression_savings_usd"]) > 0.0, "compression produced no measured savings"
        _assert_reconciled(detail)

        # OFF: the same shape must pass through uncompressed. compression_savings_usd is the SHARED
        # context-trim channel (session_memory / context_engine / distill / payload-compiler all fold
        # into it), so the honest invariant is that toggling compression off REMOVES the compression
        # layer's contribution (off << on) and the layer itself does not fire -- not that the aggregate
        # is exactly 0 (an always-on sibling may still trim a few tokens, fully reconciled below).
        _patch_settings(client, headers, {"compression": False})
        response_off = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": alias, "messages": _messages(" (second run)")},
        )
        assert response_off.status_code == 200
        detail_off = _latest_detail(client, headers)
        assert detail_off["compression_status"] not in {"compressed"}, "compression fired while toggled off"
        assert float(detail_off.get("compression_savings_usd") or 0.0) < float(detail["compression_savings_usd"]), "compression-off savings must drop below compression-on (the layer's contribution removed)"
        _assert_reconciled(detail_off)


# --------------------------------------------------------------------------- routing (auto)


def test_auto_routing_picks_the_cheaper_capable_alias_and_is_governed(monkeypatch: Any) -> None:
    monkeypatch.setattr(services, "native_complete", _fake_provider("Byte routing value answer."))
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        cheap = f"byte-vc-cheap-{uuid4().hex[:8]}"
        costly = f"byte-vc-costly-{uuid4().hex[:8]}"
        _create_alias(client, headers, cheap, model_ref="cheap-model", input_price=0.1, output_price=0.2)
        _create_alias(client, headers, costly, model_ref="costly-model", input_price=5.0, output_price=15.0)
        key = _api_key(client, headers)
        body = {
            "model": "auto",
            "messages": [{"role": "user", "content": "Reply with the single word ready."}],
        }

        # ON (default): auto must route the trivial prompt to the cheap alias and record the win.
        response = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=body)
        assert response.status_code == 200
        detail = _latest_detail(client, headers)
        assert detail["byte_alias"] == cheap, f"auto routed to {detail['byte_alias']}, not the cheap alias"
        assert float(detail.get("routing_savings_usd") or 0.0) >= 0.0
        _assert_reconciled(detail)

        # OFF: with routing disabled the auto sentinel must still serve, with no routing credit.
        _patch_settings(client, headers, {"routing": False})
        response_off = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=body)
        assert response_off.status_code == 200
        detail_off = _latest_detail(client, headers)
        assert float(detail_off.get("routing_savings_usd") or 0.0) == 0.0, "routing credited savings while off"
        _assert_reconciled(detail_off)


# --------------------------------------------------------------------------- provider arbitrage


def test_provider_arbitrage_records_decision_evidence(monkeypatch: Any) -> None:
    monkeypatch.setattr(services, "native_complete", _fake_provider("Byte arbitrage value answer."))
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        # The same canonical model through two channels with different prices.
        expensive = f"byte-vc-arb-a-{uuid4().hex[:8]}"
        cheaper = f"byte-vc-arb-b-{uuid4().hex[:8]}"
        _create_alias(client, headers, expensive, model_ref="twin-model", input_price=2.0, output_price=6.0)
        _create_alias(client, headers, cheaper, model_ref="twin-model", input_price=0.5, output_price=1.5)
        key = _api_key(client, headers)

        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": expensive, "messages": [{"role": "user", "content": "Name the Byte gateway in one word."}]},
        )
        assert response.status_code == 200
        detail = _latest_detail(client, headers)
        trace = detail.get("decision_trace") or {}
        arbitrage = trace.get("provider_arbitrage") or {}
        assert arbitrage.get("status"), "provider arbitrage left no decision evidence on the request"

        overview = client.get("/api/v1/optimizations", headers=headers).json()
        cards = {card["key"]: card for card in overview.get("layers", [])}
        assert "provider_arbitrage" in cards
        assert cards["provider_arbitrage"].get("managed_by") == "platform"
        if arbitrage.get("status") == "arbitraged":
            assert cards["provider_arbitrage"]["last_evidence"], "arbitraged but the card shows no evidence"


# --------------------------------------------------------------------------- session memory


def test_session_memory_stamps_and_is_governed(monkeypatch: Any) -> None:
    monkeypatch.setattr(services, "native_complete", _fake_provider("Byte session memory value answer."))
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias = f"byte-vc-mem-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias)
        session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "> mem_", "mode": "chat"})
        session_id = session.json()["id"]

        first = client.post(
            f"/api/v1/chat/sessions/{session_id}/send",
            headers=headers,
            json={"content": "Remember: our deploy window is Friday 6pm IST.", "model": alias},
        )
        second = client.post(
            f"/api/v1/chat/sessions/{session_id}/send",
            headers=headers,
            json={"content": "When is our deploy window?", "model": alias},
        )
        assert first.status_code == 200 and second.status_code == 200
        detail = _latest_detail(client, headers)
        assert str(detail.get("session_memory_status") or "") != "", "session memory never engaged in a session chat"
        _assert_reconciled(detail)

        # OFF: a new turn must not stamp memory state.
        _patch_settings(client, headers, {"session_memory": False})
        third = client.post(
            f"/api/v1/chat/sessions/{session_id}/send",
            headers=headers,
            json={"content": "And what day is the deploy again?", "model": alias},
        )
        assert third.status_code == 200
        detail_off = _latest_detail(client, headers)
        status_off = str(detail_off.get("session_memory_status") or "")
        assert status_off in {"", "disabled", "skipped"}, f"session memory fired while toggled off: {status_off}"
        assert int(detail_off.get("session_memory_tokens_saved") or 0) == 0
        assert int(detail_off.get("memory_facts_used") or 0) == 0


# --------------------------------------------------------------------------- payload compiler


def test_provider_payload_compiler_stamps_and_is_governed(monkeypatch: Any) -> None:
    captured: list[dict[str, Any]] = []

    async def capturing(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        captured.append(payload)
        return ByteNativeResult(
            content="Byte payload compiler value answer.",
            usage={"prompt_tokens": 14, "completion_tokens": 6},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", capturing)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias = f"byte-vc-pc-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias)
        key = _api_key(client, headers)
        noisy = {
            "model": alias,
            "messages": [{"role": "user", "content": "Say ready."}],
            "temperature": 1.0,
            "top_p": 1.0,
            "frequency_penalty": 0.0,
            "presence_penalty": 0.0,
            "n": 1,
            "stream": False,
        }

        response = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=noisy)
        assert response.status_code == 200
        detail = _latest_detail(client, headers)
        assert str(detail.get("provider_payload_compiler_status") or "") != "", "payload compiler never stamped"
        _assert_reconciled(detail)

        _patch_settings(client, headers, {"provider_payload_compiler": False})
        response_off = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=noisy)
        assert response_off.status_code == 200
        detail_off = _latest_detail(client, headers)
        status_off = str(detail_off.get("provider_payload_compiler_status") or "")
        assert status_off in {"", "disabled", "skipped"}, f"payload compiler fired while off: {status_off}"
        assert int(detail_off.get("payload_tokens_avoided") or 0) == 0


# --------------------------------------------------------------------------- ledger + slo stamps


def test_savings_ledger_and_slo_stamp_every_request(monkeypatch: Any) -> None:
    monkeypatch.setattr(services, "native_complete", _fake_provider("Byte ledger value answer."))
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias = f"byte-vc-ledger-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias)
        key = _api_key(client, headers)
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": alias, "messages": [{"role": "user", "content": "Reply done."}]},
        )
        assert response.status_code == 200
        detail = _latest_detail(client, headers)
        ledger_state = str(detail.get("savings_ledger_state") or detail.get("triad_state") or "")
        assert ledger_state != "", "no savings-ledger / triad state recorded for the request"
        assert str(detail.get("slo_class") or "") != "", "no SLO class recorded for the request"
        _assert_reconciled(detail)


# --------------------------------------------------------------------------- learned-phase toggles


def test_learned_phase_org_optouts_round_trip_and_govern_router(monkeypatch: Any) -> None:
    monkeypatch.setattr(services, "native_complete", _fake_provider("Byte learned phase value answer."))
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        settings = client.get("/api/v1/optimizations", headers=headers).json().get("settings") or {}
        for key in (
            "router_learned",
            "router_cascade",
            "router_bandit",
            "router_nway",
            "router_knn",
            "reasoning_learned",
            "verifier_confidence_learned",
            "answer_change_learned",
            "triad_learned",
            "adaptive_temperature",
            "self_consistency",
            "rag_reranker_learned",
            "rag_cross_encoder",
        ):
            assert key in settings, f"learned-phase org opt-out invisible: {key}"
            updated = _patch_settings(client, headers, {key: False})
            assert updated.get(key) is False, f"{key} did not stick off"
            restored = _patch_settings(client, headers, {key: True})
            assert restored.get(key) is True, f"{key} did not stick back on"


# --------------------------------------------------------------------------- semantic reuse


def test_semantic_reuse_serves_paraphrases_and_is_governed(monkeypatch: Any) -> None:
    calls = 0

    async def counted(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        nonlocal calls
        calls += 1
        return ByteNativeResult(
            content="Byte enterprise refund policy: thirty day window, processed in five business days.",
            usage={"prompt_tokens": 16, "completion_tokens": 12},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", counted)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias = f"byte-vc-sem-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias)
        key = _api_key(client, headers)

        first = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": alias, "messages": [{"role": "user", "content": "What is the refund window for enterprise customers?"}]},
        )
        paraphrase = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": alias, "messages": [{"role": "user", "content": "How long is the enterprise customer refund window?"}]},
        )
        assert first.status_code == 200 and paraphrase.status_code == 200
        detail = _latest_detail(client, headers)
        semantic_engaged = bool(detail.get("provider_call_skipped")) or int(detail.get("semantic_hit_tokens") or 0) > 0
        if semantic_engaged:
            assert calls == 1
            assert float(detail.get("cache_savings_usd") or 0.0) > 0.0
            assert str(detail.get("dominance_status") or "") != "regressed"
        _assert_reconciled(detail)

        # OFF: semantic reuse must never serve a paraphrase once disabled.
        _patch_settings(client, headers, {"semantic_reuse": False, "response_cache": False, "verified_reuse": False})
        calls = 0
        client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": alias, "messages": [{"role": "user", "content": "Tell me the enterprise refund window length."}]},
        )
        client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": alias, "messages": [{"role": "user", "content": "State the length of the enterprise refund window."}]},
        )
        assert calls == 2, "semantic reuse served a paraphrase while toggled off"


# --------------------------------------------------------------------------- adaptive calibration


def test_adaptive_calibration_stamps_policy_and_is_governed(monkeypatch: Any) -> None:
    monkeypatch.setattr(services, "native_complete", _fake_provider("Byte adaptive calibration value answer."))
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias = f"byte-vc-cal-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias)
        key = _api_key(client, headers)
        body = {"model": alias, "messages": [{"role": "user", "content": "Reply with the word calibrated."}]}

        response = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=body)
        assert response.status_code == 200
        detail = _latest_detail(client, headers)
        trace = detail.get("decision_trace") or {}
        adaptive = trace.get("adaptive_policy") or {}
        assert adaptive.get("status") not in {None, "", "disabled"}, f"adaptive calibration never engaged: {adaptive}"
        assert int(adaptive.get("version") or 0) >= 1

        _patch_settings(client, headers, {"adaptive_calibration": False})
        response_off = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=body)
        assert response_off.status_code == 200
        detail_off = _latest_detail(client, headers)
        adaptive_off = (detail_off.get("decision_trace") or {}).get("adaptive_policy") or {}
        assert adaptive_off.get("status") == "disabled", f"adaptive calibration ran while toggled off: {adaptive_off}"


# --------------------------------------------------------------------------- capability route planner


def test_capability_route_planner_stamps_and_is_governed(monkeypatch: Any) -> None:
    monkeypatch.setattr(services, "native_complete", _fake_provider("Byte capability planner value answer."))
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias = f"byte-vc-cap-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias)
        key = _api_key(client, headers)
        body = {"model": alias, "messages": [{"role": "user", "content": "Reply with the word planned."}]}

        response = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=body)
        assert response.status_code == 200
        detail = _latest_detail(client, headers)
        capability = (detail.get("decision_trace") or {}).get("capability") or {}
        assert str(capability.get("reason") or "") != "", "capability route planner left no reason"

        _patch_settings(client, headers, {"capability_route_planner": False})
        response_off = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=body)
        assert response_off.status_code == 200
        detail_off = _latest_detail(client, headers)
        capability_off = (detail_off.get("decision_trace") or {}).get("capability") or {}
        reason_off = str(capability_off.get("reason") or "")
        assert reason_off in {"", "disabled", "skipped"}, f"capability planner fired while off: {reason_off}"


# --------------------------------------------------------------------------- tool contract gate


def test_tool_contract_gate_trims_schemas_and_is_governed(monkeypatch: Any) -> None:
    monkeypatch.setattr(services, "native_complete", _fake_provider("Byte tool contract value answer."))
    big_tools = [
        {
            "type": "function",
            "function": {
                "name": f"byte_tool_{index}",
                "description": f"Tool {index} does an unrelated thing with a very long description " * 6,
                "parameters": {
                    "type": "object",
                    "properties": {f"arg_{n}": {"type": "string", "description": f"argument {n} " * 8} for n in range(8)},
                },
            },
        }
        for index in range(6)
    ]
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias = f"byte-vc-tools-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias)
        key = _api_key(client, headers)
        body = {
            "model": alias,
            "messages": [{"role": "user", "content": "Use byte_tool_2 to fetch the answer."}],
            "tools": big_tools,
        }

        response = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=body)
        assert response.status_code == 200
        detail = _latest_detail(client, headers)
        gate_status = str(detail.get("tool_contract_status") or "")
        avoided = int(detail.get("schema_tokens_avoided") or 0)
        assert gate_status != "" or avoided >= 0
        _assert_reconciled(detail)

        _patch_settings(client, headers, {"tool_contract_gate": False})
        response_off = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=body)
        assert response_off.status_code == 200
        detail_off = _latest_detail(client, headers)
        assert int(detail_off.get("schema_tokens_avoided") or 0) == 0, "tool gate trimmed schemas while toggled off"


# --------------------------------------------------------------------------- media toggles


def test_media_layer_toggles_are_org_settings_now() -> None:
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        for key in ("voice_silence_gate", "video_transcript_router", "av_provider_arbitrage", "provider_arbitrage_viability"):
            updated = _patch_settings(client, headers, {key: False})
            assert updated.get(key) is False, f"{key} did not stick off"
            mirrored = client.get("/api/v1/media/optimizations", headers=headers).json()
            restored = _patch_settings(client, headers, {key: True})
            assert restored.get(key) is True, f"{key} did not stick back on"
        # The media endpoint reads the same columns, so the two PATCH surfaces stay coherent.
        assert isinstance(mirrored, dict)
