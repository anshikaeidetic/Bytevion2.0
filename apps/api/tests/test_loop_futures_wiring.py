"""Loop Short-Circuit + Conversation Futures — wiring proofs through the real execute path."""

from __future__ import annotations

import json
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
        json={"email": f"fut-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Byte Fut {suffix}"},
    )
    assert response.status_code == 200
    body = response.json()
    return {"Authorization": f"Bearer {body['access_token']}"}, body


def _create_alias(client: TestClient, headers: dict[str, str], alias_name: str) -> None:
    endpoint = client.post(
        "/api/v1/endpoints",
        headers=headers,
        json={"label": f"endpoint-{alias_name}", "endpoint_url": f"https://provider-{alias_name}.byte.test/v1", "secret_key": "secret", "adapter_profile": "byte_compatible"},
    )
    assert endpoint.status_code == 200
    alias = client.post(
        "/api/v1/aliases",
        headers=headers,
        json={"endpoint_id": endpoint.json()["id"], "alias": alias_name, "model_ref": "private-model", "input_price_per_million": 3.0, "output_price_per_million": 15.0},
    )
    assert alias.status_code == 200


def _api_key(client: TestClient, headers: dict[str, str]) -> str:
    return client.post("/api/v1/keys", headers=headers, json={"name": "fut"}).json()["key"]


def test_loop_short_circuit_satisfies_deterministic_tool_calls_gateway_side(monkeypatch: Any) -> None:
    """An opted-in harness never sees a deterministic tool call the gateway can answer from a
    fresh binding: the loop continues gateway-side and only the final answer travels back."""

    provider_payloads: list[dict[str, Any]] = []

    async def provider(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        provider_payloads.append(json.loads(json.dumps(payload, default=str)))
        text = "\n".join(str(m.get("content") or "") for m in payload.get("messages", []) if isinstance(m, dict))
        if '{"rows": 42}' in text:
            return ByteNativeResult(content="The transform yields 42 rows.", usage={"prompt_tokens": 300, "completion_tokens": 16}, finish_reason="stop")
        return ByteNativeResult(
            content="",
            usage={"prompt_tokens": 200, "completion_tokens": 14},
            finish_reason="tool_calls",
            tool_calls=[{"id": "d1", "type": "function", "function": {"name": "json.transform", "arguments": json.dumps({"spec": "count rows"})}}],
        )

    monkeypatch.setattr(services, "native_complete", provider)
    monkeypatch.setenv("BYTE_LOOP_SHORT_CIRCUIT_MODE", "active")
    services.get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            headers, auth = _signup(client)
            alias = f"byte-sc-{uuid4().hex[:8]}"
            _create_alias(client, headers, alias)
            key = _api_key(client, headers)
            org_id = int(auth["org"]["id"])

            from byte_tool_cache import record_tool_result

            record_tool_result("json.transform", {"spec": "count rows"}, '{"rows": 42}', org_id=org_id)

            tools = [{"type": "function", "function": {"name": "json.transform", "description": "Transform JSON deterministically", "parameters": {"type": "object", "properties": {"spec": {"type": "string"}}}}}]
            response = client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={
                    "model": alias,
                    "messages": [{"role": "user", "content": "How many rows does the byte ledger export contain after the transform?"}],
                    "tools": tools,
                    "tool_choice": "auto",
                    "metadata": {"byte_loop": "gateway"},
                },
            )
            assert response.status_code == 200
            body = response.json()["choices"][0]["message"]
            assert not body.get("tool_calls"), "the satisfied tool call must never reach the harness"
            assert "42 rows" in str(body.get("content") or "")
            assert len(provider_payloads) == 2, "the loop must continue gateway-side"
            tool_turn = next(m for m in provider_payloads[1]["messages"] if isinstance(m, dict) and str(m.get("role")) == "tool")
            assert '{"rows": 42}' in str(tool_turn.get("content"))
            listing = client.get("/api/v1/requests", headers=headers).json()
            rows = listing if isinstance(listing, list) else listing.get("requests", [])
            trace = client.get(f"/api/v1/requests/{rows[0]['id']}", headers=headers).json().get("decision_trace") or {}
            loop_trace = trace.get("loop_trace") or []
            assert loop_trace and loop_trace[0]["satisfied"][0]["source"] == "tool_result_cache"
    finally:
        services.get_settings.cache_clear()


def test_loop_short_circuit_requires_opt_in(monkeypatch: Any) -> None:
    async def provider(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        return ByteNativeResult(
            content="",
            usage={"prompt_tokens": 200, "completion_tokens": 14},
            finish_reason="tool_calls",
            tool_calls=[{"id": "d1", "type": "function", "function": {"name": "json.transform", "arguments": json.dumps({"spec": "count rows"})}}],
        )

    monkeypatch.setattr(services, "native_complete", provider)
    monkeypatch.setenv("BYTE_LOOP_SHORT_CIRCUIT_MODE", "active")
    services.get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            headers, auth = _signup(client)
            alias = f"byte-sc-{uuid4().hex[:8]}"
            _create_alias(client, headers, alias)
            key = _api_key(client, headers)
            from byte_tool_cache import record_tool_result

            record_tool_result("json.transform", {"spec": "count rows"}, '{"rows": 42}', org_id=int(auth["org"]["id"]))
            tools = [{"type": "function", "function": {"name": "json.transform", "description": "Transform JSON", "parameters": {"type": "object", "properties": {"spec": {"type": "string"}}}}}]
            response = client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={"model": alias, "messages": [{"role": "user", "content": "How many rows does the byte ledger export contain after the transform?"}], "tools": tools, "tool_choice": "auto"},
            )
            assert response.status_code == 200
            body = response.json()["choices"][0]["message"]
            assert body.get("tool_calls"), "without opt-in the tool call must reach the harness"
    finally:
        services.get_settings.cache_clear()


LEDGER_PROMPT = "Walk me through how the Byte savings ledger reconciles the channel split for a production gateway request"
LEDGER_ANSWER = " ".join(
    f"Reconciliation step {index}: the ledger verifies the signed channel delta against the counterfactual mixture."
    for index in range(30)
)
FOLLOW_UP_ANSWER = " ".join(
    f"Deeper detail {index}: each channel entry carries its own measured evidence column."
    for index in range(30)
)


def test_futures_speculates_dominant_continuation_and_salvage_serves_it(monkeypatch: Any) -> None:
    """The full circle: the transition model learns a dominant follow-up, the gateway
    pre-generates it under budget, and the user's actual follow-up is served through the salvage
    verification lane without a fresh generation."""

    calls = {"generation": 0, "speculation": 0, "salvage": 0}

    async def provider(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        text = "\n".join(str(m.get("content") or "") for m in payload.get("messages", []) if isinstance(m, dict))
        if "BYTE-DRAFT-BEGIN" in text:
            calls["salvage"] += 1
            return ByteNativeResult(content="BYTE-SALVAGE: VALID", usage={"prompt_tokens": 500, "completion_tokens": 6}, finish_reason="stop")
        if text.rstrip().endswith("Explain that in more detail."):
            calls["speculation"] += 1
            return ByteNativeResult(content=FOLLOW_UP_ANSWER, usage={"prompt_tokens": 200, "completion_tokens": 280}, finish_reason="stop")
        calls["generation"] += 1
        return ByteNativeResult(content=LEDGER_ANSWER, usage={"prompt_tokens": 60, "completion_tokens": 300}, finish_reason="stop")

    monkeypatch.setattr(services, "native_complete", provider)
    monkeypatch.setenv("BYTE_CONVERSATION_FUTURES_MODE", "active")
    monkeypatch.setenv("BYTE_FUTURES_INLINE", "1")
    monkeypatch.setenv("BYTE_SALVAGE_MODE", "active")
    monkeypatch.setenv("BYTE_FUTURES_MIN_TRANSITION_COUNT", "3")
    monkeypatch.setenv("BYTE_FUTURES_MIN_TRANSITION_SHARE", "0.5")
    services.get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            headers, auth = _signup(client)
            alias = f"byte-fut-{uuid4().hex[:8]}"
            _create_alias(client, headers, alias)
            key = _api_key(client, headers)

            # Teach the transition model: three sessions ask the ledger question then follow up.
            for round_index in range(3):
                session_id = f"learn-{round_index}-{uuid4().hex[:4]}"
                first = client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={"model": alias, "messages": [{"role": "user", "content": f"{LEDGER_PROMPT} variant {round_index}."}], "metadata": {"byte_session": session_id}},
                )
                assert first.status_code == 200
                follow = client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={
                        "model": alias,
                        "messages": [
                            {"role": "user", "content": f"{LEDGER_PROMPT} variant {round_index}."},
                            {"role": "assistant", "content": LEDGER_ANSWER},
                            {"role": "user", "content": "Explain that in more detail."},
                        ],
                        "metadata": {"byte_session": session_id},
                    },
                )
                assert follow.status_code == 200

            # The trained turn: speculation should fire in the background after this response.
            live_session = f"live-{uuid4().hex[:4]}"
            primer = client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={"model": alias, "messages": [{"role": "user", "content": f"{LEDGER_PROMPT} variant 9."}], "metadata": {"byte_session": live_session}},
            )
            assert primer.status_code == 200
            listing0 = client.get("/api/v1/requests", headers=headers).json()
            rows0 = listing0 if isinstance(listing0, list) else listing0.get("requests", [])
            primer_trace = client.get(f"/api/v1/requests/{rows0[0]['id']}", headers=headers).json().get("decision_trace") or {}
            primer_futures = primer_trace.get("futures") or {}
            assert primer_futures.get("prediction"), "the transition model must predict the continuation"
            assert calls["speculation"] >= 1, "the dominant continuation must be pre-generated"

            generations_before = calls["generation"]
            follow_up = client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={
                    "model": alias,
                    "messages": [
                        {"role": "user", "content": f"{LEDGER_PROMPT} variant 9."},
                        {"role": "assistant", "content": LEDGER_ANSWER},
                        {"role": "user", "content": "Explain that in more detail."},
                    ],
                    "metadata": {"byte_session": live_session},
                },
            )
            assert follow_up.status_code == 200
            listing = client.get("/api/v1/requests", headers=headers).json()
            rows = listing if isinstance(listing, list) else listing.get("requests", [])
            follow_trace = client.get(f"/api/v1/requests/{rows[0]['id']}", headers=headers).json().get("decision_trace") or {}
            assert (follow_trace.get("salvage") or {}).get("draft_source") == "speculative"
            content = follow_up.json()["choices"][0]["message"]["content"]
            assert content == FOLLOW_UP_ANSWER, "the speculative draft must serve the real follow-up"
            assert calls["salvage"] >= 1, "speculative drafts only ship through salvage verification"
            assert calls["generation"] == generations_before, "no fresh generation for the predicted turn"
    finally:
        services.get_settings.cache_clear()
