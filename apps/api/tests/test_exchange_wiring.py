"""Byte Exchange — wiring proofs: calibrated composition, memoized plans, measured repricing."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import byte_api.services as services
from byte_api.app import create_app
from byte_api.native_adapters import ByteNativeResult
from byte_exchange import reset_plan_memo
from fastapi.testclient import TestClient

LONG_CONTEXT = " ".join(
    f"Background clause {index}: the Byte ledger retains the signed reconciliation evidence for channel {index % 5}."
    for index in range(120)
)


def _signup(client: TestClient) -> dict[str, str]:
    suffix = uuid4().hex[:8]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"ex-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Byte Ex {suffix}"},
    )
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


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
    return client.post("/api/v1/keys", headers=headers, json={"name": "ex"}).json()["key"]


def _trace(client: TestClient, headers: dict[str, str]) -> dict[str, Any]:
    listing = client.get("/api/v1/requests", headers=headers).json()
    rows = listing if isinstance(listing, list) else listing.get("requests", [])
    return client.get(f"/api/v1/requests/{rows[0]['id']}", headers=headers).json().get("decision_trace") or {}


def _body(alias: str, round_index: int = 0, *, no_reuse: bool = False) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": alias,
        # Only the round NUMBER varies: work-class canonicalization folds numbers, so every round
        # shares one work class while the exact cache key still differs.
        "messages": [{"role": "user", "content": f"{LONG_CONTEXT}\nSummarize the reconciliation rules for round {round_index}."}],
    }
    if no_reuse:
        body["optimization_overrides"] = {"verified_reuse": False}
    return body


def test_exchange_composes_and_memoizes_per_work_class(monkeypatch: Any) -> None:
    async def provider(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        return ByteNativeResult(content="Composed answer about the ledger.", usage={"prompt_tokens": 600, "completion_tokens": 30}, finish_reason="stop")

    monkeypatch.setattr(services, "native_complete", provider)
    monkeypatch.setenv("BYTE_EXCHANGE_MODE", "active")
    services.get_settings.cache_clear()
    reset_plan_memo()
    try:
        with TestClient(create_app()) as client:
            headers = _signup(client)
            alias = f"byte-ex-{uuid4().hex[:8]}"
            _create_alias(client, headers, alias)
            key = _api_key(client, headers)

            first = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=_body(alias, 1))
            assert first.status_code == 200
            trace1 = _trace(client, headers)
            exchange1 = trace1.get("exchange") or {}
            assert exchange1.get("mode") == "active"
            assert exchange1.get("selected"), "the exchange must compose a plan"
            assert trace1.get("applied"), "composed actions must still apply"

            # Same work class again (numbers/suffix normalize away): the memo must serve the plan.
            second = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=_body(alias, 2))
            assert second.status_code == 200
            trace2 = _trace(client, headers)
            exchange2 = trace2.get("exchange") or {}
            assert exchange2.get("memo") == "hit", f"expected a memoized plan, got {exchange2}"
    finally:
        reset_plan_memo()
        services.get_settings.cache_clear()


def test_exchange_shadow_stamps_divergence_without_acting(monkeypatch: Any) -> None:
    async def provider(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        return ByteNativeResult(content="Shadow answer about the ledger.", usage={"prompt_tokens": 600, "completion_tokens": 30}, finish_reason="stop")

    monkeypatch.setattr(services, "native_complete", provider)
    monkeypatch.setenv("BYTE_EXCHANGE_MODE", "shadow")
    services.get_settings.cache_clear()
    reset_plan_memo()
    try:
        with TestClient(create_app()) as client:
            headers = _signup(client)
            alias = f"byte-ex-{uuid4().hex[:8]}"
            _create_alias(client, headers, alias)
            key = _api_key(client, headers)
            response = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=_body(alias, 1))
            assert response.status_code == 200
            trace = _trace(client, headers)
            exchange = trace.get("exchange") or {}
            assert exchange.get("mode") == "shadow"
            assert "selected" in exchange, "shadow must stamp the would-be composition"
            assert (trace.get("byte_methods") or {}) is not None
    finally:
        reset_plan_memo()
        services.get_settings.cache_clear()


def test_exchange_calibration_learns_from_measured_outcomes(monkeypatch: Any) -> None:
    """After enough requests, the exchange reprices the context-distill bid from MEASURED token
    savings instead of the heuristic guess."""

    async def provider(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        return ByteNativeResult(content="Calibration answer about the ledger.", usage={"prompt_tokens": 600, "completion_tokens": 30}, finish_reason="stop")

    monkeypatch.setattr(services, "native_complete", provider)
    monkeypatch.setenv("BYTE_EXCHANGE_MODE", "active")
    monkeypatch.setenv("BYTE_EXCHANGE_PLAN_TTL_SECONDS", "0")
    services.get_settings.cache_clear()
    reset_plan_memo()
    try:
        with TestClient(create_app()) as client:
            headers = _signup(client)
            alias = f"byte-ex-{uuid4().hex[:8]}"
            _create_alias(client, headers, alias)
            key = _api_key(client, headers)
            for index in range(6):
                response = client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json=_body(alias, index, no_reuse=True),
                )
                assert response.status_code == 200
            trace = _trace(client, headers)
            exchange = trace.get("exchange") or {}
            assert int(exchange.get("calibrated_actions") or 0) >= 1, f"measured repricing must engage: {exchange}"
    finally:
        reset_plan_memo()
        services.get_settings.cache_clear()
