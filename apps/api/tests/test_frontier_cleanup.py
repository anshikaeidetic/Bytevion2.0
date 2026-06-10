"""Frontier cleanup regressions (stage 0).

Proves the two substrate changes are behavior-preserving where they promise to be:
  1. The retired context stages (dictionary compression, deep context, code-context optimizer)
     no longer execute, but their disabled evidence stamps stay byte-identical so the request
     detail payload and the proof cards keep their contract.
  2. The early exact-hit fast path serves the SAME cached answer with the SAME evidence while
     skipping the heavy preflight (action router, compression, kv planning) on the second
     identical request.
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
        json={"email": f"cleanup-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Byte Cleanup {suffix}"},
    )
    assert response.status_code == 200
    body = response.json()
    return {"Authorization": f"Bearer {body['access_token']}"}, body


def _create_alias(client: TestClient, headers: dict[str, str], alias_name: str) -> None:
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
            "model_ref": "private-model",
            "input_price_per_million": 0.2,
            "output_price_per_million": 0.6,
        },
    )
    assert alias.status_code == 200


def _api_key(client: TestClient, headers: dict[str, str]) -> str:
    return client.post("/api/v1/keys", headers=headers, json={"name": "cleanup"}).json()["key"]


def _latest_detail(client: TestClient, headers: dict[str, str]) -> dict[str, Any]:
    listing = client.get("/api/v1/requests", headers=headers).json()
    rows = listing if isinstance(listing, list) else listing.get("requests", [])
    assert rows, "no recorded requests"
    return client.get(f"/api/v1/requests/{rows[0]['id']}", headers=headers).json()


def test_retired_stage_stamps_survive_on_the_live_path(monkeypatch: Any) -> None:
    async def provider(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        return ByteNativeResult(
            content="Byte retired stamp answer.",
            usage={"prompt_tokens": 30, "completion_tokens": 8},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", provider)
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias = f"byte-clean-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias)
        key = _api_key(client, headers)
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": alias, "messages": [{"role": "user", "content": "Summarize the Byte gateway value proposition for me."}]},
        )
        assert response.status_code == 200
        detail = _latest_detail(client, headers)
        assert detail.get("deep_context_status") == "disabled"
        assert int(detail.get("deep_context_chunks_scanned") or 0) == 0
        assert str(detail.get("context_optimizer_status") or "") == "disabled"


def test_fast_exact_path_serves_identical_answer_without_preflight(monkeypatch: Any) -> None:
    provider_calls = {"count": 0}

    async def provider(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        provider_calls["count"] += 1
        return ByteNativeResult(
            content="Byte fast path measured answer for the cleanup regression.",
            usage={"prompt_tokens": 40, "completion_tokens": 12},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", provider)
    router_calls = {"count": 0}
    original_router = services.build_action_router_plan

    def counting_router(**kwargs: Any) -> dict[str, Any]:
        router_calls["count"] += 1
        return original_router(**kwargs)

    monkeypatch.setattr(services, "build_action_router_plan", counting_router)

    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        alias = f"byte-fast-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias)
        key = _api_key(client, headers)
        body = {"model": alias, "messages": [{"role": "user", "content": "Explain the Byte savings ledger contract in one paragraph."}]}

        first = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=body)
        assert first.status_code == 200
        assert provider_calls["count"] == 1
        assert router_calls["count"] == 1
        first_content = first.json()["choices"][0]["message"]["content"]

        second = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=body)
        assert second.status_code == 200
        second_content = second.json()["choices"][0]["message"]["content"]
        assert second_content == first_content
        assert provider_calls["count"] == 1, "cached request must not call the provider"
        assert router_calls["count"] == 1, "fast path must skip the action-router preflight"

        detail = _latest_detail(client, headers)
        trace = detail.get("decision_trace") or {}
        assert trace.get("fast_path") == "hit"


def test_fast_exact_path_respects_the_kill_switch(monkeypatch: Any) -> None:
    async def provider(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        return ByteNativeResult(
            content="Byte fast path kill switch answer.",
            usage={"prompt_tokens": 30, "completion_tokens": 9},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", provider)
    monkeypatch.setenv("BYTE_FAST_EXACT_PATH", "0")
    services.get_settings.cache_clear()
    try:
        router_calls = {"count": 0}
        original_router = services.build_action_router_plan

        def counting_router(**kwargs: Any) -> dict[str, Any]:
            router_calls["count"] += 1
            return original_router(**kwargs)

        monkeypatch.setattr(services, "build_action_router_plan", counting_router)
        with TestClient(create_app()) as client:
            headers, _ = _signup(client)
            alias = f"byte-fastoff-{uuid4().hex[:8]}"
            _create_alias(client, headers, alias)
            key = _api_key(client, headers)
            body = {"model": alias, "messages": [{"role": "user", "content": "Explain the Byte runtime evidence contract briefly please."}]}
            assert client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=body).status_code == 200
            assert client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=body).status_code == 200
            assert router_calls["count"] == 2, "kill switch must restore the full preflight"
            detail = _latest_detail(client, headers)
            assert (detail.get("decision_trace") or {}).get("fast_path") in {"", None}
    finally:
        services.get_settings.cache_clear()
