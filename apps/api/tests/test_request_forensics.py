"""Per-request forensics persist with the row and the detail tells the full story.

The typed per-layer attribution rows (request_metrics.build_layer_attribution) used to be
dead code - request detail returned 8 coarse buckets with status hardcoded "measured".
Now optimization_layers_json + forensics_json persist at record time, the detail serves
typed rows with provenance, and the requests list honors limit without a page.
"""

from __future__ import annotations

import json
from typing import Any
from uuid import uuid4

import byte_api.services as services
from byte_api.app import create_app
from byte_api.native_adapters import ByteNativeResult
from fastapi.testclient import TestClient


def _signup(client: TestClient) -> dict[str, str]:
    suffix = uuid4().hex[:8]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"forensic-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Byte Forensic {suffix}"},
    )
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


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
        json={"endpoint_id": endpoint.json()["id"], "alias": alias_name, "model_ref": "private-model", "input_price_per_million": 0.2, "output_price_per_million": 0.6},
    )
    assert alias.status_code == 200


def _fake(monkeypatch: Any) -> None:
    async def complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        messages = payload.get("messages") or []
        prompt_tokens = max(1, sum(len(str(item.get("content") or "").split()) for item in messages))
        return ByteNativeResult(content="Measured forensic answer.", usage={"prompt_tokens": prompt_tokens, "completion_tokens": 9}, finish_reason="stop")

    monkeypatch.setattr(services, "native_complete", complete)


def test_detail_serves_typed_layers_and_forensics(monkeypatch: Any) -> None:
    _fake(monkeypatch)
    alias = f"byte-forensic-{uuid4().hex[:8]}"
    filler = "\n".join(f"Reference note {i}: boilerplate background that adds no task signal {i}." for i in range(40))
    with TestClient(create_app()) as client:
        headers = _signup(client)
        _create_alias(client, headers, alias)
        key = client.post("/api/v1/keys", headers=headers, json={"name": "forensic"}).json()["key"]
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": alias,
                "messages": [
                    {"role": "user", "content": filler},
                    {"role": "assistant", "content": "Context noted."},
                    {"role": "user", "content": "Question: list the two Byte invoice dispute steps."},
                ],
            },
        )
        assert response.status_code == 200, response.text
        listing = client.get("/api/v1/requests", headers=headers, params={"page": 1, "limit": 5}).json()
        request_id = listing["requests"][0]["id"]
        detail = client.get(f"/api/v1/requests/{request_id}", headers=headers).json()

    layers = detail["layers"]
    assert layers, "typed layer rows missing"
    # Typed rows (not the coarse fallback): they carry unit/informational and real statuses.
    assert any("unit" in row for row in layers)
    statuses = {str(row.get("status") or "") for row in layers}
    assert statuses - {"measured", ""}, f"layer statuses look hardcoded: {statuses}"
    forensics = detail["forensics"]
    assert forensics["cache"]["served_from_cache"] is False
    assert "mutations" in forensics
    cache = detail["cache"]
    assert cache["served_from_cache"] is False
    assert "kv_plan_overlap_tokens" in cache


def test_agentic_request_forensics_carry_the_verbatim_stamp(monkeypatch: Any) -> None:
    _fake(monkeypatch)
    alias = f"byte-forensic-ag-{uuid4().hex[:8]}"
    tools = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]
    with TestClient(create_app()) as client:
        headers = _signup(client)
        _create_alias(client, headers, alias)
        key = client.post("/api/v1/keys", headers=headers, json={"name": "forensic"}).json()["key"]
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": alias, "messages": [{"role": "user", "content": "Read the config and summarize the retry policy in one line."}], "tools": tools},
        )
        assert response.status_code == 200, response.text
        listing = client.get("/api/v1/requests", headers=headers, params={"page": 1, "limit": 5}).json()
        detail = client.get(f"/api/v1/requests/{listing['requests'][0]['id']}", headers=headers).json()

    forensics = detail["forensics"]
    assert forensics["agentic_carveout"] is True
    assert forensics["mutations"]["style_mutations"] == []
    assert forensics["mutations"]["injected_system_prompts"] == []


def test_requests_list_honors_limit_without_page(monkeypatch: Any) -> None:
    _fake(monkeypatch)
    alias = f"byte-forensic-lim-{uuid4().hex[:8]}"
    with TestClient(create_app()) as client:
        headers = _signup(client)
        _create_alias(client, headers, alias)
        key = client.post("/api/v1/keys", headers=headers, json={"name": "forensic"}).json()["key"]
        for index in range(4):
            response = client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={"model": alias, "messages": [{"role": "user", "content": f"Distinct question {index} {uuid4().hex}: summarize the retry ladder."}]},
            )
            assert response.status_code == 200
        unpaged = client.get("/api/v1/requests", headers=headers, params={"limit": 3}).json()
    assert isinstance(unpaged, list)
    assert len(unpaged) == 3
    assert json.loads(json.dumps(unpaged))  # serializable RequestOut rows
