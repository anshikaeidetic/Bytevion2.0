from __future__ import annotations

import asyncio
from typing import Any
from uuid import uuid4

import byte_api.exact_benchmark as exact_benchmark
import byte_api.services as services
import pytest
from byte_api.app import create_app
from byte_api.db import SessionLocal
from byte_api.exact_optimization import METHOD_REGISTRY, estimated_tokens
from byte_api.models import ByteRequest
from byte_api.native_adapters import ByteNativeEmbeddingResult, ByteNativeResult
from fastapi.testclient import TestClient
from sqlalchemy import select


def _signup(client: TestClient) -> tuple[dict[str, str], int]:
    suffix = uuid4().hex[:10]
    response = client.post(
        "/api/v1/auth/signup",
        json={
            "email": f"exact-routes-{suffix}@byte.test",
            "password": "Byte-password-123",
            "org_name": f"Exact routes {suffix}",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    return (
        {"Authorization": f"Bearer {body['access_token']}"},
        int(body["org"]["id"]),
    )


def _usage_tokens(payload: dict[str, Any]) -> int:
    structural = {
        key: payload[key]
        for key in ("messages", "input", "prompt", "tools")
        if payload.get(key) not in (None, "", [])
    }
    return max(1, estimated_tokens(structural))


def _install_native_fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_complete(
        payload: dict[str, Any],
        timeout_seconds: float = 60.0,
    ) -> ByteNativeResult:
        _ = timeout_seconds
        await asyncio.sleep(0.025)
        input_tokens = _usage_tokens(payload)
        usage: dict[str, Any] = {
            "prompt_tokens": input_tokens,
            "completion_tokens": 1,
        }
        if payload.get("prompt_cache_key") or payload.get("prompt_cache_enabled"):
            usage["cached_tokens"] = max(1, input_tokens // 2)
        return ByteNativeResult(
            content="exact",
            usage=usage,
            model=str(payload.get("model_ref") or "model"),
            finish_reason="stop",
        )

    async def fake_embed(
        connection: dict[str, Any],
        model: str,
        inputs: list[str],
        timeout_seconds: float = 60.0,
        *,
        dimensions: int | None = None,
    ) -> ByteNativeEmbeddingResult:
        _ = (connection, model, timeout_seconds)
        width = dimensions or 3
        vectors = [
            [float(len(value) + index) for index in range(width)]
            for value in inputs
        ]
        return ByteNativeEmbeddingResult(
            vectors=vectors,
            usage={"input_tokens": max(1, estimated_tokens({"input": inputs}))},
        )

    monkeypatch.setattr(services, "native_complete", fake_complete)
    monkeypatch.setattr(exact_benchmark, "native_complete", fake_complete)
    monkeypatch.setattr(exact_benchmark, "native_embed_result", fake_embed)


def _create_model(client: TestClient, headers: dict[str, str]) -> str:
    suffix = uuid4().hex[:8]
    endpoint = client.post(
        "/api/v1/endpoints",
        headers=headers,
        json={
            "label": f"exact-routes-{suffix}",
            "endpoint_url": "https://api.openai.com/v1",
            "secret_key": f"test-secret-{suffix}",
            "adapter_profile": "byte_compatible",
        },
    )
    assert endpoint.status_code == 200, endpoint.text
    alias = f"exact-routes-{suffix}"
    created = client.post(
        "/api/v1/aliases",
        headers=headers,
        json={
            "endpoint_id": endpoint.json()["id"],
            "alias": alias,
            "model_ref": "gpt-4o",
            "input_price_per_million": 2.0,
            "output_price_per_million": 4.0,
        },
    )
    assert created.status_code == 200, created.text
    return alias


def _method_requests() -> dict[str, dict[str, Any]]:
    repeated = "Byte exact context remains unchanged. " * 360
    failed = (
        "Error: BYTE_NATIVE_UNAVAILABLE. Command exited with code 1 while opening Chrome. "
        * 48
    )
    tool = {
        "type": "function",
        "function": {
            "name": "run_commands",
            "description": "Run one command.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    }
    shared_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Absolute workspace path"},
            "options": {
                "type": "object",
                "properties": {
                    "recursive": {"type": "boolean"},
                    "encoding": {"type": "string", "enum": ["utf-8", "ascii"]},
                },
            },
        },
    }
    graph_tools = [
        {
            "type": "function",
            "function": {
                "name": f"inspect_resource_{index}",
                "description": f"Inspect resource {index}",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "source": shared_schema,
                        "destination": shared_schema,
                    },
                },
            },
        }
        for index in range(8)
    ]
    standard = {
        "messages": [
            {"role": "system", "content": repeated},
            {"role": "system", "content": repeated},
            {"role": "user", "content": "Return the exact deterministic response."},
        ],
        "temperature": 0,
        "max_tokens": 8,
    }
    agent = {
        "messages": [
            {"role": "user", "content": "Run the command twice."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {
                            "name": "run_commands",
                            "arguments": '{"command":"Start-Process chrome"}',
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call-1", "content": failed},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-2",
                        "type": "function",
                        "function": {
                            "name": "run_commands",
                            "arguments": '{"command":"Start-Process chrome"}',
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call-2", "content": failed},
            {"role": "user", "content": "Report the failure."},
        ],
        "tools": [tool],
        "temperature": 0,
        "max_tokens": 8,
    }
    image = {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,aGVsbG8="},
    }
    assets = {
        "messages": [
            {"role": "user", "content": [image, {"type": "text", "text": "first"}]},
            {"role": "user", "content": [image, {"type": "text", "text": "second"}]},
        ],
        "temperature": 0,
        "max_tokens": 8,
    }
    verbatim = {
        "messages": [
            {
                "role": "user",
                "content": (
                    "Preserve `pytest -q` and C:\\repo\\src\\main.py. Do not rename result.\n"
                    + "Stable implementation context with ordinary prose and no lexical values.\n"
                    * 500
                ),
            }
        ],
        "temperature": 0,
        "max_tokens": 8,
    }
    return {
        "byte_cache_lattice": standard,
        "byte_causal_context": agent,
        "byte_tool_graph": {**standard, "tools": graph_tools, "api_surface": "responses"},
        "byte_asset_ledger": assets,
        "byte_exact_work": {
            **standard,
            "metadata": {"byte_idempotency_key": "admin-proof-idempotency"},
        },
        "byte_verbatim_rail": verbatim,
    }


def test_exact_admin_routes_execute_every_method_and_expose_proof_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_native_fakes(monkeypatch)
    with TestClient(create_app()) as client:
        headers, org_id = _signup(client)
        model = _create_model(client, headers)

        catalog = client.get("/api/v1/integrations", headers=headers)
        assert catalog.status_code == 200
        assert catalog.json()["count"] == 53
        configuration = client.get(
            "/api/v1/integrations/opencode/configuration",
            headers=headers,
            params={"model": model},
        )
        assert configuration.status_code == 200
        assert model in configuration.json()["content"]
        download = client.get(
            "/api/v1/integrations/cline/configuration",
            headers=headers,
            params={"model": model, "download": "true"},
        )
        assert download.status_code == 200
        assert "attachment;" in download.headers["content-disposition"]
        assert client.get(
            "/api/v1/integrations/missing/configuration",
            headers=headers,
        ).status_code == 404

        matrix_results: list[dict[str, Any]] = []
        for method_id, request in _method_requests().items():
            api_surface = str(request.get("api_surface") or "chat")
            response = client.post(
                "/api/v1/optimizations/matrix",
                headers=headers,
                json={
                    "model": model,
                    "harness": "cline",
                    "method_ids": [method_id],
                    "samples_per_cell": 30,
                    "requests": [{**request, "api_surface": api_surface}],
                },
            )
            assert response.status_code == 200, response.text
            body = response.json()
            assert body["pairs"] == 30
            assert all(result["method_id"] == method_id for result in body["results"])
            assert all(result["endpoint_identity_match"] is True for result in body["results"])
            assert all(result["usage_trusted"] is True for result in body["results"])
            assert all(result["error"] is False for result in body["results"])
            assert all(result["accuracy"]["quality_state"] == "quality_held" for result in body["results"])
            if method_id not in {"byte_verbatim_rail", "byte_asset_ledger"}:
                if body["eligible_pairs"] == 0:
                    assert {
                        result["no_opportunity_reason"] for result in body["results"]
                    } == {"preflight_timeout"}, method_id
            matrix_results.extend(body["results"])

        embeddings = client.post(
            "/api/v1/optimizations/matrix",
            headers=headers,
            json={
                "model": model,
                "harness": "cline",
                "method_ids": ["byte_asset_ledger"],
                "samples_per_cell": 30,
                "requests": [
                    {
                        "api_surface": "embeddings",
                        "input": ["duplicate", "unique", "duplicate"],
                        "dimensions": 4,
                    }
                ],
            },
        )
        assert embeddings.status_code == 200, embeddings.text
        assert embeddings.json()["pairs"] == 30
        assert all(result["eligible"] is True for result in embeddings.json()["results"])
        assert all(result["endpoint_identity_match"] is True for result in embeddings.json()["results"])
        assert all(result["usage_trusted"] is True for result in embeddings.json()["results"])

        registry = client.get("/api/v1/optimizations/registry", headers=headers)
        assert registry.status_code == 200
        assert len(registry.json()["methods"]) == len(METHOD_REGISTRY)
        certifications = client.get("/api/v1/optimizations/certifications", headers=headers)
        assert certifications.status_code == 200
        assert len(certifications.json()["certifications"]) >= 6
        samples = client.get(
            "/api/v1/optimizations/paired-samples",
            headers=headers,
        )
        assert samples.status_code == 200
        assert len(samples.json()["items"]) == 100
        overview = client.get("/api/v1/optimizations", headers=headers)
        assert overview.status_code == 200
        assert overview.json()["summary"]["paired_samples"] == 100
        assert len(overview.json()["methods"]) == len(METHOD_REGISTRY)
        causal_context = next(
            method
            for method in overview.json()["methods"]
            if method["method_id"] == "byte_causal_context"
        )
        assert causal_context["anchored_blocks"] > 0
        assert causal_context["verified_reconstructions"] > 0

        async def latest_request_id() -> int:
            async with SessionLocal() as session:
                row = (
                    await session.execute(
                        select(ByteRequest)
                        .where(ByteRequest.org_id == org_id)
                        .order_by(ByteRequest.id.desc())
                        .limit(1)
                    )
                ).scalar_one()
                return row.id

        assert client.portal is not None
        request_id = client.portal.call(latest_request_id)
        effects = client.get(
            f"/api/v1/requests/{request_id}/optimization-effects",
            headers=headers,
        )
        assert effects.status_code == 200
        assert effects.json()["items"]
        assert client.get(
            "/api/v1/requests/999999999/optimization-effects",
            headers=headers,
        ).status_code == 404

        invalid_harness = client.post(
            "/api/v1/optimizations/matrix",
            headers=headers,
            json={
                "model": model,
                "harness": "missing",
                "method_ids": ["byte_exact_work"],
                "requests": [{"messages": [{"role": "user", "content": "x"}]}],
            },
        )
        assert invalid_harness.status_code == 400
        unknown_method = client.post(
            "/api/v1/optimizations/matrix",
            headers=headers,
            json={
                "model": model,
                "harness": "cline",
                "method_ids": ["byte_missing"],
                "requests": [{"messages": [{"role": "user", "content": "x"}]}],
            },
        )
        assert unknown_method.status_code == 400
        too_large = client.post(
            "/api/v1/optimizations/matrix",
            headers=headers,
            json={
                "model": model,
                "harness": "cline",
                "method_ids": list(_method_requests()),
                "samples_per_cell": 30,
                "requests": [
                    {"messages": [{"role": "user", "content": str(index)}]}
                    for index in range(6)
                ],
            },
        )
        assert too_large.status_code == 400
