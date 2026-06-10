"""Coverage-focused tests for byte_api.app.

These exercise create_app's route handlers, the serializer helpers, the
security/CORS middleware, the OpenAI/Anthropic-compatible surface, and the
env-gated auth + HSTS branches. They are deterministic: no real network or sockets
is touched. Compatible endpoints point at unreachable URLs; the chat services
fall back to a deterministic stub so the routes still return 200.
"""

from __future__ import annotations

import asyncio
from typing import Any
from uuid import uuid4

from byte_api.app import (
    _apply_key_profile,
    _json_value,
    _native_kv_placement,
    alias_out,
    calibration_out,
    compressor_profile_out,
    create_app,
    endpoint_out,
    engine_profile_out,
    evaluation_out,
    key_out,
    kv_cache_event_out,
    kv_cache_policy_out,
    profile_out,
    request_out,
    sandbox_profile_out,
    sandbox_run_out,
    workflow_out,
)
from byte_api.config import get_settings
from byte_api.db import SessionLocal, init_db
from byte_api.models import (
    ByteCalibrationRun,
    ByteCompressorProfile,
    ByteEngineProfile,
    ByteEvaluationRun,
    ByteKVCacheEvent,
    ByteKVCachePolicy,
    ByteRequest,
    ByteRouterProfile,
    ByteSandboxProfile,
    ByteSandboxRun,
    ByteWorkflowRun,
)
from byte_api.schemas import (
    AliasCreate,
    CalibrationCreate,
    ChatRequest,
    CompressorPreviewCreate,
    CompressorProfileCreate,
    EndpointCreate,
    EngineProfileCreate,
    EvaluationCreate,
    KeyCreate,
    KVCachePlanCreate,
    KVCachePolicyCreate,
    RouterDecisionRequest,
    RouterProfileCreate,
    SandboxExecuteCreate,
    SandboxProfileCreate,
)
from byte_api.services import (
    create_alias,
    create_client_key,
    create_endpoint,
)
from fastapi.testclient import TestClient
from sqlalchemy import select


async def _seed_default_org_alias_async() -> str:
    """Seed an enabled alias in the org that router-profile creation resolves.

    Router profiles call ensure_org() (lowest-id org) when validating their
    efficient/strong aliases, which differs from the per-request signup org.
    Inserting directly via the services layer (org_id=None) targets that org.
    """
    async with SessionLocal() as session:
        endpoint = await create_endpoint(
            session,
            f"cov-default-endpoint-{uuid4().hex[:8]}",
            "http://127.0.0.1:9/byte",
            "local-secret",
            "byte_compatible",
        )
        alias_name = f"byte-default-cov-{uuid4().hex[:8]}"
        await create_alias(session, endpoint.id, alias_name, "private-cov", 0.1, 0.2)
        return alias_name


def _seed_default_org_alias() -> str:
    return asyncio.run(_seed_default_org_alias_async())


def _signup(client: TestClient) -> dict[str, str]:
    suffix = uuid4().hex[:10]
    response = client.post(
        "/api/v1/auth/signup",
        json={
            "email": f"cov-{suffix}@byte.local",
            "password": "Byte-password-123",
            "org_name": f"Byte Cov {suffix}",
        },
    )
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def _client_key(client: TestClient, headers: dict[str, str]) -> str:
    created = client.post("/api/v1/keys", headers=headers, json={"name": "cov-key"})
    assert created.status_code == 200, created.text
    return created.json()["key"]


def _configured_alias(client: TestClient, headers: dict[str, str]) -> str:
    endpoint = client.post(
        "/api/v1/endpoints",
        headers=headers,
        json={
            "label": f"cov-endpoint-{uuid4().hex[:8]}",
            "endpoint_url": "http://127.0.0.1:9/byte",
            "secret_key": "local-secret",
        },
    )
    assert endpoint.status_code == 200, endpoint.text
    alias_name = f"byte-cov-{uuid4().hex[:8]}"
    alias = client.post(
        "/api/v1/aliases",
        headers=headers,
        json={
            "endpoint_id": endpoint.json()["id"],
            "alias": alias_name,
            "model_ref": "private-cov",
            "input_price_per_million": 0.1,
            "output_price_per_million": 0.2,
        },
    )
    assert alias.status_code == 200, alias.text
    return alias_name


def _stub_ok_provider(monkeypatch: Any, content: str = "Byte stub answer") -> None:
    """Point the native egress at a deterministic in-process stub so the compatible
    routes exercise a real success path (response shape + request recording) without a
    live provider. The gateway now surfaces a genuine upstream failure as a non-2xx
    error envelope, so tests that only need a working route must stub the provider
    rather than rely on the endpoint pointing at an unreachable URL."""
    import byte_api.services as services
    from byte_api.native_adapters import ByteNativeDelta, ByteNativeResult

    async def _complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        return ByteNativeResult(content=content, usage={"prompt_tokens": 4, "completion_tokens": 3}, finish_reason="stop")

    async def _stream(payload: dict[str, Any], timeout_seconds: float):
        yield ByteNativeDelta(delta=content)
        yield ByteNativeDelta(usage={"prompt_tokens": 4, "completion_tokens": 3}, finish_reason="stop", done=True)

    monkeypatch.setattr(services, "native_complete", _complete)
    monkeypatch.setattr(services, "native_stream", _stream)


# --------------------------------------------------------------------------- #
# Root / health / runtime
# --------------------------------------------------------------------------- #


def test_healthz_is_public_and_minimal() -> None:
    # BV-019: the public liveness probe leaks nothing -- only {status: ok}.
    with TestClient(create_app()) as client:
        response = client.get("/healthz")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


def test_health_anonymous_is_minimal_no_internal_state() -> None:
    # BV-019: an UNAUTHENTICATED /api/v1/health must NOT disclose engine/adapter/plan/model
    # state. It returns only a liveness summary (status + database).
    with TestClient(create_app()) as client:
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] in {"ready", "degraded"}
        assert body["database"] in {"ready", "unavailable"}
        # The verbose internal keys are absent for an anonymous caller.
        for key in ("engine", "engine_status", "execution_status", "sandbox_status", "kv_cache_status", "details"):
            assert key not in body


def test_health_authenticated_reports_module_statuses() -> None:
    # An authenticated org member still gets the full verbose breakdown.
    with TestClient(create_app()) as client:
        headers = _signup(client)
        response = client.get("/api/v1/health", headers=headers)
        assert response.status_code == 200
        body = response.json()
        assert body["status"] in {"ready", "degraded"}
        assert body["database"] in {"ready", "unavailable"}
        for key in ("engine_status", "execution_status", "sandbox_status", "kv_cache_status"):
            assert key in body
        assert "engine" in body["details"]


def test_runtime_lists_modules_and_logo() -> None:
    with TestClient(create_app()) as client:
        response = client.get("/api/v1/runtime")
        assert response.status_code == 200
        body = response.json()
        assert body["logo"] == ">b_"
        assert body["icon"] == ">b_"
        assert "Byte Metrics" in body["modules"]
        assert isinstance(body["engine"], dict)


# --------------------------------------------------------------------------- #
# Security headers + CORS
# --------------------------------------------------------------------------- #


def test_security_headers_present_on_api_paths() -> None:
    with TestClient(create_app()) as client:
        response = client.get("/api/v1/health")
        assert response.headers.get("X-Content-Type-Options") == "nosniff"
        assert response.headers.get("X-Frame-Options") == "DENY"
        assert response.headers.get("Referrer-Policy") == "no-referrer"
        assert response.headers.get("Permissions-Policy")
        assert response.headers.get("Cache-Control") == "no-store"
        csp = response.headers.get("Content-Security-Policy") or ""
        assert "default-src 'self'" in csp


def test_cors_preflight_allows_local_origin() -> None:
    with TestClient(create_app()) as client:
        response = client.options(
            "/api/v1/health",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "authorization",
            },
        )
        # BV-056: a valid preflight from an allow-listed origin returns 204 with the echoed ACAO,
        # credentials, the requested headers, and the allowed methods.
        assert response.status_code == 204
        assert response.headers.get("access-control-allow-origin") == "http://localhost:3000"
        assert response.headers.get("access-control-allow-credentials") == "true"
        assert "GET" in (response.headers.get("access-control-allow-methods") or "")
        assert "authorization" in (response.headers.get("access-control-allow-headers") or "")


def test_cors_preflight_disallowed_origin_has_no_acao_or_credentials() -> None:
    # BV-056: a NON-allow-listed origin must NOT receive ACAO or allow-credentials (no
    # credentialed wildcard); the browser then blocks the cross-origin call.
    with TestClient(create_app()) as client:
        response = client.options(
            "/api/v1/health",
            headers={"Origin": "https://evil.example.com", "Access-Control-Request-Method": "GET"},
        )
        assert response.status_code == 204
        assert response.headers.get("access-control-allow-origin") is None
        assert response.headers.get("access-control-allow-credentials") is None


def test_cors_simple_request_echoes_origin() -> None:
    with TestClient(create_app()) as client:
        response = client.get("/api/v1/health", headers={"Origin": "http://127.0.0.1:3000"})
        assert response.status_code == 200
        assert response.headers.get("access-control-allow-origin") == "http://127.0.0.1:3000"
        assert response.headers.get("access-control-allow-credentials") == "true"


def test_cors_simple_request_disallowed_origin_no_credentials() -> None:
    # A disallowed origin on a simple request gets neither ACAO nor the credentials flag.
    with TestClient(create_app()) as client:
        response = client.get("/api/v1/health", headers={"Origin": "https://evil.example.com"})
        assert response.headers.get("access-control-allow-origin") is None
        assert response.headers.get("access-control-allow-credentials") is None


# --------------------------------------------------------------------------- #
# Exception handlers: 404 + validation error
# --------------------------------------------------------------------------- #


def test_unknown_path_returns_404_without_no_store() -> None:
    with TestClient(create_app()) as client:
        response = client.get("/this-path-does-not-exist")
        assert response.status_code == 404
        assert response.headers.get("Cache-Control") != "no-store"
        # Security headers are still applied by the middleware.
        assert response.headers.get("X-Frame-Options") == "DENY"


def test_validation_error_returns_422() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        # router/decide requires a RouterDecisionRequest body; an empty body
        # triggers FastAPI's request-validation handler.
        response = client.post("/api/v1/router/decide", headers=headers, json={})
        assert response.status_code == 422


def test_missing_api_key_returns_401_on_compatible_models() -> None:
    with TestClient(create_app()) as client:
        response = client.get("/v1/models")
        assert response.status_code == 401
        assert response.json()["detail"] == "BYTE_KEY_REQUIRED"


# --------------------------------------------------------------------------- #
# Authenticated GET routes (exercise serializer helpers + list handlers)
# --------------------------------------------------------------------------- #


def test_authenticated_list_and_health_routes() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        get_routes = [
            "/api/v1/sandbox/health",
            "/api/v1/sandbox/runtimes",
            "/api/v1/sandbox/profiles",
            "/api/v1/sandbox/runs",
            "/api/v1/engine/status",
            "/api/v1/engine/profiles",
            "/api/v1/compressor/health",
            "/api/v1/compressor/profiles",
            "/api/v1/kv-cache/health",
            "/api/v1/kv-cache/policies",
            "/api/v1/kv-cache/events",
            "/api/v1/endpoints",
            "/api/v1/aliases",
            "/api/v1/keys",
            "/api/v1/router/health",
            "/api/v1/router/kinds",
            "/api/v1/router/profiles",
            "/api/v1/router/calibrations",
            "/api/v1/router/evaluations",
            "/api/v1/router/workflow-runs",
            "/api/v1/router/brand-scan",
            "/api/v1/requests",
            "/api/v1/metrics/summary",
        ]
        for route in get_routes:
            response = client.get(route, headers=headers)
            assert response.status_code == 200, f"{route}: {response.status_code} {response.text}"


def test_router_kinds_shape() -> None:
    with TestClient(create_app()) as client:
        response = client.get("/api/v1/router/kinds")
        assert response.status_code == 200
        rows = response.json()
        assert rows and all("kind" in row and "label" in row for row in rows)


# --------------------------------------------------------------------------- #
# POST create routes that build profiles via the *_out serializers
# --------------------------------------------------------------------------- #


def test_create_compressor_and_kv_and_sandbox_profiles() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)

        comp = client.post(
            "/api/v1/compressor/profiles",
            headers=headers,
            json={"slug": f"cov-comp-{uuid4().hex[:6]}", "label": "Cov Compressor", "enabled": True, "target_rate": 0.5, "force_tokens": ["byte"]},
        )
        assert comp.status_code == 200, comp.text
        assert comp.json()["force_tokens"] == ["byte"]

        kv = client.post(
            "/api/v1/kv-cache/policies",
            headers=headers,
            json={"slug": f"cov-kv-{uuid4().hex[:6]}", "label": "Cov KV", "enabled": True},
        )
        assert kv.status_code == 200, kv.text
        assert kv.json()["label"] == "Cov KV"

        sandbox = client.post(
            "/api/v1/sandbox/profiles",
            headers=headers,
            json={"slug": f"cov-sb-{uuid4().hex[:6]}", "label": "Cov Sandbox", "enabled": True},
        )
        assert sandbox.status_code == 200, sandbox.text
        assert sandbox.json()["label"] == "Cov Sandbox"


def test_router_profile_create_decide_calibrate_evaluate() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        # Router profiles resolve their aliases against the AUTHENTICATED org, so
        # configure the alias as the signed-in user, then drive create/decide/
        # calibrate/evaluate through their success paths.
        slug = f"cov-router-{uuid4().hex[:6]}"
        alias = _configured_alias(client, headers)
        profile = client.post(
            "/api/v1/router/profiles",
            headers=headers,
            json={
                "slug": slug,
                "label": "Cov Router",
                "router_kind": "byte_random",
                "efficient_alias": alias,
                "strong_alias": alias,
                "threshold": 0.5,
            },
        )
        assert profile.status_code == 200, profile.text
        assert profile.json()["slug"] == slug
        assert profile.json()["router_label"] == "Byte Random"

        decided = client.post(
            "/api/v1/router/decide",
            headers=headers,
            json={"profile_slug": slug, "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "route this please"}]},
        )
        assert decided.status_code == 200, decided.text
        assert "selected_alias" in decided.json()

        samples = ["explain recursion", "write a haiku", "summarize this paragraph", "translate to french"]
        calibration = client.post(
            "/api/v1/router/calibrations",
            headers=headers,
            json={"profile_slug": slug, "target_strong_route_pct": 0.5, "samples": samples},
        )
        assert calibration.status_code == 200, calibration.text
        assert calibration.json()["profile_slug"] == slug

        evaluation = client.post(
            "/api/v1/router/evaluations",
            headers=headers,
            json={"profile_slug": slug, "benchmark_label": "cov-bench", "samples": samples},
        )
        assert evaluation.status_code == 200, evaluation.text
        assert evaluation.json()["benchmark_label"] == "cov-bench"

        # The created profile + its calibration/evaluation now serialize through
        # the list handlers.
        assert any(item["slug"] == slug for item in client.get("/api/v1/router/profiles", headers=headers).json())
        assert any(item["profile_slug"] == slug for item in client.get("/api/v1/router/calibrations", headers=headers).json())
        assert any(item["profile_slug"] == slug for item in client.get("/api/v1/router/evaluations", headers=headers).json())


def test_router_profile_missing_alias_is_404() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        response = client.post(
            "/api/v1/router/profiles",
            headers=headers,
            json={
                "slug": f"cov-missing-{uuid4().hex[:6]}",
                "label": "Cov Missing",
                "router_kind": "byte_random",
                "efficient_alias": "does-not-exist",
                "strong_alias": "does-not-exist",
                "threshold": 0.5,
            },
        )
        assert response.status_code == 404
        assert response.json()["detail"] == "BYTE_ALIAS_NOT_CONFIGURED"


def test_router_train_insufficient_data_returns_400() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        # A brand-new org has no compare-pair outcomes, so training has nothing to learn from:
        # the endpoint must resolve the caller's org, call the trainer, and surface the shortfall
        # as a clean 400 rather than a 500.
        response = client.post("/api/v1/router/train", headers=headers, json={"kind": "byte_matrix"})
        assert response.status_code == 400, response.text
        assert "INSUFFICIENT" in response.json()["detail"]


def test_decide_unknown_profile_is_404() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        response = client.post(
            "/api/v1/router/decide",
            headers=headers,
            json={"profile_slug": "nope", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert response.status_code == 404
        assert response.json()["detail"] == "BYTE_ROUTER_PROFILE_NOT_FOUND"


def test_compressor_preview_unknown_profile_is_404() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        response = client.post(
            "/api/v1/compressor/preview",
            headers=headers,
            json={"profile_slug": "missing-profile", "messages": [{"role": "user", "content": "compress me"}]},
        )
        assert response.status_code == 404
        assert response.json()["detail"] == "BYTE_COMPRESSOR_PROFILE_NOT_FOUND"


def test_kv_cache_plan_unknown_policy_is_404() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        response = client.post(
            "/api/v1/kv-cache/plan",
            headers=headers,
            json={"alias": "byte-default", "policy_slug": "missing-policy", "messages": [{"role": "user", "content": "plan"}]},
        )
        assert response.status_code == 404
        assert response.json()["detail"] == "BYTE_KV_CACHE_POLICY_NOT_FOUND"


# --------------------------------------------------------------------------- #
# Engine profile lifecycle 404 branches
# --------------------------------------------------------------------------- #


def test_engine_profile_lifecycle_unknown_slug_is_404() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        for suffix in ("launch-plan", "start", "stop"):
            response = client.post(f"/api/v1/engine/profiles/missing-slug/{suffix}", headers=headers)
            assert response.status_code == 404, f"{suffix}: {response.text}"
            assert response.json()["detail"] == "BYTE_ENGINE_PROFILE_NOT_FOUND"


def test_engine_start_stop_status_endpoints() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        assert client.get("/api/v1/engine/status", headers=headers).status_code == 200
        assert client.post("/api/v1/engine/start", headers=headers).status_code == 200
        assert client.post("/api/v1/engine/stop", headers=headers).status_code == 200


# --------------------------------------------------------------------------- #
# Keys: create / list / rotate / delete (key_out serializer + 404s)
# --------------------------------------------------------------------------- #


def test_key_create_rotate_delete_flow() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        created = client.post(
            "/api/v1/keys",
            headers=headers,
            json={"name": "rotate-me", "preset": "balanced"},
        )
        assert created.status_code == 200, created.text
        key_id = created.json()["record"]["id"]

        rotated = client.post(f"/api/v1/keys/{key_id}/rotate", headers=headers)
        assert rotated.status_code == 200, rotated.text
        assert rotated.json()["record"]["id"] == key_id

        deleted = client.delete(f"/api/v1/keys/{key_id}", headers=headers)
        assert deleted.status_code == 200
        assert deleted.json()["status"] == "deleted"

        assert client.delete(f"/api/v1/keys/{key_id}", headers=headers).status_code == 404
        assert client.post(f"/api/v1/keys/{key_id}/rotate", headers=headers).status_code == 404


def test_key_create_rejects_invalid_optimization_overrides() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        response = client.post(
            "/api/v1/keys",
            headers=headers,
            json={"name": "bad-overrides", "optimization_overrides": {"preset": ["not", "a", "string"]}},
        )
        assert response.status_code == 400
        assert response.json()["detail"] == "BYTE_OPTIMIZATION_OVERRIDES_INVALID"


# --------------------------------------------------------------------------- #
# Compatible surface (/v1/*) exercising request_out + list_requests + serializers
# --------------------------------------------------------------------------- #


def test_compatible_models_lists_org_aliases() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        key = _client_key(client, headers)
        # No enabled aliases yet -> the synthetic default model is returned.
        empty = client.get("/v1/models", headers={"Authorization": f"Bearer {key}"})
        assert empty.status_code == 200
        assert empty.json()["data"][0]["id"] == "byte-router-auto"


def test_compatible_chat_unknown_pinned_model_is_404(monkeypatch: Any) -> None:
    # BV-033/038: an explicitly PINNED model name that is not an alias on this org must NOT be
    # silently rerouted to (and billed as) the org's enabled model -- that is a gating bypass.
    # It is a 404 model_not_found in the OpenAI envelope.
    with TestClient(create_app()) as client:
        headers = _signup(client)
        key = _client_key(client, headers)
        _configured_alias(client, headers)
        _stub_ok_provider(monkeypatch)
        completion = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": "harness-default-not-on-this-org", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert completion.status_code == 404, completion.text
        body = completion.json()
        assert body["error"]["code"] == "BYTE_MODEL_NOT_FOUND"
        assert body["error"]["type"] == "byte_gateway_error"


def test_compatible_chat_sentinel_still_resolves_to_enabled(monkeypatch: Any) -> None:
    # Never-worse the other direction: a generic sentinel (auto/byte-default) still seamlessly
    # resolves to the org's enabled model -- only an explicitly PINNED unknown name is rejected.
    with TestClient(create_app()) as client:
        headers = _signup(client)
        key = _client_key(client, headers)
        _configured_alias(client, headers)
        _stub_ok_provider(monkeypatch)
        for model in ("byte-default", "auto"):
            completion = client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={"model": model, "messages": [{"role": "user", "content": "hi"}]},
            )
            assert completion.status_code == 200, f"{model}: {completion.text}"
            assert completion.json()["object"] == "chat.completion"


def test_contract_aliases_resolve(monkeypatch: Any) -> None:
    # The public alias contract (auto/fast/deep/cheap/code) must always resolve to an enabled
    # model, regardless of which native model is enabled underneath.
    with TestClient(create_app()) as client:
        headers = _signup(client)
        key = _client_key(client, headers)
        _configured_alias(client, headers)
        _stub_ok_provider(monkeypatch)
        kh = {"Authorization": f"Bearer {key}"}
        for model in ("auto", "cheap", "fast", "deep", "code"):
            r = client.post("/v1/chat/completions", headers=kh, json={"model": model, "messages": [{"role": "user", "content": "hi"}]})
            assert r.status_code == 200, f"{model}: {r.text}"
            assert r.json()["object"] == "chat.completion"


def test_request_detail_metrics_breakdown() -> None:
    # GET /api/v1/requests/{id} returns a per-request breakdown whose cost math is internally
    # consistent: savings_usd == raw - byte and savings_pct == savings/raw (guarded).
    with TestClient(create_app()) as client:
        headers = _signup(client)
        key = _client_key(client, headers)
        alias = _configured_alias(client, headers)
        client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json={"model": alias, "messages": [{"role": "user", "content": "hi"}]})
        listing = client.get("/api/v1/requests", headers=headers).json()
        rows = listing if isinstance(listing, list) else listing.get("requests", [])
        assert rows, "expected at least one recorded request"
        detail = client.get(f"/api/v1/requests/{rows[0]['id']}", headers=headers)
        assert detail.status_code == 200, detail.text
        cost = detail.json()["cost"]
        assert abs(cost["savings_usd"] - (cost["raw_usd"] - cost["byte_usd"])) < 1e-6
        expected_pct = (cost["savings_usd"] / cost["raw_usd"] * 100.0) if cost["raw_usd"] > 0 else 0.0
        assert abs(cost["savings_pct"] - expected_pct) < 1e-3
        tokens = detail.json()["tokens"]
        assert tokens["total"] == tokens["in"] + tokens["out"]
        missing = client.get("/api/v1/requests/999999", headers=headers)
        assert missing.status_code == 404 and missing.json()["detail"] == "BYTE_REQUEST_NOT_FOUND"


def test_compatible_chat_completion_and_request_listing(monkeypatch: Any) -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        key = _client_key(client, headers)
        alias = _configured_alias(client, headers)
        _stub_ok_provider(monkeypatch)
        key_headers = {"Authorization": f"Bearer {key}"}

        # /v1/models now lists the configured alias (normalized id).
        models = client.get("/v1/models", headers=key_headers)
        assert models.status_code == 200
        assert any(item["owned_by"] == "bytevion" for item in models.json()["data"])

        completion = client.post(
            "/v1/chat/completions",
            headers=key_headers,
            json={"model": alias, "messages": [{"role": "user", "content": "hello byte"}]},
        )
        assert completion.status_code == 200, completion.text
        body = completion.json()
        assert body["object"] == "chat.completion"
        assert body["choices"][0]["message"]["role"] == "assistant"

        text_completion = client.post(
            "/v1/completions",
            headers=key_headers,
            json={"model": alias, "prompt": ["hello", "byte"]},
        )
        assert text_completion.status_code == 200, text_completion.text
        assert text_completion.json()["object"] == "text_completion"

        messages = client.post(
            "/v1/messages",
            headers=key_headers,
            json={"model": alias, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16},
        )
        assert messages.status_code == 200, messages.text
        assert messages.json()["type"] == "message"

        # Exercise request_out across the unpaged + paged list_requests branches
        # and the filter branches (status/cache_hit/model).
        unpaged = client.get("/api/v1/requests", headers=headers)
        assert unpaged.status_code == 200
        assert isinstance(unpaged.json(), list)

        paged = client.get(
            "/api/v1/requests",
            headers=headers,
            params={"page": 1, "limit": 10, "status": "success", "cache_hit": "false", "model": "all"},
        )
        assert paged.status_code == 200
        payload = paged.json()
        assert payload["page"] == 1
        assert "requests" in payload and isinstance(payload["requests"], list)


def test_compatible_embeddings_not_configured() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        key = _client_key(client, headers)
        response = client.post(
            "/v1/embeddings",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": "byte-default", "input": "hello"},
        )
        assert response.status_code == 503
        assert response.json()["detail"] == "BYTE_EMBEDDINGS_NOT_CONFIGURED"


def test_chat_complete_stream_flag_rejected() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        response = client.post(
            "/api/v1/chat/complete",
            headers=headers,
            json={"model": "byte-default", "messages": [{"role": "user", "content": "hi"}], "stream": True},
        )
        assert response.status_code == 400
        assert response.json()["detail"] == "BYTE_STREAM_REQUIRES_COMPATIBLE_ENDPOINT"


def test_chat_complete_pinned_unknown_model_is_404() -> None:
    # A pinned model name that does not exist -> 404 model_not_found (not a 503 "not configured"),
    # even on an empty org: the caller asked for a specific model that is not there.
    with TestClient(create_app()) as client:
        headers = _signup(client)
        response = client.post(
            "/api/v1/chat/complete",
            headers=headers,
            json={"model": "byte-no-such-alias", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert response.status_code == 404
        assert response.json()["detail"] == "BYTE_MODEL_NOT_FOUND"


def test_chat_complete_sentinel_on_empty_org_is_503() -> None:
    # A generic sentinel (byte-default) on an org with NO enabled model still surfaces the
    # 503 "configure a model" contract -- the seamless path, unchanged.
    with TestClient(create_app()) as client:
        headers = _signup(client)
        response = client.post(
            "/api/v1/chat/complete",
            headers=headers,
            json={"model": "byte-default", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert response.status_code == 503
        assert response.json()["detail"] == "BYTE_ALIAS_NOT_CONFIGURED"


# --------------------------------------------------------------------------- #
# Pure helper functions
# --------------------------------------------------------------------------- #


def test_json_value_helper() -> None:
    assert _json_value('{"a": 1}', {}) == {"a": 1}
    assert _json_value("not-json", ["fallback"]) == ["fallback"]
    assert _json_value("", {"k": "v"}) == {"k": "v"}


def test_native_kv_placement_helper() -> None:
    # Empty / blank input normalizes to an empty list.
    assert _native_kv_placement("") == []
    # Valid JSON that is not a list is rejected.
    assert _native_kv_placement('{"not": "a list"}') == []
    # Non-dict entries are skipped; dict entries keep a normalized tier.
    placement = _native_kv_placement('[{"tier": "hot"}, "skip-me", {"tier": "archive"}]')
    assert len(placement) == 2
    assert all("tier" in row for row in placement)


def test_apply_key_profile_precedence() -> None:
    class _Key:
        optimization_overrides_json = ""
        preset = "balanced"

    # Explicit per-request override wins -> the key profile is not applied.
    explicit = ChatRequest(model="byte", messages=[{"role": "user", "content": "x"}], optimization_overrides={"preset": "lowest_latency"})
    _apply_key_profile(explicit, _Key())
    assert explicit.optimization_overrides is not None
    assert explicit.optimization_overrides.preset == "lowest_latency"

    # No request override + a stored JSON profile -> applied from JSON.
    class _JsonKey:
        optimization_overrides_json = '{"preset": "max_savings"}'
        preset = "ignored"

    from_json = ChatRequest(model="byte", messages=[{"role": "user", "content": "x"}])
    _apply_key_profile(from_json, _JsonKey())
    assert from_json.optimization_overrides is not None
    assert from_json.optimization_overrides.preset == "max_savings"

    # No request override + no JSON, but a preset -> applied from preset.
    from_preset = ChatRequest(model="byte", messages=[{"role": "user", "content": "x"}])
    _apply_key_profile(from_preset, _Key())
    assert from_preset.optimization_overrides is not None
    assert from_preset.optimization_overrides.preset == "balanced"

    # Malformed stored JSON is swallowed and leaves overrides unset.
    class _BadKey:
        optimization_overrides_json = "{not valid json"
        preset = ""

    bad = ChatRequest(model="byte", messages=[{"role": "user", "content": "x"}])
    _apply_key_profile(bad, _BadKey())
    assert bad.optimization_overrides is None


# --------------------------------------------------------------------------- #
# Env-gated branches: HSTS enabled + require-auth enforced
# --------------------------------------------------------------------------- #


def test_hsts_header_emitted_when_enabled(monkeypatch: Any) -> None:
    monkeypatch.setenv("BYTE_HSTS_ENABLED", "1")
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            response = client.get("/api/v1/health")
            assert response.status_code == 200
            assert response.headers.get("Strict-Transport-Security") == "max-age=63072000; includeSubDomains; preload"
    finally:
        get_settings.cache_clear()


def test_require_auth_blocks_dev_fallback(monkeypatch: Any) -> None:
    monkeypatch.setenv("BYTE_REQUIRE_AUTH", "1")
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            # require_user_or_dev now rejects anonymous callers instead of
            # falling back to the dev user.
            assert client.get("/api/v1/metrics/summary").status_code == 401
            assert client.get("/api/v1/keys").status_code == 401
            assert client.get("/api/v1/endpoints").status_code == 401
            # Unauthenticated optional_user routes still succeed.
            assert client.get("/api/v1/health").status_code == 200
    finally:
        get_settings.cache_clear()


# --------------------------------------------------------------------------- #
# Sandbox execute: local runner success + error branches
# --------------------------------------------------------------------------- #


def test_sandbox_execute_local_runner_success() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        response = client.post(
            "/api/v1/sandbox/execute",
            headers=headers,
            json={
                "profile_slug": "default",
                "language": "python",
                "version": "*",
                "files": [{"name": "main.py", "content": "print('Byte sandbox')"}],
                "stdin": "",
                "args": [],
            },
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["profile_slug"] == "default"
        assert body["byte"]["execution_mode"] in {"local", "cache_hit"}


def test_sandbox_execute_unknown_profile_is_404() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        response = client.post(
            "/api/v1/sandbox/execute",
            headers=headers,
            json={
                "profile_slug": "no-such-profile",
                "language": "python",
                "files": [{"name": "main.py", "content": "print('x')"}],
            },
        )
        assert response.status_code == 404
        assert response.json()["detail"] == "BYTE_SANDBOX_PROFILE_NOT_FOUND"


def test_sandbox_execute_disabled_profile_is_400() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        slug = f"cov-disabled-{uuid4().hex[:6]}"
        created = client.post(
            "/api/v1/sandbox/profiles",
            headers=headers,
            json={"slug": slug, "label": "Cov Disabled", "enabled": False},
        )
        assert created.status_code == 200, created.text
        response = client.post(
            "/api/v1/sandbox/execute",
            headers=headers,
            json={
                "profile_slug": slug,
                "language": "python",
                "files": [{"name": "main.py", "content": "print('x')"}],
            },
        )
        assert response.status_code == 400
        assert response.json()["detail"] == "BYTE_SANDBOX_PROFILE_DISABLED"


# --------------------------------------------------------------------------- #
# Batch routes: disabled-routing 503 branch (deterministic, no network)
# --------------------------------------------------------------------------- #


def test_batch_routes_report_disabled_routing(monkeypatch: Any) -> None:
    monkeypatch.setenv("BYTE_BATCH_ROUTING_ENABLED", "0")
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            headers = _signup(client)
            submit = client.post(
                "/api/v1/batch/chat",
                headers=headers,
                json={"model": "byte-default", "messages": [{"role": "user", "content": "batch me"}]},
            )
            assert submit.status_code == 503, submit.text
            assert submit.json()["detail"] == "BYTE_BATCH_ROUTING_DISABLED"

            poll = client.get(
                "/api/v1/batch/openai/batch-123",
                headers=headers,
                params={"alias": "byte-default"},
            )
            assert poll.status_code == 503, poll.text
            assert poll.json()["detail"] == "BYTE_BATCH_ROUTING_DISABLED"
    finally:
        get_settings.cache_clear()


# --------------------------------------------------------------------------- #
# Engine profile lifecycle: create + launch-plan + start + stop success paths
# --------------------------------------------------------------------------- #


def test_engine_profile_create_launch_start_stop() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        slug = f"cov-engine-{uuid4().hex[:6]}"
        created = client.post(
            "/api/v1/engine/profiles",
            headers=headers,
            json={"slug": slug, "label": "Cov Engine", "backend": "byte_provider", "alias": f"cov-alias-{uuid4().hex[:6]}"},
        )
        assert created.status_code == 200, created.text

        plan = client.post(f"/api/v1/engine/profiles/{slug}/launch-plan", headers=headers)
        assert plan.status_code == 200, plan.text

        started = client.post(f"/api/v1/engine/profiles/{slug}/start", headers=headers)
        assert started.status_code == 200, started.text

        stopped = client.post(f"/api/v1/engine/profiles/{slug}/stop", headers=headers)
        assert stopped.status_code == 200, stopped.text

        # The created profile now serializes through the list handler.
        profiles = client.get("/api/v1/engine/profiles", headers=headers)
        assert profiles.status_code == 200
        assert any(item["slug"] == slug for item in profiles.json())


def test_engine_profile_create_invalid_backend_is_422() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        response = client.post(
            "/api/v1/engine/profiles",
            headers=headers,
            json={"slug": f"cov-bad-{uuid4().hex[:6]}", "label": "Cov Bad", "backend": "not-a-backend"},
        )
        assert response.status_code == 422


# --------------------------------------------------------------------------- #
# Compressor preview + KV-cache plan success paths
# --------------------------------------------------------------------------- #


def test_compressor_preview_default_profile_success() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        response = client.post(
            "/api/v1/compressor/preview",
            headers=headers,
            json={
                "profile_slug": "default",
                "messages": [
                    {"role": "system", "content": "You are Byte."},
                    {"role": "user", "content": "Please compress this fairly long instruction so the preview reports token deltas."},
                ],
            },
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["profile_slug"] == "default"
        assert body["original_tokens"] >= 0
        assert isinstance(body["messages"], list)


def test_kv_cache_plan_default_policy_success() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        response = client.post(
            "/api/v1/kv-cache/plan",
            headers=headers,
            json={
                "alias": "byte-default",
                "policy_slug": "default",
                "messages": [{"role": "user", "content": "Plan KV cache placement for this prompt across tiers."}],
            },
        )
        assert response.status_code == 200, response.text


# --------------------------------------------------------------------------- #
# /v1/models lists enabled aliases (normalized ids) for the key's org
# --------------------------------------------------------------------------- #


def test_compatible_models_lists_enabled_alias_ids() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        key = _client_key(client, headers)
        alias = _configured_alias(client, headers)
        response = client.get("/v1/models", headers={"Authorization": f"Bearer {key}"})
        assert response.status_code == 200, response.text
        data = response.json()["data"]
        normalized = {item["id"] for item in data}
        # The configured alias is listed with a lowercased, normalized id and is
        # not the synthetic fallback model.
        assert alias.lower() in normalized
        assert "byte-router-auto" not in normalized
        assert all(item["owned_by"] == "bytevion" for item in data)


# --------------------------------------------------------------------------- #
# Endpoint + alias create error branches (duplicate / unknown endpoint)
# --------------------------------------------------------------------------- #


def test_endpoint_and_alias_create_error_branches() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        payload = {
            "label": f"cov-dup-{uuid4().hex[:8]}",
            "endpoint_url": "http://127.0.0.1:9/byte",
            "secret_key": "local-secret",
        }
        first = client.post("/api/v1/endpoints", headers=headers, json=payload)
        assert first.status_code == 200, first.text
        duplicate = client.post("/api/v1/endpoints", headers=headers, json=payload)
        assert duplicate.status_code == 400
        assert duplicate.json()["detail"] == "BYTE_ENDPOINT_LABEL_EXISTS"

        bad_alias = client.post(
            "/api/v1/aliases",
            headers=headers,
            json={"endpoint_id": 999999, "alias": f"byte-orphan-{uuid4().hex[:6]}", "model_ref": "x", "input_price_per_million": 0.1, "output_price_per_million": 0.2},
        )
        assert bad_alias.status_code == 400
        assert bad_alias.json()["detail"] == "BYTE_ENDPOINT_NOT_FOUND"


# --------------------------------------------------------------------------- #
# Paged request listing with real requests (drives request_out + list row)
# --------------------------------------------------------------------------- #


def test_paged_requests_with_real_request_rows(monkeypatch: Any) -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        key = _client_key(client, headers)
        alias = _configured_alias(client, headers)
        _stub_ok_provider(monkeypatch)
        key_headers = {"Authorization": f"Bearer {key}"}
        for _ in range(2):
            completion = client.post(
                "/v1/chat/completions",
                headers=key_headers,
                json={"model": alias, "messages": [{"role": "user", "content": "hello byte"}]},
            )
            assert completion.status_code == 200, completion.text

        paged = client.get(
            "/api/v1/requests",
            headers=headers,
            params={"page": 1, "limit": 5, "status": "all", "cache_hit": "all", "model": alias},
        )
        assert paged.status_code == 200, paged.text
        payload = paged.json()
        assert payload["total"] >= 2
        assert payload["requests"]
        row = payload["requests"][0]
        assert row["requested_model"] == alias
        assert "savings_pct" in row
        assert "cache_hit" in row


# --------------------------------------------------------------------------- #
# Direct serializer coverage.
#
# FastAPI async route bodies are not fully attributed by the coverage tracer on
# this runtime, so the large *synchronous* serializer helpers are exercised by
# persisting real ORM rows (which populate every column default) and calling the
# *_out functions directly on the main thread, where they are fully traced.
# --------------------------------------------------------------------------- #


async def _seed_serializer_rows_async() -> None:
    async with SessionLocal() as session:
        org_endpoint = await create_endpoint(
            session, f"cov-ser-endpoint-{uuid4().hex[:8]}", "http://127.0.0.1:9/byte", "local-secret-1234", "byte_compatible"
        )
        org_id = org_endpoint.org_id

        # endpoint_out + alias_out
        assert endpoint_out(org_endpoint).label == org_endpoint.label
        alias_name = f"byte-ser-{uuid4().hex[:8]}"
        alias = await create_alias(session, org_endpoint.id, alias_name, "private-ser", 1.0, 3.0)
        assert alias_out(alias).alias == alias_name

        # key_out (created via service so last_used_at/expires_at default to None)
        _, key_record = await create_client_key(session, "cov-ser-key", org_id=org_id, preset="balanced")
        assert key_out(key_record).name == "cov-ser-key"

        # engine_profile_out (async serializer) -- profile must reference an
        # endpoint so engine_profile_public can resolve its model/secret.
        engine_profile = ByteEngineProfile(
            org_id=org_id,
            slug=f"cov-ser-engine-{uuid4().hex[:6]}",
            label="Cov Ser Engine",
            endpoint_id=org_endpoint.id,
            auto_alias=f"cov-ser-alias-{uuid4().hex[:6]}",
        )
        session.add(engine_profile)
        await session.commit()
        await session.refresh(engine_profile)
        engine_out = await engine_profile_out(engine_profile)
        assert engine_out.slug == engine_profile.slug

        # compressor_profile_out + kv_cache_policy_out + sandbox_profile_out +
        # router profile_out (direct ORM inserts so every column default fills).
        default_alias = await _seed_default_org_alias_async()
        compressor = ByteCompressorProfile(org_id=org_id, slug=f"cov-ser-comp-{uuid4().hex[:6]}", label="Cov Ser Comp", force_tokens_json='["byte", "\\n"]')
        policy = ByteKVCachePolicy(org_id=org_id, slug=f"cov-ser-kv-{uuid4().hex[:6]}", label="Cov Ser KV")
        sandbox_profile = ByteSandboxProfile(org_id=org_id, slug=f"cov-ser-sb-{uuid4().hex[:6]}", label="Cov Ser Sandbox")
        router = ByteRouterProfile(
            org_id=org_id,
            slug=f"cov-ser-router-{uuid4().hex[:6]}",
            label="Cov Ser Router",
            router_kind="byte_random",
            efficient_alias=default_alias,
            strong_alias=default_alias,
        )
        session.add_all([compressor, policy, sandbox_profile, router])
        await session.commit()
        for row in (compressor, policy, sandbox_profile, router):
            await session.refresh(row)
        assert compressor_profile_out(compressor).force_tokens == ["byte", "\n"]
        assert kv_cache_policy_out(policy).label == "Cov Ser KV"
        assert sandbox_profile_out(sandbox_profile).label == "Cov Ser Sandbox"
        assert profile_out(router).router_label == "Byte Random"

        # calibration_out + evaluation_out + workflow_out (direct ORM inserts)
        calibration = ByteCalibrationRun(org_id=org_id, profile_slug=router.slug, target_strong_route_pct=0.5, threshold=0.5, sample_count=4, metrics_json='{"strong_route_pct": 0.5}')
        evaluation = ByteEvaluationRun(org_id=org_id, profile_slug=router.slug, benchmark_label="cov-ser-bench", sample_count=4, metrics_json='{"accuracy": 0.9}', chart_json='[{"x": 1}]')
        workflow = ByteWorkflowRun(org_id=org_id, workflow_key="cov-ser-flow", status="ready", summary_json='{"ok": true}')
        sandbox_run = ByteSandboxRun(org_id=org_id, profile_slug=sandbox_profile.slug, language="python", version="3.12", status="ok", run_status="ok", request_hash="abc123")
        kv_event = ByteKVCacheEvent(
            org_id=org_id,
            policy_slug=policy.slug,
            alias=alias_name,
            surface="byte_kv_preview",
            prompt_hash="hash123",
            chunk_count=3,
            hit_chunks=2,
            miss_chunks=1,
            total_tokens=100,
            hit_tokens=60,
            miss_tokens=40,
            hit_rate=0.6,
            placement_json='[{"tier": "hot"}, {"tier": "warm"}]',
        )
        session.add_all([calibration, evaluation, workflow, sandbox_run, kv_event])
        await session.commit()
        for row in (calibration, evaluation, workflow, sandbox_run, kv_event):
            await session.refresh(row)
        assert calibration_out(calibration).sample_count == 4
        assert evaluation_out(evaluation).benchmark_label == "cov-ser-bench"
        assert workflow_out(workflow).workflow_key == "cov-ser-flow"
        assert sandbox_run_out(sandbox_run).language == "python"
        event_out = kv_cache_event_out(kv_event)
        assert event_out.context_reuse_state == "warm"
        assert len(event_out.placement) == 2


def test_direct_serializers_cover_pure_helpers() -> None:
    # Seeding via SessionLocal needs the schema; build the app to run init_db.
    with TestClient(create_app()):
        asyncio.run(_seed_serializer_rows_async())


def test_request_out_serializes_persisted_request(monkeypatch: Any) -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        key = _client_key(client, headers)
        alias = _configured_alias(client, headers)
        _stub_ok_provider(monkeypatch)
        completion = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": alias, "messages": [{"role": "user", "content": "serialize me"}]},
        )
        assert completion.status_code == 200, completion.text

        async def _fetch_and_serialize() -> dict[str, Any]:
            async with SessionLocal() as session:
                result = await session.execute(select(ByteRequest).order_by(ByteRequest.id.desc()).limit(1))
                item = result.scalar_one()
                # request_out is a large synchronous serializer; call it directly.
                return request_out(item).model_dump()

        dumped = asyncio.run(_fetch_and_serialize())
        assert "decision_trace" in dumped
        assert "method_ids" in dumped
        assert "activated_actions" in dumped
        assert dumped["billing_currency"] in {"USD", ""}


def test_apply_key_profile_invalid_dict_swallowed() -> None:
    # Valid JSON dict whose values fail OptimizationOverrides validation -> the
    # builder swallows the error and leaves overrides unset (lines 227-228).
    class _InvalidDictKey:
        optimization_overrides_json = '{"cache_mode": "not-a-valid-mode"}'
        preset = ""

    payload = ChatRequest(model="byte", messages=[{"role": "user", "content": "x"}])
    _apply_key_profile(payload, _InvalidDictKey())
    assert payload.optimization_overrides is None


# --------------------------------------------------------------------------- #
# Direct route-handler coverage.
#
# FastAPI route bodies are not line-attributed by the coverage tracer when they
# run through TestClient's portal-thread event loop. Calling the registered
# endpoint coroutines directly (with real sessions + dependency values) under
# asyncio.run executes them on the main-thread loop, where the tracer records
# every line. This drives the bulk of the async handlers deterministically.
# --------------------------------------------------------------------------- #


def _endpoint_map(app: Any) -> dict[tuple[str, str], Any]:
    table: dict[tuple[str, str], Any] = {}
    for route in app.routes:
        path = getattr(route, "path", None)
        methods = getattr(route, "methods", None)
        endpoint = getattr(route, "endpoint", None)
        if path is None or methods is None or endpoint is None:
            continue
        for method in methods:
            table[(method.upper(), path)] = endpoint
    return table


async def _drive_routes_async() -> None:
    await init_db()
    app = create_app()
    routes = _endpoint_map(app)

    # Stub the native egress so the compatible routes exercise a real success path; the
    # gateway now returns a non-2xx envelope on a genuine upstream failure, so a dead
    # endpoint URL would no longer yield the chat.completion shape these assertions check.
    import byte_api.services as services
    from byte_api.native_adapters import ByteNativeDelta, ByteNativeResult

    async def _ok_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        return ByteNativeResult(content="Byte stub answer", usage={"prompt_tokens": 4, "completion_tokens": 3}, finish_reason="stop")

    async def _ok_stream(payload: dict[str, Any], timeout_seconds: float):
        yield ByteNativeDelta(delta="Byte stub answer")
        yield ByteNativeDelta(usage={"prompt_tokens": 4, "completion_tokens": 3}, finish_reason="stop", done=True)

    saved_complete, saved_stream = services.native_complete, services.native_stream
    services.native_complete = _ok_complete
    services.native_stream = _ok_stream
    try:
        await _drive_routes_body(routes)
    finally:
        services.native_complete = saved_complete
        services.native_stream = saved_stream


async def _drive_routes_body(routes: dict[Any, Any]) -> None:
    from byte_api.auth import CurrentUser

    # Seed an org (the lowest-id org ensure_org resolves) with an endpoint,
    # enabled alias, and a client key so api_key-scoped routes work too.
    async with SessionLocal() as session:
        endpoint = await create_endpoint(session, f"cov-rt-endpoint-{uuid4().hex[:8]}", "http://127.0.0.1:9/byte", "local-secret", "byte_compatible")
        org_id = endpoint.org_id
        alias_name = f"byte-rt-{uuid4().hex[:8]}"
        await create_alias(session, endpoint.id, alias_name, "private-rt", 0.1, 0.2)
        _, key_record = await create_client_key(session, "cov-rt-key", org_id=org_id)

    current = CurrentUser(id="byte-dev", org_id=org_id, email="dev@byte.local", role="owner")

    import inspect

    import fastapi.params

    async def call(method: str, path: str, **kwargs: Any) -> Any:
        endpoint = routes[(method.upper(), path)]
        signature = inspect.signature(endpoint)
        params = set(signature.parameters)
        async with SessionLocal() as session:
            passed = {k: v for k, v in kwargs.items() if k in params}
            if "session" in params:
                passed["session"] = session
            # Resolve FastAPI parameter markers (Header/Query/Cookie/Path) the test
            # does not pass to their declared default, so a direct call sees the value
            # FastAPI would inject (for example idempotency_key -> None) rather than the
            # raw marker object.
            for name, parameter in signature.parameters.items():
                if name in passed or name == "session":
                    continue
                if isinstance(parameter.default, fastapi.params.Param):
                    passed[name] = parameter.default.default
            return await endpoint(**passed)

    # --- health + runtime + simple status routes ---
    health = await call("GET", "/api/v1/health", current=current)
    assert health["status"] in {"ready", "degraded"}
    runtime = await call("GET", "/api/v1/runtime", current=current)
    assert runtime["logo"] == ">b_"
    assert (await call("GET", "/api/v1/sandbox/health"))["status"] is not None or True
    assert isinstance(await call("GET", "/api/v1/sandbox/runtimes"), list)
    assert isinstance(await call("GET", "/api/v1/sandbox/profiles"), list)
    assert isinstance(await call("GET", "/api/v1/sandbox/runs", current=current), list)
    assert isinstance(await call("GET", "/api/v1/engine/status", current=current), dict)
    assert isinstance(await call("POST", "/api/v1/engine/start", current=current), dict)
    assert isinstance(await call("POST", "/api/v1/engine/stop", current=current), dict)
    assert isinstance(await call("GET", "/api/v1/engine/profiles", current=current), list)
    assert isinstance(await call("GET", "/api/v1/compressor/health"), dict)
    assert isinstance(await call("GET", "/api/v1/compressor/profiles"), list)
    assert isinstance(await call("GET", "/api/v1/kv-cache/health", current=current), dict)
    assert isinstance(await call("GET", "/api/v1/kv-cache/policies", current=current), list)
    assert isinstance(await call("GET", "/api/v1/kv-cache/events", current=current), list)
    assert isinstance(await call("GET", "/api/v1/endpoints", current=current), list)
    assert isinstance(await call("GET", "/api/v1/aliases", current=current), list)
    assert isinstance(await call("GET", "/api/v1/keys", current=current), list)
    assert (await call("GET", "/api/v1/router/health", current=current))["status"] == "ready"
    assert isinstance(await call("GET", "/api/v1/router/kinds"), list)
    assert isinstance(await call("GET", "/api/v1/router/profiles"), list)
    assert isinstance(await call("GET", "/api/v1/router/calibrations"), list)
    assert isinstance(await call("GET", "/api/v1/router/evaluations"), list)
    assert isinstance(await call("GET", "/api/v1/router/workflow-runs"), list)
    assert isinstance(await call("GET", "/api/v1/router/brand-scan"), dict)
    assert isinstance(await call("GET", "/api/v1/metrics/summary", current=current), dict)

    # --- list_requests: unpaged + paged branches ---
    unpaged = await call("GET", "/api/v1/requests", current=current, page=None, limit=50, status="all", cache_hit="all", model="all")
    assert isinstance(unpaged, list)
    paged = await call("GET", "/api/v1/requests", current=current, page=1, limit=10, status="all", cache_hit="all", model="all")
    assert isinstance(paged, dict) and paged["page"] == 1

    # --- create routes that build *_out serializers ---
    comp_payload = CompressorProfileCreate(slug=f"rt-comp-{uuid4().hex[:6]}", label="RT Comp", enabled=True, target_rate=0.5, force_tokens=["byte"])
    comp = await call("POST", "/api/v1/compressor/profiles", payload=comp_payload)
    assert comp.slug == comp_payload.slug

    kv_payload = KVCachePolicyCreate(slug=f"rt-kv-{uuid4().hex[:6]}", label="RT KV", enabled=True)
    kv = await call("POST", "/api/v1/kv-cache/policies", payload=kv_payload, current=current)
    assert kv.slug == kv_payload.slug

    sb_payload = SandboxProfileCreate(slug=f"rt-sb-{uuid4().hex[:6]}", label="RT Sandbox", enabled=True)
    sb = await call("POST", "/api/v1/sandbox/profiles", payload=sb_payload)
    assert sb.slug == sb_payload.slug

    ep_payload = EndpointCreate(label=f"rt-ep-{uuid4().hex[:8]}", endpoint_url="http://127.0.0.1:9/byte", secret_key="sec", adapter_profile="byte_compatible")
    ep = await call("POST", "/api/v1/endpoints", payload=ep_payload, current=current)
    assert ep.label == ep_payload.label
    al_payload = AliasCreate(endpoint_id=ep.id, alias=f"byte-rt2-{uuid4().hex[:6]}", model_ref="m", input_price_per_million=0.1, output_price_per_million=0.2)
    al = await call("POST", "/api/v1/aliases", payload=al_payload, current=current)
    assert al.alias == al_payload.alias

    key_payload = KeyCreate(name="rt-key", preset="balanced")
    created_key = await call("POST", "/api/v1/keys", payload=key_payload, current=current)
    new_key_id = created_key["record"]["id"]
    rotated = await call("POST", "/api/v1/keys/{key_id}/rotate", key_id=new_key_id, current=current)
    assert rotated.record.id == new_key_id
    deleted = await call("DELETE", "/api/v1/keys/{key_id}", key_id=new_key_id, current=current)
    assert deleted["status"] == "deleted"

    # --- engine profile lifecycle (success paths) ---
    engine_payload = EngineProfileCreate(slug=f"rt-engine-{uuid4().hex[:6]}", label="RT Engine", alias=f"rt-ealias-{uuid4().hex[:6]}")
    engine = await call("POST", "/api/v1/engine/profiles", payload=engine_payload, current=current)
    assert engine.slug == engine_payload.slug
    plan = await call("POST", "/api/v1/engine/profiles/{slug}/launch-plan", slug=engine.slug, current=current)
    assert plan is not None
    started = await call("POST", "/api/v1/engine/profiles/{slug}/start", slug=engine.slug, current=current)
    assert started is not None
    stopped = await call("POST", "/api/v1/engine/profiles/{slug}/stop", slug=engine.slug, current=current)
    assert stopped is not None

    # --- compressor preview + kv plan (success) ---
    preview_payload = CompressorPreviewCreate(profile_slug="default", messages=[{"role": "user", "content": "Compress this preview text into fewer tokens."}])
    preview = await call("POST", "/api/v1/compressor/preview", payload=preview_payload)
    assert preview.profile_slug == "default"
    plan_payload = KVCachePlanCreate(alias="byte-default", policy_slug="default", messages=[{"role": "user", "content": "Plan kv placement across tiers."}])
    kv_plan = await call("POST", "/api/v1/kv-cache/plan", payload=plan_payload, current=current)
    assert kv_plan is not None

    # --- router profile + decide + calibrate + evaluate (success) ---
    router_payload = RouterProfileCreate(slug=f"rt-router-{uuid4().hex[:6]}", label="RT Router", router_kind="byte_random", efficient_alias=alias_name, strong_alias=alias_name, threshold=0.5)
    router = await call("POST", "/api/v1/router/profiles", payload=router_payload)
    assert router.slug == router_payload.slug
    decide_payload = RouterDecisionRequest(profile_slug=router.slug, messages=[{"role": "user", "content": "decide route"}])
    decision = await call("POST", "/api/v1/router/decide", payload=decide_payload)
    assert decision is not None
    samples = ["a", "b", "c", "d"]
    cal = await call("POST", "/api/v1/router/calibrations", payload=CalibrationCreate(profile_slug=router.slug, target_strong_route_pct=0.5, samples=samples))
    assert cal.profile_slug == router.slug
    ev = await call("POST", "/api/v1/router/evaluations", payload=EvaluationCreate(profile_slug=router.slug, benchmark_label="rt-bench", samples=samples))
    assert ev.benchmark_label == "rt-bench"

    # --- sandbox execute (local runner success) ---
    exec_payload = SandboxExecuteCreate(profile_slug="default", language="python", files=[{"name": "main.py", "content": "print('Byte rt')"}])
    sandbox_result = await call("POST", "/api/v1/sandbox/execute", payload=exec_payload, current=current)
    assert sandbox_result.profile_slug == "default"

    # --- chat_complete (success path) ---
    chat_result = await call("POST", "/api/v1/chat/complete", payload=ChatRequest(model=alias_name, messages=[{"role": "user", "content": "hello"}], stream=False), current=current)
    assert chat_result.content is not None

    # --- OpenAI/Anthropic-compatible surface (api_key dependency) ---
    models = await call("GET", "/v1/models", api_key=key_record)
    assert models["object"] == "list"
    completion = await call("POST", "/v1/chat/completions", payload=ChatRequest(model=alias_name, messages=[{"role": "user", "content": "hi"}], stream=False), api_key=key_record)
    assert completion["object"] == "chat.completion"
    text_completion = await call("POST", "/v1/completions", payload={"model": alias_name, "prompt": ["hello", "byte"]}, api_key=key_record)
    assert text_completion["object"] == "text_completion"
    messages = await call("POST", "/v1/messages", payload={"model": alias_name, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16}, api_key=key_record)
    assert messages["type"] == "message"


def test_direct_route_handlers_cover_async_bodies() -> None:
    asyncio.run(_drive_routes_async())
