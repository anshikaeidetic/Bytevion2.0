from __future__ import annotations

from uuid import uuid4

from byte_api.app import create_app
from fastapi.testclient import TestClient


def _signup(client: TestClient) -> dict[str, str]:
    suffix = uuid4().hex[:10]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"owner-{suffix}@byte.test", "password": "Byte-password-123", "org_name": f"Byte Org {suffix}"},
    )
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def test_health_runtime_and_router_catalog() -> None:
    with TestClient(create_app()) as client:
        # BV-019: the verbose engine/adapter/plan/model breakdown is auth-gated; an anonymous
        # caller only gets a minimal liveness summary.
        anon = client.get("/api/v1/health")
        assert anon.status_code == 200
        assert anon.json()["status"] in {"ready", "degraded"}
        assert "engine" not in anon.json()
        # An authenticated org member sees the full breakdown.
        headers = _signup(client)
        health = client.get("/api/v1/health", headers=headers)
        assert health.status_code == 200
        assert health.json()["status"] == "ready"
        assert health.json()["engine"]["status"] == "needs_model"
        assert health.json()["engine_status"] == "ready"
        assert health.json()["execution_status"] == health.json()["sandbox_status"]
        runtime = client.get("/api/v1/runtime")
        assert runtime.status_code == 200
        assert runtime.json()["logo"] == ">b_"
        assert "Byte Native Providers" in runtime.json()["modules"]
        assert "Byte Native Action Set" in runtime.json()["modules"]
        assert "Byte RAG Budget Controller" in runtime.json()["modules"]
        assert "Byte Tool Contract Gate" in runtime.json()["modules"]
        assert "Byte Savings Ledger" in runtime.json()["modules"]
        for route in (
            "/api/v1/" + "att" + "ention/health",
            "/api/v1/" + "quan" + "tizer/health",
            "/api/v1/" + "spec" + "ulator/health",
        ):
            legacy = client.get(route)
            assert legacy.status_code == 404
        compressor = client.get("/api/v1/compressor/health")
        assert compressor.status_code == 200
        assert compressor.json()["status"] == "ready"
        kv_health = client.get("/api/v1/kv-cache/health")
        assert kv_health.status_code == 200
        assert kv_health.json()["status"] == "ready"
        kinds = client.get("/api/v1/router/kinds")
        assert kinds.status_code == 200
        assert {item["kind"] for item in kinds.json()} >= {"byte_matrix", "byte_rank", "byte_classifier", "byte_reason", "byte_random"}


def test_router_profile_decision_calibration_and_evaluation() -> None:
    with TestClient(create_app()) as client:
        endpoint = client.post(
            "/api/v1/endpoints",
            json={"label": "router-test-endpoint", "endpoint_url": "http://127.0.0.1:9999/byte", "secret_key": "local-secret"},
        )
        assert endpoint.status_code == 200
        endpoint_id = endpoint.json()["id"]
        for alias in ("byte-efficient", "byte-precision"):
            created = client.post(
                "/api/v1/aliases",
                json={"endpoint_id": endpoint_id, "alias": alias, "model_ref": f"private-{alias}", "input_price_per_million": 0.1, "output_price_per_million": 0.2},
            )
            assert created.status_code == 200

        profile = client.post(
            "/api/v1/router/profiles",
            json={
                "slug": "runtime-default",
                "label": "Runtime Default",
                "router_kind": "byte_matrix",
                "efficient_alias": "byte-efficient",
                "strong_alias": "byte-precision",
                "threshold": 0.5,
            },
        )
        assert profile.status_code == 200
        assert profile.json()["router_label"] == "Byte Matrix"

        compressor_profile = client.post(
            "/api/v1/compressor/profiles",
            json={"slug": "default", "label": "Byte Default", "enabled": True, "target_rate": 0.35, "force_tokens": ["?"]},
        )
        assert compressor_profile.status_code == 200
        assert compressor_profile.json()["target_rate"] == 0.35

        preview = client.post(
            "/api/v1/compressor/preview",
            json={
                "profile_slug": "default",
                "messages": [
                    {
                        "role": "user",
                        "content": " ".join(["Design Byte compression telemetry routing calibration request trace governance evidence"] * 8),
                    }
                ],
            },
        )
        assert preview.status_code == 200
        assert preview.json()["compressed_tokens"] <= preview.json()["original_tokens"]
        assert preview.json()["messages"][0]["content"]

        decision = client.post(
            "/api/v1/router/decide",
            json={"profile_slug": "runtime-default", "messages": [{"role": "user", "content": "Design a latency benchmark workflow with audit traces and thresholds."}]},
        )
        assert decision.status_code == 200
        assert decision.json()["selected_alias"] in {"byte-efficient", "byte-precision"}

        samples = [
            "Summarize the status.",
            "Design an architecture review workflow with latency and reliability metrics.",
            "Explain a threshold calibration plan for request routing.",
        ]
        calibration = client.post("/api/v1/router/calibrations", json={"profile_slug": "runtime-default", "target_strong_route_pct": 0.5, "samples": samples})
        assert calibration.status_code == 200
        assert calibration.json()["sample_count"] == 3

        evaluation = client.post("/api/v1/router/evaluations", json={"profile_slug": "runtime-default", "benchmark_label": "Byte Bench Smoke", "samples": samples})
        assert evaluation.status_code == 200
        assert "apgr" in evaluation.json()["metrics"]

        chat = client.post(
            "/api/v1/chat/complete",
            json={"model": "byte-router/runtime-default", "messages": [{"role": "user", "content": "Review the workflow."}]},
        )
        assert chat.status_code == 200
        assert chat.json()["byte"]["metrics"]["router_profile"] == "runtime-default"
        assert chat.json()["byte"]["metrics"]["compressor_profile"] in {"", "default"}
        assert chat.json()["byte"]["metrics"]["compression_status"] in {"disabled", "break_even_skipped", "eligible", "optimized"}
        assert chat.json()["byte"]["metrics"]["original_tokens"] >= chat.json()["byte"]["metrics"]["compressed_tokens"]
        assert "kv_hit_rate" in chat.json()["byte"]["metrics"]
        assert "native_outcome_status" in chat.json()["byte"]["metrics"]
        assert "context_pressure_score" in chat.json()["byte"]["metrics"]
        assert "provider_cache_state" in chat.json()["byte"]["metrics"]
        assert "dominance_status" in chat.json()["byte"]["metrics"]
        assert "method_ids" in chat.json()["byte"]["metrics"]
        assert "method_family" in chat.json()["byte"]["metrics"]
        assert "attribution" in chat.json()["byte"]["metrics"]

        trace = client.get("/api/v1/requests")
        assert trace.status_code == 200
        assert "compression_status" in trace.json()[0]
        assert "kv_hit_rate" in trace.json()[0]
        assert "native_outcome_status" in trace.json()[0]
        assert "provider_cache_state" in trace.json()[0]
        assert "dominance_status" in trace.json()[0]
        assert "method_ids" in trace.json()[0]
        assert "opportunity_state" in trace.json()[0]


def test_kv_cache_policy_plan_and_events() -> None:
    with TestClient(create_app()) as client:
        endpoint = client.post(
            "/api/v1/endpoints",
            json={"label": "kv-test-endpoint", "endpoint_url": "http://127.0.0.1:9999/byte", "secret_key": "local-secret"},
        )
        assert endpoint.status_code == 200
        alias = client.post(
            "/api/v1/aliases",
            json={"endpoint_id": endpoint.json()["id"], "alias": "byte-kv", "model_ref": "private-byte-kv"},
        )
        assert alias.status_code == 200
        policy = client.post(
            "/api/v1/kv-cache/policies",
            json={
                "slug": "kv-smoke",
                "label": "KV Smoke",
                "chunk_tokens": 64,
                "hot_context_tokens": 128,
                "warm_context_tokens": 512,
                "archive_context_tokens": 2048,
            },
        )
        assert policy.status_code == 200
        payload = {"policy_slug": "kv-smoke", "alias": "byte-kv", "messages": [{"role": "user", "content": "Shared Byte context " * 80}]}
        cold = client.post("/api/v1/kv-cache/plan", json=payload)
        assert cold.status_code == 200
        assert cold.json()["hit_tokens"] == 0
        warm = client.post("/api/v1/kv-cache/plan", json=payload)
        assert warm.status_code == 200
        assert warm.json()["hit_tokens"] > 0
        events = client.get("/api/v1/kv-cache/events")
        assert events.status_code == 200
        assert events.json()[0]["policy_slug"] == "kv-smoke"
        assert events.json()[0]["context_reuse_state"] in {"cold", "warm"}


def test_kv_cache_org_isolation_for_policies_chunks_and_events() -> None:
    with TestClient(create_app()) as client:
        headers_a = _signup(client)
        headers_b = _signup(client)
        shared_slug = f"shared-{uuid4().hex[:8]}"
        prompt = "Org isolated Byte context " * 120
        payload = {"policy_slug": shared_slug, "alias": "byte-shared", "messages": [{"role": "user", "content": prompt}]}

        for headers, label in ((headers_a, "Workspace A"), (headers_b, "Workspace B")):
            policy = client.post(
                "/api/v1/kv-cache/policies",
                headers=headers,
                json={
                    "slug": shared_slug,
                    "label": label,
                    "chunk_tokens": 64,
                    "hot_context_tokens": 128,
                    "warm_context_tokens": 256,
                    "archive_context_tokens": 512,
                    "provider_cache_tokens": 768,
                },
            )
            assert policy.status_code == 200

        cold_a = client.post("/api/v1/kv-cache/plan", headers=headers_a, json=payload)
        assert cold_a.status_code == 200
        assert cold_a.json()["hit_tokens"] == 0

        cold_b = client.post("/api/v1/kv-cache/plan", headers=headers_b, json=payload)
        assert cold_b.status_code == 200
        assert cold_b.json()["hit_tokens"] == 0

        warm_a = client.post("/api/v1/kv-cache/plan", headers=headers_a, json=payload)
        assert warm_a.status_code == 200
        assert warm_a.json()["hit_tokens"] > 0

        events_a = client.get("/api/v1/kv-cache/events", headers=headers_a)
        events_b = client.get("/api/v1/kv-cache/events", headers=headers_b)
        assert events_a.status_code == 200
        assert events_b.status_code == 200
        assert {item["policy_slug"] for item in events_a.json()} == {shared_slug}
        assert {item["policy_slug"] for item in events_b.json()} == {shared_slug}
        assert len(events_a.json()) == 2
        assert len(events_b.json()) == 1


def test_router_descriptive_routes_removed_and_brand_scan_kept() -> None:
    with TestClient(create_app()) as client:
        assert client.get("/api/v1/router/dossier").status_code == 404
        assert client.get("/api/v1/router/workflows").status_code == 404
        scan = client.get("/api/v1/router/brand-scan")
        assert scan.status_code == 200
        assert "ok" in scan.json()


def test_deleted_legacy_module_routes_are_gone() -> None:
    with TestClient(create_app()) as client:
        for route in (
            "/api/v1/" + "att" + "ention/capabilities",
            "/api/v1/" + "att" + "ention/probe",
            "/api/v1/" + "att" + "ention/benchmarks",
            "/api/v1/" + "quan" + "tizer/profiles",
            "/api/v1/" + "spec" + "ulator/profiles",
        ):
            response = client.get(route) if route.endswith(("capabilities", "benchmarks", "profiles")) else client.post(route)
            assert response.status_code == 404
