from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest
from byte_api import exact_benchmark
from byte_api.app import create_app
from byte_api.db import SessionLocal
from byte_api.exact_benchmark import (
    LaneResult,
    _persist_pair,
    _quality_result,
    _run_direct_lane,
    ensure_certification_cell,
    evaluate_certification_cell,
)
from byte_api.exact_optimization import (
    METHOD_REGISTRY,
    GateDimensions,
    active_methods_for_cell,
    invalidate_gate_cache,
)
from byte_api.models import ByteOptimizationPairedSample, ByteRequest
from byte_api.native_adapters import ByteNativeError, ByteNativeResult
from byte_api.schemas import ChatRequest
from byte_api.services import create_alias, create_endpoint, ensure_org
from fastapi.testclient import TestClient
from sqlalchemy import func, select


def _dimensions(suffix: str) -> GateDimensions:
    endpoint = f"endpoint-{suffix}"
    return GateDimensions(
        adapter_profile="byte_compatible",
        endpoint_fingerprint=endpoint,
        model_alias=f"model-{suffix}",
        api_surface="chat",
        workload_family="coding",
        stream_mode="nonstream",
        tool_mode="no_tools",
        modality="text",
        harness="cline",
        provider_family="byte_compatible",
        model_revision=f"model-{suffix}",
        capability_signature=endpoint,
        context_regime="coding",
    )


def _sample(certification_id: str, org_id: int, *, index: int) -> ByteOptimizationPairedSample:
    return ByteOptimizationPairedSample(
        pair_id=str(uuid4()),
        org_id=org_id,
        gate_cell_id=None,
        certification_id=certification_id,
        randomized_order="direct_first" if index % 2 else "byte_first",
        direct_endpoint_identity="identity",
        byte_endpoint_identity="identity",
        direct_payload_hash=f"direct-{index}",
        byte_payload_hash=f"byte-{index}",
        endpoint_identity_match=True,
        eligible=True,
        measurement_basis="paired_certified",
        direct_usage_state="trusted",
        byte_usage_state="trusted",
        direct_input_tokens=100,
        direct_output_tokens=20,
        byte_input_tokens=70,
        byte_output_tokens=20,
        direct_cost_usd=1.0,
        byte_cost_usd=0.7,
        direct_ttft_ms=100.0,
        byte_ttft_ms=90.0,
        direct_latency_ms=500.0,
        byte_latency_ms=450.0,
        byte_planning_ms=2.0,
        byte_cache_lookup_ms=1.0,
        byte_persistence_ms=1.0,
        quality_validator="python_compile",
        direct_quality_passed=True,
        byte_quality_passed=True,
        quality_result_json='{"passed":true}',
        method_ids_json='["byte_causal_context"]',
    )


def test_certification_promotes_after_two_independent_30_sample_windows() -> None:
    async def scenario() -> None:
        async with SessionLocal() as session:
            org = await ensure_org(session)
            dimensions = _dimensions(uuid4().hex[:8])
            certification = await ensure_certification_cell(
                session,
                org.id,
                dimensions,
                "byte_causal_context",
            )
            session.add_all([_sample(certification.id, org.id, index=index) for index in range(30)])
            await session.commit()
            first = await evaluate_certification_cell(session, certification)
            assert first["evaluated"] is True
            assert first["activation_state"] == "observing"
            assert certification.consecutive_passing_windows == 1
            assert certification.observed_direct_p50_ms == 500.0

            session.add_all([_sample(certification.id, org.id, index=index + 30) for index in range(30)])
            await session.commit()
            second = await evaluate_certification_cell(session, certification)
            assert second["evaluated"] is True
            assert second["activation_state"] == "active"
            assert certification.consecutive_passing_windows == 2
            assert certification.cost_reduction_lcb_pct >= 25.0
            assert certification.ttft_delta_ucb_ms <= 0
            assert certification.p50_delta_ucb_ms <= 0
            assert certification.p95_delta_ucb_ms <= 0
            assert certification.predicted_overhead_ms == 4.0

            active = await active_methods_for_cell(session, org.id, dimensions)
            assert "byte_causal_context" in active

            certification.predicted_overhead_ms = 26.0
            await session.commit()
            invalidate_gate_cache(org.id)
            active = await active_methods_for_cell(session, org.id, dimensions)
            assert "byte_causal_context" not in active

    with TestClient(create_app()) as client:
        assert client.portal is not None
        client.portal.call(scenario)


def test_verified_quality_regression_immediately_demotes_active_certification() -> None:
    async def scenario() -> None:
        async with SessionLocal() as session:
            org = await ensure_org(session)
            method_id = "byte_causal_context"
            certification = await ensure_certification_cell(
                session,
                org.id,
                _dimensions(uuid4().hex[:8]),
                method_id,
            )
            certification.activation_state = "active"
            certification.consecutive_passing_windows = 2
            await session.commit()
            direct = LaneResult(
                content="valid",
                tool_calls=[],
                metrics={
                    "status": "ok",
                    "usage_state": "trusted",
                    "byte_cost_usd": 1.0,
                    "optimizations": {
                        "measurement_lane": "direct",
                        "endpoint_identity": "same",
                        "direct_payload_snapshot": {"payload_hash": "direct"},
                    },
                },
                wall_latency_ms=500,
                ttft_ms=100,
            )
            byte = LaneResult(
                content="invalid",
                tool_calls=[],
                metrics={
                    "status": "ok",
                    "usage_state": "trusted",
                    "byte_cost_usd": 0.7,
                    "optimizations": {
                        "endpoint_identity": "same",
                        "byte_payload_hash": "byte",
                        "method_effects": {
                            method_id: {
                                "eligible": True,
                                "applied": True,
                                "certification_id": certification.id,
                                "physical_input_tokens_removed": 30,
                            }
                        },
                    },
                },
                wall_latency_ms=450,
                ttft_ms=90,
            )
            await _persist_pair(
                session,
                org_id=org.id,
                certification=certification,
                method_id=method_id,
                randomized_order="direct_first",
                direct=direct,
                byte=byte,
                eligible=True,
                no_opportunity_reason="quality_regression",
                measurement_basis="none",
                direct_quality_passed=True,
                byte_quality_passed=False,
                quality_result={"validator": "python_compile", "passed": False},
            )
            assert certification.activation_state == "demoted"
            assert certification.consecutive_passing_windows == 0
            assert certification.last_failure_reason == "quality_regression"

    with TestClient(create_app()) as client:
        assert client.portal is not None
        client.portal.call(scenario)


def test_single_slower_pair_does_not_reset_a_passing_certification_window() -> None:
    async def scenario() -> None:
        async with SessionLocal() as session:
            org = await ensure_org(session)
            method_id = "byte_causal_context"
            certification = await ensure_certification_cell(
                session,
                org.id,
                _dimensions(uuid4().hex[:8]),
                method_id,
            )
            certification.activation_state = "observing"
            certification.consecutive_passing_windows = 1
            await session.commit()
            direct = LaneResult(
                content="777",
                tool_calls=[],
                metrics={
                    "status": "ok",
                    "usage_state": "trusted",
                    "byte_cost_usd": 1.0,
                    "optimizations": {
                        "measurement_lane": "direct",
                        "endpoint_identity": "same",
                        "direct_payload_snapshot": {"payload_hash": "direct"},
                    },
                },
                wall_latency_ms=500,
                ttft_ms=100,
            )
            byte = LaneResult(
                content="777",
                tool_calls=[],
                metrics={
                    "status": "ok",
                    "usage_state": "trusted",
                    "byte_cost_usd": 0.5,
                    "optimizations": {
                        "endpoint_identity": "same",
                        "byte_payload_hash": "byte",
                        "method_effects": {
                            method_id: {
                                "eligible": True,
                                "applied": True,
                                "certification_id": certification.id,
                                "physical_input_tokens_removed": 100,
                            }
                        },
                    },
                },
                wall_latency_ms=510,
                ttft_ms=110,
            )

            await _persist_pair(
                session,
                org_id=org.id,
                certification=certification,
                method_id=method_id,
                randomized_order="direct_first",
                direct=direct,
                byte=byte,
                eligible=True,
                no_opportunity_reason="",
                measurement_basis="paired_certified",
                direct_quality_passed=True,
                byte_quality_passed=True,
                quality_result={"validator": "numeric", "passed": True},
            )

            assert certification.activation_state == "observing"
            assert certification.consecutive_passing_windows == 1
            assert certification.last_failure_reason == ""

    with TestClient(create_app()) as client:
        assert client.portal is not None
        client.portal.call(scenario)


def test_direct_lane_bypasses_byte_persistence_and_retries_only_same_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str]] = []

    async def fake_complete(payload: dict[str, object], timeout_seconds: float = 60.0) -> ByteNativeResult:
        _ = timeout_seconds
        calls.append((str(payload["endpoint_url"]), str(payload["model_ref"])))
        if len(calls) == 1:
            raise ByteNativeError("BYTE_NATIVE_RATE_LIMITED", "slow", status=429)
        return ByteNativeResult(
            content="direct result",
            usage={"prompt_tokens": 12, "completion_tokens": 3},
            model=str(payload["model_ref"]),
            finish_reason="stop",
        )

    monkeypatch.setattr(exact_benchmark, "native_complete", fake_complete)

    async def scenario() -> None:
        async with SessionLocal() as session:
            org = await ensure_org(session)
            suffix = uuid4().hex[:8]
            endpoint = await create_endpoint(
                session,
                f"direct-{suffix}",
                "https://direct-provider.test/v1",
                f"secret-{suffix}",
                "byte_compatible",
                org_id=org.id,
            )
            alias = await create_alias(
                session,
                endpoint.id,
                f"direct-model-{suffix}",
                "provider-model-direct",
                2.0,
                4.0,
                org_id=org.id,
            )
            before = int((await session.execute(select(func.count()).select_from(ByteRequest))).scalar_one())
            result = await _run_direct_lane(
                session,
                org.id,
                ChatRequest(
                    model=alias.alias,
                    messages=[{"role": "user", "content": "Return the exact result."}],
                    temperature=0,
                ),
                harness="cline",
                api_surface="chat",
            )
            after = int((await session.execute(select(func.count()).select_from(ByteRequest))).scalar_one())
            assert result.status == "ok"
            assert result.content == "direct result"
            assert result.usage_state == "trusted"
            assert result.optimizations["same_endpoint_retries"] == 1
            assert result.endpoint_identity
            assert result.metrics["cost_usd"] > 0
            assert before == after

    with TestClient(create_app()) as client:
        assert client.portal is not None
        client.portal.call(scenario)
    assert calls == [
        ("https://direct-provider.test/v1", "provider-model-direct"),
        ("https://direct-provider.test/v1", "provider-model-direct"),
    ]


def test_registry_version_is_bound_to_persisted_method_effect() -> None:
    assert METHOD_REGISTRY["byte_causal_context"].version == "3"


def test_tool_quality_does_not_pass_on_equal_empty_tool_traces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_blinded(*_args: object, **_kwargs: object):
        return (
            True,
            False,
            {
                "validator": "blinded_byte_judge",
                "passed": False,
                "details": {"direct_score": 4, "byte_score": 1},
            },
        )

    monkeypatch.setattr(exact_benchmark, "_blinded_quality", fake_blinded)
    request = ChatRequest(
        model="model-a",
        messages=[{"role": "user", "content": "Run the failing command."}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "run_commands",
                    "parameters": {"type": "object"},
                },
            }
        ],
    )
    direct = LaneResult(
        content="The command failed as expected.",
        tool_calls=[],
        metrics={"status": "ok", "optimizations": {}},
        wall_latency_ms=100,
        ttft_ms=50,
    )
    byte = LaneResult(
        content="The command succeeded.",
        tool_calls=[],
        metrics={
            "status": "ok",
            "optimizations": {"tool_turn_pairing_preserved": True},
        },
        wall_latency_ms=90,
        ttft_ms=45,
    )

    direct_passed, byte_passed, result = asyncio.run(
        _quality_result(
            request,
            direct,
            byte,
            validator="tool_names_arguments_results",
            provider_payload={},
        )
    )

    assert direct_passed is True
    assert byte_passed is False
    assert result["passed"] is False
    assert result["content"]["details"]["byte_score"] == 1
