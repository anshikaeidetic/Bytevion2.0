from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from .auth import CurrentUser, require_admin, require_user
from .db import get_session
from .exact_benchmark import run_exact_embedding_pair, run_exact_pair
from .exact_optimization import (
    GATE_WINDOW_DAYS,
    METHOD_REGISTRY,
    METHOD_VERSION,
    PairedMeasurement,
    evaluate_portfolio_window,
    percentile,
    registry_payload,
)
from .harness_catalog import HARNESS_BY_KEY, catalog_payload, is_supported_harness, render_configuration
from .models import (
    ByteMethodCertification,
    ByteOptimizationPairedSample,
    BytePrefixSurvivalStat,
    ByteRequest,
    ByteRequestMethodEffect,
)
from .optimization_reporting import rollup_method_effects
from .schemas import ChatRequest


class ExactMatrixIn(BaseModel):
    model: str = Field(min_length=1, max_length=120)
    harness: str = Field(min_length=1, max_length=80)
    method_ids: list[str] = Field(
        default_factory=lambda: list(METHOD_REGISTRY),
        min_length=1,
        max_length=len(METHOD_REGISTRY),
    )
    samples_per_cell: int = Field(default=30, ge=30, le=30)
    requests: list[dict[str, Any]] = Field(min_length=1, max_length=30)

def _sample_payload(row: ByteOptimizationPairedSample) -> dict[str, Any]:
    return {
        "id": row.id,
        "pair_id": row.pair_id,
        "request_id": row.request_id,
        "certification_id": row.certification_id,
        "randomized_order": row.randomized_order,
        "endpoint_identity_match": row.endpoint_identity_match,
        "eligible": row.eligible,
        "no_opportunity_reason": row.no_opportunity_reason,
        "measurement_basis": row.measurement_basis,
        "direct_usage_state": row.direct_usage_state,
        "byte_usage_state": row.byte_usage_state,
        "direct_input_tokens": row.direct_input_tokens,
        "direct_output_tokens": row.direct_output_tokens,
        "byte_input_tokens": row.byte_input_tokens,
        "byte_output_tokens": row.byte_output_tokens,
        "cache_skipped_input_tokens": row.cache_skipped_input_tokens,
        "provider_cached_input_tokens": row.provider_cached_input_tokens,
        "provider_cache_write_input_tokens": row.provider_cache_write_input_tokens,
        "physical_input_tokens_removed": row.physical_input_tokens_removed,
        "direct_cost_usd": row.direct_cost_usd,
        "byte_cost_usd": row.byte_cost_usd,
        "direct_ttft_ms": row.direct_ttft_ms,
        "byte_ttft_ms": row.byte_ttft_ms,
        "direct_latency_ms": row.direct_latency_ms,
        "byte_latency_ms": row.byte_latency_ms,
        "byte_planning_ms": row.byte_planning_ms,
        "byte_cache_lookup_ms": row.byte_cache_lookup_ms,
        "byte_persistence_ms": row.byte_persistence_ms,
        "direct_retries": row.direct_retries,
        "byte_retries": row.byte_retries,
        "quality_validator": row.quality_validator,
        "direct_quality_passed": row.direct_quality_passed,
        "byte_quality_passed": row.byte_quality_passed,
        "quality_result": json.loads(row.quality_result_json or "{}"),
        "method_ids": json.loads(row.method_ids_json or "[]"),
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }


async def _overview(session: AsyncSession, org_id: int) -> dict[str, Any]:
    certifications = list(
        (
            await session.execute(
                select(ByteMethodCertification).where(
                    (ByteMethodCertification.org_id == org_id)
                    | (ByteMethodCertification.org_id.is_(None)),
                    ByteMethodCertification.method_version == METHOD_VERSION,
                )
            )
        ).scalars()
    )
    samples = list(
        (
            await session.execute(
                select(ByteOptimizationPairedSample)
                .where(ByteOptimizationPairedSample.org_id == org_id)
                .where(ByteOptimizationPairedSample.created_at >= datetime.now(UTC) - timedelta(days=GATE_WINDOW_DAYS))
                .order_by(ByteOptimizationPairedSample.created_at.desc())
                .limit(100)
            )
        ).scalars()
    )
    eligible = [sample for sample in samples if sample.eligible]
    trusted = [
        sample
        for sample in samples
        if sample.direct_usage_state == "trusted"
        and sample.byte_usage_state == "trusted"
    ]
    # The product SLO is deliberately fail-closed over every paired request. Invalid
    # identity, untrusted usage, a quality miss, and a measured no-op all remain in
    # the denominator and can block promotion instead of disappearing from the view.
    portfolio = evaluate_portfolio_window(
        [
            PairedMeasurement(
                direct_cost_usd=row.direct_cost_usd,
                byte_cost_usd=row.byte_cost_usd,
                direct_ttft_ms=row.direct_ttft_ms,
                byte_ttft_ms=row.byte_ttft_ms,
                direct_latency_ms=row.direct_latency_ms,
                byte_latency_ms=row.byte_latency_ms,
                direct_quality_passed=row.direct_quality_passed,
                byte_quality_passed=row.byte_quality_passed,
                endpoint_identity_match=row.endpoint_identity_match,
                usage_trusted=row.direct_usage_state == "trusted"
                and row.byte_usage_state == "trusted",
                eligible=row.eligible,
                created_at=row.created_at
                if row.created_at.tzinfo
                else row.created_at.replace(tzinfo=UTC),
            )
            for row in samples
        ]
    )
    direct_cost = sum(float(sample.direct_cost_usd or 0.0) for sample in trusted)
    byte_cost = sum(float(sample.byte_cost_usd or 0.0) for sample in trusted)
    no_opportunity: dict[str, int] = {}
    for sample in samples:
        if not sample.eligible:
            reason = str(sample.no_opportunity_reason or "unspecified")
            no_opportunity[reason] = no_opportunity.get(reason, 0) + 1
    effects = list((await session.execute(select(ByteRequestMethodEffect).where(ByteRequestMethodEffect.org_id == org_id, ByteRequestMethodEffect.method_version == METHOD_VERSION).order_by(ByteRequestMethodEffect.id.desc()).limit(2000))).scalars())
    method_rollup = rollup_method_effects(effects)
    direct_latencies = [float(sample.direct_latency_ms or 0.0) for sample in samples]
    byte_latencies = [float(sample.byte_latency_ms or 0.0) for sample in samples]
    direct_ttft = [float(sample.direct_ttft_ms or 0.0) for sample in samples]
    byte_ttft = [float(sample.byte_ttft_ms or 0.0) for sample in samples]
    prefix_counts = (
        await session.execute(
            select(
                func.count(BytePrefixSurvivalStat.id),
                func.coalesce(func.sum(BytePrefixSurvivalStat.observations), 0),
                func.coalesce(func.sum(BytePrefixSurvivalStat.survivals), 0),
            ).where(BytePrefixSurvivalStat.org_id == org_id)
        )
    ).one()
    prefix_observations = int(prefix_counts[1] or 0)
    return {
        "policy": {"name": "Byte Savings Fabric", "version": METHOD_VERSION, "target_cost_reduction_lcb_pct": 25.0, "latency_contract": "never_slower", "traffic_basis": "all_traffic_including_no_opportunity"},
        "summary": {
            "paired_samples": len(samples),
            "eligible_samples": len(eligible),
            "eligibility_rate_pct": (len(eligible) / len(samples) * 100.0) if samples else 0.0,
            "weighted_cost_reduction_pct": portfolio.cost_reduction_pct,
            "cost_reduction_lcb_pct": portfolio.cost_reduction_lcb_pct,
            "slo_passing": portfolio.passed,
            "direct_cost_usd": direct_cost,
            "byte_cost_usd": byte_cost,
            "certification_cells": len(certifications),
            "active_certification_cells": sum(1 for cell in certifications if cell.activation_state == "active"),
            "observing_certification_cells": sum(1 for cell in certifications if cell.activation_state == "observing"),
            "demoted_certification_cells": sum(1 for cell in certifications if cell.activation_state == "demoted"),
            "quality_regressions": sum(1 for sample in eligible if sample.direct_quality_passed and not sample.byte_quality_passed),
            "endpoint_identity_violations": sum(1 for sample in samples if not sample.endpoint_identity_match),
            "usage_untrusted_samples": sum(1 for sample in samples if sample.direct_usage_state != "trusted" or sample.byte_usage_state != "trusted"),
        },
        "latency": {
            "direct_ttft_p50_ms": percentile(direct_ttft, 0.50),
            "byte_ttft_p50_ms": percentile(byte_ttft, 0.50),
            "direct_p50_ms": percentile(direct_latencies, 0.50),
            "byte_p50_ms": percentile(byte_latencies, 0.50),
            "direct_p95_ms": percentile(direct_latencies, 0.95),
            "byte_p95_ms": percentile(byte_latencies, 0.95),
        },
        "cache_lattice": {
            "prefix_cells": int(prefix_counts[0] or 0),
            "observations": prefix_observations,
            "survival_rate_pct": (
                float(prefix_counts[2] or 0) / prefix_observations * 100.0
                if prefix_observations
                else 0.0
            ),
            "content_retained": False,
        },
        "methods": method_rollup,
        "certifications": [
            {
                "id": cell.id,
                "provider_family": cell.provider_family,
                "model_revision": cell.model_revision,
                "native_surface": cell.native_surface,
                "modality": cell.modality,
                "context_regime": cell.context_regime,
                "method_id": cell.method_id,
                "activation_state": cell.activation_state,
                "samples": cell.latest_window_samples,
                "cost_reduction_lcb_pct": cell.cost_reduction_lcb_pct,
                "ttft_delta_ucb_ms": cell.ttft_delta_ucb_ms,
                "p50_delta_ucb_ms": cell.p50_delta_ucb_ms,
                "p95_delta_ucb_ms": cell.p95_delta_ucb_ms,
                "quality_regressions": cell.direct_pass_byte_fail_count,
                "failure_reason": cell.last_failure_reason,
            }
            for cell in certifications
        ],
        "no_opportunity_reasons": [{"reason": reason, "count": count} for reason, count in sorted(no_opportunity.items(), key=lambda item: (-item[1], item[0]))],
    }


def register_exact_routes(app: FastAPI) -> None:
    @app.get("/api/v1/integrations")
    async def integrations(current: CurrentUser = Depends(require_user)) -> dict[str, Any]:
        _ = current
        return {"count": len(HARNESS_BY_KEY), "items": catalog_payload()}

    @app.get("/api/v1/integrations/{harness}/configuration", response_model=None)
    async def integration_configuration(
        harness: str,
        request: Request,
        model: str = Query(default="BYTE_MODEL", min_length=1, max_length=120),
        download: bool = False,
        current: CurrentUser = Depends(require_user),
    ) -> dict[str, Any] | Response:
        _ = current
        try:
            definition, content = render_configuration(
                harness,
                base_url=str(request.base_url).rstrip("/"),
                api_key="BYTE_API_KEY",
                model=model,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail="BYTE_HARNESS_NOT_FOUND") from exc
        if download:
            return Response(
                content=content,
                media_type=definition.content_type,
                headers={"Content-Disposition": f'attachment; filename="{definition.file_name}"'},
            )
        return {"harness": definition.key, "file_name": definition.file_name, "content_type": definition.content_type, "content": content}

    @app.get("/api/v1/optimizations")
    async def optimization_overview(current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        return await _overview(session, current.org_id)

    @app.get("/api/v1/optimizations/registry")
    async def optimization_registry(current: CurrentUser = Depends(require_user)) -> dict[str, Any]:
        _ = current
        return {"version": METHOD_VERSION, "methods": registry_payload()}

    @app.get("/api/v1/optimizations/paired-samples")
    async def paired_samples(
        limit: int = Query(default=100, ge=1, le=1000),
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, Any]:
        rows = list(
            (
                await session.execute(select(ByteOptimizationPairedSample).where(ByteOptimizationPairedSample.org_id == current.org_id).order_by(ByteOptimizationPairedSample.id.desc()).limit(limit))
            ).scalars()
        )
        return {"items": [_sample_payload(row) for row in rows]}

    @app.post("/api/v1/optimizations/matrix")
    async def run_optimization_matrix(
        payload: ExactMatrixIn,
        current: CurrentUser = Depends(require_admin),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, Any]:
        if not is_supported_harness(payload.harness):
            raise HTTPException(status_code=400, detail="BYTE_HARNESS_NOT_SUPPORTED")
        unknown = [method_id for method_id in payload.method_ids if method_id not in METHOD_REGISTRY]
        if unknown:
            raise HTTPException(status_code=400, detail=f"BYTE_OPTIMIZATION_METHOD_NOT_FOUND: {unknown[0]}")
        pair_count = len(payload.requests) * len(payload.method_ids) * payload.samples_per_cell
        if pair_count > 180:
            raise HTTPException(status_code=400, detail="BYTE_OPTIMIZATION_MATRIX_TOO_LARGE")
        results: list[dict[str, Any]] = []
        for raw_request in payload.requests:
            api_surface = str(raw_request.get("api_surface") or "chat")
            if api_surface == "embeddings":
                unsupported = [
                    method_id
                    for method_id in payload.method_ids
                    if "embeddings" not in METHOD_REGISTRY[method_id].supported_surfaces
                ]
                if unsupported:
                    raise HTTPException(
                        status_code=400,
                        detail=f"BYTE_OPTIMIZATION_METHOD_SURFACE_MISMATCH: {unsupported[0]}",
                    )
                raw_input = raw_request.get("input")
                if isinstance(raw_input, str):
                    embedding_inputs = [raw_input]
                elif isinstance(raw_input, list):
                    embedding_inputs = [
                        " ".join(str(token) for token in item)
                        if isinstance(item, list)
                        else str(item)
                        for item in raw_input
                    ]
                else:
                    raise HTTPException(status_code=400, detail="BYTE_EMBEDDINGS_INPUT_REQUIRED")
                requested_dimensions = raw_request.get("dimensions")
                requested_dimensions = (
                    int(requested_dimensions)
                    if isinstance(requested_dimensions, int) and requested_dimensions > 0
                    else None
                )
                encoding_format = (
                    "base64"
                    if str(raw_request.get("encoding_format") or "float").lower()
                    == "base64"
                    else "float"
                )
                for _index in range(payload.samples_per_cell):
                    results.append(
                        await run_exact_embedding_pair(
                            session,
                            current.org_id,
                            model_alias=payload.model,
                            harness=payload.harness,
                            inputs=embedding_inputs,
                            vector_dimensions=requested_dimensions,
                            encoding_format=encoding_format,
                        )
                    )
                continue
            body = dict(raw_request)
            body["model"] = payload.model
            metadata = dict(body.get("metadata") or {})
            metadata["_byte_client"] = {
                "harness": payload.harness,
                "integration": payload.harness,
                "model_alias": payload.model,
            }
            body["metadata"] = metadata
            try:
                request = ChatRequest.model_validate(body)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            for method_id in payload.method_ids:
                for _index in range(payload.samples_per_cell):
                    results.append(
                        await run_exact_pair(
                            session,
                            current.org_id,
                            request=request,
                            method_id=method_id,
                            harness=payload.harness,
                            api_surface=api_surface,
                        )
                    )
        return {
            "pairs": len(results),
            "eligible_pairs": sum(1 for result in results if result.get("eligible")),
            "results": results,
        }

    @app.get("/api/v1/requests/{request_id}/optimization-effects")
    async def request_optimization_effects(
        request_id: int,
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, Any]:
        request_row = await session.get(ByteRequest, request_id)
        if request_row is None or request_row.org_id != current.org_id:
            raise HTTPException(status_code=404, detail="BYTE_REQUEST_NOT_FOUND")
        effects = list(
            (
                await session.execute(
                    select(ByteRequestMethodEffect).where(ByteRequestMethodEffect.org_id == current.org_id, ByteRequestMethodEffect.request_id == request_id).order_by(ByteRequestMethodEffect.id.asc())
                )
            ).scalars()
        )
        return {
            "request_id": request_id,
            "measurement_basis": request_row.measurement_basis,
            "eligibility": request_row.opportunity_state,
            "physical_input_tokens_removed": request_row.physical_input_tokens_removed,
            "direct_input_tokens": request_row.direct_input_tokens,
            "actual_input_tokens": request_row.actual_input_tokens,
            "theoretical_saving_ceiling_pct": request_row.theoretical_saving_ceiling_pct,
            "certification_ids": json.loads(request_row.certification_ids_json or "[]"),
            "transform_regions": json.loads(request_row.transform_regions_json or "[]"),
            "overhead_ms": request_row.byte_overhead_ms,
            "quality_result": request_row.quality_gate_state,
            "items": [
                {
                    "method_id": effect.method_id,
                    "method_version": effect.method_version,
                    "certification_id": effect.certification_id,
                    "eligibility_state": effect.eligibility_state,
                    "activation_state": effect.activation_state,
                    "applied": effect.applied,
                    "no_opportunity_reason": effect.no_opportunity_reason,
                    "measurement_basis": effect.measurement_basis,
                    "usage_state": effect.usage_state,
                    "physical_input_tokens_removed": effect.physical_input_tokens_removed,
                    "cache_skipped_input_tokens": effect.cache_skipped_input_tokens,
                    "provider_cached_input_tokens": effect.provider_cached_input_tokens,
                    "provider_cache_write_input_tokens": effect.provider_cache_write_input_tokens,
                    "measured_savings_usd": effect.measured_savings_usd,
                    "overhead_ms": effect.overhead_ms,
                    "quality_result": effect.quality_result,
                    "endpoint_identity_match": effect.endpoint_identity_match,
                    "telemetry": json.loads(effect.telemetry_json or "{}"),
                }
                for effect in effects
            ],
        }
