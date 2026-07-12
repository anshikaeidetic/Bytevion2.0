from __future__ import annotations

import asyncio
import json
import random
import re
import statistics
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from .byte_utils import usage_count
from .db import SessionLocal
from .exact_optimization import (
    GATE_WINDOW_DAYS,
    MAX_GATE_SAMPLES,
    METHOD_REGISTRY,
    MIN_GATE_SAMPLES,
    GateDimensions,
    PairedMeasurement,
    capture_direct_payload,
    deduplicate_embedding_inputs,
    embedding_gate_dimensions,
    endpoint_identity,
    evaluate_gate_window,
    exact_measurement_scope,
    invalidate_gate_cache,
    payload_hash,
    percentile,
    preflight_budget_ms,
    restore_embedding_order,
    validate_provider_usage,
    validate_task_output,
)
from .models import (
    ByteMethodCertification,
    ByteOptimizationPairedSample,
    ByteRequest,
    ByteRequestMethodEffect,
)
from .native_adapters import ByteNativeError
from .native_adapters import complete as native_complete
from .native_adapters import embed_result as native_embed_result
from .native_adapters import stream as native_stream
from .provider_capabilities import cached_input_price_ratio
from .schemas import ChatRequest


@dataclass(slots=True)
class LaneResult:
    content: str
    tool_calls: list[dict[str, Any]]
    metrics: dict[str, Any]
    wall_latency_ms: float
    ttft_ms: float

    @property
    def optimizations(self) -> dict[str, Any]:
        value = self.metrics.get("optimizations")
        return value if isinstance(value, dict) else {}

    @property
    def status(self) -> str:
        return str(self.metrics.get("status") or "error")

    @property
    def endpoint_identity(self) -> str:
        return str(self.optimizations.get("endpoint_identity") or "")

    @property
    def payload_hash(self) -> str:
        if self.optimizations.get("measurement_lane") == "direct":
            return str(
                (self.optimizations.get("direct_payload_snapshot") or {}).get(
                    "payload_hash"
                )
                or ""
            )
        return str(
            self.optimizations.get("byte_payload_hash")
            or (self.optimizations.get("direct_payload_snapshot") or {}).get("payload_hash")
            or ""
        )

    @property
    def usage_state(self) -> str:
        return str(self.metrics.get("usage_state") or self.optimizations.get("usage_state") or "usage_untrusted")


def _surface_name(api_surface: str, stream: bool) -> str:
    suffix = "stream" if stream else "nonstream"
    return f"byte_exact_matrix_{api_surface}_{suffix}"


async def ensure_certification_cell(
    session: AsyncSession,
    org_id: int,
    dimensions: GateDimensions,
    method_id: str,
    *,
    model_revision: str = "",
    capability_signature: str = "",
) -> ByteMethodCertification:
    spec = METHOD_REGISTRY.get(method_id)
    if spec is None:
        raise ValueError("BYTE_OPTIMIZATION_METHOD_NOT_FOUND")
    scope_key = f"org:{int(org_id)}"
    provider_family = dimensions.provider_family or dimensions.adapter_profile
    revision = str(model_revision or dimensions.model_revision or dimensions.model_alias)
    signature = str(capability_signature or dimensions.capability_signature or dimensions.endpoint_fingerprint)
    filters = (
        ByteMethodCertification.scope_key == scope_key,
        ByteMethodCertification.provider_family == provider_family,
        ByteMethodCertification.model_revision == revision,
        ByteMethodCertification.native_surface == dimensions.api_surface,
        ByteMethodCertification.capability_signature == signature,
        ByteMethodCertification.modality == dimensions.modality,
        ByteMethodCertification.context_regime == dimensions.workload_family,
        ByteMethodCertification.method_id == method_id,
        ByteMethodCertification.method_version == spec.version,
    )
    existing = (await session.execute(select(ByteMethodCertification).where(*filters).limit(1))).scalar_one_or_none()
    if existing is not None:
        return existing
    row = ByteMethodCertification(
        id=str(uuid4()),
        org_id=int(org_id),
        scope_key=scope_key,
        provider_family=provider_family,
        model_revision=revision,
        native_surface=dimensions.api_surface,
        capability_signature=signature,
        modality=dimensions.modality,
        context_regime=dimensions.workload_family,
        method_id=method_id,
        method_version=spec.version,
        proof_class=spec.proof_class,
        activation_state="active" if spec.proof_class == "algebraic_exact" else "observing",
    )
    try:
        session.add(row)
        await session.commit()
        await session.refresh(row)
        return row
    except IntegrityError:
        await session.rollback()
        winner = (await session.execute(select(ByteMethodCertification).where(*filters).limit(1))).scalar_one()
        return winner


def paired_measurement(row: ByteOptimizationPairedSample) -> PairedMeasurement:
    return PairedMeasurement(
        direct_cost_usd=float(row.direct_cost_usd or 0.0),
        byte_cost_usd=float(row.byte_cost_usd or 0.0),
        direct_ttft_ms=float(row.direct_ttft_ms or 0.0),
        byte_ttft_ms=float(row.byte_ttft_ms or 0.0),
        direct_latency_ms=float(row.direct_latency_ms or 0.0),
        byte_latency_ms=float(row.byte_latency_ms or 0.0),
        direct_quality_passed=bool(row.direct_quality_passed),
        byte_quality_passed=bool(row.byte_quality_passed),
        endpoint_identity_match=bool(row.endpoint_identity_match),
        usage_trusted=row.direct_usage_state == "trusted" and row.byte_usage_state == "trusted",
        eligible=bool(row.eligible),
        created_at=row.created_at,
    )


async def evaluate_certification_cell(
    session: AsyncSession,
    certification: ByteMethodCertification,
) -> dict[str, Any]:
    cutoff = datetime.now(UTC) - timedelta(days=GATE_WINDOW_DAYS)
    try:
        evidence = json.loads(certification.evidence_json or "{}")
    except (TypeError, ValueError):
        evidence = {}
    last_sample_id = int(evidence.get("last_window_end_sample_id") or 0)
    rows = list(
        (
            await session.execute(
                select(ByteOptimizationPairedSample)
                .where(
                    ByteOptimizationPairedSample.certification_id == certification.id,
                    ByteOptimizationPairedSample.created_at >= cutoff,
                    ByteOptimizationPairedSample.id > last_sample_id,
                )
                .order_by(ByteOptimizationPairedSample.id.asc())
            )
        ).scalars()
    )
    if not rows:
        return {"evaluated": False, "reason": "no_new_samples", "new_samples": 0}
    if certification.method_id == "byte_verbatim_rail" and int(
        certification.verbatim_failure_count or 0
    ) > 0:
        certification.activation_state = "demoted"
        certification.last_failure_reason = "verbatim_miss_permanent_block"
        await session.commit()
        return {
            "evaluated": True,
            "activation_state": "demoted",
            "reason": "verbatim_miss_permanent_block",
        }
    immediate_reason = ""
    if any(not row.endpoint_identity_match for row in rows):
        immediate_reason = "endpoint_identity_violation"
    elif any(row.direct_usage_state != "trusted" or row.byte_usage_state != "trusted" for row in rows):
        immediate_reason = "accounting_inconsistency"
    elif any(row.direct_quality_passed and not row.byte_quality_passed for row in rows):
        immediate_reason = "quality_regression"
    if immediate_reason:
        certification.activation_state = "demoted"
        certification.consecutive_passing_windows = 0
        certification.last_failure_reason = immediate_reason
        certification.demoted_at = datetime.now(UTC)
        if (
            certification.method_id == "byte_verbatim_rail"
            and immediate_reason == "quality_regression"
        ):
            certification.verbatim_failure_count = max(
                1, int(certification.verbatim_failure_count or 0) + 1
            )
        certification.last_evaluated_at = datetime.now(UTC)
        evidence["last_window_end_sample_id"] = max(row.id for row in rows)
        certification.evidence_json = json.dumps(evidence, sort_keys=True)
        await session.commit()
        invalidate_gate_cache(int(certification.org_id or 0))
        return {"evaluated": True, "activation_state": "demoted", "reason": immediate_reason}

    eligible_rows = [row for row in rows if row.eligible]
    spec = METHOD_REGISTRY[certification.method_id]
    if spec.proof_class == "algebraic_exact":
        certification.activation_state = "active"
        certification.latest_window_samples = len(rows)
        certification.eligible_samples = len(eligible_rows)
        certification.last_failure_reason = ""
        certification.last_evaluated_at = datetime.now(UTC)
        certification.activated_at = certification.activated_at or datetime.now(UTC)
        evidence["last_window_end_sample_id"] = max(row.id for row in rows)
        certification.evidence_json = json.dumps(evidence, sort_keys=True)
        await session.commit()
        invalidate_gate_cache(int(certification.org_id or 0))
        return {"evaluated": True, "activation_state": "active", "proof_class": spec.proof_class}
    if len(eligible_rows) < MIN_GATE_SAMPLES:
        return {
            "evaluated": False,
            "reason": "insufficient_new_samples",
            "new_samples": len(rows),
            "new_eligible_samples": len(eligible_rows),
            "required": MIN_GATE_SAMPLES,
        }

    window_rows = eligible_rows[-MAX_GATE_SAMPLES:]
    evaluation = evaluate_gate_window(
        [paired_measurement(row) for row in window_rows],
        required_cost_reduction_pct=0.0,
    )
    certification.latest_window_samples = evaluation.sample_count
    certification.eligible_samples = evaluation.eligible_count
    certification.cost_reduction_pct = evaluation.cost_reduction_pct
    certification.cost_reduction_lcb_pct = evaluation.cost_reduction_lcb_pct
    certification.ttft_delta_ucb_ms = evaluation.ttft_delta_ucb_ms
    certification.p50_delta_ucb_ms = evaluation.p50_delta_ucb_ms
    certification.p95_delta_ucb_ms = evaluation.p95_delta_ucb_ms
    certification.observed_direct_p50_ms = statistics.median(
        float(row.direct_latency_ms or 0.0) for row in window_rows
    )
    certification.predicted_overhead_ms = percentile(
        [
            float(row.byte_planning_ms or 0.0)
            + float(row.byte_cache_lookup_ms or 0.0)
            + float(row.byte_persistence_ms or 0.0)
            for row in window_rows
        ],
        0.95,
    )
    certification.direct_pass_byte_fail_count = evaluation.direct_pass_byte_fail_count
    certification.last_evaluated_at = datetime.now(UTC)
    required_windows = 1 if spec.proof_class == "provider_contract" else 2
    if evaluation.passed:
        certification.consecutive_passing_windows += 1
        state = "active" if certification.consecutive_passing_windows >= required_windows else "observing"
        certification.activation_state = state
        certification.last_failure_reason = ""
        if state == "active" and certification.activated_at is None:
            certification.activated_at = datetime.now(UTC)
    else:
        state = "demoted" if certification.activation_state == "active" else "observing"
        certification.activation_state = state
        certification.consecutive_passing_windows = 0
        certification.last_failure_reason = evaluation.reason
        if state == "demoted":
            certification.demoted_at = datetime.now(UTC)
    evidence["last_window_end_sample_id"] = max(row.id for row in rows)
    evidence["latest_evaluation"] = asdict(evaluation)
    certification.evidence_json = json.dumps(evidence, sort_keys=True, default=str)
    await session.commit()
    invalidate_gate_cache(int(certification.org_id or 0))
    return {"evaluated": True, "evaluation": asdict(evaluation), "activation_state": state}


async def _run_direct_lane(
    session: AsyncSession,
    org_id: int,
    request: ChatRequest,
    *,
    harness: str,
    api_surface: str,
) -> LaneResult:
    from .services import billing_quote_for_alias, prepare_chat_payload

    started = time.perf_counter()
    first_delta_at: float | None = None
    content_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    usage: dict[str, Any] = {}
    status = "ok"
    error_code = ""
    with exact_measurement_scope("direct", harness=harness):
        _requested, alias, payload, optimizations = await prepare_chat_payload(
            session,
            request,
            _surface_name(api_surface, bool(request.stream)),
            org_id=org_id,
        )
    retries = 0
    try:
        if request.stream:
            payload["stream"] = True
            emitted = False
            for attempt in range(2):
                try:
                    async for event in native_stream(payload):
                        usage.update(dict(event.usage or {}))
                        if event.finish_reason:
                            usage["finish_reason"] = event.finish_reason
                        choices = list(event.choices or [])
                        if choices:
                            emitted = True
                            first_delta_at = first_delta_at or time.perf_counter()
                            for choice in choices:
                                if not isinstance(choice, dict) or int(choice.get("index") or 0) != 0:
                                    continue
                                delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
                                text = delta.get("content")
                                if isinstance(text, str):
                                    content_parts.append(text)
                                tool_calls.extend(
                                    call
                                    for call in delta.get("tool_calls") or []
                                    if isinstance(call, dict)
                                )
                        elif event.tool_calls:
                            emitted = True
                            first_delta_at = first_delta_at or time.perf_counter()
                            tool_calls.extend(
                                call for call in event.tool_calls if isinstance(call, dict)
                            )
                        elif event.delta:
                            emitted = True
                            first_delta_at = first_delta_at or time.perf_counter()
                            content_parts.append(event.delta)
                    if not emitted and str(usage.get("finish_reason") or "").lower() not in {
                        "length",
                        "max_tokens",
                        "max_output_tokens",
                    }:
                        raise ByteNativeError("BYTE_NATIVE_EMPTY_RESPONSE")
                    break
                except ByteNativeError as exc:
                    if emitted or attempt or exc.code not in {
                        "BYTE_NATIVE_UNAVAILABLE",
                        "BYTE_NATIVE_REQUEST_FAILED",
                        "BYTE_NATIVE_RATE_LIMITED",
                        "BYTE_NATIVE_EMPTY_RESPONSE",
                    }:
                        raise
                    retries = 1
        else:
            for attempt in range(2):
                try:
                    result = await native_complete(payload)
                    content_parts.append(str(result.content or ""))
                    tool_calls = list(result.tool_calls or [])
                    usage = dict(result.usage or {})
                    if result.finish_reason:
                        usage["finish_reason"] = result.finish_reason
                    if not "".join(content_parts).strip() and not tool_calls and str(result.finish_reason or "").lower() not in {
                        "length",
                        "max_tokens",
                        "max_output_tokens",
                    }:
                        raise ByteNativeError("BYTE_NATIVE_EMPTY_RESPONSE")
                    first_delta_at = time.perf_counter()
                    break
                except ByteNativeError as exc:
                    if attempt or exc.code not in {
                        "BYTE_NATIVE_UNAVAILABLE",
                        "BYTE_NATIVE_REQUEST_FAILED",
                        "BYTE_NATIVE_RATE_LIMITED",
                        "BYTE_NATIVE_EMPTY_RESPONSE",
                    }:
                        raise
                    retries = 1
    except ByteNativeError as exc:
        status = "error"
        error_code = exc.code

    reported_in = usage_count(usage, "prompt_tokens", "input_tokens", "tokens_in")
    reported_out = usage_count(usage, "completion_tokens", "output_tokens", "tokens_out")
    cached_input = usage_count(
        usage,
        "cached_tokens",
        "cached_input_tokens",
        "cache_read_input_tokens",
        "prompt_cache_hit_tokens",
    )
    cache_write = usage_count(
        usage,
        "cache_creation_input_tokens",
        "cache_write_input_tokens",
        "cache_creation_tokens",
    )
    accounted_in = (
        reported_in + cached_input + cache_write
        if bool(usage.get("input_excludes_cache_tokens"))
        else reported_in
    )
    usage_present = any(key in usage for key in ("prompt_tokens", "input_tokens", "tokens_in"))
    output_present = any(key in usage for key in ("completion_tokens", "output_tokens", "tokens_out"))
    trust = validate_provider_usage(
        accounted_in if usage_present else None,
        reported_out if output_present else None,
        payload,
    )
    quote = await billing_quote_for_alias(
        session,
        accounted_in if trust.state == "trusted" else 0,
        reported_out if trust.state == "trusted" else 0,
        alias,
    )
    regular_cost = float(quote.get("cost_usd") or 0.0)
    ratio = cached_input_price_ratio(str(payload.get("model_ref") or ""))
    input_price = float(quote.get("input_price_per_million") or 0.0) / 1_000_000.0
    actual_cost = max(
        0.0,
        regular_cost
        - cached_input * input_price * (1.0 - ratio)
        + cache_write * input_price * 0.25,
    )
    optimizations["same_endpoint_retries"] = retries
    optimizations["usage_state"] = trust.state
    wall_latency_ms = (time.perf_counter() - started) * 1000.0
    ttft_ms = (
        (first_delta_at - started) * 1000.0
        if first_delta_at is not None
        else wall_latency_ms
    )
    return LaneResult(
        content="".join(content_parts),
        tool_calls=tool_calls,
        metrics={
            "status": status,
            "error_code": error_code,
            "tokens_in": accounted_in if trust.state == "trusted" else 0,
            "tokens_out": reported_out if trust.state == "trusted" else 0,
            "cost_usd": actual_cost,
            "byte_cost_usd": actual_cost,
            "usage_state": trust.state,
            "optimizations": optimizations,
        },
        wall_latency_ms=wall_latency_ms,
        ttft_ms=ttft_ms,
    )


async def _run_lane(
    session: AsyncSession,
    org_id: int,
    request: ChatRequest,
    *,
    lane: str,
    method_id: str,
    certification_id: str,
    harness: str,
    api_surface: str,
) -> LaneResult:
    from .services import execute_chat, execute_chat_stream_events

    if lane == "direct":
        return await _run_direct_lane(
            session,
            org_id,
            request,
            harness=harness,
            api_surface=api_surface,
        )

    forced = (method_id,)
    certifications = {method_id: certification_id} if forced else {}
    started = time.perf_counter()
    content = ""
    metrics: dict[str, Any] = {}
    tool_calls: list[dict[str, Any]] = []
    first_delta_ms = 0.0
    with exact_measurement_scope(
        "byte",
        forced_method_ids=forced,
        certification_ids=certifications,
        harness=harness,
    ):
        if request.stream:
            first_delta_at: float | None = None
            async for event in execute_chat_stream_events(
                session,
                request,
                _surface_name(api_surface, True),
                org_id=org_id,
            ):
                if event.get("delta"):
                    if first_delta_at is None:
                        first_delta_at = time.perf_counter()
                    content += str(event["delta"])
                if event.get("choices"):
                    for choice in event.get("choices") or []:
                        if not isinstance(choice, dict) or int(choice.get("index") or 0) != 0:
                            continue
                        delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
                        text = delta.get("content")
                        calls = delta.get("tool_calls") if isinstance(delta.get("tool_calls"), list) else []
                        if (isinstance(text, str) and text) or calls:
                            if first_delta_at is None:
                                first_delta_at = time.perf_counter()
                        if isinstance(text, str):
                            content += text
                        tool_calls.extend(item for item in calls if isinstance(item, dict))
                if event.get("tool_calls"):
                    if first_delta_at is None:
                        first_delta_at = time.perf_counter()
                    tool_calls.extend(item for item in event["tool_calls"] if isinstance(item, dict))
                if event.get("done"):
                    content = str(event.get("content") or content)
                    metrics = dict(event.get("metrics") or {})
            if first_delta_at is not None:
                first_delta_ms = (first_delta_at - started) * 1000.0
        else:
            content, metrics = await execute_chat(
                session,
                request,
                _surface_name(api_surface, False),
                org_id=org_id,
            )
            tool_calls = [item for item in metrics.get("tool_calls") or [] if isinstance(item, dict)]
    wall_latency_ms = (time.perf_counter() - started) * 1000.0
    ttft_ms = float(metrics.get("ttft_ms") or first_delta_ms or wall_latency_ms)
    return LaneResult(
        content=str(content or ""),
        tool_calls=tool_calls,
        metrics=metrics,
        wall_latency_ms=wall_latency_ms,
        ttft_ms=ttft_ms,
    )


def _aggregate_duplicate_group(
    results: list[tuple[float, LaneResult]],
    *,
    group_latency_ms: float,
) -> LaneResult:
    follower = next(
        (
            result
            for _offset, result in results
            if bool(result.metrics.get("provider_call_skipped"))
        ),
        results[-1][1],
    )
    merged_metrics = dict(follower.metrics)
    merged_metrics.update(
        {
            "status": "ok" if all(result.status == "ok" for _offset, result in results) else "error",
            "tokens_in": sum(max(0, int(result.metrics.get("tokens_in") or 0)) for _offset, result in results),
            "tokens_out": sum(max(0, int(result.metrics.get("tokens_out") or 0)) for _offset, result in results),
            "cost_usd": sum(max(0.0, float(result.metrics.get("cost_usd") or 0.0)) for _offset, result in results),
            "byte_cost_usd": sum(max(0.0, float(result.metrics.get("byte_cost_usd") or result.metrics.get("cost_usd") or 0.0)) for _offset, result in results),
            "usage_state": "trusted" if all(result.usage_state == "trusted" for _offset, result in results) else "usage_untrusted",
        }
    )
    ttft_ms = max(offset + result.ttft_ms for offset, result in results)
    return LaneResult(
        content=follower.content,
        tool_calls=follower.tool_calls,
        metrics=merged_metrics,
        wall_latency_ms=group_latency_ms,
        ttft_ms=ttft_ms,
    )


async def _run_duplicate_group(
    org_id: int,
    request: ChatRequest,
    *,
    lane: str,
    method_id: str,
    certification_id: str,
    harness: str,
    api_surface: str,
) -> LaneResult:
    group_started = time.perf_counter()

    async def run_one(delay_seconds: float) -> tuple[float, LaneResult]:
        if delay_seconds:
            await asyncio.sleep(delay_seconds)
        offset_ms = (time.perf_counter() - group_started) * 1000.0
        async with SessionLocal() as isolated_session:
            result = await _run_lane(
                isolated_session,
                org_id,
                request,
                lane=lane,
                method_id=method_id,
                certification_id=certification_id,
                harness=harness,
                api_surface=api_surface,
            )
        return offset_ms, result

    first = asyncio.create_task(run_one(0.0))
    second = asyncio.create_task(run_one(0.010))
    results = list(await asyncio.gather(first, second))
    return _aggregate_duplicate_group(
        results,
        group_latency_ms=(time.perf_counter() - group_started) * 1000.0,
    )


async def _run_prefix_group(
    session: AsyncSession,
    org_id: int,
    request: ChatRequest,
    *,
    lane: str,
    method_id: str,
    certification_id: str,
    harness: str,
    api_surface: str,
) -> LaneResult:
    results = [
        await _run_lane(
            session,
            org_id,
            request,
            lane=lane,
            method_id=method_id,
            certification_id=certification_id,
            harness=harness,
            api_surface=api_surface,
        )
        for _ in range(2)
    ]
    representative = results[-1]
    metrics = dict(representative.metrics)
    metrics.update(
        {
            "status": "ok" if all(result.status == "ok" for result in results) else "error",
            "tokens_in": sum(max(0, int(result.metrics.get("tokens_in") or 0)) for result in results),
            "tokens_out": sum(max(0, int(result.metrics.get("tokens_out") or 0)) for result in results),
            "cost_usd": sum(max(0.0, float(result.metrics.get("cost_usd") or 0.0)) for result in results),
            "byte_cost_usd": sum(
                max(
                    0.0,
                    float(
                        result.metrics.get("byte_cost_usd")
                        or result.metrics.get("cost_usd")
                        or 0.0
                    ),
                )
                for result in results
            ),
            "usage_state": (
                "trusted"
                if all(result.usage_state == "trusted" for result in results)
                else "usage_untrusted"
            ),
        }
    )
    return LaneResult(
        content=representative.content,
        tool_calls=representative.tool_calls,
        metrics=metrics,
        wall_latency_ms=max(result.wall_latency_ms for result in results),
        ttft_ms=max(result.ttft_ms for result in results),
    )


def _task_text(request: ChatRequest) -> str:
    return "\n".join(str(message.content or "") for message in request.messages if message.role in {"user", "tool"})


def _validator_for_request(
    request: ChatRequest,
    workload_family: str,
    modality: str,
    method_id: str,
) -> str:
    workload_kind = workload_family.split(":", 1)[0]
    configured = str((request.metadata or {}).get("quality_validator") or "").strip()
    if configured:
        return configured
    if request.tools:
        return "tool_names_arguments_results"
    if method_id == "byte_exact_work":
        return "exact_response"
    if request.response_format:
        return "json_schema"
    if workload_kind == "numeric" and (request.metadata or {}).get("expected") is not None:
        return "numeric"
    if workload_kind == "rag" and (request.metadata or {}).get("allowed_citations"):
        return "rag_citations"
    if workload_kind == "coding":
        task = _task_text(request).lower()
        if re.search(r"\b(unified diff|diff|patch)\b", task):
            return "unified_diff"
        if str((request.metadata or {}).get("language") or "").lower() in {"py", "python"} or "python" in task:
            return "python_compile"
    if modality == "audio" and (request.metadata or {}).get("reference_transcript"):
        return "audio_wer"
    if modality == "image":
        return "image_answer"
    if modality == "video":
        return "video_answer"
    return "blinded_byte_judge"


def _validator_context(request: ChatRequest) -> dict[str, Any]:
    metadata = dict(request.metadata or {})
    response_format = request.response_format or {}
    schema_block = response_format.get("json_schema") if isinstance(response_format.get("json_schema"), dict) else {}
    schema = schema_block.get("schema") if isinstance(schema_block.get("schema"), dict) else response_format.get("schema")
    return {
        "schema": schema if isinstance(schema, dict) else {},
        "expected": metadata.get("expected"),
        "tolerance": metadata.get("tolerance", 1e-9),
        "allowed_citations": metadata.get("allowed_citations") or [],
        "reference": metadata.get("reference_transcript") or "",
    }


async def _blinded_quality(
    request: ChatRequest,
    direct: LaneResult,
    byte: LaneResult,
    provider_payload: dict[str, Any],
) -> tuple[bool, bool, dict[str, Any]]:
    if direct.content == byte.content and direct.tool_calls == byte.tool_calls:
        result = {
            "validator": "blinded_byte_judge",
            "passed": True,
            "details": {"direct_score": 4.0, "byte_score": 4.0, "blinded": True, "exact_match": True},
        }
        return direct.status == "ok", byte.status == "ok", result

    order = [direct.content, byte.content]
    direct_label = "A"
    if random.SystemRandom().randrange(2):
        order.reverse()
        direct_label = "B"
    judge_payload = dict(provider_payload)
    for key in (
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "prompt_cache_key",
        "prompt_cache_retention",
        "prompt_cache_enabled",
        "prompt_cache_breakpoints",
        "prompt_cache_ttl",
        "stream",
        "provider_parameters",
    ):
        judge_payload.pop(key, None)
    judge_payload.update(
        {
            "messages": [
                {
                    "role": "system",
                    "content": "Judge task success. Score each candidate from 0 to 4 for correctness and instruction compliance. Return JSON only: {\"A\":{\"score\":0},\"B\":{\"score\":0}}.",
                },
                {
                    "role": "user",
                    "content": f"TASK:\n{_task_text(request)[:12000]}\n\nCANDIDATE A:\n{order[0][:12000]}\n\nCANDIDATE B:\n{order[1][:12000]}",
                },
            ],
            "temperature": 0,
            "max_tokens": 180,
            "response_format": {"type": "json_object"},
        }
    )
    try:
        judged = await native_complete(judge_payload)
        raw = str(judged.content or "")
        start, end = raw.find("{"), raw.rfind("}")
        parsed = json.loads(raw[start : end + 1]) if start >= 0 and end > start else {}
        a_score = float((parsed.get("A") or {}).get("score"))
        b_score = float((parsed.get("B") or {}).get("score"))
    except (ByteNativeError, TypeError, ValueError, json.JSONDecodeError, KeyError):
        result = {
            "validator": "blinded_byte_judge",
            "passed": False,
            "details": {"blinded": True, "reason": "judge_unavailable"},
        }
        return False, False, result
    direct_score = a_score if direct_label == "A" else b_score
    byte_score = b_score if direct_label == "A" else a_score
    direct_passed = direct.status == "ok" and direct_score >= 2.0
    byte_passed = byte.status == "ok" and byte_score >= direct_score
    result = validate_task_output(
        "blinded_byte_judge",
        direct.content,
        byte.content,
        context={"direct_score": direct_score, "byte_score": byte_score},
    )
    return direct_passed, byte_passed, result


async def _quality_result(
    request: ChatRequest,
    direct: LaneResult,
    byte: LaneResult,
    *,
    validator: str,
    provider_payload: dict[str, Any],
) -> tuple[bool, bool, dict[str, Any]]:
    if validator in {"blinded_byte_judge", "image_answer", "video_answer"}:
        return await _blinded_quality(request, direct, byte, provider_payload)
    context = _validator_context(request)
    if validator in {"tool_trace", "tool_names_arguments_results"}:
        direct_value: Any = direct.tool_calls
        byte_value: Any = byte.tool_calls
        context["direct_tool_trace"] = direct_value
        trace_result = validate_task_output(
            validator,
            direct_value,
            byte_value,
            context=context,
        )
        request_turns = [
            message.model_dump(exclude_none=True)
            for message in request.messages
        ]
        pairing_result = validate_task_output(
            "tool_turn_pairing",
            request_turns,
            request_turns,
        )
        pairing_preserved = bool(
            byte.optimizations.get("tool_turn_pairing_preserved", True)
        )
        if bool(trace_result.get("passed")) and bool(pairing_result.get("passed")) and pairing_preserved:
            direct_content_passed, byte_content_passed, content_result = await _blinded_quality(
                request,
                direct,
                byte,
                provider_payload,
            )
        else:
            direct_content_passed = direct.status == "ok"
            byte_content_passed = False
            content_result = {
                "validator": "blinded_byte_judge",
                "passed": False,
                "details": {"reason": "tool_trace_or_pairing_failure"},
            }
        passed = (
            bool(trace_result.get("passed"))
            and bool(pairing_result.get("passed"))
            and pairing_preserved
            and byte_content_passed
        )
        return (
            direct.status == "ok"
            and bool(pairing_result.get("passed"))
            and direct_content_passed,
            byte.status == "ok" and passed,
            {
                "validator": validator,
                "passed": passed,
                "tool_trace": trace_result,
                "tool_turn_pairing": pairing_result,
                "byte_pairing_preserved": pairing_preserved,
                "content": content_result,
            },
        )
    else:
        direct_value = direct.content
        byte_value = byte.content
    direct_result = validate_task_output(validator, direct_value, direct_value, context=context)
    byte_result = validate_task_output(validator, direct_value, byte_value, context=context)
    return (
        direct.status == "ok" and bool(direct_result.get("passed")),
        byte.status == "ok" and bool(byte_result.get("passed")),
        {
            "validator": validator,
            "passed": bool(byte_result.get("passed")),
            "direct": direct_result,
            "byte": byte_result,
        },
    )


def _effect(result: LaneResult, method_id: str) -> dict[str, Any]:
    effects = result.optimizations.get("method_effects")
    if not isinstance(effects, dict) or not isinstance(effects.get(method_id), dict):
        return {}
    return dict(effects[method_id])


async def _persist_pair(
    session: AsyncSession,
    *,
    org_id: int,
    certification: ByteMethodCertification,
    method_id: str,
    randomized_order: str,
    direct: LaneResult,
    byte: LaneResult,
    eligible: bool,
    no_opportunity_reason: str,
    measurement_basis: str,
    direct_quality_passed: bool,
    byte_quality_passed: bool,
    quality_result: dict[str, Any],
) -> ByteOptimizationPairedSample:
    effect = _effect(byte, method_id)
    endpoint_match = bool(direct.endpoint_identity) and direct.endpoint_identity == byte.endpoint_identity
    stage_timings = byte.optimizations.get("stage_timings_ms") if isinstance(byte.optimizations.get("stage_timings_ms"), dict) else {}
    row = ByteOptimizationPairedSample(
        pair_id=str(uuid4()),
        org_id=int(org_id),
        gate_cell_id=None,
        certification_id=certification.id,
        request_id=int(byte.metrics.get("request_id") or 0) or None,
        randomized_order=randomized_order,
        direct_endpoint_identity=direct.endpoint_identity,
        byte_endpoint_identity=byte.endpoint_identity,
        direct_payload_hash=direct.payload_hash,
        byte_payload_hash=byte.payload_hash,
        endpoint_identity_match=endpoint_match,
        eligible=eligible,
        no_opportunity_reason=no_opportunity_reason[:120],
        measurement_basis=measurement_basis,
        direct_usage_state=direct.usage_state,
        byte_usage_state=byte.usage_state,
        direct_input_tokens=max(0, int(direct.metrics.get("tokens_in") or 0)),
        direct_output_tokens=max(0, int(direct.metrics.get("tokens_out") or 0)),
        byte_input_tokens=max(0, int(byte.metrics.get("tokens_in") or 0)),
        byte_output_tokens=max(0, int(byte.metrics.get("tokens_out") or 0)),
        cache_skipped_input_tokens=max(0, int(effect.get("cache_skipped_input_tokens") or 0)),
        provider_cached_input_tokens=max(
            0,
            int(effect.get("provider_cached_input_tokens") or 0),
        ),
        provider_cache_write_input_tokens=max(
            0,
            int(effect.get("provider_cache_write_input_tokens") or 0),
        ),
        physical_input_tokens_removed=max(0, int(effect.get("physical_input_tokens_removed") or 0)),
        direct_cost_usd=max(0.0, float(direct.metrics.get("byte_cost_usd") or direct.metrics.get("cost_usd") or 0.0)),
        byte_cost_usd=max(0.0, float(byte.metrics.get("byte_cost_usd") or byte.metrics.get("cost_usd") or 0.0)),
        direct_ttft_ms=max(0.0, direct.ttft_ms),
        byte_ttft_ms=max(0.0, byte.ttft_ms),
        direct_latency_ms=max(0.0, direct.wall_latency_ms),
        byte_latency_ms=max(0.0, byte.wall_latency_ms),
        byte_planning_ms=max(0.0, float(stage_timings.get("planning_ms") or byte.optimizations.get("preflight_ms") or 0.0)),
        byte_cache_lookup_ms=max(0.0, float(stage_timings.get("cache_lookup_ms") or 0.0)),
        byte_persistence_ms=max(0.0, float(byte.optimizations.get("persistence_ms") or stage_timings.get("persistence_ms") or 0.0)),
        direct_retries=max(0, int(direct.optimizations.get("same_endpoint_retries") or 0)),
        byte_retries=max(0, int(byte.optimizations.get("same_endpoint_retries") or 0)),
        quality_validator=str(quality_result.get("validator") or "")[:80],
        direct_quality_passed=direct_quality_passed,
        byte_quality_passed=byte_quality_passed,
        quality_result_json=json.dumps(quality_result, sort_keys=True, default=str),
        method_ids_json=json.dumps([method_id]),
    )
    session.add(row)
    await session.flush()

    request_id = int(byte.metrics.get("request_id") or 0)
    if request_id:
        request_row = await session.get(ByteRequest, request_id)
        claimable = (
            eligible
            and direct.status == "ok"
            and byte.status == "ok"
            and direct.usage_state == "trusted"
            and byte.usage_state == "trusted"
            and endpoint_match
            and direct_quality_passed
            and byte_quality_passed
        )
        savings = row.direct_cost_usd - row.byte_cost_usd if claimable else 0.0
        if request_row is not None:
            attribution = json.loads(request_row.attribution_json or "{}")
            attribution.update(
                {
                    "pair_id": row.pair_id,
                    "measurement_basis": measurement_basis if claimable else "none",
                    "endpoint_identity_match": endpoint_match,
                    "quality_result": quality_result,
                }
            )
            request_row.raw_cost_usd = row.direct_cost_usd if claimable else request_row.raw_cost_usd
            request_row.byte_cost_usd = row.byte_cost_usd
            request_row.cost_usd = row.byte_cost_usd
            request_row.savings_usd = savings
            request_row.measurement_basis = measurement_basis if claimable else "none"
            request_row.cost_reduction_pct = (
                (row.direct_cost_usd - row.byte_cost_usd) / row.direct_cost_usd * 100.0
                if claimable and row.direct_cost_usd > 0
                else 0.0
            )
            request_row.quality_gate_state = "passed" if byte_quality_passed else "failed"
            request_row.quality_result = "passed" if byte_quality_passed else "failed"
            request_row.endpoint_identity_match = endpoint_match
            request_row.certification_ids_json = json.dumps([certification.id])
            request_row.attribution_json = json.dumps(attribution, sort_keys=True, default=str)
        effect_row = (
            await session.execute(
                select(ByteRequestMethodEffect).where(
                    ByteRequestMethodEffect.request_id == request_id,
                    ByteRequestMethodEffect.method_id == method_id,
                    ByteRequestMethodEffect.method_version == METHOD_REGISTRY[method_id].version,
                )
            )
        ).scalar_one_or_none()
        if effect_row is not None:
            effect_row.paired_sample_id = row.id
            effect_row.gate_cell_id = None
            effect_row.certification_id = certification.id
            effect_row.eligibility_state = "eligible" if eligible else "ineligible"
            effect_row.measurement_basis = measurement_basis if claimable else "none"
            effect_row.measured_savings_usd = savings
            effect_row.quality_result = "passed" if byte_quality_passed else "failed"
            effect_row.endpoint_identity_match = endpoint_match

    immediate_reason = ""
    if not endpoint_match:
        immediate_reason = "endpoint_identity_violation"
    elif direct.usage_state != "trusted" or byte.usage_state != "trusted":
        immediate_reason = "accounting_inconsistency"
    elif direct_quality_passed and not byte_quality_passed:
        immediate_reason = "quality_regression"
    if immediate_reason:
        certification.activation_state = "demoted"
        certification.consecutive_passing_windows = 0
        certification.last_failure_reason = immediate_reason
        certification.demoted_at = datetime.now(UTC)
    await session.commit()
    invalidate_gate_cache(org_id)
    await evaluate_certification_cell(session, certification)
    return row


async def run_exact_embedding_pair(
    session: AsyncSession,
    org_id: int,
    *,
    model_alias: str,
    harness: str,
    inputs: Sequence[str],
    vector_dimensions: int | None = None,
    encoding_format: str = "float",
) -> dict[str, Any]:
    from .crypto import decrypt_text
    from .services import billing_quote_for_alias, resolve_alias

    texts = [str(value) for value in inputs]
    if not texts:
        raise ValueError("BYTE_EMBEDDINGS_INPUT_REQUIRED")
    alias, endpoint = await resolve_alias(session, model_alias, org_id=org_id)
    endpoint_url = decrypt_text(endpoint.endpoint_cipher)
    model_ref = decrypt_text(alias.model_cipher)
    connection = {
        "base_url": endpoint_url,
        "secret_key": decrypt_text(endpoint.secret_cipher),
        "adapter_profile": endpoint.adapter_profile,
    }
    direct_payload = {
        "endpoint_url": endpoint_url,
        "secret_key": connection["secret_key"],
        "adapter_profile": endpoint.adapter_profile,
        "model_ref": model_ref,
        "input": texts,
        "dimensions": vector_dimensions,
        "encoding_format": encoding_format,
    }
    snapshot = capture_direct_payload(direct_payload, api_surface="embeddings")
    dimensions = embedding_gate_dimensions(
        payload=direct_payload,
        model_alias=model_alias,
        harness=harness,
        vector_dimensions=vector_dimensions,
        encoding_format=encoding_format,
    )
    certification = await ensure_certification_cell(
        session,
        org_id,
        dimensions,
        "byte_asset_ledger",
        model_revision=model_ref,
        capability_signature=dimensions.endpoint_fingerprint,
    )

    async def run_lane(lane: str) -> LaneResult:
        started = time.perf_counter()
        selected = list(texts)
        expansion = list(range(len(texts)))
        dedup_metrics: dict[str, Any] = {
            "status": "no_safe_opportunity",
            "duplicate_items_removed": 0,
            "physical_input_tokens_removed": 0,
        }
        if lane == "byte":
            selected, expansion, dedup_metrics = deduplicate_embedding_inputs(texts)
            if (time.perf_counter() - started) * 1000.0 > preflight_budget_ms(None):
                selected = list(texts)
                expansion = list(range(len(texts)))
                dedup_metrics = {
                    "status": "no_safe_opportunity",
                    "reason": "preflight_timeout",
                    "duplicate_items_removed": 0,
                    "physical_input_tokens_removed": 0,
                }
        result = await native_embed_result(
            connection,
            model_ref,
            selected,
            dimensions=vector_dimensions,
        )
        restored = restore_embedding_order(result.vectors, expansion)
        usage_present = any(key in result.usage for key in ("prompt_tokens", "input_tokens", "tokens_in"))
        input_tokens = int(
            result.usage.get("prompt_tokens")
            or result.usage.get("input_tokens")
            or result.usage.get("tokens_in")
            or 0
        )
        trust = validate_provider_usage(
            input_tokens if usage_present else None,
            0 if usage_present else None,
            {"input": selected},
        )
        quote = await billing_quote_for_alias(
            session,
            input_tokens if trust.state == "trusted" else 0,
            0,
            alias,
        )
        applied = lane == "byte" and int(dedup_metrics.get("duplicate_items_removed") or 0) > 0
        effect = {
            "method_id": "byte_asset_ledger",
            "eligible": True,
            "applied": applied,
            "reason": "exact_duplicate_embeddings_removed" if applied else str(dedup_metrics.get("reason") or "no_exact_duplicate_embedding"),
            "measurement_basis": "paired_certified" if applied else "none",
            "physical_input_tokens_removed": max(
                0,
                int(dedup_metrics.get("physical_input_tokens_removed") or 0),
            ),
            "cache_skipped_input_tokens": 0,
            "provider_cached_input_tokens": 0,
            "measured_savings_usd": 0.0,
            "overhead_ms": 0.0,
            "certification_id": certification.id,
            "activation_state": "observing",
            "telemetry": dedup_metrics,
        }
        optimizations = {
            "endpoint_identity": snapshot["endpoint_identity"],
            "byte_payload_hash": payload_hash({**direct_payload, "input": selected}),
            "direct_payload_snapshot": {
                "endpoint_identity": snapshot["endpoint_identity"],
                "payload_hash": snapshot["payload_hash"],
            },
            "endpoint_identity_match": endpoint_identity(direct_payload, api_surface="embeddings") == snapshot["endpoint_identity"],
            "method_effects": {"byte_asset_ledger": effect},
            "usage_state": trust.state,
            "stage_timings_ms": {"planning_ms": 0, "cache_lookup_ms": 0, "persistence_ms": 0},
        }
        metrics = {
            "status": "ok",
            "tokens_in": input_tokens if trust.state == "trusted" else 0,
            "tokens_out": 0,
            "cost_usd": float(quote.get("cost_usd") or 0.0),
            "byte_cost_usd": float(quote.get("cost_usd") or 0.0),
            "usage_state": trust.state,
            "optimizations": optimizations,
        }
        latency_ms = (time.perf_counter() - started) * 1000.0
        return LaneResult(
            content=json.dumps(restored, separators=(",", ":")),
            tool_calls=[],
            metrics=metrics,
            wall_latency_ms=latency_ms,
            ttft_ms=latency_ms,
        )

    randomized_order = "direct_first" if random.SystemRandom().randrange(2) == 0 else "byte_first"
    lane_results: dict[str, LaneResult] = {}
    for lane in (["direct", "byte"] if randomized_order == "direct_first" else ["byte", "direct"]):
        lane_results[lane] = await run_lane(lane)
    direct, byte = lane_results["direct"], lane_results["byte"]
    quality = validate_task_output("embeddings", direct.content, byte.content)
    effect = _effect(byte, "byte_asset_ledger")
    endpoint_match = direct.endpoint_identity == byte.endpoint_identity and bool(direct.endpoint_identity)
    eligible = bool(effect.get("applied"))
    reason = ""
    if not effect.get("applied"):
        reason = str(effect.get("reason") or "no_exact_duplicate_embedding")
    elif direct.usage_state != "trusted" or byte.usage_state != "trusted":
        reason = "usage_untrusted"
    elif not endpoint_match:
        reason = "endpoint_identity_violation"
    elif not quality.get("passed"):
        reason = "quality_regression"
    row = await _persist_pair(
        session,
        org_id=org_id,
        certification=certification,
        method_id="byte_asset_ledger",
        randomized_order=randomized_order,
        direct=direct,
        byte=byte,
        eligible=eligible,
        no_opportunity_reason=reason,
        measurement_basis=(
            "paired_certified"
            if eligible
            and direct.usage_state == "trusted"
            and byte.usage_state == "trusted"
            and endpoint_match
            and bool(quality.get("passed"))
            else "none"
        ),
        direct_quality_passed=True,
        byte_quality_passed=bool(quality.get("passed")),
        quality_result=quality,
    )
    return {
        "pair_id": row.pair_id,
        "certification_id": certification.id,
        "method_id": "byte_asset_ledger",
        "randomized_order": randomized_order,
        "eligible": eligible,
        "no_opportunity_reason": reason,
        "measurement_basis": row.measurement_basis,
        "direct_cost": row.direct_cost_usd,
        "byte_cost": row.byte_cost_usd,
        "direct_latency": row.direct_latency_ms,
        "byte_latency": row.byte_latency_ms,
        "direct_ttft_ms": row.direct_ttft_ms,
        "byte_ttft_ms": row.byte_ttft_ms,
        "accuracy": {
            "quality_state": "quality_held" if quality.get("passed") else "failed_verification",
            "direct_verifier_state": "quality_held",
            "validator": quality,
        },
        "dominance": "dominant"
        if eligible and row.byte_cost_usd <= row.direct_cost_usd and row.byte_latency_ms <= row.direct_latency_ms
        else "neutral",
        "endpoint_identity_match": endpoint_match,
        "usage_trusted": direct.usage_state == "trusted" and byte.usage_state == "trusted",
        "error": False,
    }


async def run_exact_pair(
    session: AsyncSession,
    org_id: int,
    *,
    request: ChatRequest,
    method_id: str,
    harness: str,
    api_surface: str = "chat",
) -> dict[str, Any]:
    if method_id not in METHOD_REGISTRY:
        raise ValueError("BYTE_OPTIMIZATION_METHOD_NOT_FOUND")
    from .services import prepare_chat_payload

    with exact_measurement_scope("direct", harness=harness):
        _requested, _alias, provider_payload, probe = await prepare_chat_payload(
            session,
            request,
            _surface_name(api_surface, bool(request.stream)),
            org_id=org_id,
        )
    dimensions = GateDimensions(**dict(probe.get("gate_dimensions") or {}))
    certification = await ensure_certification_cell(
        session,
        org_id,
        dimensions,
        method_id,
        model_revision=str(provider_payload.get("model_ref") or dimensions.model_alias),
        capability_signature=dimensions.endpoint_fingerprint,
    )
    surface_supported = (
        dimensions.api_surface in METHOD_REGISTRY[method_id].supported_surfaces
    )
    randomized_order = "direct_first" if random.SystemRandom().randrange(2) == 0 else "byte_first"
    results: dict[str, LaneResult] = {}
    for lane in (["direct", "byte"] if randomized_order == "direct_first" else ["byte", "direct"]):
        if method_id == "byte_exact_work":
            results[lane] = await _run_duplicate_group(
                org_id,
                request,
                lane=lane,
                method_id=method_id,
                certification_id=certification.id,
                harness=harness,
                api_surface=api_surface,
            )
        elif method_id == "byte_cache_lattice":
            results[lane] = await _run_prefix_group(
                session,
                org_id,
                request,
                lane=lane,
                method_id=method_id,
                certification_id=certification.id,
                harness=harness,
                api_surface=api_surface,
            )
        else:
            results[lane] = await _run_lane(
                session,
                org_id,
                request,
                lane=lane,
                method_id=method_id,
                certification_id=certification.id,
                harness=harness,
                api_surface=api_surface,
            )
    direct, byte = results["direct"], results["byte"]
    validator = _validator_for_request(
        request,
        dimensions.workload_family,
        dimensions.modality,
        method_id,
    )
    direct_quality, byte_quality, quality_result = await _quality_result(
        request,
        direct,
        byte,
        validator=validator,
        provider_payload=provider_payload,
    )
    effect = _effect(byte, method_id)
    endpoint_match = bool(direct.endpoint_identity) and direct.endpoint_identity == byte.endpoint_identity
    applied = bool(effect.get("applied")) and surface_supported
    quality_observed = quality_result.get("details", {}).get("reason") != "judge_unavailable"
    eligible = applied and direct.status == "ok" and direct_quality and quality_observed
    no_opportunity_reason = ""
    if not surface_supported:
        no_opportunity_reason = "surface_not_supported"
    elif not applied:
        no_opportunity_reason = str(effect.get("reason") or "no_safe_opportunity")
    elif direct.status != "ok" or byte.status != "ok":
        no_opportunity_reason = "lane_error"
    elif direct.usage_state != "trusted" or byte.usage_state != "trusted":
        no_opportunity_reason = "usage_untrusted"
    elif not endpoint_match:
        no_opportunity_reason = "endpoint_identity_violation"
    elif quality_result.get("details", {}).get("reason") == "judge_unavailable":
        no_opportunity_reason = "quality_unverified"
    elif not direct_quality:
        no_opportunity_reason = "direct_quality_unverified"
    elif direct_quality and not byte_quality:
        no_opportunity_reason = "quality_regression"

    provider_cached = max(0, int(effect.get("provider_cached_input_tokens") or 0))
    cache_skipped = max(0, int(effect.get("cache_skipped_input_tokens") or 0))
    measurement_basis = (
        "provider_usage_delta"
        if provider_cached
        else "cache_skipped"
        if cache_skipped or bool(byte.metrics.get("provider_call_skipped"))
        else "paired_certified"
    )
    row = await _persist_pair(
        session,
        org_id=org_id,
        certification=certification,
        method_id=method_id,
        randomized_order=randomized_order,
        direct=direct,
        byte=byte,
        eligible=eligible,
        no_opportunity_reason=no_opportunity_reason,
        measurement_basis=(
            measurement_basis
            if eligible
            and byte.status == "ok"
            and direct.usage_state == "trusted"
            and byte.usage_state == "trusted"
            and endpoint_match
            and byte_quality
            else "none"
        ),
        direct_quality_passed=direct_quality,
        byte_quality_passed=byte_quality,
        quality_result=quality_result,
    )
    return {
        "pair_id": row.pair_id,
        "certification_id": certification.id,
        "method_id": method_id,
        "randomized_order": randomized_order,
        "eligible": eligible,
        "no_opportunity_reason": no_opportunity_reason,
        "measurement_basis": row.measurement_basis,
        "direct_cost": row.direct_cost_usd,
        "byte_cost": row.byte_cost_usd,
        "direct_latency": row.direct_latency_ms,
        "byte_latency": row.byte_latency_ms,
        "direct_ttft_ms": row.direct_ttft_ms,
        "byte_ttft_ms": row.byte_ttft_ms,
        "direct_output": direct.content,
        "byte_output": byte.content,
        "direct_tool_calls": direct.tool_calls,
        "byte_tool_calls": byte.tool_calls,
        "accuracy": {
            "quality_state": "quality_held" if byte_quality else "failed_verification",
            "direct_verifier_state": "quality_held" if direct_quality else "failed_verification",
            "validator": quality_result,
        },
        "dominance": "dominant"
        if eligible and row.byte_cost_usd <= row.direct_cost_usd and row.byte_latency_ms <= row.direct_latency_ms and byte_quality
        else "regressed"
        if direct_quality and not byte_quality
        else "neutral",
        "endpoint_identity_match": row.endpoint_identity_match,
        "usage_trusted": row.direct_usage_state == "trusted" and row.byte_usage_state == "trusted",
        "error": direct.status != "ok" or byte.status != "ok",
    }
