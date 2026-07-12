from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import random
import re
import time
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from .context_policy import apply_payload_methods
from .crypto import decrypt_text
from .exact_optimization import (
    METHOD_REGISTRY,
    GateEvaluation,
    MethodActivation,
    PairedMeasurement,
    endpoint_identity,
    evaluate_gate_window,
    initial_method_effects,
    payload_hash,
    validate_provider_usage,
    validate_task_output,
)
from .gemini_cache import ensure_cached_content
from .models import (
    ByteCalibrationJob,
    ByteEndpoint,
    ByteEndpointCompatibility,
    ByteMethodCertification,
    ByteOptimizationPairedSample,
)
from .native_adapters import complete as native_complete
from .native_adapters import stream as native_stream
from .provider_capabilities import capabilities_for, prompt_cache_control
from .schemas import ChatRequest

_CERTIFICATION_HOSTS = {
    "api.anthropic.com",
    "api.cohere.com",
    "api.deepseek.com",
    "api.groq.com",
    "api.mistral.ai",
    "api.openai.com",
    "api.x.ai",
    "generativelanguage.googleapis.com",
}
_CERTIFICATION_HOST_SUFFIXES = (
    ".aiplatform.googleapis.com",
    ".openai.azure.com",
)


def _bedrock_runtime_host(host: str) -> bool:
    return bool(
        host.endswith(".amazonaws.com")
        and (
            host.startswith("bedrock-runtime.")
            or host.startswith("bedrock-runtime-fips.")
            or "-bedrock-runtime." in host
        )
    )


def calibration_target_allowed(value: str) -> bool:
    parsed = urlsplit(str(value or "").strip())
    host = str(parsed.hostname or "").lower()
    return bool(
        parsed.scheme == "https"
        and host
        and (
            host in _CERTIFICATION_HOSTS
            or any(host.endswith(suffix) for suffix in _CERTIFICATION_HOST_SUFFIXES)
            or _bedrock_runtime_host(host)
        )
    )


def calibration_credential_allowed(value: str) -> bool:
    return bool(re.fullmatch(r"BYTE_CERT_[A-Z0-9_]{3,100}", str(value or "")))


def calibration_credential_value(name: str) -> str:
    if not calibration_credential_allowed(name):
        return ""
    direct = os.getenv(name, "").strip()
    if direct:
        return direct
    bundle = _json(os.getenv("BYTE_CERT_CREDENTIALS", ""), {})
    if not isinstance(bundle, dict):
        return ""
    value = bundle.get(name)
    return value.strip() if isinstance(value, str) else ""


def _json(raw: str, fallback: Any) -> Any:
    try:
        return json.loads(raw or "")
    except (TypeError, ValueError):
        return fallback


def _usage_count(usage: dict[str, Any], *keys: str) -> int:
    for key in keys:
        if usage.get(key) is not None:
            try:
                return max(0, int(usage[key]))
            except (TypeError, ValueError):
                continue
    return 0


def _cost(usage: dict[str, Any], dimensions: dict[str, Any]) -> float:
    input_tokens = _usage_count(usage, "prompt_tokens", "input_tokens", "tokens_in")
    output_tokens = _usage_count(
        usage, "completion_tokens", "output_tokens", "tokens_out"
    )
    cached_tokens = _usage_count(
        usage, "cached_tokens", "cache_read_input_tokens", "cached_input_tokens"
    )
    input_rate = float(dimensions.get("input_price_per_million") or 0.0)
    output_rate = float(dimensions.get("output_price_per_million") or 0.0)
    cache_ratio = float(dimensions.get("cache_read_price_ratio") or 1.0)
    regular_input = max(0, input_tokens - cached_tokens)
    return (
        regular_input * input_rate
        + cached_tokens * input_rate * cache_ratio
        + output_tokens * output_rate
    ) / 1_000_000.0


def _request(
    dimensions: dict[str, Any], sample_index: int, method_id: str = ""
) -> ChatRequest:
    corpus = dimensions.get("corpus")
    if isinstance(corpus, list) and corpus:
        item = corpus[sample_index % len(corpus)]
        if isinstance(item, dict):
            return ChatRequest.model_validate(item)
    repeated_state = "\n".join(f"line_{index} = {index}" for index in range(1, 181))
    if method_id == "byte_tool_graph":
        shared = {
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
            "required": ["path"],
        }
        tools = [
            {
                "type": "function",
                "function": {
                    "name": f"inspect_resource_{index}",
                    "description": f"Inspect resource {index}",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "source": shared,
                            "destination": shared,
                        },
                    },
                },
            }
            for index in range(8)
        ]
        return ChatRequest.model_validate(
            {
                "model": str(dimensions.get("model_revision") or "byte-default"),
                "messages": [
                    {
                        "role": "user",
                        "content": "Use inspect_resource_0 for C:\\repo\\src\\state.py and return line_10.",
                    }
                ],
                "tools": tools,
                "temperature": 0,
                "max_tokens": 64,
                "metadata": {
                    "quality_validator": "provider_output",
                    "required_tool_name": "inspect_resource_0",
                },
            }
        )
    if method_id == "byte_verbatim_rail":
        bulk = "\n".join(
            f"Module paragraph {index} describes stable implementation context and behavior."
            for index in range(500)
        )
        return ChatRequest.model_validate(
            {
                "model": str(dimensions.get("model_revision") or "byte-default"),
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Keep C:\\repo\\src\\state.py, SHA256 "
                            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef, "
                            "and the command `pytest -q` verbatim. Do not rename line_10.\n" + bulk
                        ),
                    },
                    {"role": "user", "content": "Return only 10."},
                ],
                "temperature": 0,
                "max_tokens": 16,
                "metadata": {"quality_validator": "numeric", "expected": 10},
            }
        )
    return ChatRequest.model_validate(
        {
            "model": str(dimensions.get("model_revision") or "byte-default"),
            "messages": [
                {
                    "role": "system",
                    "content": "Preserve paths, commands, constraints, and failed tool outcomes exactly.",
                },
                {
                    "role": "user",
                    "content": "Inspect C:\\repo\\src\\state.py and do not rename line_10.",
                },
                {"role": "assistant", "content": "I will inspect the current file."},
                {"role": "tool", "tool_call_id": "read-1", "content": repeated_state},
                {"role": "assistant", "content": "The first read completed."},
                {"role": "tool", "tool_call_id": "read-2", "content": repeated_state},
                {
                    "role": "user",
                    "content": "Return only the integer assigned to line_10.",
                },
            ],
            "temperature": 0,
            "max_tokens": 16,
            "metadata": {"quality_validator": "numeric", "expected": 10},
        }
    )


def _payload(
    request: ChatRequest,
    dimensions: dict[str, Any],
    secret: str,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "endpoint_url": str(dimensions.get("endpoint_url") or ""),
        "secret_key": secret,
        "adapter_profile": str(dimensions.get("adapter_profile") or "byte_compatible"),
        "model_ref": str(dimensions.get("model_revision") or request.model),
        "native_api_surface": str(dimensions.get("native_surface") or "chat"),
        "messages": [message.model_dump(exclude_none=True) for message in request.messages],
        "temperature": request.temperature,
        "max_tokens": request.max_tokens,
    }
    if request.tools:
        payload["tools"] = request.tools
    if request.tool_choice is not None:
        payload["tool_choice"] = request.tool_choice
    return {key: value for key, value in payload.items() if value is not None}


@dataclasses.dataclass(slots=True)
class _Lane:
    content: str
    tool_calls: list[dict[str, Any]]
    usage: dict[str, Any]
    latency_ms: float
    ttft_ms: float
    planning_ms: float = 0.0


async def _run_lane(
    payload: dict[str, Any], timeout_seconds: float, *, stream: bool = False
) -> _Lane:
    started = time.perf_counter()
    if stream:
        chunks: list[str] = []
        usage: dict[str, Any] = {}
        tool_calls: list[dict[str, Any]] = []
        first_delta_at: float | None = None
        async for delta in native_stream(payload, timeout_seconds):
            if (delta.delta or delta.tool_calls) and first_delta_at is None:
                first_delta_at = time.perf_counter()
            if delta.delta:
                chunks.append(delta.delta)
            if delta.usage:
                usage.update(delta.usage)
            if delta.tool_calls:
                tool_calls.extend(delta.tool_calls)
        finished = time.perf_counter()
        latency_ms = (finished - started) * 1000.0
        return _Lane(
            content="".join(chunks),
            tool_calls=tool_calls,
            usage=usage,
            latency_ms=latency_ms,
            ttft_ms=((first_delta_at or finished) - started) * 1000.0,
        )
    result = await native_complete(payload, timeout_seconds)
    finished = time.perf_counter()
    latency_ms = (finished - started) * 1000.0
    return _Lane(
        content=result.content,
        tool_calls=list(result.tool_calls or []),
        usage=dict(result.usage or {}),
        latency_ms=latency_ms,
        # A non-streaming caller receives its first response byte with the completed body.
        ttft_ms=latency_ms,
    )


def _measurement(
    direct: _Lane,
    byte: _Lane,
    *,
    dimensions: dict[str, Any],
    endpoint_match: bool,
    quality_passed: bool,
) -> PairedMeasurement:
    direct_input = _usage_count(
        direct.usage, "prompt_tokens", "input_tokens", "tokens_in"
    )
    direct_output = _usage_count(
        direct.usage, "completion_tokens", "output_tokens", "tokens_out"
    )
    byte_input = _usage_count(
        byte.usage, "prompt_tokens", "input_tokens", "tokens_in"
    )
    byte_output = _usage_count(
        byte.usage, "completion_tokens", "output_tokens", "tokens_out"
    )
    direct_trust = validate_provider_usage(
        direct_input,
        direct_output,
        dimensions.get("direct_payload")
        if isinstance(dimensions.get("direct_payload"), dict)
        else {},
    )
    byte_trust = validate_provider_usage(
        byte_input,
        byte_output,
        dimensions.get("byte_payload")
        if isinstance(dimensions.get("byte_payload"), dict)
        else {},
    )
    return PairedMeasurement(
        direct_cost_usd=_cost(direct.usage, dimensions),
        byte_cost_usd=_cost(byte.usage, dimensions),
        direct_ttft_ms=direct.ttft_ms,
        byte_ttft_ms=byte.ttft_ms,
        direct_latency_ms=direct.latency_ms,
        byte_latency_ms=byte.latency_ms,
        direct_quality_passed=True,
        byte_quality_passed=quality_passed,
        endpoint_identity_match=endpoint_match,
        usage_trusted=(
            direct_trust.state == "trusted" and byte_trust.state == "trusted"
        ),
        eligible=True,
        created_at=datetime.now(UTC),
    )


def _evaluation_payload(evaluation: GateEvaluation) -> dict[str, Any]:
    return dataclasses.asdict(evaluation)


async def _compatibility_probe(
    session: AsyncSession,
    job: ByteCalibrationJob,
    dimensions: dict[str, Any],
    secret: str,
) -> None:
    request = _request(dimensions, 0, job.method_id)
    payload = _payload(request, dimensions, secret)
    direct_identity = endpoint_identity(
        payload, api_surface=str(dimensions.get("native_surface") or "chat")
    )
    capabilities = dataclasses.asdict(
        capabilities_for(
            str(payload["adapter_profile"]), str(payload["model_ref"])
        )
    )
    capabilities["prompt_cache_control"] = prompt_cache_control(
        str(payload["adapter_profile"]),
        str(payload["model_ref"]),
        str(payload["endpoint_url"]),
    )
    effects = initial_method_effects(
        {
            "byte_cache_lattice": MethodActivation(
                state="candidate", budget_ms=25.0
            )
        }
    )
    proofs = apply_payload_methods(payload, effects, request, capabilities)
    if not proofs and capabilities["prompt_cache_control"] == "gemini":
        handle = await ensure_cached_content(
            payload,
            timeout_seconds=float(dimensions.get("timeout_seconds") or 20.0),
        )
        if handle is not None:
            payload["cached_content_name"] = handle.name
            payload["gemini_cached_system_and_tools"] = True
            payload["byte_explicit_cache_storage_cost_known"] = False
            effects = initial_method_effects(
                {
                    "byte_cache_lattice": MethodActivation(
                        state="candidate", budget_ms=25.0
                    )
                }
            )
            proofs = apply_payload_methods(payload, effects, request, capabilities)
    if not proofs:
        raise RuntimeError("provider_cache_control_unsupported")
    if endpoint_identity(
        payload, api_surface=str(dimensions.get("native_surface") or "chat")
    ) != direct_identity:
        raise RuntimeError("endpoint_identity_violation")
    await _run_lane(payload, float(dimensions.get("timeout_seconds") or 60.0))

    scope_key = f"org:{job.org_id}" if job.org_id is not None else "global"
    row = (
        await session.execute(
            select(ByteEndpointCompatibility).where(
                ByteEndpointCompatibility.scope_key == scope_key,
                ByteEndpointCompatibility.endpoint_fingerprint
                == str(dimensions.get("endpoint_fingerprint") or ""),
                ByteEndpointCompatibility.model_revision == job.model_revision,
                ByteEndpointCompatibility.native_surface == job.native_surface,
                ByteEndpointCompatibility.capability_signature
                == job.capability_signature,
            )
        )
    ).scalar_one_or_none()
    if row is None:
        row = ByteEndpointCompatibility(
            id=str(uuid4()),
            org_id=job.org_id,
            scope_key=scope_key,
            endpoint_fingerprint=str(dimensions.get("endpoint_fingerprint") or ""),
            provider_family=job.provider_family,
            model_revision=job.model_revision,
            native_surface=job.native_surface,
            capability_signature=job.capability_signature,
        )
        session.add(row)
    row.status = "compatible"
    row.capabilities_json = json.dumps(capabilities, sort_keys=True, default=str)
    row.probe_result_json = json.dumps(
        {"endpoint_identity_match": True, "method_id": job.method_id},
        sort_keys=True,
    )
    row.last_error = ""
    row.probed_at = datetime.now(UTC)


async def _certification_window(
    session: AsyncSession,
    job: ByteCalibrationJob,
    dimensions: dict[str, Any],
    secret: str,
) -> None:
    spec = METHOD_REGISTRY[job.method_id]
    if job.provider_family == "private" and not job.customer_funded:
        raise RuntimeError("private_endpoint_requires_customer_funded_opt_in")
    scope_key = f"org:{job.org_id}" if job.org_id is not None else "global"
    if job.method_id == "byte_verbatim_rail":
        prior_failure = (
            await session.execute(
                select(ByteMethodCertification.verbatim_failure_count).where(
                    ByteMethodCertification.scope_key == scope_key,
                    ByteMethodCertification.provider_family == job.provider_family,
                    ByteMethodCertification.model_revision == job.model_revision,
                    ByteMethodCertification.native_surface == job.native_surface,
                    ByteMethodCertification.capability_signature
                    == job.capability_signature,
                    ByteMethodCertification.modality
                    == str(dimensions.get("modality") or "text"),
                    ByteMethodCertification.context_regime
                    == str(dimensions.get("context_regime") or "general"),
                    ByteMethodCertification.method_id == job.method_id,
                    ByteMethodCertification.method_version == spec.version,
                )
            )
        ).scalar_one_or_none()
        if int(prior_failure or 0) > 0:
            raise RuntimeError("verbatim_model_cell_permanently_blocked")
    certification = (
        await session.execute(
            select(ByteMethodCertification).where(
                ByteMethodCertification.scope_key == scope_key,
                ByteMethodCertification.provider_family == job.provider_family,
                ByteMethodCertification.model_revision == job.model_revision,
                ByteMethodCertification.native_surface == job.native_surface,
                ByteMethodCertification.capability_signature
                == job.capability_signature,
                ByteMethodCertification.modality
                == str(dimensions.get("modality") or "text"),
                ByteMethodCertification.context_regime
                == str(dimensions.get("context_regime") or "general"),
                ByteMethodCertification.method_id == job.method_id,
                ByteMethodCertification.method_version == spec.version,
            )
        )
    ).scalar_one_or_none()
    if certification is None:
        certification = ByteMethodCertification(
            id=str(uuid4()),
            org_id=job.org_id,
            scope_key=scope_key,
            provider_family=job.provider_family,
            model_revision=job.model_revision,
            native_surface=job.native_surface,
            capability_signature=job.capability_signature,
            modality=str(dimensions.get("modality") or "text"),
            context_regime=str(dimensions.get("context_regime") or "general"),
            method_id=job.method_id,
            method_version=spec.version,
            proof_class=spec.proof_class,
        )
        session.add(certification)
        await session.flush()
    sample_count = max(30, min(100, int(dimensions.get("samples_per_window") or 30)))
    samples: list[PairedMeasurement] = []
    timeout_seconds = float(dimensions.get("timeout_seconds") or 60.0)
    for index in range(sample_count):
        request = _request(dimensions, index, job.method_id)
        direct_payload = _payload(request, dimensions, secret)
        byte_payload = json.loads(json.dumps(direct_payload))
        capabilities = dataclasses.asdict(
            capabilities_for(
                str(byte_payload["adapter_profile"]), str(byte_payload["model_ref"])
            )
        )
        capabilities["prompt_cache_control"] = prompt_cache_control(
            str(byte_payload["adapter_profile"]),
            str(byte_payload["model_ref"]),
            str(byte_payload["endpoint_url"]),
        )
        capabilities["native_tool_search"] = (
            job.native_surface in {"responses", "messages"}
            and str(byte_payload["adapter_profile"])
            in {"byte_auto", "byte_compatible", "byte_reasoning", "byte_messages"}
        )
        planning_started = time.perf_counter()
        effects = initial_method_effects(
            {
                job.method_id: MethodActivation(
                    state="candidate", budget_ms=25.0
                )
            }
        )
        proofs = apply_payload_methods(byte_payload, effects, request, capabilities)
        planning_ms = (time.perf_counter() - planning_started) * 1000.0
        direct_identity = endpoint_identity(
            direct_payload, api_surface=job.native_surface
        )
        endpoint_match = (
            endpoint_identity(byte_payload, api_surface=job.native_surface)
            == direct_identity
        )
        dimensions["direct_payload"] = direct_payload
        dimensions["byte_payload"] = byte_payload
        if not endpoint_match or not proofs:
            raise RuntimeError(
                "endpoint_identity_violation" if not endpoint_match else "method_no_opportunity"
            )
        order = ["direct", "byte"]
        random.SystemRandom().shuffle(order)
        lanes: dict[str, _Lane] = {}
        for lane in order:
            lanes[lane] = await _run_lane(
                direct_payload if lane == "direct" else byte_payload,
                timeout_seconds,
                stream=bool(dimensions.get("stream")),
            )
        lanes["byte"].planning_ms = planning_ms
        lanes["byte"].latency_ms += planning_ms
        lanes["byte"].ttft_ms += planning_ms
        validator = str(
            (request.metadata or {}).get("quality_validator")
            or spec.quality_validator
        )
        quality_input_direct: Any = lanes["direct"].content
        quality_input_byte: Any = lanes["byte"].content
        quality_context = dict(request.metadata or {})
        if validator in {"tool_trace", "tool_names_arguments_results"}:
            quality_input_direct = lanes["direct"].tool_calls
            quality_input_byte = lanes["byte"].tool_calls
            quality_context["direct_tool_trace"] = lanes["direct"].tool_calls
        quality = validate_task_output(
            validator,
            quality_input_direct,
            quality_input_byte,
            context=quality_context,
        )
        measurement = _measurement(
            lanes["direct"],
            lanes["byte"],
            dimensions=dimensions,
            endpoint_match=endpoint_match,
            quality_passed=bool(quality.get("passed")),
        )
        samples.append(measurement)
        direct_usage = lanes["direct"].usage
        byte_usage = lanes["byte"].usage
        effect = effects[job.method_id]
        session.add(
            ByteOptimizationPairedSample(
                pair_id=str(uuid4()),
                org_id=job.org_id,
                gate_cell_id=None,
                certification_id=certification.id,
                randomized_order=(
                    "direct_first" if order[0] == "direct" else "byte_first"
                ),
                direct_endpoint_identity=direct_identity,
                byte_endpoint_identity=endpoint_identity(
                    byte_payload, api_surface=job.native_surface
                ),
                direct_payload_hash=payload_hash(direct_payload),
                byte_payload_hash=payload_hash(byte_payload),
                endpoint_identity_match=endpoint_match,
                eligible=True,
                no_opportunity_reason="",
                measurement_basis=(
                    "paired_certified"
                    if measurement.usage_trusted
                    and endpoint_match
                    and bool(quality.get("passed"))
                    else "none"
                ),
                direct_usage_state=(
                    "trusted" if measurement.usage_trusted else "usage_untrusted"
                ),
                byte_usage_state=(
                    "trusted" if measurement.usage_trusted else "usage_untrusted"
                ),
                direct_input_tokens=_usage_count(
                    direct_usage, "prompt_tokens", "input_tokens", "tokens_in"
                ),
                direct_output_tokens=_usage_count(
                    direct_usage, "completion_tokens", "output_tokens", "tokens_out"
                ),
                byte_input_tokens=_usage_count(
                    byte_usage, "prompt_tokens", "input_tokens", "tokens_in"
                ),
                byte_output_tokens=_usage_count(
                    byte_usage, "completion_tokens", "output_tokens", "tokens_out"
                ),
                cache_skipped_input_tokens=0,
                provider_cached_input_tokens=_usage_count(
                    byte_usage,
                    "cached_tokens",
                    "cached_input_tokens",
                    "cache_read_input_tokens",
                ),
                provider_cache_write_input_tokens=_usage_count(
                    byte_usage,
                    "cache_creation_input_tokens",
                    "cache_write_input_tokens",
                ),
                physical_input_tokens_removed=max(
                    0, int(effect.physical_input_tokens_removed or 0)
                ),
                direct_cost_usd=measurement.direct_cost_usd,
                byte_cost_usd=measurement.byte_cost_usd,
                direct_ttft_ms=measurement.direct_ttft_ms,
                byte_ttft_ms=measurement.byte_ttft_ms,
                direct_latency_ms=measurement.direct_latency_ms,
                byte_latency_ms=measurement.byte_latency_ms,
                byte_planning_ms=planning_ms,
                byte_cache_lookup_ms=0.0,
                byte_persistence_ms=0.0,
                direct_retries=0,
                byte_retries=0,
                quality_validator=validator[:80],
                direct_quality_passed=True,
                byte_quality_passed=bool(quality.get("passed")),
                quality_result_json=json.dumps(quality, sort_keys=True, default=str),
                method_ids_json=json.dumps([job.method_id]),
            )
        )

    history = _json(certification.evidence_json, {}).get("samples", [])
    serialized = [dataclasses.asdict(sample) for sample in samples]
    combined_raw = (history + serialized)[-100:]
    combined = [
        PairedMeasurement(
            **{
                **item,
                "created_at": datetime.fromisoformat(item["created_at"])
                if isinstance(item.get("created_at"), str)
                else item["created_at"],
            }
        )
        for item in combined_raw
    ]
    evaluation = evaluate_gate_window(combined, required_cost_reduction_pct=0.0)
    certification.latest_window_samples = evaluation.eligible_count
    certification.eligible_samples = evaluation.eligible_count
    certification.cost_reduction_pct = evaluation.cost_reduction_pct
    certification.cost_reduction_lcb_pct = evaluation.cost_reduction_lcb_pct
    certification.ttft_delta_ucb_ms = evaluation.ttft_delta_ucb_ms
    certification.p50_delta_ucb_ms = evaluation.p50_delta_ucb_ms
    certification.p95_delta_ucb_ms = evaluation.p95_delta_ucb_ms
    certification.observed_direct_p50_ms = sorted(
        sample.direct_latency_ms for sample in combined
    )[len(combined) // 2]
    certification.predicted_overhead_ms = max(
        0.0,
        sum(sample.byte_latency_ms - sample.direct_latency_ms for sample in combined)
        / len(combined),
    )
    certification.direct_pass_byte_fail_count = evaluation.direct_pass_byte_fail_count
    certification.last_evaluated_at = datetime.now(UTC)
    verbatim_misses = sum(
        1
        for sample in samples
        if sample.direct_quality_passed and not sample.byte_quality_passed
    )
    if job.method_id == "byte_verbatim_rail" and verbatim_misses:
        certification.verbatim_failure_count = int(
            certification.verbatim_failure_count or 0
        ) + verbatim_misses
        certification.consecutive_passing_windows = 0
        certification.activation_state = "demoted"
        certification.last_failure_reason = "verbatim_miss_permanent_block"
        certification.demoted_at = datetime.now(UTC)
    elif evaluation.passed:
        certification.consecutive_passing_windows += 1
        if certification.consecutive_passing_windows >= 2:
            certification.activation_state = "active"
            certification.activated_at = datetime.now(UTC)
    else:
        certification.consecutive_passing_windows = 0
        certification.activation_state = (
            "demoted" if certification.activation_state == "active" else "observing"
        )
        certification.last_failure_reason = evaluation.reason
        if certification.activation_state == "demoted":
            certification.demoted_at = datetime.now(UTC)
    certification.evidence_json = json.dumps(
        {
            "samples": combined_raw,
            "latest_evaluation": _evaluation_payload(evaluation),
            "raw_content_retained": False,
        },
        sort_keys=True,
        default=str,
    )


async def process_calibration_job(
    session: AsyncSession,
    job: ByteCalibrationJob,
) -> None:
    dimensions = _json(job.dimensions_json, {})
    if not isinstance(dimensions, dict):
        raise RuntimeError("invalid_calibration_dimensions")
    if job.customer_funded:
        endpoint_id = int(dimensions.get("endpoint_id") or 0)
        endpoint = await session.get(ByteEndpoint, endpoint_id)
        if endpoint is None or endpoint.org_id != job.org_id:
            raise RuntimeError("customer_endpoint_unavailable")
        secret = decrypt_text(endpoint.secret_cipher)
        dimensions["endpoint_url"] = decrypt_text(endpoint.endpoint_cipher)
        dimensions["adapter_profile"] = endpoint.adapter_profile
    else:
        credential_name = str(job.credential_env_name or "").strip()
        if not calibration_credential_allowed(credential_name):
            raise RuntimeError("worker_credential_name_rejected")
        secret = calibration_credential_value(credential_name)
        if not secret:
            raise RuntimeError("worker_credential_unavailable")
        if not calibration_target_allowed(str(dimensions.get("endpoint_url") or "")):
            raise RuntimeError("worker_endpoint_rejected")
    if not secret:
        raise RuntimeError("worker_credential_unavailable")
    if job.method_id == "byte_cache_lattice":
        await _compatibility_probe(session, job, dimensions, secret)
    else:
        await _certification_window(session, job, dimensions, secret)


async def run_worker_once(session: AsyncSession) -> bool:
    job = (
        await session.execute(
            select(ByteCalibrationJob)
            .where(ByteCalibrationJob.state == "queued")
            .order_by(ByteCalibrationJob.created_at.asc())
            .limit(1)
        )
    ).scalar_one_or_none()
    if job is None:
        return False
    job.state = "running"
    job.started_at = datetime.now(UTC)
    job.attempts += 1
    await session.commit()
    try:
        await process_calibration_job(session, job)
    except Exception as exc:
        job.last_error = str(exc)[:240]
        job.state = "queued" if job.attempts < job.max_attempts else "failed"
    else:
        job.state = "completed"
        job.last_error = ""
        job.completed_at = datetime.now(UTC)
    await session.commit()
    return True


async def run_worker_forever(
    session_factory: Any,
    *,
    poll_seconds: float = 2.0,
) -> None:
    while True:
        async with session_factory() as session:
            processed = await run_worker_once(session)
        if not processed:
            await asyncio.sleep(max(0.25, poll_seconds))
