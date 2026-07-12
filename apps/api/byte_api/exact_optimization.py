from __future__ import annotations

import hashlib
import json
import math
import random
import re
import statistics
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, Literal
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from uuid import uuid4

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from .models import (
    ByteEndpointCompatibility,
    ByteMethodCertification,
)
from .provider_cache import provider_prefix_hint as provider_prefix_hint
from .workload_classification import (
    canonical_api_surface as canonical_api_surface,
)
from .workload_classification import (
    classify_workload,
    context_size_bucket,
    has_tool_history,
)

METHOD_VERSION = "3"
MIN_GATE_SAMPLES = 30
MAX_GATE_SAMPLES = 100
GATE_WINDOW_DAYS = 30
REQUIRED_PASSING_WINDOWS = 2
REQUIRED_COST_REDUCTION_PCT = 25.0

MeasurementBasis = Literal[
    "provider_counted_counterfactual",
    "provider_usage_delta",
    "cache_skipped",
    "paired_certified",
    "external_billing_reconciled",
    "none",
]


@dataclass(frozen=True, slots=True)
class ExactProofLane:
    lane: Literal["direct", "byte"]
    forced_method_ids: tuple[str, ...] = ()
    certification_ids: tuple[tuple[str, str], ...] = ()
    harness: str = ""

    def certifications(self) -> dict[str, str]:
        return dict(self.certification_ids)


_PROOF_LANE: ContextVar[ExactProofLane | None] = ContextVar(
    "byte_exact_proof_lane",
    default=None,
)


@contextmanager
def exact_measurement_scope(
    lane: Literal["direct", "byte"],
    *,
    forced_method_ids: Sequence[str] = (),
    certification_ids: dict[str, str] | None = None,
    harness: str = "",
) -> Iterator[ExactProofLane]:
    """Bind a server-owned direct or Byte proof lane to the current async context."""
    methods = tuple(method_id for method_id in forced_method_ids if method_id in METHOD_REGISTRY)
    proof_lane = ExactProofLane(
        lane=lane,
        forced_method_ids=methods,
        certification_ids=tuple(
            sorted(
                (method_id, str(certification_id))
                for method_id, certification_id in (certification_ids or {}).items()
                if method_id in methods and str(certification_id)
            )
        ),
        harness=str(harness or "")[:80],
    )
    token = _PROOF_LANE.set(proof_lane)
    try:
        yield proof_lane
    finally:
        _PROOF_LANE.reset(token)


def current_exact_measurement() -> ExactProofLane | None:
    return _PROOF_LANE.get()


@dataclass(frozen=True, slots=True)
class MethodSpec:
    method_id: str
    label: str
    version: str
    proof_class: Literal[
        "algebraic_exact",
        "provider_contract",
        "model_interpreted",
        "research",
    ]
    default_enabled: bool
    supported_surfaces: tuple[str, ...]
    required_capabilities: tuple[str, ...]
    touched_regions: tuple[str, ...]
    safety_invariants: tuple[str, ...]
    telemetry_fields: tuple[str, ...]
    quality_validator: str


METHOD_REGISTRY: dict[str, MethodSpec] = {
    "byte_cache_lattice": MethodSpec(
        method_id="byte_cache_lattice",
        label="Byte cache lattice",
        version=METHOD_VERSION,
        proof_class="provider_contract",
        default_enabled=False,
        supported_surfaces=(
            "chat",
            "completions",
            "responses",
            "messages",
            "interactions",
            "generate",
            "stream",
            "batch",
        ),
        required_capabilities=("provider_prefix_cache",),
        touched_regions=("cache_metadata",),
        safety_invariants=(
            "same_endpoint_contract",
            "content_unchanged",
            "generation_parameters_unchanged",
        ),
        telemetry_fields=(
            "prefix_nodes",
            "selected_breakpoints",
            "expected_net_savings_usd",
            "provider_cached_input_tokens",
            "provider_cache_write_tokens",
            "hint_ms",
        ),
        quality_validator="provider_output",
    ),
    "byte_causal_context": MethodSpec(
        method_id="byte_causal_context",
        label="Byte causal context",
        version=METHOD_VERSION,
        proof_class="model_interpreted",
        default_enabled=False,
        supported_surfaces=(
            "chat",
            "responses",
            "messages",
            "interactions",
            "generate",
            "stream",
            "batch",
        ),
        required_capabilities=(),
        touched_regions=("messages", "rag_context", "tool_results"),
        safety_invariants=(
            "same_endpoint_contract",
            "tool_pairing_preserved",
            "user_constraints_preserved",
            "failed_and_open_tools_preserved",
            "one_hop_reconstruction",
            "local_sha256_verification",
            "prefix_stable_encoding",
            "forward_only_block_references",
            "risky_atoms_verbatim",
        ),
        telemetry_fields=(
            "state_nodes",
            "delta_nodes",
            "checkpoint_nodes",
            "anchored_blocks",
            "verified_reconstructions",
            "physical_input_tokens_removed",
            "component_effects",
        ),
        quality_validator="tool_trace_and_task_oracle",
    ),
    "byte_tool_graph": MethodSpec(
        method_id="byte_tool_graph",
        label="Byte tool graph",
        version=METHOD_VERSION,
        proof_class="model_interpreted",
        default_enabled=False,
        supported_surfaces=(
            "chat",
            "responses",
            "messages",
            "interactions",
            "generate",
            "stream",
            "batch",
        ),
        required_capabilities=("tools",),
        touched_regions=("tools",),
        safety_invariants=(
            "same_endpoint_contract",
            "tool_name_exact",
            "arguments_exact",
            "result_exact",
            "tool_pairing_preserved",
            "schema_reconstruction_exact",
        ),
        telemetry_fields=(
            "schema_nodes",
            "deferred_tools",
            "schema_tokens_removed",
            "tool_graph_ms",
        ),
        quality_validator="tool_names_arguments_results",
    ),
    "byte_asset_ledger": MethodSpec(
        method_id="byte_asset_ledger",
        label="Byte asset ledger",
        version=METHOD_VERSION,
        proof_class="algebraic_exact",
        default_enabled=True,
        supported_surfaces=(
            "chat",
            "responses",
            "messages",
            "interactions",
            "generate",
            "embeddings",
            "image",
            "audio",
            "video",
            "batch",
        ),
        required_capabilities=(),
        touched_regions=("embeddings", "rag_assets", "media", "files"),
        safety_invariants=(
            "same_endpoint_contract",
            "exact_content_hash",
            "result_order_restored",
        ),
        telemetry_fields=(
            "duplicate_items_removed",
            "asset_cache_hits",
            "provider_asset_handles",
            "physical_input_tokens_removed",
            "dedup_ms",
        ),
        quality_validator="surface_exactness",
    ),
    "byte_exact_work": MethodSpec(
        method_id="byte_exact_work",
        label="Byte exact work",
        version=METHOD_VERSION,
        proof_class="algebraic_exact",
        default_enabled=True,
        supported_surfaces=(
            "chat",
            "completions",
            "responses",
            "messages",
            "interactions",
            "generate",
            "stream",
            "embeddings",
        ),
        required_capabilities=(),
        touched_regions=("provider_call",),
        safety_invariants=(
            "exact_request_identity",
            "same_endpoint_contract",
            "explicit_idempotency_or_concurrent_duplicate",
            "leader_result_passthrough",
        ),
        telemetry_fields=(
            "coalesced_requests",
            "idempotent_retries",
            "queue_wait_ms",
            "cache_skipped_input_tokens",
        ),
        quality_validator="exact_response",
    ),
    "byte_verbatim_rail": MethodSpec(
        method_id="byte_verbatim_rail",
        label="Byte verbatim rail",
        version=METHOD_VERSION,
        proof_class="research",
        default_enabled=False,
        supported_surfaces=(
            "chat",
            "responses",
            "messages",
            "interactions",
            "generate",
            "batch",
        ),
        required_capabilities=("vision",),
        touched_regions=("messages", "media"),
        safety_invariants=(
            "same_endpoint_contract",
            "risky_atoms_verbatim",
            "verbatim_probe_zero_failures",
            "research_certification_required",
        ),
        telemetry_fields=(
            "verbatim_atoms",
            "dense_regions",
            "secondary_channel_tokens",
            "verbatim_failures",
        ),
        quality_validator="verbatim_and_task_oracle",
    ),
}


def registry_payload() -> list[dict[str, Any]]:
    return [asdict(spec) for spec in METHOD_REGISTRY.values()]


def method_supports_request(
    method_id: str,
    *,
    api_surface: str,
    request: Any,
    capabilities: dict[str, Any],
) -> bool:
    spec = METHOD_REGISTRY.get(method_id)
    if spec is None or api_surface not in spec.supported_surfaces:
        return False
    for capability in spec.required_capabilities:
        if capability == "provider_prefix_cache" and str(
            capabilities.get("prompt_cache_control") or "none"
        ) == "none":
            return False
        if capability == "tools":
            messages = getattr(request, "messages", None) or []
            if not bool(getattr(request, "tools", None)) and not has_tool_history(
                messages
            ):
                return False
        if capability == "vision" and not bool(capabilities.get("vision")):
            return False
    return True


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _normalized_endpoint_url(value: str, *, bind_credentials: bool = True) -> str:
    parsed = urlsplit(str(value or "").strip())
    path = parsed.path.rstrip("/")
    secret_query_names = {"api_key", "apikey", "key", "token", "access_token", "signature"}
    query = urlencode(
        sorted(
            (
                name,
                (
                    f"[secret:{hashlib.sha256(item.encode('utf-8')).hexdigest()}]"
                    if bind_credentials
                    else "[credential]"
                )
                if name.lower() in secret_query_names
                else item,
            )
            for name, item in parse_qsl(parsed.query, keep_blank_values=True)
        )
    )
    return urlunsplit((parsed.scheme.lower(), parsed.netloc.lower(), path, query, ""))


_ENDPOINT_GENERATION_FIELDS = (
    "temperature",
    "max_tokens",
    "max_completion_tokens",
    "top_p",
    "top_k",
    "stop",
    "response_format",
    "tool_choice",
    "seed",
    "n",
    "logprobs",
    "top_logprobs",
    "reasoning_effort",
    "thinking",
    "modalities",
    "audio",
    "frequency_penalty",
    "presence_penalty",
    "parallel_tool_calls",
    "service_tier",
    "verbosity",
    "prediction",
    "stream_options",
    "metadata",
    "store",
    "user",
    "provider_parameters",
    "dimensions",
    "encoding_format",
)


def _endpoint_generation_value(key: str, value: Any) -> Any:
    if key != "tools" or not isinstance(value, list):
        return value
    seen: set[str] = set()
    unique: list[Any] = []
    for item in value:
        encoded = _canonical_json(item)
        if encoded in seen:
            continue
        seen.add(encoded)
        unique.append(item)
    return unique


def endpoint_identity(payload: dict[str, Any], *, api_surface: str) -> str:
    identity = {
        "endpoint_url": _normalized_endpoint_url(str(payload.get("endpoint_url") or "")),
        "credential_fingerprint": hashlib.sha256(
            str(payload.get("secret_key") or "").encode("utf-8")
        ).hexdigest(),
        "adapter_profile": str(payload.get("adapter_profile") or ""),
        "model_ref": str(payload.get("model_ref") or ""),
        "api_surface": api_surface,
        "generation": {
            key: _endpoint_generation_value(key, payload.get(key))
            for key in _ENDPOINT_GENERATION_FIELDS
            if key in payload
        },
    }
    return _sha256(identity)


def endpoint_capability_fingerprint(payload: dict[str, Any], capabilities: dict[str, Any] | None = None) -> str:
    return _sha256(
        {
            "endpoint_url": _normalized_endpoint_url(
                str(payload.get("endpoint_url") or ""), bind_credentials=False
            ),
            "adapter_profile": str(payload.get("adapter_profile") or ""),
            "model_ref": str(payload.get("model_ref") or ""),
            "capabilities": capabilities or {},
        }
    )


_SECRET_KEYS = {"secret_key", "api_key", "authorization", "x-api-key", "token", "password"}


def _redact_secrets(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: "[redacted]" if str(key).lower() in _SECRET_KEYS else _redact_secrets(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact_secrets(item) for item in value]
    return value


def payload_hash(payload: dict[str, Any]) -> str:
    return _sha256(_redact_secrets(payload))


def capture_direct_payload(payload: dict[str, Any], *, api_surface: str) -> dict[str, Any]:
    snapshot = json.loads(json.dumps(payload, ensure_ascii=False, default=str))
    snapshot.pop("secret_key", None)
    return {
        "payload": snapshot,
        "payload_hash": payload_hash(payload),
        "endpoint_identity": endpoint_identity(payload, api_surface=api_surface),
    }


def preflight_budget_ms(observed_direct_p50_ms: float | int | None) -> float:
    observed = max(0.0, float(observed_direct_p50_ms or 0.0))
    if observed <= 0:
        return 25.0
    return max(1.0, min(25.0, observed * 0.10))


def estimated_tokens(value: Any) -> int:
    if value is None:
        return 0
    if not isinstance(value, str):
        value = _canonical_json(value)
    return max(0, math.ceil(len(value.encode("utf-8")) / 4))


def _usage_shape(value: Any) -> Any:
    if isinstance(value, dict):
        shaped: dict[str, Any] = {}
        for key, item in value.items():
            lowered = str(key).lower()
            if (
                (
                    lowered in {"b64", "data"}
                    and isinstance(item, str)
                    and len(item) > 256
                )
                or (
                    lowered in {"url", "image_url"}
                    and isinstance(item, str)
                    and item.startswith("data:")
                )
            ):
                shaped[key] = f"<media:{len(item)}-chars>"
            else:
                shaped[key] = _usage_shape(item)
        return shaped
    if isinstance(value, list):
        return [_usage_shape(item) for item in value]
    return value


@dataclass(frozen=True, slots=True)
class UsageTrust:
    state: Literal["trusted", "usage_untrusted"]
    expected_tokens: int
    reported_tokens: int
    lower_bound: int
    upper_bound: int
    reason: str = ""


def validate_provider_usage(
    provider_input_tokens: int | None,
    provider_output_tokens: int | None,
    payload: dict[str, Any],
    *,
    provider_call_skipped: bool = False,
) -> UsageTrust:
    has_native_prompt = "prompt" in payload
    structural_input = {
        "messages": None if has_native_prompt else _usage_shape(payload.get("messages")),
        "input": _usage_shape(payload.get("input")),
        "prompt": _usage_shape(payload.get("prompt")),
        "tools": _usage_shape(payload.get("tools")),
    }
    expected = estimated_tokens(
        {
            key: value
            for key, value in structural_input.items()
            if value is not None and value != ""
        }
    )
    reported = int(provider_input_tokens or 0)
    lower = max(0, int(expected * 0.40) - 24)
    upper = max(96, int(expected * 2.50) + 96)
    if provider_call_skipped:
        state = "trusted" if reported == 0 else "usage_untrusted"
        return UsageTrust(state, expected, reported, 0, 0, "provider call skipped" if state == "trusted" else "usage reported for skipped call")
    if provider_input_tokens is None or provider_output_tokens is None:
        return UsageTrust("usage_untrusted", expected, reported, lower, upper, "provider omitted usage")
    if reported < lower:
        return UsageTrust("usage_untrusted", expected, reported, lower, upper, "reported input is below structural bound")
    if reported > upper:
        return UsageTrust("usage_untrusted", expected, reported, lower, upper, "reported input is above structural bound")
    if int(provider_output_tokens) < 0:
        return UsageTrust("usage_untrusted", expected, reported, lower, upper, "negative output usage")
    return UsageTrust("trusted", expected, reported, lower, upper)


@dataclass(frozen=True, slots=True)
class GateDimensions:
    adapter_profile: str
    endpoint_fingerprint: str
    model_alias: str
    api_surface: str
    workload_family: str
    stream_mode: str
    tool_mode: str
    modality: str
    harness: str
    provider_family: str = ""
    model_revision: str = ""
    capability_signature: str = ""
    context_regime: str = ""

    @property
    def fingerprint(self) -> str:
        return _sha256(
            {
                "adapter_profile": self.adapter_profile,
                "endpoint_fingerprint": self.endpoint_fingerprint,
                "provider_family": self.provider_family,
                "model_revision": self.model_revision or self.model_alias,
                "api_surface": self.api_surface,
                "capability_signature": self.capability_signature,
                "context_regime": self.context_regime or self.workload_family,
                "modality": self.modality,
            }
        )


def _provider_family(adapter_profile: str) -> str:
    return {
        "byte_messages": "anthropic",
        "byte_generative": "gemini",
        "byte_vertex": "vertex",
        "byte_azure": "azure",
        "byte_bedrock": "bedrock",
        "byte_cohere": "cohere",
        "byte_reasoning": "openai_compatible",
        "byte_compatible": "openai_compatible",
        "byte_private": "private",
    }.get(adapter_profile, "openai_compatible")


def gate_dimensions(
    *,
    payload: dict[str, Any],
    model_alias: str,
    api_surface: str,
    request: Any,
    harness: str,
    capabilities: dict[str, Any] | None = None,
) -> GateDimensions:
    workload_family, modality = classify_workload(request, api_surface=api_surface)
    messages = getattr(request, "messages", None) or []
    if api_surface != "embeddings":
        prompt_tokens = estimated_tokens(
            {
                "messages": [_message_dict(message) for message in messages],
                "tools": getattr(request, "tools", None) or [],
            }
        )
        workload_family = (
            f"{workload_family}:{context_size_bucket(prompt_tokens)}"
        )
    tool_history = has_tool_history(messages)
    return GateDimensions(
        adapter_profile=str(payload.get("adapter_profile") or ""),
        endpoint_fingerprint=endpoint_capability_fingerprint(payload, capabilities),
        model_alias=model_alias,
        api_surface=api_surface,
        workload_family=workload_family,
        stream_mode="stream" if bool(getattr(request, "stream", False)) else "nonstream",
        tool_mode=(
            "tools"
            if bool(getattr(request, "tools", None)) or tool_history
            else "no_tools"
        ),
        modality=modality,
        harness=(harness or "unknown")[:80],
        provider_family=_provider_family(str(payload.get("adapter_profile") or "")),
        model_revision=str(payload.get("model_ref") or model_alias)[:240],
        capability_signature=_sha256(capabilities or {}),
        context_regime=workload_family,
    )


def embedding_gate_dimensions(
    *,
    payload: dict[str, Any],
    model_alias: str,
    harness: str,
    vector_dimensions: int | None,
    encoding_format: str,
) -> GateDimensions:
    request = SimpleNamespace(
        metadata={"_byte_client": {"harness": harness, "model_alias": model_alias}},
        messages=[],
        tools=[],
        stream=False,
        response_format=None,
    )
    return gate_dimensions(
        payload=payload,
        model_alias=model_alias,
        api_surface="embeddings",
        request=request,
        harness=harness,
        capabilities={
            "dimensions": vector_dimensions,
            "encoding_format": encoding_format,
        },
    )


@dataclass(frozen=True, slots=True)
class MethodActivation:
    state: str
    budget_ms: float
    certification_id: str = ""
    compatibility_id: str = ""


_GATE_CACHE: dict[
    tuple[int, str],
    tuple[float, dict[str, MethodActivation]],
] = {}
_GATE_CACHE_TTL_SECONDS = 30.0


def invalidate_gate_cache(org_id: int | None = None) -> None:
    if org_id is None:
        _GATE_CACHE.clear()
        return
    for key in [key for key in _GATE_CACHE if key[0] == int(org_id)]:
        _GATE_CACHE.pop(key, None)


async def active_methods_for_cell(
    session: AsyncSession,
    org_id: int,
    dimensions: GateDimensions,
) -> dict[str, MethodActivation]:
    key = (int(org_id), dimensions.fingerprint)
    cached = _GATE_CACHE.get(key)
    now = time.monotonic()
    if cached is not None and now - cached[0] <= _GATE_CACHE_TTL_SECONDS:
        return dict(cached[1])
    scope_keys = (
        [f"org:{int(org_id)}"]
        if dimensions.provider_family == "private"
        else ["global", f"org:{int(org_id)}"]
    )
    compatibility = (
        await session.execute(
            select(ByteEndpointCompatibility).where(
                ByteEndpointCompatibility.scope_key.in_(scope_keys),
                ByteEndpointCompatibility.endpoint_fingerprint
                == dimensions.endpoint_fingerprint,
                ByteEndpointCompatibility.model_revision
                == (dimensions.model_revision or dimensions.model_alias),
                ByteEndpointCompatibility.native_surface == dimensions.api_surface,
                ByteEndpointCompatibility.capability_signature
                == dimensions.capability_signature,
                ByteEndpointCompatibility.status == "compatible",
            )
        )
    ).scalars().first()
    certifications = list(
        (
            await session.execute(
                select(ByteMethodCertification).where(
                    ByteMethodCertification.scope_key.in_(scope_keys),
                    ByteMethodCertification.provider_family
                    == dimensions.provider_family,
                    ByteMethodCertification.model_revision
                    == (dimensions.model_revision or dimensions.model_alias),
                    ByteMethodCertification.native_surface == dimensions.api_surface,
                    ByteMethodCertification.capability_signature
                    == dimensions.capability_signature,
                    ByteMethodCertification.modality == dimensions.modality,
                    or_(
                        ByteMethodCertification.context_regime
                        == (dimensions.context_regime or dimensions.workload_family),
                        ByteMethodCertification.context_regime == "*",
                    ),
                )
            )
        ).scalars()
    )
    blocked_methods = {
        str(row.method_id)
        for row in certifications
        if row.activation_state == "demoted"
    }
    active: dict[str, MethodActivation] = {
        method_id: MethodActivation(state="active_exact", budget_ms=25.0)
        for method_id, spec in METHOD_REGISTRY.items()
        if spec.proof_class == "algebraic_exact" and spec.default_enabled
        and method_id not in blocked_methods
    }
    if compatibility is not None and "byte_cache_lattice" not in blocked_methods:
        active["byte_cache_lattice"] = MethodActivation(
            state="active_probed",
            budget_ms=25.0,
            compatibility_id=str(compatibility.id),
        )
    for row in certifications:
        method_id = str(row.method_id)
        spec = METHOD_REGISTRY.get(method_id)
        required_windows = 1 if spec and spec.proof_class == "provider_contract" else REQUIRED_PASSING_WINDOWS
        if (
            row.activation_state != "active"
            or spec is None
            or method_id in blocked_methods
            or str(row.method_version) != spec.version
            or int(row.consecutive_passing_windows or 0) < required_windows
            or int(row.latest_window_samples or 0) < MIN_GATE_SAMPLES
            or int(row.eligible_samples or 0) < MIN_GATE_SAMPLES
            or float(row.cost_reduction_lcb_pct or 0.0) <= 0.0
            or int(row.direct_pass_byte_fail_count or 0) > 0
            or int(row.endpoint_mismatch_count or 0) > 0
            or int(row.verbatim_failure_count or 0) > 0
            or max(
                float(row.ttft_delta_ucb_ms or 0.0),
                float(row.p50_delta_ucb_ms or 0.0),
                float(row.p95_delta_ucb_ms or 0.0),
            )
            > 0.0
        ):
            continue
        budget = preflight_budget_ms(float(row.observed_direct_p50_ms or 0.0))
        if float(row.predicted_overhead_ms or 0.0) > budget:
            continue
        active[method_id] = MethodActivation(
            state="active_certified",
            budget_ms=budget,
            certification_id=str(row.id),
        )
    _GATE_CACHE[key] = (now, active)
    return dict(active)


async def demote_method_activations(
    session: AsyncSession,
    *,
    org_id: int,
    dimensions: GateDimensions,
    activations: dict[str, MethodActivation],
    reason: str,
) -> None:
    """Block the exact v3 cell locally after a verified runtime invariant failure."""
    now = datetime.now(UTC)
    failure_reason = str(reason or "runtime_invariant_failure")[:240]
    for method_id in activations:
        spec = METHOD_REGISTRY.get(method_id)
        if spec is None:
            continue
        blocker = (
            await session.execute(
                select(ByteMethodCertification).where(
                    ByteMethodCertification.scope_key == f"org:{int(org_id)}",
                    ByteMethodCertification.provider_family
                    == dimensions.provider_family,
                    ByteMethodCertification.model_revision
                    == (dimensions.model_revision or dimensions.model_alias),
                    ByteMethodCertification.native_surface == dimensions.api_surface,
                    ByteMethodCertification.capability_signature
                    == dimensions.capability_signature,
                    ByteMethodCertification.modality == dimensions.modality,
                    ByteMethodCertification.context_regime
                    == (dimensions.context_regime or dimensions.workload_family),
                    ByteMethodCertification.method_id == method_id,
                    ByteMethodCertification.method_version == spec.version,
                )
            )
        ).scalar_one_or_none()
        if blocker is None:
            blocker = ByteMethodCertification(
                id=str(uuid4()),
                org_id=int(org_id),
                scope_key=f"org:{int(org_id)}",
                provider_family=dimensions.provider_family,
                model_revision=dimensions.model_revision or dimensions.model_alias,
                native_surface=dimensions.api_surface,
                capability_signature=dimensions.capability_signature,
                modality=dimensions.modality,
                context_regime=dimensions.context_regime
                or dimensions.workload_family,
                method_id=method_id,
                method_version=spec.version,
                proof_class=spec.proof_class,
            )
            session.add(blocker)
        blocker.activation_state = "demoted"
        blocker.consecutive_passing_windows = 0
        blocker.last_failure_reason = failure_reason
        blocker.demoted_at = now
        blocker.updated_at = now
        if failure_reason == "quality_regression":
            blocker.direct_pass_byte_fail_count = max(
                1, int(blocker.direct_pass_byte_fail_count or 0)
            )
        if failure_reason == "endpoint_identity_violation":
            blocker.endpoint_mismatch_count = max(
                1, int(blocker.endpoint_mismatch_count or 0)
            )
        if method_id == "byte_verbatim_rail" and "verbatim" in failure_reason:
            blocker.verbatim_failure_count = max(
                1, int(blocker.verbatim_failure_count or 0)
            )
        blocker.evidence_json = _canonical_json(
            {
                "source": "runtime",
                "reason": failure_reason,
                "cell_fingerprint": dimensions.fingerprint,
                "observed_at": now.isoformat(),
            }
        )
    await session.flush()
    invalidate_gate_cache(org_id)


@dataclass(slots=True)
class MethodEffect:
    method_id: str
    eligible: bool
    applied: bool = False
    reason: str = ""
    measurement_basis: MeasurementBasis = "none"
    physical_input_tokens_removed: int = 0
    cache_skipped_input_tokens: int = 0
    provider_cached_input_tokens: int = 0
    provider_cache_write_input_tokens: int = 0
    measured_savings_usd: float = 0.0
    overhead_ms: float = 0.0
    certification_id: str = ""
    compatibility_id: str = ""
    activation_state: str = "observing"
    telemetry: dict[str, Any] = field(default_factory=dict)


def initial_method_effects(
    active: dict[str, MethodActivation],
) -> dict[str, MethodEffect]:
    effects: dict[str, MethodEffect] = {}
    for method_id in METHOD_REGISTRY:
        gate = active.get(method_id)
        effects[method_id] = MethodEffect(
            method_id=method_id,
            eligible=gate is not None,
            reason="certification_active" if gate else "certification_not_active",
            certification_id=gate.certification_id if gate else "",
            compatibility_id=gate.compatibility_id if gate else "",
            activation_state=gate.state if gate else "observing",
        )
    return effects


def _message_dict(message: Any) -> dict[str, Any]:
    if isinstance(message, dict):
        return dict(message)
    if hasattr(message, "model_dump"):
        return message.model_dump(exclude_none=True)
    return {"role": str(getattr(message, "role", "")), "content": getattr(message, "content", "")}


def compact_agent_loop_duplicates(
    messages: Sequence[Any],
    *,
    min_tokens: int = 96,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    started = time.perf_counter()
    normalized = [_message_dict(message) for message in messages]
    calls: dict[str, tuple[str, Any]] = {}
    for message in normalized:
        if str(message.get("role") or "") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            if not isinstance(call, dict) or not call.get("id"):
                continue
            function = call.get("function") if isinstance(call.get("function"), dict) else {}
            arguments: Any = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = arguments
            calls[str(call["id"])] = (str(function.get("name") or ""), arguments)

    seen: dict[str, str] = {}
    handles: list[str] = []
    removed = 0
    duplicate_results = 0
    compacted: list[dict[str, Any]] = []
    for message in normalized:
        if str(message.get("role") or "") != "tool":
            compacted.append(message)
            continue
        content = message.get("content")
        call_id = str(message.get("tool_call_id") or "")
        call = calls.get(call_id)
        if (
            call is None
            or not isinstance(content, str)
            or estimated_tokens(content) < min_tokens
        ):
            compacted.append(message)
            continue
        digest = _sha256(
            {
                "name": call[0],
                "arguments": call[1],
                "result": content,
            }
        )
        handle = seen.get(digest)
        if handle is None:
            seen[digest] = f"byte_tool_recall:{digest[:20]}"
            compacted.append(message)
            continue
        replacement = (
            f"[Byte exact tool-result duplicate; recall {handle}. "
            "The tool name, arguments, and result are byte-identical to the earlier turn.]"
        )
        compacted.append({**message, "content": replacement})
        handles.append(handle)
        duplicate_results += 1
        removed += max(0, estimated_tokens(content) - estimated_tokens(replacement))
    return compacted, {
        "status": "applied" if duplicate_results else "no_safe_opportunity",
        "duplicate_tool_results_suppressed": duplicate_results,
        "physical_input_tokens_removed": removed,
        "recall_handles": sorted(set(handles)),
        "overhead_ms": (time.perf_counter() - started) * 1000.0,
    }


_MEDIA_PART_TYPES = {
    "image",
    "image_url",
    "input_image",
    "input_audio",
    "audio",
    "video",
    "video_url",
    "input_video",
}


def deduplicate_exact_media(
    messages: Sequence[dict[str, Any]],
    media_items: Sequence[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    started = time.perf_counter()
    # Repeated media occurrences are semantically observable (for example, image
    # position in a comparison). Keep every occurrence until a same-endpoint file
    # handle can replace the bytes without changing the ordered prompt structure.
    output_messages = [dict(message) for message in messages]
    kept_media = [dict(item) for item in media_items or []]
    hashes: list[str] = []
    for message in output_messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and str(part.get("type") or "") in _MEDIA_PART_TYPES:
                hashes.append(hashlib.sha256(_canonical_json(part).encode("utf-8")).hexdigest())
    hashes.extend(
        hashlib.sha256(_canonical_json(item).encode("utf-8")).hexdigest()
        for item in kept_media
    )
    duplicates_observed = len(hashes) - len(set(hashes))
    return output_messages, kept_media, {
        "status": "no_safe_opportunity",
        "reason": "provider_asset_handle_required" if duplicates_observed else "no_exact_duplicate_asset",
        "duplicate_media_observed": duplicates_observed,
        "duplicate_media_removed": 0,
        "physical_bytes_removed": 0,
        "physical_input_tokens_removed": 0,
        "overhead_ms": (time.perf_counter() - started) * 1000.0,
    }


def deduplicate_embedding_inputs(inputs: str | Sequence[str]) -> tuple[list[str], list[int], dict[str, Any]]:
    values = [inputs] if isinstance(inputs, str) else [str(value) for value in inputs]
    unique: list[str] = []
    indexes: dict[str, int] = {}
    expansion: list[int] = []
    removed_tokens = 0
    for value in values:
        digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
        if digest not in indexes:
            indexes[digest] = len(unique)
            unique.append(value)
        else:
            removed_tokens += estimated_tokens(value)
        expansion.append(indexes[digest])
    return (
        unique,
        expansion,
        {
            "status": "applied" if len(unique) != len(values) else "no_safe_opportunity",
            "duplicate_items_removed": len(values) - len(unique),
            "physical_input_tokens_removed": removed_tokens,
        },
    )


def restore_embedding_order(unique_vectors: Sequence[Any], expansion: Sequence[int]) -> list[Any]:
    return [unique_vectors[index] for index in expansion]


@dataclass(frozen=True, slots=True)
class PairedMeasurement:
    direct_cost_usd: float
    byte_cost_usd: float
    direct_ttft_ms: float
    byte_ttft_ms: float
    direct_latency_ms: float
    byte_latency_ms: float
    direct_quality_passed: bool
    byte_quality_passed: bool
    endpoint_identity_match: bool = True
    usage_trusted: bool = True
    eligible: bool = True
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


def percentile(values: Sequence[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    position = max(0.0, min(1.0, quantile)) * (len(ordered) - 1)
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    weight = position - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def _weighted_cost_reduction(samples: Sequence[PairedMeasurement]) -> float:
    direct = sum(max(0.0, sample.direct_cost_usd) for sample in samples)
    byte = sum(max(0.0, sample.byte_cost_usd) for sample in samples)
    return ((direct - byte) / direct) * 100.0 if direct > 0 else 0.0


def _bootstrap_statistics(samples: Sequence[PairedMeasurement], rounds: int = 2000) -> tuple[float, float, float, float]:
    seed = int(hashlib.sha256(_canonical_json([asdict(sample) for sample in samples]).encode("utf-8")).hexdigest()[:16], 16)
    rng = random.Random(seed)
    cost: list[float] = []
    ttft: list[float] = []
    p50: list[float] = []
    p95: list[float] = []
    count = len(samples)
    for _ in range(rounds):
        draw = [samples[rng.randrange(count)] for _index in range(count)]
        cost.append(_weighted_cost_reduction(draw))
        ttft.append(
            statistics.median(sample.byte_ttft_ms for sample in draw)
            - statistics.median(sample.direct_ttft_ms for sample in draw)
        )
        byte_latencies = [sample.byte_latency_ms for sample in draw]
        direct_latencies = [sample.direct_latency_ms for sample in draw]
        p50.append(percentile(byte_latencies, 0.50) - percentile(direct_latencies, 0.50))
        p95.append(percentile(byte_latencies, 0.95) - percentile(direct_latencies, 0.95))
    return percentile(cost, 0.05), percentile(ttft, 0.95), percentile(p50, 0.95), percentile(p95, 0.95)


@dataclass(frozen=True, slots=True)
class GateEvaluation:
    passed: bool
    sample_count: int
    eligible_count: int
    cost_reduction_pct: float
    cost_reduction_lcb_pct: float
    ttft_delta_ucb_ms: float
    p50_delta_ucb_ms: float
    p95_delta_ucb_ms: float
    direct_pass_byte_fail_count: int
    reason: str


def evaluate_gate_window(
    samples: Sequence[PairedMeasurement],
    *,
    now: datetime | None = None,
    required_cost_reduction_pct: float = 0.0,
    include_ineligible: bool = False,
) -> GateEvaluation:
    current = now or datetime.now(UTC)
    cutoff = current - timedelta(days=GATE_WINDOW_DAYS)
    eligible = [
        sample
        for sample in samples
        if (include_ineligible or sample.eligible)
        and (
            sample.created_at
            if sample.created_at.tzinfo is not None
            else sample.created_at.replace(tzinfo=UTC)
        )
        >= cutoff
    ][-MAX_GATE_SAMPLES:]
    regressions = sum(1 for sample in eligible if sample.direct_quality_passed and not sample.byte_quality_passed)
    identity_failures = sum(1 for sample in eligible if not sample.endpoint_identity_match)
    usage_failures = sum(1 for sample in eligible if not sample.usage_trusted)
    if len(eligible) < MIN_GATE_SAMPLES:
        return GateEvaluation(False, len(samples), len(eligible), _weighted_cost_reduction(eligible), 0.0, 0.0, 0.0, 0.0, regressions, "insufficient_samples")
    if identity_failures:
        return GateEvaluation(False, len(samples), len(eligible), _weighted_cost_reduction(eligible), 0.0, 0.0, 0.0, 0.0, regressions, "endpoint_identity_violation")
    if usage_failures:
        return GateEvaluation(False, len(samples), len(eligible), _weighted_cost_reduction(eligible), 0.0, 0.0, 0.0, 0.0, regressions, "accounting_inconsistency")
    cost_lcb, ttft_ucb, p50_ucb, p95_ucb = _bootstrap_statistics(eligible)
    reduction = _weighted_cost_reduction(eligible)
    reason = "passed"
    if regressions:
        reason = "quality_regression"
    elif cost_lcb <= required_cost_reduction_pct:
        reason = "cost_reduction_below_slo"
    elif max(ttft_ucb, p50_ucb, p95_ucb) > 0:
        reason = "latency_regression"
    return GateEvaluation(
        passed=reason == "passed",
        sample_count=len(samples),
        eligible_count=len(eligible),
        cost_reduction_pct=reduction,
        cost_reduction_lcb_pct=cost_lcb,
        ttft_delta_ucb_ms=ttft_ucb,
        p50_delta_ucb_ms=p50_ucb,
        p95_delta_ucb_ms=p95_ucb,
        direct_pass_byte_fail_count=regressions,
        reason=reason,
    )


def evaluate_portfolio_window(
    samples: Sequence[PairedMeasurement],
    *,
    now: datetime | None = None,
) -> GateEvaluation:
    """Evaluate the product SLO over every request, including measured no-op traffic."""
    return evaluate_gate_window(
        samples,
        now=now,
        required_cost_reduction_pct=REQUIRED_COST_REDUCTION_PCT,
        include_ineligible=True,
    )


def next_activation_state(current_state: str, consecutive_passing_windows: int, evaluation: GateEvaluation) -> tuple[str, int]:
    if not evaluation.passed:
        return ("demoted" if current_state == "active" else "observing", 0)
    next_windows = consecutive_passing_windows + 1
    return ("active" if next_windows >= REQUIRED_PASSING_WINDOWS else "observing", next_windows)


def _normalize_answer(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _fenced_code(value: Any) -> str:
    text = str(value or "")
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return max(blocks, key=len).strip() if blocks else text.strip()


def _json_schema_valid(value: Any, schema: dict[str, Any]) -> bool:
    from byte_verifier.jsonschema import is_valid

    return is_valid(value, schema)


def _canonical_tool_trace(value: Any) -> list[dict[str, Any]]:
    source = value if isinstance(value, list) else []
    trace: list[dict[str, Any]] = []
    for item in source:
        if not isinstance(item, dict):
            continue
        function = item.get("function") if isinstance(item.get("function"), dict) else item
        arguments: Any = function.get("arguments") if isinstance(function, dict) else None
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = arguments.strip()
        trace.append(
            {
                "name": str((function or {}).get("name") or item.get("name") or ""),
                "arguments": arguments if arguments is not None else {},
                "result": item.get("result") if "result" in item else item.get("output"),
                "error": item.get("error"),
            }
        )
    return trace


def _word_error_rate(reference: str, hypothesis: str) -> float:
    expected = reference.lower().split()
    actual = hypothesis.lower().split()
    if not expected:
        return 0.0 if not actual else 1.0
    previous = list(range(len(actual) + 1))
    for index, word in enumerate(expected, start=1):
        current = [index]
        for other_index, other in enumerate(actual, start=1):
            current.append(min(current[-1] + 1, previous[other_index] + 1, previous[other_index - 1] + (word != other)))
        previous = current
    return previous[-1] / len(expected)


def validate_task_output(
    validator: str,
    direct_output: Any,
    byte_output: Any,
    *,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    context = context or {}
    passed = False
    details: dict[str, Any] = {}
    if validator in {"exact_response", "provider_output"}:
        passed = _canonical_json(direct_output) == _canonical_json(byte_output)
    elif validator == "python_compile":
        try:
            compile(_fenced_code(byte_output), "<byte-output>", "exec")
            passed = True
        except SyntaxError as exc:
            details["error"] = str(exc)
    elif validator == "unified_diff":
        text = str(byte_output or "")
        passed = bool(re.search(r"(?m)^--- .+\n\+\+\+ .+\n@@", text))
    elif validator == "json_schema":
        try:
            raw_json = _fenced_code(byte_output) if isinstance(byte_output, str) else byte_output
            parsed = json.loads(raw_json) if isinstance(raw_json, str) else raw_json
            passed = _json_schema_valid(parsed, context.get("schema") or {})
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            details["error"] = str(exc)
    elif validator == "numeric":
        expected = context.get("expected")
        tolerance = float(context.get("tolerance") or 1e-9)
        numbers = re.findall(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", str(byte_output))
        passed = bool(numbers) and expected is not None and math.isclose(float(numbers[-1]), float(expected), rel_tol=tolerance, abs_tol=tolerance)
    elif validator == "rag_citations":
        allowed = {str(value) for value in context.get("allowed_citations") or []}
        found = set(re.findall(r"\[([^\]]+)\]", str(byte_output)))
        passed = bool(found) and found.issubset(allowed)
        details.update({"found": sorted(found), "allowed": sorted(allowed)})
    elif validator in {"tool_trace", "tool_names_arguments_results"}:
        expected = context.get("direct_tool_trace", direct_output)
        expected_trace = _canonical_tool_trace(expected)
        byte_trace = _canonical_tool_trace(byte_output)
        passed = _canonical_json(expected_trace) == _canonical_json(byte_trace)
        details.update({"direct_trace": expected_trace, "byte_trace": byte_trace})
    elif validator == "tool_turn_pairing":
        turns = byte_output if isinstance(byte_output, list) else []
        calls = {str(call.get("id")) for turn in turns if isinstance(turn, dict) for call in (turn.get("tool_calls") or []) if isinstance(call, dict) and call.get("id")}
        results = {str(turn.get("tool_call_id")) for turn in turns if isinstance(turn, dict) and turn.get("role") == "tool" and turn.get("tool_call_id")}
        passed = calls == results
        details.update({"calls": sorted(calls), "results": sorted(results)})
    elif validator == "embeddings":
        passed = _canonical_json(direct_output) == _canonical_json(byte_output)
    elif validator == "audio_wer":
        direct_wer = _word_error_rate(str(context.get("reference") or direct_output), str(direct_output))
        byte_wer = _word_error_rate(str(context.get("reference") or direct_output), str(byte_output))
        passed = byte_wer <= direct_wer
        details.update({"direct_wer": direct_wer, "byte_wer": byte_wer})
    elif validator in {"image_answer", "video_answer", "blinded_byte_judge"}:
        direct_score = context.get("direct_score")
        byte_score = context.get("byte_score")
        passed = direct_score is not None and byte_score is not None and float(byte_score) >= float(direct_score)
        details.update({"direct_score": direct_score, "byte_score": byte_score, "blinded": True})
    else:
        passed = _normalize_answer(str(direct_output)) == _normalize_answer(str(byte_output))
    return {"validator": validator, "passed": bool(passed), "details": details}
