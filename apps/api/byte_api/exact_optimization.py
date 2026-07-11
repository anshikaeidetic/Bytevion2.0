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

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from .models import ByteOptimizationGateCell

METHOD_VERSION = "1"
MIN_GATE_SAMPLES = 30
MAX_GATE_SAMPLES = 100
GATE_WINDOW_DAYS = 30
REQUIRED_PASSING_WINDOWS = 2
REQUIRED_COST_REDUCTION_PCT = 25.0

MeasurementBasis = Literal["provider_reported", "cache_skipped", "paired_measured", "none"]


@dataclass(frozen=True, slots=True)
class ExactProofLane:
    lane: Literal["direct", "byte"]
    forced_method_ids: tuple[str, ...] = ()
    gate_cell_ids: tuple[tuple[str, int], ...] = ()
    harness: str = ""

    def gates(self) -> dict[str, int]:
        return dict(self.gate_cell_ids)


_PROOF_LANE: ContextVar[ExactProofLane | None] = ContextVar(
    "byte_exact_proof_lane",
    default=None,
)


@contextmanager
def exact_measurement_scope(
    lane: Literal["direct", "byte"],
    *,
    forced_method_ids: Sequence[str] = (),
    gate_cell_ids: dict[str, int] | None = None,
    harness: str = "",
) -> Iterator[ExactProofLane]:
    """Bind a server-owned direct or Byte proof lane to the current async context."""
    methods = tuple(method_id for method_id in forced_method_ids if method_id in METHOD_REGISTRY)
    proof_lane = ExactProofLane(
        lane=lane,
        forced_method_ids=methods,
        gate_cell_ids=tuple(sorted((method_id, int(gate_id)) for method_id, gate_id in (gate_cell_ids or {}).items() if method_id in methods)),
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
    supported_surfaces: tuple[str, ...]
    required_capabilities: tuple[str, ...]
    safety_invariants: tuple[str, ...]
    telemetry_fields: tuple[str, ...]
    quality_validator: str


METHOD_REGISTRY: dict[str, MethodSpec] = {
    "byte_exact_reuse": MethodSpec(
        method_id="byte_exact_reuse",
        label="Deterministic exact reuse",
        version=METHOD_VERSION,
        supported_surfaces=("chat", "completions", "responses", "messages", "stream"),
        required_capabilities=(),
        safety_invariants=("exact_request_identity", "same_endpoint_identity", "tool_free_response"),
        telemetry_fields=("cache_skipped_input_tokens", "cache_skipped_output_tokens", "lookup_ms"),
        quality_validator="exact_response",
    ),
    "byte_request_coalescing": MethodSpec(
        method_id="byte_request_coalescing",
        label="Duplicate-request coalescing",
        version=METHOD_VERSION,
        supported_surfaces=("chat", "completions", "responses", "messages", "stream"),
        required_capabilities=(),
        safety_invariants=("exact_request_identity", "same_endpoint_identity", "leader_result_passthrough"),
        telemetry_fields=("coalesced_requests", "queue_wait_ms", "cache_skipped_input_tokens"),
        quality_validator="exact_response",
    ),
    "byte_provider_prefix_cache": MethodSpec(
        method_id="byte_provider_prefix_cache",
        label="Provider-prefix caching",
        version=METHOD_VERSION,
        supported_surfaces=("chat", "completions", "responses", "messages", "stream", "batch"),
        required_capabilities=("provider_prefix_cache",),
        safety_invariants=("same_endpoint_identity", "content_unchanged", "generation_parameters_unchanged"),
        telemetry_fields=("provider_cached_input_tokens", "provider_cache_write_tokens", "hint_ms"),
        quality_validator="provider_output",
    ),
    "byte_reversible_compaction": MethodSpec(
        method_id="byte_reversible_compaction",
        label="Reversible context compaction",
        version=METHOD_VERSION,
        supported_surfaces=("chat", "completions", "responses", "messages", "stream", "batch"),
        required_capabilities=(),
        safety_invariants=("same_endpoint_identity", "exact_duplicate_only", "first_value_preserved", "recall_handle_present"),
        telemetry_fields=("physical_input_tokens_removed", "recall_handles", "compaction_ms"),
        quality_validator="task_oracle",
    ),
    "byte_exact_payload_dedup": MethodSpec(
        method_id="byte_exact_payload_dedup",
        label="Exact schema, embedding, and media deduplication",
        version=METHOD_VERSION,
        supported_surfaces=("chat", "responses", "messages", "embeddings", "image", "audio", "video", "batch"),
        required_capabilities=(),
        safety_invariants=("same_endpoint_identity", "byte_exact_duplicate_only", "result_order_restored"),
        telemetry_fields=("duplicate_items_removed", "physical_input_tokens_removed", "dedup_ms"),
        quality_validator="surface_exactness",
    ),
    "byte_agent_loop_recall": MethodSpec(
        method_id="byte_agent_loop_recall",
        label="Deterministic agent-loop recall",
        version=METHOD_VERSION,
        supported_surfaces=("chat", "responses", "messages", "stream"),
        required_capabilities=("tools",),
        safety_invariants=("same_endpoint_identity", "tool_name_exact", "arguments_exact", "result_exact", "tool_pairing_preserved"),
        telemetry_fields=("duplicate_tool_results_suppressed", "recall_handles", "physical_input_tokens_removed"),
        quality_validator="tool_trace",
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
        if capability == "tools" and not bool(getattr(request, "tools", None)):
            return False
    return True


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _normalized_endpoint_url(value: str) -> str:
    parsed = urlsplit(str(value or "").strip())
    path = parsed.path.rstrip("/")
    secret_query_names = {"api_key", "apikey", "key", "token", "access_token", "signature"}
    query = urlencode(
        sorted(
            (
                name,
                f"[secret:{hashlib.sha256(item.encode('utf-8')).hexdigest()}]"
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
    "tools",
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
            "endpoint_url": _normalized_endpoint_url(str(payload.get("endpoint_url") or "")),
            "credential_fingerprint": hashlib.sha256(
                str(payload.get("secret_key") or "").encode("utf-8")
            ).hexdigest(),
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

    @property
    def fingerprint(self) -> str:
        return _sha256(asdict(self))


def classify_workload(request: Any, *, api_surface: str) -> tuple[str, str]:
    if api_surface == "embeddings":
        return "embeddings", "text"
    metadata = getattr(request, "metadata", None) or {}
    messages = getattr(request, "messages", None) or []
    tools = getattr(request, "tools", None) or []
    text_parts: list[str] = []
    modality = "text"
    for message in messages:
        content = getattr(message, "content", None)
        if content is None and isinstance(message, dict):
            content = message.get("content")
        text_parts.append(str(content or ""))
        images = getattr(message, "_byte_images", None) or []
        if images:
            modality = "image"
    if metadata.get("byte_video_frames"):
        modality = "video"
    elif metadata.get("byte_audio") or metadata.get("audio_attachment"):
        modality = "audio"
    text = "\n".join(text_parts).lower()
    if tools:
        return "agent_tools", modality
    if metadata.get("rag_chunks") or re.search(r"\bcitation|sources?|retriev|rag\b", text):
        return "rag", modality
    if getattr(request, "response_format", None):
        return "structured_output", modality
    if re.search(r"\b(diff|patch|compile|tests?|function|class|repository|code)\b", text):
        return "coding", modality
    if re.search(r"\b(calculate|equation|numeric|percentage|sum|average)\b", text):
        return "numeric", modality
    if modality != "text":
        return f"{modality}_understanding", modality
    return "general", modality


def canonical_api_surface(surface: str, *, stream: bool = False) -> str:
    value = str(surface or "").lower()
    if "embedding" in value:
        return "embeddings"
    if "response" in value:
        return "responses"
    if "message" in value:
        return "messages"
    if "batch" in value:
        return "batch"
    if "completion" in value and "chat" not in value and "compatible" not in value:
        return "completions"
    return "chat"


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
    return GateDimensions(
        adapter_profile=str(payload.get("adapter_profile") or ""),
        endpoint_fingerprint=endpoint_capability_fingerprint(payload, capabilities),
        model_alias=model_alias,
        api_surface=api_surface,
        workload_family=workload_family,
        stream_mode="stream" if bool(getattr(request, "stream", False)) else "nonstream",
        tool_mode="tools" if bool(getattr(request, "tools", None)) else "no_tools",
        modality=modality,
        harness=(harness or "unknown")[:80],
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


_GATE_CACHE: dict[tuple[int, str], tuple[float, dict[str, tuple[int, str, float]]]] = {}
_GATE_CACHE_TTL_SECONDS = 30.0


def invalidate_gate_cache(org_id: int | None = None) -> None:
    if org_id is None:
        _GATE_CACHE.clear()
        return
    for key in [key for key in _GATE_CACHE if key[0] == int(org_id)]:
        _GATE_CACHE.pop(key, None)


async def demote_gate_cell(
    session: AsyncSession,
    *,
    org_id: int,
    gate_cell_id: int,
    reason: str,
) -> bool:
    gate = await session.get(ByteOptimizationGateCell, int(gate_cell_id))
    if gate is None or gate.org_id != int(org_id) or gate.activation_state != "active":
        return False
    gate.activation_state = "demoted"
    gate.consecutive_passing_windows = 0
    gate.last_failure_reason = str(reason or "gate_failure")[:240]
    gate.demoted_at = datetime.now(UTC)
    await session.flush()
    invalidate_gate_cache(org_id)
    return True


async def active_methods_for_cell(session: AsyncSession, org_id: int, dimensions: GateDimensions) -> dict[str, tuple[int, str, float]]:
    key = (int(org_id), dimensions.fingerprint)
    cached = _GATE_CACHE.get(key)
    now = time.monotonic()
    if cached is not None and now - cached[0] <= _GATE_CACHE_TTL_SECONDS:
        return dict(cached[1])
    rows = (
        await session.execute(
            select(ByteOptimizationGateCell).where(
                ByteOptimizationGateCell.org_id == int(org_id),
                ByteOptimizationGateCell.cell_fingerprint == dimensions.fingerprint,
                ByteOptimizationGateCell.activation_state == "active",
            )
        )
    ).scalars()
    active = {
        str(row.method_id): (
            int(row.id),
            str(row.activation_state),
            preflight_budget_ms(float(row.observed_direct_p50_ms or 0.0)),
        )
        for row in rows
        if str(row.method_id) in METHOD_REGISTRY
        and str(row.method_version) == METHOD_REGISTRY[str(row.method_id)].version
        and int(row.latest_window_samples or 0) >= MIN_GATE_SAMPLES
        and int(row.eligible_samples or 0) >= MIN_GATE_SAMPLES
        and float(row.observed_direct_p50_ms or 0.0) > 0.0
        and float(row.predicted_overhead_ms or 0.0)
        <= preflight_budget_ms(float(row.observed_direct_p50_ms or 0.0))
    }
    _GATE_CACHE[key] = (now, active)
    return dict(active)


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
    gate_cell_id: int | None = None
    activation_state: str = "observing"
    telemetry: dict[str, Any] = field(default_factory=dict)


def initial_method_effects(active: dict[str, tuple[int, str, float]]) -> dict[str, MethodEffect]:
    effects: dict[str, MethodEffect] = {}
    for method_id in METHOD_REGISTRY:
        gate = active.get(method_id)
        effects[method_id] = MethodEffect(
            method_id=method_id,
            eligible=gate is not None,
            reason="gate_active" if gate else "gate_not_active",
            gate_cell_id=gate[0] if gate else None,
            activation_state=gate[1] if gate else "observing",
        )
    return effects


def _message_dict(message: Any) -> dict[str, Any]:
    if isinstance(message, dict):
        return dict(message)
    if hasattr(message, "model_dump"):
        return message.model_dump(exclude_none=True)
    return {"role": str(getattr(message, "role", "")), "content": getattr(message, "content", "")}


def compact_exact_duplicates(messages: Sequence[Any], *, min_tokens: int = 96) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    started = time.perf_counter()
    seen: dict[tuple[str, str], str] = {}
    compacted: list[dict[str, Any]] = []
    removed = 0
    handles: list[str] = []
    for raw in messages:
        message = _message_dict(raw)
        role = str(message.get("role") or "")
        content = message.get("content")
        if not isinstance(content, str) or estimated_tokens(content) < min_tokens or role not in {"tool", "system", "user"}:
            compacted.append(message)
            continue
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:20]
        key = (role, digest)
        first_handle = seen.get(key)
        if first_handle is None:
            handle = f"byte_recall:{digest}"
            seen[key] = handle
            compacted.append(message)
            continue
        replacement = f"[Byte exact duplicate; recall {first_handle}. The content is byte-identical to its earlier occurrence.]"
        removed += max(0, estimated_tokens(content) - estimated_tokens(replacement))
        handles.append(first_handle)
        compacted.append({**message, "content": replacement})
    return compacted, {
        "status": "applied" if removed else "no_safe_opportunity",
        "physical_input_tokens_removed": removed,
        "recall_handles": sorted(set(handles)),
        "overhead_ms": (time.perf_counter() - started) * 1000.0,
    }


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


def deduplicate_exact_tools(tools: Sequence[dict[str, Any]] | None) -> tuple[list[dict[str, Any]] | None, dict[str, Any]]:
    started = time.perf_counter()
    if not tools:
        return None if tools is None else [], {"status": "no_safe_opportunity", "duplicate_items_removed": 0, "physical_input_tokens_removed": 0, "overhead_ms": 0.0}
    seen: set[str] = set()
    kept: list[dict[str, Any]] = []
    removed_tokens = 0
    for tool in tools:
        encoded = _canonical_json(tool)
        digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        if digest in seen:
            removed_tokens += estimated_tokens(encoded)
            continue
        seen.add(digest)
        kept.append(tool)
    removed = len(tools) - len(kept)
    return kept, {
        "status": "applied" if removed else "no_safe_opportunity",
        "duplicate_items_removed": removed,
        "physical_input_tokens_removed": removed_tokens,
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
    seen: set[str] = set()
    duplicate_parts = 0
    bytes_removed = 0
    output_messages: list[dict[str, Any]] = []
    for raw_message in messages:
        message = dict(raw_message)
        content = message.get("content")
        if not isinstance(content, list):
            output_messages.append(message)
            continue
        kept_parts: list[Any] = []
        for part in content:
            if not isinstance(part, dict) or str(part.get("type") or "") not in _MEDIA_PART_TYPES:
                kept_parts.append(part)
                continue
            encoded = _canonical_json(part)
            digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
            if digest in seen:
                duplicate_parts += 1
                bytes_removed += len(encoded.encode("utf-8"))
                continue
            seen.add(digest)
            kept_parts.append(part)
        message["content"] = kept_parts
        output_messages.append(message)

    kept_media: list[dict[str, Any]] = []
    for item in media_items or []:
        encoded = _canonical_json(item)
        digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        if digest in seen:
            duplicate_parts += 1
            bytes_removed += len(encoded.encode("utf-8"))
            continue
        seen.add(digest)
        kept_media.append(dict(item))
    return output_messages, kept_media, {
        "status": "applied" if duplicate_parts else "no_safe_opportunity",
        "duplicate_media_removed": duplicate_parts,
        "physical_bytes_removed": bytes_removed,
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


def provider_prefix_hint(
    payload: dict[str, Any],
    *,
    cache_control: str = "none",
) -> dict[str, Any]:
    started = time.perf_counter()
    messages = payload.get("messages") if isinstance(payload.get("messages"), list) else []
    stable = messages[:-1] if len(messages) > 1 else messages
    stable_tokens = estimated_tokens(stable)
    control = str(cache_control or "none")
    result = {"status": "no_safe_opportunity", "stable_tokens": stable_tokens, "overhead_ms": 0.0}
    if stable_tokens < 256:
        result["reason"] = "prefix_below_provider_floor"
    elif control == "messages" and any(
        str(message.get("role") or "") == "system" for message in messages
    ):
        payload["prompt_cache_enabled"] = True
        payload["prompt_cache_breakpoints"] = [
            {"segment": "system"},
            {"segment": "tools"},
        ]
        payload["prompt_cache_ttl"] = "5m"
        result["status"] = "applied"
    elif control == "messages" and payload.get("tools"):
        payload["prompt_cache_enabled"] = True
        payload["prompt_cache_breakpoints"] = [{"segment": "tools"}]
        payload["prompt_cache_ttl"] = "5m"
        result["status"] = "applied"
    elif control == "key":
        payload["prompt_cache_key"] = _sha256(stable)[:64]
        result["status"] = "applied"
    else:
        result["reason"] = "provider_cache_control_unavailable"
    result["overhead_ms"] = (time.perf_counter() - started) * 1000.0
    return result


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


def evaluate_gate_window(samples: Sequence[PairedMeasurement], *, now: datetime | None = None) -> GateEvaluation:
    current = now or datetime.now(UTC)
    cutoff = current - timedelta(days=GATE_WINDOW_DAYS)
    eligible = [
        sample
        for sample in samples
        if sample.eligible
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
    elif cost_lcb < REQUIRED_COST_REDUCTION_PCT:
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
