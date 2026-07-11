from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from .context_state_graph import (
    optimize_context_state_graph,
    optimize_exact_block_anchors,
)
from .exact_optimization import (
    MethodEffect,
    compact_agent_loop_duplicates,
    compact_exact_duplicates,
    deduplicate_exact_media,
    deduplicate_exact_tools,
    provider_prefix_hint,
)


@dataclass(slots=True)
class _CodecResults:
    components: dict[str, Any]
    graph: dict[str, Any]
    anchors: dict[str, Any]
    recall: dict[str, Any]
    tools: dict[str, Any]
    media: dict[str, Any]


def automatic_policy_flags(
    active_methods: dict[str, tuple[int, str, float]],
) -> dict[str, Any]:
    exact_reuse = "byte_exact_reuse" in active_methods
    coalescing = "byte_request_coalescing" in active_methods
    prefix_cache = bool(
        {"byte_provider_prefix_cache", "byte_coding_context_graph"}
        & active_methods.keys()
    )
    return {
        "automatic_policy": True,
        "cache_mode": "exact",
        "exact_reuse": exact_reuse,
        "prefix_cache": prefix_cache,
        "provider_cache_signals": prefix_cache,
        "request_coalescing": coalescing,
        "streaming_coalescing": coalescing,
    }


def _apply_state_codecs(payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    messages, graph = optimize_context_state_graph(payload["messages"])
    payload["messages"] = messages
    if graph.get("status") == "applied":
        anchors = {
            "status": "no_safe_opportunity",
            "reason": "higher_yield_state_delta_selected",
            "anchored_blocks": 0,
            "verified_reconstructions": 0,
            "physical_input_tokens_removed": 0,
            "overhead_ms": 0.0,
        }
    else:
        messages, anchors = optimize_exact_block_anchors(payload["messages"])
        payload["messages"] = messages
    messages, recall = compact_agent_loop_duplicates(payload["messages"])
    payload["messages"] = messages
    return graph, anchors, recall


def _apply_payload_codecs(payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    tools, tool_metrics = deduplicate_exact_tools(payload.get("tools"))
    if tools is not None:
        payload["tools"] = tools
    messages, media_items, media_metrics = deduplicate_exact_media(
        payload["messages"], payload.get("byte_vision_images")
    )
    payload["messages"] = messages
    if payload.get("byte_vision_images") is not None:
        payload["byte_vision_images"] = media_items
    return tool_metrics, media_metrics


def _component_applied(metrics: Any) -> bool:
    if not isinstance(metrics, dict):
        return False
    if metrics.get("status") == "applied":
        return True
    return any(
        isinstance(value, dict) and value.get("status") == "applied"
        for value in metrics.values()
    )


def _run_codecs(
    payload: dict[str, Any], provider_capabilities: dict[str, Any]
) -> _CodecResults:
    graph, anchors, recall = _apply_state_codecs(payload)
    tools, media = _apply_payload_codecs(payload)
    cache = provider_prefix_hint(
        payload,
        cache_control=str(provider_capabilities["prompt_cache_control"]),
    )
    return _CodecResults(
        components={
            "context_state_graph": graph,
            "exact_block_anchors": anchors,
            "exact_tool_recall": recall,
            "exact_payload_dedup": {"tools": tools, "media": media},
            "cache_geometry": cache,
        },
        graph=graph,
        anchors=anchors,
        recall=recall,
        tools=tools,
        media=media,
    )


def apply_coding_context_policy(
    payload: dict[str, Any],
    effect: MethodEffect,
    provider_capabilities: dict[str, Any],
) -> bool:
    started = time.perf_counter()
    results = _run_codecs(payload, provider_capabilities)
    applied_components = [
        name
        for name, metrics in results.components.items()
        if _component_applied(metrics)
    ]
    effect.applied = bool(applied_components)
    effect.reason = (
        "coding_context_graph_applied"
        if effect.applied
        else "no_verified_state_transition"
    )
    effect.measurement_basis = "paired_measured" if effect.applied else "none"
    effect.physical_input_tokens_removed = sum(
        int(metrics.get("physical_input_tokens_removed") or 0)
        for metrics in (
            results.graph,
            results.anchors,
            results.recall,
            results.tools,
            results.media,
        )
    )
    effect.overhead_ms = (time.perf_counter() - started) * 1000.0
    effect.telemetry = {
        "component_effects": results.components,
        "applied_components": applied_components,
        "composition_gated": True,
        "state_nodes": int(results.graph.get("state_nodes") or 0),
        "delta_nodes": int(results.graph.get("delta_nodes") or 0),
        "anchored_blocks": int(results.anchors.get("anchored_blocks") or 0),
        "checkpoint_nodes": int(results.graph.get("checkpoint_nodes") or 0),
        "prefix_stable": bool(results.graph.get("prefix_stable", True)),
        "verified_reconstructions": int(
            results.graph.get("verified_reconstructions") or 0
        )
        + int(results.anchors.get("verified_reconstructions") or 0),
    }
    return effect.applied


def _apply_legacy_compaction(
    payload: dict[str, Any], effect: MethodEffect, *, use_tools: bool
) -> bool:
    compacted, metrics = (
        compact_agent_loop_duplicates(payload["messages"])
        if use_tools
        else compact_exact_duplicates(payload["messages"])
    )
    effect.applied = metrics["status"] == "applied"
    effect.reason = (
        "exact_duplicates_compacted"
        if effect.applied
        else "no_exact_duplicate_content"
    )
    if effect.applied:
        payload["messages"] = compacted
        effect.measurement_basis = "paired_measured"
        effect.physical_input_tokens_removed = int(
            metrics["physical_input_tokens_removed"]
        )
    effect.overhead_ms = float(metrics["overhead_ms"])
    effect.telemetry = metrics
    return effect.applied


def _apply_legacy_dedup(payload: dict[str, Any], effect: MethodEffect) -> bool:
    tools, tool_metrics = deduplicate_exact_tools(payload.get("tools"))
    if tools is not None:
        payload["tools"] = tools
    messages, media_items, media_metrics = deduplicate_exact_media(
        payload["messages"], payload.get("byte_vision_images")
    )
    payload["messages"] = messages
    if payload.get("byte_vision_images") is not None:
        payload["byte_vision_images"] = media_items
    effect.applied = any(
        metrics["status"] == "applied"
        for metrics in (tool_metrics, media_metrics)
    )
    effect.reason = (
        "exact_duplicate_payload_removed"
        if effect.applied
        else "no_exact_duplicate_payload"
    )
    if effect.applied:
        effect.measurement_basis = "paired_measured"
        effect.physical_input_tokens_removed = int(
            tool_metrics["physical_input_tokens_removed"]
        )
    effect.overhead_ms = float(tool_metrics["overhead_ms"]) + float(
        media_metrics["overhead_ms"]
    )
    effect.telemetry = {"tools": tool_metrics, "media": media_metrics}
    return effect.applied


def _apply_legacy_prefix(
    payload: dict[str, Any], effect: MethodEffect, *, cache_control: str
) -> None:
    metrics = provider_prefix_hint(payload, cache_control=cache_control)
    effect.applied = metrics["status"] == "applied"
    effect.reason = (
        "provider_prefix_hint_applied"
        if effect.applied
        else str(metrics.get("reason") or "no_cacheable_prefix")
    )
    effect.measurement_basis = "provider_reported" if effect.applied else "none"
    effect.overhead_ms = float(metrics["overhead_ms"])
    effect.telemetry = metrics


def apply_payload_methods(
    payload: dict[str, Any],
    effects: dict[str, MethodEffect],
    request: Any,
    provider_capabilities: dict[str, Any],
) -> None:
    transformed = False
    coding = effects["byte_coding_context_graph"]
    if coding.eligible:
        transformed = apply_coding_context_policy(
            payload, coding, provider_capabilities
        )

    compaction = (
        effects["byte_agent_loop_recall"]
        if request.tools
        else effects["byte_reversible_compaction"]
    )
    if compaction.eligible and not transformed:
        transformed = _apply_legacy_compaction(
            payload, compaction, use_tools=bool(request.tools)
        )
    elif compaction.eligible:
        compaction.reason = "covered_by_coding_context_graph"

    dedup = effects["byte_exact_payload_dedup"]
    if dedup.eligible and not transformed:
        transformed = _apply_legacy_dedup(payload, dedup)
    elif dedup.eligible:
        dedup.reason = "mutually_exclusive_method_applied"

    prefix = effects["byte_provider_prefix_cache"]
    if prefix.eligible and not transformed:
        _apply_legacy_prefix(
            payload,
            prefix,
            cache_control=str(provider_capabilities["prompt_cache_control"]),
        )
    elif prefix.eligible:
        prefix.reason = "mutually_exclusive_method_applied"
