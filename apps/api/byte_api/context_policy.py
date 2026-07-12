from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from .context_state_graph import (
    optimize_context_state_graph,
    optimize_exact_block_anchors,
)
from .exact_optimization import (
    MethodActivation,
    MethodEffect,
    compact_agent_loop_duplicates,
    deduplicate_exact_media,
    provider_prefix_hint,
)
from .tool_graph import apply_tool_graph
from .verbatim_rail import apply_verbatim_rail


@dataclass(slots=True)
class _CodecResults:
    components: dict[str, Any]
    graph: dict[str, Any]
    anchors: dict[str, Any]
    recall: dict[str, Any]
    tools: dict[str, Any]
    media: dict[str, Any]


def automatic_policy_flags(
    active_methods: dict[str, MethodActivation],
) -> dict[str, Any]:
    exact_work = "byte_exact_work" in active_methods
    prefix_cache = "byte_cache_lattice" in active_methods
    return {
        "automatic_policy": True,
        "cache_mode": "exact",
        "exact_reuse": exact_work,
        "prefix_cache": prefix_cache,
        "provider_cache_signals": prefix_cache,
        "request_coalescing": exact_work,
        "streaming_coalescing": exact_work,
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
    _ = provider_capabilities
    graph, anchors, recall = _apply_state_codecs(payload)
    tools = {
        "status": "no_safe_opportunity",
        "reason": "owned_by_byte_tool_graph",
        "physical_input_tokens_removed": 0,
    }
    media = {
        "status": "no_safe_opportunity",
        "reason": "owned_by_byte_asset_ledger",
        "physical_input_tokens_removed": 0,
    }
    return _CodecResults(
        components={
            "context_state_graph": graph,
            "exact_block_anchors": anchors,
            "exact_tool_recall": recall,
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
    effect.measurement_basis = "paired_certified" if effect.applied else "none"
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


def _apply_cache_lattice(
    payload: dict[str, Any], effect: MethodEffect, *, cache_control: str
) -> None:
    metrics = provider_prefix_hint(payload, cache_control=cache_control)
    effect.applied = metrics["status"] == "applied"
    effect.reason = (
        "provider_prefix_hint_applied"
        if effect.applied
        else str(metrics.get("reason") or "no_cacheable_prefix")
    )
    effect.measurement_basis = "provider_usage_delta" if effect.applied else "none"
    effect.overhead_ms = float(metrics["overhead_ms"])
    effect.telemetry = metrics


def apply_payload_methods(
    payload: dict[str, Any],
    effects: dict[str, MethodEffect],
    request: Any,
    provider_capabilities: dict[str, Any],
) -> list[dict[str, Any]]:
    proofs: list[dict[str, Any]] = []
    claimed_regions: set[str] = set()

    assets = effects["byte_asset_ledger"]
    if assets.eligible:
        messages, media_items, metrics = deduplicate_exact_media(
            payload["messages"], payload.get("byte_vision_images")
        )
        payload["messages"] = messages
        if payload.get("byte_vision_images") is not None:
            payload["byte_vision_images"] = media_items
        assets.applied = metrics["status"] == "applied"
        assets.reason = (
            "exact_asset_deduplication"
            if assets.applied
            else str(metrics.get("reason") or "no_exact_duplicate_asset")
        )
        assets.measurement_basis = "none"
        assets.overhead_ms = float(metrics.get("overhead_ms") or 0.0)
        assets.telemetry = metrics
        if assets.applied:
            claimed_regions.add("media")
            proofs.append({"method_id": assets.method_id, "region": "media", **metrics})

    causal = effects["byte_causal_context"]
    if causal.eligible and apply_coding_context_policy(
        payload, causal, provider_capabilities
    ):
        claimed_regions.update({"messages", "rag_context", "tool_results"})
        proofs.append(
            {
                "method_id": causal.method_id,
                "region": "messages",
                "verified_reconstructions": int(
                    causal.telemetry.get("verified_reconstructions") or 0
                ),
            }
        )

    tool_graph = effects["byte_tool_graph"]
    tool_capabilities = {
        **provider_capabilities,
        "schema_ref_support": bool(tool_graph.certification_id)
        or tool_graph.activation_state == "candidate",
    }
    if tool_graph.eligible and apply_tool_graph(
        payload,
        tool_graph,
        api_surface=str(payload.get("native_api_surface") or "chat"),
        capabilities=tool_capabilities,
    ):
        claimed_regions.add("tools")
        proofs.append(
            {
                "method_id": tool_graph.method_id,
                "region": "tools",
                "direct_schema_digest": tool_graph.telemetry.get(
                    "direct_schema_digest"
                ),
            }
        )

    cache_lattice = effects["byte_cache_lattice"]
    if cache_lattice.eligible:
        _apply_cache_lattice(
            payload,
            cache_lattice,
            cache_control=str(provider_capabilities["prompt_cache_control"]),
        )
        if cache_lattice.applied:
            claimed_regions.add("cache_metadata")
            proofs.append(
                {
                    "method_id": cache_lattice.method_id,
                    "region": "cache_metadata",
                    "content_unchanged": True,
                }
            )

    rail = effects["byte_verbatim_rail"]
    rail_regions = {"messages", "media"}
    if rail.eligible and not bool(provider_capabilities.get("vision")):
        rail.reason = "vision_capability_required"
    elif rail.eligible and claimed_regions & rail_regions:
        rail.reason = "transform_region_conflict"
        rail.telemetry = {
            "conflicting_regions": sorted(claimed_regions & rail_regions)
        }
    elif rail.eligible:
        messages, metrics = apply_verbatim_rail(payload["messages"])
        rail.applied = metrics.get("status") == "applied"
        rail.reason = (
            "verbatim_rail_applied"
            if rail.applied
            else str(metrics.get("reason") or "no_certified_low_risk_bulk_region")
        )
        rail.measurement_basis = "paired_certified" if rail.applied else "none"
        rail.physical_input_tokens_removed = max(
            0, int(metrics.get("diagnostic_text_bytes_removed") or 0) // 4
        )
        rail.overhead_ms = float(metrics.get("overhead_ms") or 0.0)
        rail.telemetry = metrics
        if rail.applied:
            payload["messages"] = messages
            claimed_regions.update(rail_regions)
            proofs.extend(
                [
                    {
                        "method_id": rail.method_id,
                        "region": "messages",
                        "source_sha256": metrics.get("source_sha256"),
                    },
                    {
                        "method_id": rail.method_id,
                        "region": "media",
                        "dense_pages": metrics.get("dense_pages"),
                    },
                ]
            )

    return proofs
