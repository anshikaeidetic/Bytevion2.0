from __future__ import annotations

from collections.abc import Callable
from typing import Any

NumberSelector = Callable[[Any], int | float]


def _zero(_row: Any) -> int:
    return 0


def _zero_float(_row: Any) -> float:
    return 0.0


def _selector(selector: NumberSelector | None, default: NumberSelector) -> NumberSelector:
    if selector is None:
        return default
    return selector


def _as_float(value: int | float | None) -> float:
    if value is None:
        return 0.0
    return float(value)


def _as_int(value: int | float | None) -> int:
    if value is None:
        return 0
    return int(value)


def _sum_float(rows: list[Any], selector: NumberSelector) -> float:
    return round(sum(_as_float(selector(row)) for row in rows), 8)


def _sum_positive_int(rows: list[Any], selector: NumberSelector) -> int:
    return sum(max(0, _as_int(selector(row))) for row in rows)


def measured_impact(
    rows: list[Any],
    predicate: Callable[[Any], bool],
    *,
    cost_selector: NumberSelector | None = None,
    routing_savings_selector: NumberSelector | None = None,
    compression_savings_selector: NumberSelector | None = None,
    cache_savings_selector: NumberSelector | None = None,
    latency_selector: NumberSelector | None = None,
    tokens_selector: NumberSelector | None = None,
    cached_selector: NumberSelector | None = None,
    fallback_selector: NumberSelector | None = None,
    exact_selector: NumberSelector | None = None,
    semantic_selector: NumberSelector | None = None,
    dictionary_selector: NumberSelector | None = None,
    step_selector: NumberSelector | None = None,
    schema_selector: NumberSelector | None = None,
    chunks_scanned_selector: NumberSelector | None = None,
    chunks_selected_selector: NumberSelector | None = None,
    manifest_selector: NumberSelector | None = None,
) -> dict[str, Any]:
    matches = [row for row in rows if predicate(row)]
    cost_selector = _selector(cost_selector, _zero_float)
    routing_savings_selector = _selector(routing_savings_selector, _zero_float)
    compression_savings_selector = _selector(compression_savings_selector, _zero_float)
    cache_savings_selector = _selector(cache_savings_selector, _zero_float)
    latency_selector = _selector(latency_selector, _zero)
    tokens_selector = _selector(tokens_selector, _zero)
    cached_selector = _selector(cached_selector, _zero)
    fallback_selector = _selector(fallback_selector, _zero)
    exact_selector = _selector(exact_selector, _zero)
    semantic_selector = _selector(semantic_selector, _zero)
    dictionary_selector = _selector(dictionary_selector, _zero)
    step_selector = _selector(step_selector, _zero)
    schema_selector = _selector(schema_selector, _zero)
    chunks_scanned_selector = _selector(chunks_scanned_selector, _zero)
    chunks_selected_selector = _selector(chunks_selected_selector, _zero)
    manifest_selector = _selector(manifest_selector, _zero)
    return {
        "requests": len(matches),
        "cost_saved_usd": _sum_float(matches, cost_selector),
        "routing_savings_usd": _sum_float(matches, routing_savings_selector),
        "compression_savings_usd": _sum_float(matches, compression_savings_selector),
        "cache_savings_usd": _sum_float(matches, cache_savings_selector),
        "latency_saved_ms": _sum_positive_int(matches, latency_selector),
        "tokens_saved": _sum_positive_int(matches, tokens_selector),
        "cached_input_tokens": _sum_positive_int(matches, cached_selector),
        "fallback_attempts": _sum_positive_int(matches, fallback_selector),
        "exact_hit_tokens": _sum_positive_int(matches, exact_selector),
        "semantic_hit_tokens": _sum_positive_int(matches, semantic_selector),
        "dictionary_tokens_saved": _sum_positive_int(matches, dictionary_selector),
        "step_tokens_saved": _sum_positive_int(matches, step_selector),
        "schema_tokens_avoided": _sum_positive_int(matches, schema_selector),
        "deep_context_chunks_scanned": _sum_positive_int(matches, chunks_scanned_selector),
        "deep_context_chunks_selected": _sum_positive_int(matches, chunks_selected_selector),
        "deep_context_manifest_tokens": _sum_positive_int(matches, manifest_selector),
    }


def build_layer_groups(cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    card_by_key = {card["key"]: card for card in cards}
    groups = [
        ("build_now", "Build Now", ["verified_reuse", "context_distill", "rag_budget_controller", "tool_contract_gate", "output_bound", "repair_not_retry", "savings_ledger"]),
        ("runtime_core", "Runtime Core", ["provider_payload_compiler", "session_memory", "verifier_receipts_v2", "tool_result_cache", "output_contract_compiler"]),
        ("operations", "Operations", ["gateway_slo_scheduler", "streaming_coalescing", "batch_offline", "runtime_evidence"]),
        ("calibrate", "Calibrate", ["adaptive_calibration", "capability_route_planner", "reasoning_budget_gate", "claim_level_cascade", "prediction_prepared_tokens"]),
        ("media_optimizations", "Media Optimization", ["voice_silence_gate", "video_transcript_router", "media_cache", "av_provider_arbitrage"]),
    ]
    return [
        {"key": key, "title": title, "layers": [card_by_key[layer_key] for layer_key in layer_keys if layer_key in card_by_key]}
        for key, title, layer_keys in groups
    ]


def optimization_setup_fields() -> dict[str, list[str]]:
    return {
        "routing": ["api_key", "gateway_mode", "provider_base_url"],
        "provider_fallback": ["api_key", "provider_base_url", "model_ref", "adapter_profile", "fallback_alias"],
        "managed_sandbox": ["sandbox_url"],
    }


def optimization_activation_conditions() -> dict[str, str]:
    return {
        "verified_reuse": "Skips the provider only for verified exact or safe semantic cache hits.",
        "context_distill": "Requires long separable context; Byte Local Splitter and prompt-module compaction must preserve constraints.",
        "rag_budget_controller": "Requires retrieval chunks or workspace context; Byte uses one-pass evidence budgeting before generation.",
        "tool_contract_gate": "Requires more than six tools and automatic tool choice.",
        "output_bound": "Counts token savings only when max output was actually shaped downward.",
        "repair_not_retry": "Runs only for one deterministic repair opportunity before output is committed.",
        "savings_ledger": "Runs on every Byte runtime request.",
        "gateway_slo_scheduler": "Runs on provider-bound requests and coalesces duplicate non-streaming work.",
        "batch_offline": "Requires submitting a queued batch job.",
        "runtime_evidence": "Requires provider usage or Byte runtime telemetry.",
        "provider_payload_compiler": "Runs before provider calls and records minimal payload deltas.",
        "session_memory": "Requires stable repeated user, session, or workspace facts.",
        "verifier_receipts_v2": "Runs after generation and before reuse promotion.",
        "streaming_coalescing": "Requires matching streaming requests in flight.",
        "tool_result_cache": "Requires deterministic non-sensitive tool results.",
        "adaptive_calibration": "Learns only from measured outcomes and disables regressions.",
        "capability_route_planner": "Observes model capability and routes only when allowed.",
        "output_contract_compiler": "Compiles concise contracts while preserving full artifacts.",
        "reasoning_budget_gate": "Uses Byte Step Policy and Direct-vs-Byte evidence before tightening reasoning budgets.",
        "claim_level_cascade": "Needs multiple enabled priced aliases, claim-level proof, and accuracy-aware fallback.",
        "prediction_prepared_tokens": "Counts savings only if the provider reports accepted prediction tokens; Byte can still prepare code deltas.",
        "voice_silence_gate": "Requires audio uploads with the media pipeline enabled.",
        "video_transcript_router": "Requires video uploads with transcript-answerable questions and the media pipeline enabled.",
        "media_cache": "Requires audio or video uploads with the media pipeline enabled.",
        "av_provider_arbitrage": "Requires audio or video uploads, multiple provider connections, and the AV pipeline enabled.",
    }
