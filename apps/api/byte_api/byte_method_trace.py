from __future__ import annotations

from collections.abc import Mapping
from typing import Any

METHOD_FAMILY_DEFS: tuple[dict[str, Any], ...] = (
    {
        "id": "method:budget_aware_prompt_context_planning",
        "family": "Budget-aware prompt and context planning",
        "attribution_keys": ("compression", "prompt_distill", "typed_context", "session_memory", "payload_compiler", "reasoning_budget", "provider_prefix_cache"),
        "runtime_policy": "Byte prompt planner chooses context, memory, payload, prefix, and reasoning budget before provider calls.",
    },
    {
        "id": "method:adaptive_semantic_cache_admission",
        "family": "Adaptive semantic cache admission",
        "attribution_keys": ("semantic_reuse", "semantic_risk", "cache_hit"),
        "runtime_policy": "Byte admits semantic reuse only with scoped keys, mismatch-risk state, verifier promotion, and freshness blockers.",
    },
    {
        "id": "method:accuracy_preserving_cascades_lookahead_routing",
        "family": "Accuracy-preserving cascades and lookahead routing",
        "attribution_keys": ("route_decision", "capability_route", "quality_fallback"),
        "runtime_policy": "Byte routes only when projected savings, latency, capability, and verifier fallback gates pass.",
    },
    {
        "id": "method:verifier_gated_shortcut_execution",
        "family": "Verifier-gated shortcut execution",
        "attribution_keys": ("verifier_receipt", "verifier_repair", "quality_fallback", "cache_hit"),
        "runtime_policy": "Byte shortcuts are promoted only after receipts or deterministic repair keep quality intact.",
    },
    {
        "id": "method:output_budget_structure_control",
        "family": "Output budget and structure control",
        "attribution_keys": ("output_cap", "output_contract", "early_close"),
        "runtime_policy": "Byte bounds generation through structure contracts, artifact protection, and measured output-token avoidance.",
    },
    {
        "id": "method:provider_cache_prefix_alignment",
        "family": "Provider-cache and prefix alignment",
        "attribution_keys": ("provider_prefix_cache", "provider_prompt_cache"),
        "runtime_policy": "Byte aligns stable request prefixes and records provider/cacheable input-token reuse for hosted APIs.",
    },
    {
        "id": "method:tool_rag_spend_elimination",
        "family": "Tool/RAG spend elimination",
        "attribution_keys": ("rag_budget", "tool_contract", "tool_result_cache"),
        "runtime_policy": "Byte prunes retrieval/tool spend before generation and accounts for no-call decisions explicitly.",
    },
    {
        "id": "method:verified_output_prediction_response_reuse",
        "family": "Verified output prediction and response reuse",
        "attribution_keys": ("cache_hit", "step_reuse", "prediction_reuse", "semantic_reuse"),
        "runtime_policy": "Byte reuses exact, semantic, section, step, and prediction-backed output only when verification gates pass.",
    },
    {
        "id": "method:request_batching_scheduling",
        "family": "Request batching and scheduling",
        "attribution_keys": ("request_coalescing", "batch_scheduling", "slo_scheduling"),
        "runtime_policy": "Byte coalesces duplicate work, records queue impact, and keeps batch traffic on the same signed ledger.",
    },
    {
        "id": "method:verified_draft_salvage",
        "family": "Verified draft salvage",
        "attribution_keys": ("draft_salvage",),
        "runtime_policy": "Byte transmutes near-miss drafts (gray-zone cache, cascade probes, failing answers, speculative futures) into verified answers via bounded verdict+edit calls instead of regenerating.",
    },
)

METHOD_IDS_BY_FAMILY = {str(item["family"]): str(item["id"]) for item in METHOD_FAMILY_DEFS}
METHODS_BY_ATTRIBUTION: dict[str, list[dict[str, str]]] = {}
for _item in METHOD_FAMILY_DEFS:
    for _key in _item["attribution_keys"]:
        METHODS_BY_ATTRIBUTION.setdefault(str(_key), []).append({"id": str(_item["id"]), "family": str(_item["family"])})


def byte_method_catalog() -> list[dict[str, Any]]:
    return [
        {
            "id": item["id"],
            "title": item["family"],
            "family": item["family"],
            "runtime_policy": item["runtime_policy"],
            "attribution_keys": list(item["attribution_keys"]),
        }
        for item in METHOD_FAMILY_DEFS
    ]


def byte_method_summary() -> dict[str, Any]:
    catalog = byte_method_catalog()
    return {
        "total_methods": len(catalog),
        "implemented_methods": len(catalog),
        "method_families": [item["family"] for item in METHOD_FAMILY_DEFS],
        "catalog": catalog,
    }


def _as_int(value: Any) -> int:
    try:
        return int(float(value or 0))
    except (TypeError, ValueError):
        return 0


def _as_float(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _status_in(value: Any, states: set[str]) -> bool:
    return str(value or "").strip().lower() in states


def _any(*values: Any) -> bool:
    return any(bool(value) for value in values)


def _reduction_pct(baseline: float, byte_value: float) -> float:
    if baseline <= 0:
        return 0.0
    return round(((baseline - byte_value) / baseline) * 100.0, 2)


def _latency_reduction_pct(latency_ms: int, latency_delta_ms: int) -> float:
    if latency_delta_ms >= 0:
        return 0.0
    baseline = max(1, latency_ms - latency_delta_ms)
    return _reduction_pct(float(baseline), float(latency_ms))


def _reasoning_enforced(state: Any) -> bool:
    """True only when the governor ENFORCED a reasoning control on the payload.

    The governor stamps enforcement as ``mechanism:value`` (reasoning_effort:medium,
    thinking_budget:1024, thinking_level:low, adaptive_effort:high). Advisory /
    standard / none / error states carry no colon and must never claim attribution
    (B10: the incident attributed a request on an advisory 2662-token candidate while
    the governor enforced budget_tokens=0).
    """
    return ":" in str(state or "")


def _active_attribution(values: Mapping[str, Any]) -> dict[str, bool]:
    response_reuse = _mapping(values.get("response_reuse"))
    prompt_module = _mapping(values.get("prompt_module"))
    tool_result_cache = _mapping(values.get("tool_result_cache"))
    optimizations = _mapping(values.get("optimizations"))
    reuse_kind = response_reuse.get("kind")
    return {
        "cache_hit": _any(values.get("provider_call_skipped"), _as_int(values.get("exact_hit_tokens")) > 0, reuse_kind in {"exact", "route_exact"}),
        "semantic_reuse": _any(reuse_kind == "semantic", _as_int(values.get("semantic_hit_tokens")) > 0),
        "semantic_risk": bool(values.get("semantic_risk_state")),
        "compression": _any(_as_int(values.get("compression_tokens_saved")) > 0, _status_in(values.get("compression_status"), {"optimized", "context_distill"})),
        "prompt_distill": _any(_as_int(values.get("context_tokens_saved")) > 0, _as_int(prompt_module.get("tokens_saved")) > 0, _as_int(prompt_module.get("prompt_distill_tokens_saved")) > 0),
        "typed_context": _status_in(values.get("typed_context_status"), {"prepared", "optimized"}),
        "session_memory": _any(_status_in(values.get("session_memory_status"), {"used", "compacted"}), _as_int(values.get("session_memory_tokens_saved")) > 0),
        "payload_compiler": _any(_status_in(values.get("provider_payload_compiler_status"), {"compiled"}), _as_int(values.get("payload_tokens_avoided")) > 0),
        "provider_prefix_cache": _as_int(values.get("cacheable_prefix_tokens")) > 0,
        "provider_prompt_cache": _any(_as_int(values.get("cached_input_tokens")) > 0, _as_int(values.get("provider_cached_tokens")) > 0),
        "route_decision": _any(values.get("router_profile"), optimizations.get("auto_route_policy"), _as_float(values.get("cascade_savings_usd")) > 0),
        "capability_route": _any(values.get("capability_route_reason"), _as_float(values.get("capability_score")) > 0),
        "quality_fallback": _status_in(values.get("quality_fallback_state"), {"used", "efficient_repair"}),
        "verifier_receipt": _any(_status_in(values.get("verifier_receipt_status"), {"held", "repaired", "needs_review"}), _as_int(values.get("verifier_receipt_count")) > 0),
        "verifier_repair": _any(_as_int(values.get("repair_attempts")) > 0, _status_in(values.get("repair_status"), {"repaired", "used"})),
        "output_cap": _any(_as_int(values.get("output_tokens_avoided")) > 0, _as_int(values.get("cancelled_output_tokens")) > 0),
        "output_contract": _any(_as_int(values.get("output_contract_tokens_saved")) > 0, _status_in(values.get("output_contract_status"), {"prepared", "preserved", "shaped"})),
        "early_close": _status_in(values.get("early_close_status"), {"closed", "applied"}),
        "rag_budget": _any(_as_int(values.get("retrieval_tokens_saved")) > 0, _status_in(values.get("rag_budget_status"), {"optimized", "guarded"})),
        "tool_contract": _any(_as_int(values.get("schema_tokens_avoided")) > 0, _as_int(values.get("tools_before")) > _as_int(values.get("tools_after"))),
        "tool_result_cache": _any(values.get("tool_result_cache_hit"), tool_result_cache.get("hit"), _as_int(values.get("tool_result_tokens_saved")) > 0),
        "step_reuse": _any(_as_int(values.get("step_tokens_saved")) > 0, _as_int(values.get("claims_reused")) > 0),
        "prediction_reuse": _any(_as_int(values.get("prediction_accepted_tokens")) > 0, _as_int(values.get("prediction_prepared_tokens")) > 0, _as_int(values.get("reused_output_tokens")) > 0),
        "reasoning_budget": _reasoning_enforced(values.get("reasoning_budget_state")),
        "request_coalescing": _any(_as_int(values.get("coalesced_requests")) > 0, _as_int(values.get("stream_coalesced_subscribers")) > 0),
        "batch_scheduling": bool(values.get("batch_job_id")),
        "slo_scheduling": _any(values.get("slo_class"), _as_int(values.get("queue_wait_ms")) > 0),
        "draft_salvage": _status_in(optimizations.get("salvage_state"), {"accepted_valid", "accepted_patched", "rewrite_inline"}),
    }


# Keys whose truthiness is a STATE marker, not measured work — they must never make a
# family the PRIMARY attribution on their own (the incident branded a no-cache request
# "Adaptive semantic cache admission" because the semantic_risk flag outranked layers
# with real measured savings purely by dict order).
_STATE_ONLY_KEYS = {
    "semantic_risk",
    "slo_scheduling",
    "capability_route",
    "batch_scheduling",
    "early_close",
    "reasoning_budget",
    "provider_prefix_cache",
    "typed_context",
}


def _key_magnitude(values: Mapping[str, Any], key: str) -> float:
    """The MEASURED magnitude a key contributed (tokens; USD scaled to token-ish units)."""
    prompt_module = _mapping(values.get("prompt_module"))
    usd = 1_000_000.0
    table: dict[str, float] = {
        "cache_hit": _as_int(values.get("exact_hit_tokens")),
        "semantic_reuse": _as_int(values.get("semantic_hit_tokens")),
        "compression": _as_int(values.get("compression_tokens_saved")),
        "prompt_distill": _as_int(values.get("context_tokens_saved")) + _as_int(prompt_module.get("tokens_saved")),
        "session_memory": _as_int(values.get("session_memory_tokens_saved")),
        "payload_compiler": _as_int(values.get("payload_tokens_avoided")),
        "provider_prompt_cache": _as_int(values.get("cached_input_tokens")) + _as_int(values.get("provider_cached_tokens")),
        "route_decision": (_as_float(values.get("cascade_savings_usd")) + _as_float(values.get("routing_savings_usd"))) * usd,
        "quality_fallback": _as_int(values.get("repair_attempts")),
        "verifier_receipt": _as_int(values.get("verifier_receipt_count")),
        "verifier_repair": _as_int(values.get("repair_attempts")),
        "output_cap": _as_int(values.get("output_tokens_avoided")),
        "output_contract": _as_int(values.get("output_contract_tokens_saved")),
        "rag_budget": _as_int(values.get("retrieval_tokens_saved")),
        "tool_contract": _as_int(values.get("schema_tokens_avoided")),
        "tool_result_cache": _as_int(values.get("tool_result_tokens_saved")),
        "step_reuse": _as_int(values.get("step_tokens_saved")) + _as_int(values.get("claims_reused")),
        "prediction_reuse": _as_int(values.get("prediction_accepted_tokens")) + _as_int(values.get("reused_output_tokens")),
        "request_coalescing": _as_int(values.get("coalesced_requests")) + _as_int(values.get("stream_coalesced_subscribers")),
    }
    return max(0.0, float(table.get(key, 0.0)))


def _families_for(active: Mapping[str, bool]) -> list[dict[str, str]]:
    seen: dict[str, dict[str, str]] = {}
    for key, enabled in active.items():
        if not enabled or key not in METHODS_BY_ATTRIBUTION:
            continue
        for family in METHODS_BY_ATTRIBUTION[key]:
            seen[family["id"]] = family
    return list(seen.values())


def _opportunity_state(active_keys: list[str], triad_state: str, quality_gate_state: str, cost_reduction_pct: float, latency_reduction_pct: float) -> str:
    if triad_state in {"fallback", "failed_verification"} or quality_gate_state in {"failed_guard", "failed"}:
        return "blocked"
    if not active_keys or triad_state == "no_opportunity":
        return "no_opportunity"
    if triad_state == "won" or cost_reduction_pct > 0 or latency_reduction_pct > 0:
        return "won"
    return "eligible"


_FAMILY_KEYS_BY_ID: dict[str, tuple[str, ...]] = {
    str(item["id"]): tuple(str(key) for key in item["attribution_keys"]) for item in METHOD_FAMILY_DEFS
}


def _rank_families(values: Mapping[str, Any], active: Mapping[str, bool], families: list[dict[str, str]]) -> list[dict[str, str]]:
    """Order families by their summed MEASURED contribution (B7).

    A family with measured savings always outranks one that only has state flags lit;
    among zero-magnitude families, those holding at least one enabled non-state key
    outrank state-only ones; first-seen order breaks remaining ties (stable)."""
    if len(families) <= 1:
        return families

    def family_score(family: Mapping[str, Any]) -> tuple[float, int]:
        keys = [key for key in _FAMILY_KEYS_BY_ID.get(str(family.get("id") or ""), ()) if active.get(key)]
        magnitude = sum(_key_magnitude(values, key) for key in keys)
        substantive = sum(1 for key in keys if key not in _STATE_ONLY_KEYS)
        return (magnitude, substantive)

    scored = [(family_score(family), index, family) for index, family in enumerate(families)]
    scored.sort(key=lambda entry: (-entry[0][0], -entry[0][1], entry[1]))
    return [family for _, _, family in scored]


def build_byte_method_trace(values: Mapping[str, Any]) -> dict[str, Any]:
    active_map = _active_attribution(values)
    active_keys = sorted(key for key, enabled in active_map.items() if enabled)
    families = _rank_families(values, active_map, _families_for(active_map))
    method_ids = sorted({item["id"] for item in families})
    quality_gate_state = str(values.get("quality_gate_state") or values.get("quality_guard_state") or "not_measured")
    triad_state = str(values.get("triad_state") or "")
    latency_ms = _as_int(values.get("latency_ms"))
    latency_delta_ms = _as_int(values.get("actual_latency_delta_ms") if "actual_latency_delta_ms" in values else values.get("latency_delta_ms"))
    cost_reduction = values.get("cost_reduction_pct")
    if cost_reduction is None:
        raw_cost = _as_float(values.get("raw_cost_usd") or values.get("direct_cost_usd"))
        byte_cost = _as_float(values.get("byte_cost_usd") or values.get("cost_usd"))
        cost_reduction = _reduction_pct(raw_cost, byte_cost)
    latency_reduction = values.get("latency_reduction_pct")
    if latency_reduction is None:
        latency_reduction = _latency_reduction_pct(latency_ms, latency_delta_ms)
    opportunity_state = _opportunity_state(active_keys, triad_state, quality_gate_state, _as_float(cost_reduction), _as_float(latency_reduction))
    discard_reason = ""
    if opportunity_state == "no_opportunity":
        discard_reason = str(values.get("no_opportunity_reason") or values.get("triad_reason") or "No safe Byte optimization opportunity for this request.")
    primary_family = families[0]["family"] if families else "No safe Byte opportunity"
    multi_model_savings = _as_float(values.get("multi_model_savings_usd"))
    # Routing/cascade only count as multi-model when a real multi-model baseline existed; a no_baseline
    # single-model row keeps multi_model at 0 (honest — routing is force-zeroed there).
    if multi_model_savings <= 0 and not bool(values.get("no_baseline")):
        multi_model_savings = _as_float(values.get("routing_savings_usd") or values.get("cascade_savings_usd"))
    attribution = {
        **active_map,
        "active": active_keys,
        "method_families": [item["family"] for item in families],
        "no_opportunity": opportunity_state == "no_opportunity",
    }
    return {
        "method_ids": method_ids,
        "method_family": primary_family,
        "opportunity_state": opportunity_state,
        "attribution": attribution,
        "cost_reduction_pct": round(_as_float(cost_reduction), 2),
        "latency_reduction_pct": round(_as_float(latency_reduction), 2),
        "quality_gate_state": quality_gate_state,
        # Driven by the canonical single-model column finalize writes; legacy aliases only as fallback.
        "same_model_savings_usd": round(_as_float(values.get("single_model_savings_usd") or values.get("same_model_savings_usd") or values.get("single_model_savings")), 8),
        "multi_model_savings_usd": round(multi_model_savings, 8),
        "discard_reason": discard_reason[:240],
    }
