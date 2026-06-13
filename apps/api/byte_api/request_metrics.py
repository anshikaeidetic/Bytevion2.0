from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

# Layers whose ``build_layer_deltas`` value is a signed USD cost delta (everything
# else is a token count or a status string). Used to split the per-layer delta into
# the right axis for the explain forensic and to feed the residual reconciliation.
_USD_DELTA_LAYERS = frozenset(
    {
        "verified_reuse",
        "savings_ledger",
        "multi_model_routing",
        "claim_level_cascade",
        # provider_arbitrage emits a PERCENT, not dollars -- routing it into the USD
        # axis was a unit bug that polluted the explain reconciliation (B11).
    }
)
# Layers whose delta is a percentage figure (informational; never summed into an axis).
_PCT_DELTA_LAYERS = frozenset({"provider_arbitrage"})
# Layers whose delta is a SIZE or SPEND figure (informational; not savings).
_INFORMATIONAL_LAYERS = frozenset(
    {
        "provider_payload_compiler",  # synthetic bytes/4 vs a never-sent body
        "prefix_immutability",        # stable-prefix SIZE, not savings
        "single_model_governor",      # rollup of members that own their own rows
        "reasoning_budget_gate",      # reasoning SPEND (tokens consumed, not saved)
        "reasoning_intelligence",     # same spend, surfaced once
        "provider_arbitrage",
        "reliability_engine",         # avoided-waste tokens (a prevented doomed call), not booked savings
    }
)
# Layers whose delta is best read as a latency delta (ms).
_LATENCY_DELTA_LAYERS = frozenset({"gateway_slo_scheduler"})

# Statuses that mean the layer never fired / had no effect on this request. A
# forensic view hides these by default so the explain shows only what acted.
_INERT_LAYER_STATUSES = frozenset(
    {
        "", "disabled", "skipped", "miss", "single_model", "not_reported", "observed", "standard",
        # Idle terminal states that previously read as "acted" (B11/B13): a compiled
        # payload body, an advisory budget, a stream that simply ENDED, and prepared
        # contracts are not actions on the answer.
        "completed", "compiled", "advisory", "prepared", "injected", "no_early_close",
        "needs_calibration", "ready", "none",
        # D5: declining to cap a cap-less request is a non-action by definition.
        "uncapped_passthrough",
        # P2-6: telemetry-only states for the temperature/window rows. "band_caller"
        # means the caller's value was honored unchanged — not an action.
        "within_budget", "band_caller",
        # Context engine / thinking governor non-actions: the engine ran but moved nothing
        # (no candidates, full thinking kept, provider without the knob, client pinned it).
        "inactive", "no_tool_turns", "no_candidates", "store_failed", "full_thinking",
        "client_pinned", "provider_unsupported",
        # Reliability preflight non-actions: no overflow to fix, or it couldn't be fitted.
        "no_overflow", "overflow_unfittable",
    }
)


def _dict(values: Mapping[str, Any], key: str) -> dict[str, Any]:
    value = values.get(key)
    return value if isinstance(value, dict) else {}


def _text(values: Mapping[str, Any], key: str, default: str = "") -> str:
    value = values.get(key)
    if value is None:
        return default
    return str(value)


def _int(values: Mapping[str, Any], key: str, default: int = 0) -> int:
    try:
        return int(values.get(key, default) or 0)
    except (TypeError, ValueError):
        return default


def _float(values: Mapping[str, Any], key: str, default: float = 0.0) -> float:
    try:
        return float(values.get(key, default) or 0.0)
    except (TypeError, ValueError):
        return default


def _bool(values: Mapping[str, Any], key: str) -> bool:
    return bool(values.get(key))


def _nested_int(values: Mapping[str, Any], mapping_key: str, key: str, default: int = 0) -> int:
    try:
        return int(_dict(values, mapping_key).get(key, default) or 0)
    except (TypeError, ValueError):
        return default


def _nested_float(values: Mapping[str, Any], mapping_key: str, key: str, default: float = 0.0) -> float:
    try:
        return float(_dict(values, mapping_key).get(key, default) or 0.0)
    except (TypeError, ValueError):
        return default


def _mapping_status(values: Mapping[str, Any], key: str, default: str) -> str:
    value = values.get(key)
    return str(value) if value else default


def _triad_mode_won(values: Mapping[str, Any], mode: str) -> bool:
    return _bool(values, "triad_win") and _text(values, "triad_mode") == mode


def _calibrated_status(values: Mapping[str, Any], optimizations: Mapping[str, Any], key: str, mode: str) -> str:
    if _triad_mode_won(values, mode):
        return "won"
    if optimizations.get(key):
        return "needs_calibration"
    return "disabled"


def _verified_reuse_status(values: Mapping[str, Any], response_reuse: Mapping[str, Any]) -> str:
    if _bool(values, "provider_call_skipped") and _bool(values, "triad_win"):
        return "won"
    return _mapping_status(response_reuse, "status", "skipped")


def _section_reuse_status(values: Mapping[str, Any], optimizations: Mapping[str, Any]) -> str:
    if _triad_mode_won(values, "section_reuse"):
        return "won"
    return _mapping_status(optimizations, "work_graph_status", "skipped")


def _measured_or_status(values: Mapping[str, Any], amount_key: str, status_key: str) -> str:
    if _int(values, amount_key) > 0:
        return "measured"
    return _text(values, status_key)


def _slo_status(optimizations: Mapping[str, Any], slo_metrics: Mapping[str, Any]) -> str:
    if not optimizations.get("gateway_slo_scheduler"):
        return "disabled"
    return _mapping_status(slo_metrics, "status", "active")


def _batch_status(values: Mapping[str, Any], optimizations: Mapping[str, Any]) -> str:
    if _text(values, "batch_job_id"):
        return "measured"
    if optimizations.get("batch_offline"):
        return "ready"
    return "disabled"


def _runtime_evidence_status(native_outcome: Mapping[str, Any]) -> str:
    return str(native_outcome.get("provider_cache_state") or native_outcome.get("native_outcome_status") or "not_reported")


def _dict_status(values: Mapping[str, Any], key: str, field: str, default: str) -> str:
    return _mapping_status(_dict(values, key), field, default)


def _routing_status(values: Mapping[str, Any], optimizations: Mapping[str, Any], claim_level_cascade: Mapping[str, Any]) -> str:
    if values.get("decision"):
        return "active"
    return str(claim_level_cascade.get("status") or optimizations.get("routing_status") or "single_model")


def _reasoning_status(optimizations: Mapping[str, Any], reasoning_governor: Mapping[str, Any]) -> str:
    if reasoning_governor.get("applied"):
        return str(reasoning_governor["applied"])
    if optimizations.get("reasoning_budget_state"):
        return str(optimizations["reasoning_budget_state"])
    return "needs_calibration" if optimizations.get("reasoning_budget_gate") else "disabled"


def _claim_cascade_status(optimizations: Mapping[str, Any], claim_level_cascade: Mapping[str, Any]) -> str:
    if claim_level_cascade.get("status"):
        return str(claim_level_cascade["status"])
    return "needs_calibration" if optimizations.get("claim_level_cascade") else "disabled"


def _capability_status(values: Mapping[str, Any]) -> str:
    reason = _text(values, "capability_route_reason")
    return reason if reason else "observed"


def _measured_reasoning_tokens(values: Mapping[str, Any]) -> int:
    """Measured provider thinking/reasoning tokens, when the usage parsers captured them.

    Reads the real axis we optimize (Anthropic ``thinking_tokens`` / OpenAI-compatible
    ``reasoning_tokens`` / Gemini ``thoughtsTokenCount``, all normalized to ``reasoning_tokens``
    by the native usage parsers) from wherever the producer surfaced it. Returns 0 when no
    measured value exists so the caller can fall back to the legacy budget proxy.
    """
    for source_key in ("usage", "native_outcome", "optimizations"):
        source = _dict(values, source_key)
        for token_key in ("reasoning_tokens", "thinking_tokens", "thoughtsTokenCount"):
            measured = _int(source, token_key)
            if measured > 0:
                return measured
    for token_key in ("reasoning_tokens", "thinking_tokens", "thoughtsTokenCount"):
        measured = _int(values, token_key)
        if measured > 0:
            return measured
    return 0


def _reasoning_attribution(values: Mapping[str, Any], reasoning_governor: Mapping[str, Any], optimizations: Mapping[str, Any]) -> int:
    # Attribute the MEASURED thinking/reasoning tokens when the provider reported them. With no
    # measured value, fall back ONLY to the governor's emitted thinking budget — that one was
    # actually SENT to the provider as a native parameter. The computed reasoning_budget_tokens
    # (the budget-gate figure) is ADVISORY: since the max_tokens clamp was removed it never caps
    # the payload, so attributing it as reasoning spend reported enforcement that does not exist.
    measured = _measured_reasoning_tokens(values)
    if measured > 0:
        return measured
    return int(reasoning_governor.get("budget_tokens") or 0)


def build_optimization_layers(values: Mapping[str, Any]) -> dict[str, str]:
    response_reuse = _dict(values, "response_reuse")
    optimizations = _dict(values, "optimizations")
    slo_metrics = _dict(values, "slo_metrics")
    native_outcome = _dict(values, "native_outcome")
    single_model_governor = _dict(values, "single_model_governor")
    prompt_module = _dict(values, "prompt_module")
    evidence_sketch = _dict(values, "evidence_sketch")
    output_governor = _dict(values, "output_governor")
    reasoning_governor = _dict(values, "reasoning_governor")
    provider_payload_compiler = _dict(values, "provider_payload_compiler")
    session_memory = _dict(values, "session_memory")
    tool_result_cache = _dict(values, "tool_result_cache")
    adaptive_policy = _dict(values, "adaptive_policy")
    output_contract_compiler = _dict(values, "output_contract_compiler")
    provider_arbitrage_metrics = _dict(optimizations, "provider_arbitrage_metrics")
    reasoning_intelligence = _dict(optimizations, "reasoning_intelligence_metrics")
    claim_level_cascade = optimizations.get("claim_level_cascade_state")
    claim_level_cascade = claim_level_cascade if isinstance(claim_level_cascade, dict) else {}
    return {
        "verified_reuse": _verified_reuse_status(values, response_reuse),
        "section_reuse": _section_reuse_status(values, optimizations),
        "context_distill": _calibrated_status(values, optimizations, "context_distill", "context_distill"),
        "rag_budget_controller": _measured_or_status(values, "retrieval_tokens_saved", "rag_budget_status"),
        "tool_contract_gate": _measured_or_status(values, "schema_tokens_avoided", "tool_contract_status"),
        "output_bound": _calibrated_status(values, optimizations, "output_bound", "output_bound"),
        "repair_not_retry": _text(values, "repair_status"),
        "savings_ledger": _text(values, "savings_ledger_state"),
        "gateway_slo_scheduler": _slo_status(optimizations, slo_metrics),
        "batch_offline": _batch_status(values, optimizations),
        "runtime_evidence": _runtime_evidence_status(native_outcome),
        "single_model_governor": _dict_status(values, "single_model_governor", "status", "active" if single_model_governor else "observed"),
        "prompt_module": _mapping_status(prompt_module, "status", "observed"),
        "evidence_sketch": _mapping_status(evidence_sketch, "status", "skipped"),
        "output_governor": _mapping_status(output_governor, "status", _text(values, "output_contract_status")),
        "multi_model_routing": _routing_status(values, optimizations, claim_level_cascade),
        "reasoning_budget_gate": _reasoning_status(optimizations, reasoning_governor),
        "claim_level_cascade": _claim_cascade_status(optimizations, claim_level_cascade),
        "prediction_prepared_tokens": _text(values, "code_delta_status"),
        "verification": _text(values, "quality_guard_state"),
        "provider_payload_compiler": _mapping_status(provider_payload_compiler, "status", "compiled"),
        "session_memory": _mapping_status(session_memory, "status", "miss"),
        "verifier_receipts_v2": _text(values, "verifier_receipt_status"),
        "streaming_coalescing": str(slo_metrics.get("stream_status") or slo_metrics.get("status") or "active"),
        "tool_result_cache": _mapping_status(tool_result_cache, "status", "miss"),
        "adaptive_calibration": _mapping_status(adaptive_policy, "status", "active"),
        "capability_route_planner": _capability_status(values),
        "output_contract_compiler": _mapping_status(output_contract_compiler, "status", _text(values, "output_contract_status")),
        "provider_arbitrage": _mapping_status(provider_arbitrage_metrics, "status", "disabled"),
        "reasoning_intelligence": _mapping_status(reasoning_intelligence, "status", "disabled"),
        "stream_interceptor": _interceptor_status(_dict(optimizations, "stream_interceptor_metrics")),
        # P2-2 (D6): the conciseness system prompt was injected invisibly; it now has
        # its own layer row whenever it shaped the transcript.
        "conciseness_prompt": "conciseness_injected" if optimizations.get("conciseness_injection") else "",
        # P2-6 (D20): the two payload mutators that had NO layer row at all.
        "adaptive_temperature": _mapping_status(_dict(optimizations, "adaptive_temperature_metrics"), "status", ""),
        "window_budget": _mapping_status(_dict(optimizations, "window_budget_metrics"), "status", ""),
        "prefix_immutability": _mapping_status(_dict(optimizations, "prefix_immutability_metrics"), "status", "disabled"),
        "token_economics": _mapping_status(_dict(optimizations, "token_economics_metrics"), "status", "disabled"),
        "byte_multimodal_coalesce": _mapping_status(_dict(optimizations, "media_coalesce_metrics"), "status", "disabled"),
        "context_engine": _mapping_status(_dict(optimizations, "context_engine_metrics"), "status", "inactive"),
        "thinking_governor": _mapping_status(_dict(optimizations, "thinking_governor_metrics"), "status", "inactive"),
        "reliability_engine": _mapping_status(_dict(optimizations, "reliability_metrics"), "status", "inactive"),
    }


def build_layer_deltas(values: Mapping[str, Any]) -> dict[str, Any]:
    prompt_module = _dict(values, "prompt_module")
    evidence_sketch = _dict(values, "evidence_sketch")
    output_governor = _dict(values, "output_governor")
    provider_payload_compiler = _dict(values, "provider_payload_compiler")
    session_memory = _dict(values, "session_memory")
    slo_metrics = _dict(values, "slo_metrics")
    tool_result_cache = _dict(values, "tool_result_cache")
    optimizations = _dict(values, "optimizations")
    billing_summary = _dict(values, "billing_summary")
    reasoning_governor = _dict(values, "reasoning_governor")
    provider_arbitrage_metrics = _dict(optimizations, "provider_arbitrage_metrics")
    return {
        "verified_reuse": _nested_float(values, "billing_summary", "cache_savings_usd") if _bool(values, "provider_call_skipped") else 0.0,
        "section_reuse": max(0, _int(values, "reused_output_tokens")) if _text(values, "triad_mode") == "section_reuse" else 0,
        "context_distill": max(0, _int(values, "context_tokens_saved")) if _text(values, "triad_mode") == "context_distill" else 0,
        "rag_budget_controller": _int(values, "retrieval_tokens_saved"),
        "tool_contract_gate": _int(values, "schema_tokens_avoided"),
        "output_bound": max(0, _int(values, "output_tokens_avoided")) if _text(values, "triad_mode") == "output_bound" else 0,
        "repair_not_retry": _int(values, "repair_attempts"),
        "savings_ledger": _float(values, "cost_delta_usd"),
        "gateway_slo_scheduler": _int(values, "queue_wait_ms"),
        "batch_offline": _text(values, "batch_job_id"),
        "runtime_evidence": _int(values, "provider_cached_tokens"),
        "single_model_governor": _nested_int(values, "prompt_module", "tokens_saved") + _nested_int(values, "evidence_sketch", "tokens_saved") + _int(values, "output_contract_tokens_saved") + _nested_int(values, "provider_payload_compiler", "tokens_avoided"),
        "prompt_module": int(prompt_module.get("tokens_saved") or 0),
        "evidence_sketch": int(evidence_sketch.get("tokens_saved") or 0),
        "output_governor": int(output_governor.get("tokens_saved") or 0),
        "multi_model_routing": float(billing_summary.get("routing_savings_usd") or 0.0),
        # B10: reasoning spend is emitted ONCE, on the reasoning_intelligence row (the layer
        # that allocated it). The budget-gate row is a calibration STATE, not a second copy
        # of the same spend figure in the deltas map.
        "reasoning_budget_gate": 0,
        "claim_level_cascade": float(optimizations.get("cascade_savings_usd") or 0.0),
        "prediction_prepared_tokens": _int(values, "prediction_prepared_tokens"),
        "verification": str(optimizations.get("verification_status") or ""),
        "provider_payload_compiler": int(provider_payload_compiler.get("tokens_avoided") or 0),
        "session_memory": int(session_memory.get("tokens_saved") or 0),
        "verifier_receipts_v2": _int(values, "verifier_receipt_count"),
        "streaming_coalescing": max(0, int(slo_metrics.get("stream_subscribers") or 0)),
        "tool_result_cache": int(tool_result_cache.get("tokens_saved") or 0),
        "adaptive_calibration": _int(values, "calibration_policy_version"),
        "capability_route_planner": _float(values, "capability_score"),
        "output_contract_compiler": _int(values, "output_contract_tokens_saved"),
        "provider_arbitrage": _float(optimizations, "provider_arbitrage_savings_pct") if provider_arbitrage_metrics.get("status") == "arbitraged" else 0.0,
        "reasoning_intelligence": _reasoning_attribution(values, reasoning_governor, optimizations),
        "stream_interceptor": _nested_int(optimizations, "stream_interceptor_metrics", "estimated_tokens_saved"),
        "prefix_immutability": _nested_int(optimizations, "prefix_immutability_metrics", "stable_tokens"),
        "token_economics": _nested_int(optimizations, "token_economics_metrics", "prefill_tokens") + _nested_int(optimizations, "token_economics_metrics", "predicted_tokens"),
        # Shadow coalescing never dropped a tile from the real request — only an
        # ACTIVE pass may ride the deltas (the figure keeps its _est name).
        "byte_multimodal_coalesce": (
            _nested_int(optimizations, "media_coalesce_metrics", "tokens_saved_est")
            if _dict(optimizations, "media_coalesce_metrics").get("status") == "active"
            else 0
        ),
        "context_engine": max(
            0,
            _nested_int(optimizations, "context_engine_metrics", "original_tokens")
            - _nested_int(optimizations, "context_engine_metrics", "crushed_tokens"),
        ),
        # The thinking governor's measured benefit (fewer reasoning tokens) is reported on the
        # reasoning_intelligence row; this row carries only its state, never a second token count.
        "thinking_governor": str(_dict(optimizations, "thinking_governor_metrics").get("status") or ""),
        "reliability_engine": _nested_int(optimizations, "reliability_metrics", "prevented_cost_tokens"),
    }


def _coerce_number(value: Any) -> float:
    if isinstance(value, bool):
        return 0.0
    if isinstance(value, int | float):
        return float(value)
    return 0.0


def _interceptor_status(metrics: Mapping[str, Any]) -> str:
    """B13: "completed" means the stream simply ENDED -- nothing was intercepted.

    Surfacing it raw made the idle interceptor read as having acted on every
    streamed request. Only a real termination is an action -- and a real
    termination carries its REASON on the card (P2-1: termination_reason was
    computed but never persisted anywhere a reader could see)."""
    status = str(metrics.get("status") or "disabled")
    if status == "completed":
        return "no_early_close"
    if status == "terminated":
        reason = str(metrics.get("termination_reason") or "")
        return f"terminated:{reason}"[:80] if reason else "terminated"
    return status


def build_layer_attribution(values: Mapping[str, Any], *, include_inert: bool = False) -> list[dict[str, Any]]:
    """Per-layer forensic rows for the explain view.

    Joins the layer status (``build_optimization_layers``) with the layer delta
    (``build_layer_deltas``) into one row per layer:
    ``{label, status, cost_delta_usd, latency_delta_ms, tokens_delta}``. The
    single heterogeneous delta is routed to whichever axis the layer reports on
    (USD cost, latency ms, or token count); the other axes stay 0 so the row is
    honest about what was actually measured for that layer. Each row also carries
    legacy ``layer``/``savings_usd`` aliases for back-compat with older readers.

    By default only layers that actually acted are returned (a layer is kept when
    it has any non-zero delta or a non-inert status); pass ``include_inert=True``
    to get the full set. Rows are returned in a stable (alphabetical) order so the
    render is deterministic.
    """
    statuses = build_optimization_layers(values)
    deltas = build_layer_deltas(values)
    rows: list[dict[str, Any]] = []
    for label in sorted(set(statuses) | set(deltas)):
        delta = deltas.get(label)
        status = str(statuses.get(label, ""))
        informational = label in _INFORMATIONAL_LAYERS
        cost_delta_usd = 0.0
        latency_delta_ms = 0
        tokens_delta = 0
        pct_delta = 0.0
        if label in _USD_DELTA_LAYERS:
            cost_delta_usd = _coerce_number(delta)
            unit = "usd"
        elif label in _LATENCY_DELTA_LAYERS:
            latency_delta_ms = int(_coerce_number(delta))
            unit = "ms"
        elif label in _PCT_DELTA_LAYERS:
            pct_delta = _coerce_number(delta)
            unit = "pct"
        elif isinstance(delta, bool):
            unit = "state"
        elif isinstance(delta, int | float):
            tokens_delta = int(delta)
            unit = "size" if label == "prefix_immutability" else ("tokens_spend" if label in {"reasoning_budget_gate", "reasoning_intelligence"} else "tokens")
        else:
            unit = "state"
        # An informational figure (synthetic size/spend/rollup) never counts as the
        # layer having ACTED -- only a real measured delta or a non-inert status does.
        measured = (bool(cost_delta_usd) or bool(latency_delta_ms) or bool(tokens_delta) or bool(pct_delta)) and not informational
        acted = measured or status not in _INERT_LAYER_STATUSES
        if not include_inert and not acted:
            continue
        cost_delta_usd = round(cost_delta_usd, 10)
        rows.append(
            {
                "label": label,
                "status": status,
                "unit": unit,
                "informational": informational,
                "cost_delta_usd": cost_delta_usd,
                "latency_delta_ms": latency_delta_ms,
                "tokens_delta": tokens_delta,
                "pct_delta": round(pct_delta, 4),
                # Back-compat aliases for readers that predate the forensic shape.
                "layer": label,
                "savings_usd": cost_delta_usd,
            }
        )
    return rows


def reconcile_layer_residual(layer_deltas: Iterable[Any], measured_total_usd: Any) -> dict[str, float]:
    """Reconcile attributed per-layer cost deltas against the measured total.

    ``layer_deltas`` is an iterable of signed per-layer cost deltas in USD (e.g.
    the ``cost_delta_usd`` field of each :func:`build_layer_attribution` row, or a
    billing savings split). The sum is the attributed total; the honest gap to the
    independently measured total is surfaced as ``unattributed_usd``. The math is
    never forced to 100% — a positive residual means savings we could not pin to a
    specific layer, a negative one means the layers over-claim versus the meter.
    """
    attributed_total = round(sum(_coerce_number(item) for item in layer_deltas), 10)
    measured_total = round(_coerce_number(measured_total_usd), 10)
    return {
        "attributed_total_usd": attributed_total,
        "measured_total_usd": measured_total,
        "unattributed_usd": round(measured_total - attributed_total, 10),
    }
