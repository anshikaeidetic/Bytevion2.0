from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Any

from byte_router import is_router_selector, make_decision

from .byte_utils import approx_tokens
from .models import ByteAlias

AUTO_ROUTER_SELECTOR = "byte-router/auto"
ALIAS_SAVINGS_ROUTER_PROFILE = "byte-alias-savings"
AUTO_ROUTER_THRESHOLD = 0.56
VERIFIED_ROUTE_SAVINGS_FLOOR = 0.25


async def maybe_apply_alias_savings_route(
    *,
    session: Any,
    org_id: int,
    requested_model: str,
    selected_model: str,
    decision: Any,
    prompt: str,
    surface: str,
    optimizations: dict[str, Any],
    stream: bool,
    resolve_alias_fn: Callable[..., Awaitable[tuple[ByteAlias, Any]]],
    lowest_cost_enabled_alias_fn: Callable[..., Awaitable[ByteAlias]],
    billing_quote_for_alias_fn: Callable[..., Awaitable[dict[str, Any]]],
    record_router_decision_fn: Callable[..., Awaitable[Any]],
    policy_fn: Callable[..., dict[str, Any]],
) -> tuple[Any, str]:
    if requested_model in {"auto", AUTO_ROUTER_SELECTOR} or is_router_selector(requested_model):
        return decision, selected_model
    optimizations["routing_status"] = "single_model"
    if not optimizations.get("routing") or str(optimizations.get("preset") or "balanced") not in {"balanced", "max_savings", "lowest_latency", "maximum"}:
        return decision, selected_model
    try:
        alias_decision, baseline_alias, policy = await _decide_alias_savings_route(
            session=session,
            org_id=org_id,
            requested_model=requested_model,
            prompt=prompt,
            surface=surface,
            preset=str(optimizations.get("preset") or "balanced"),
            quality_fallback_available=not bool(stream),
            resolve_alias_fn=resolve_alias_fn,
            lowest_cost_enabled_alias_fn=lowest_cost_enabled_alias_fn,
            billing_quote_for_alias_fn=billing_quote_for_alias_fn,
            record_router_decision_fn=record_router_decision_fn,
            policy_fn=policy_fn,
        )
    except LookupError as exc:
        optimizations["routing_status"] = "single_model" if str(exc) == "BYTE_ALIAS_SAVINGS_SINGLE_MODEL" else "inactive"
        optimizations["routing_reason"] = str(exc) or "BYTE_ALIAS_SAVINGS_INACTIVE"
        return decision, selected_model
    optimizations["auto_route_policy"] = policy
    optimizations["routing_baseline_alias"] = baseline_alias.alias
    optimizations["routing_requested_alias"] = baseline_alias.alias
    optimizations["routing_status"] = "active" if alias_decision.selected_alias != baseline_alias.alias else "precision_baseline"
    return alias_decision, alias_decision.selected_alias


async def _decide_alias_savings_route(
    *,
    session: Any,
    org_id: int,
    requested_model: str,
    prompt: str,
    surface: str,
    preset: str,
    quality_fallback_available: bool,
    resolve_alias_fn: Callable[..., Awaitable[tuple[ByteAlias, Any]]],
    lowest_cost_enabled_alias_fn: Callable[..., Awaitable[ByteAlias]],
    billing_quote_for_alias_fn: Callable[..., Awaitable[dict[str, Any]]],
    record_router_decision_fn: Callable[..., Awaitable[Any]],
    policy_fn: Callable[..., dict[str, Any]],
) -> tuple[Any, ByteAlias, dict[str, Any]]:
    baseline_alias, _ = await resolve_alias_fn(session, requested_model, org_id=org_id)
    efficiency_alias = await lowest_cost_enabled_alias_fn(session, org_id)
    if efficiency_alias.alias == baseline_alias.alias:
        raise LookupError("BYTE_ALIAS_SAVINGS_SINGLE_MODEL")
    preset_name = str(preset or "balanced")
    savings_pct = await _verified_savings_pct(session, prompt, baseline_alias, efficiency_alias, billing_quote_for_alias_fn)
    if savings_pct < _savings_floor(preset_name):
        raise LookupError("BYTE_ALIAS_SAVINGS_FLOOR")
    decision = make_decision(
        profile_slug=ALIAS_SAVINGS_ROUTER_PROFILE,
        router_kind="byte_matrix",
        efficient_alias=efficiency_alias.alias,
        strong_alias=baseline_alias.alias,
        threshold=0.86 if preset_name == "balanced" else AUTO_ROUTER_THRESHOLD,
        prompt=prompt,
        artifact_config={},
    )
    policy = policy_fn(
        prompt=prompt,
        preset=preset_name,
        savings_pct=savings_pct,
        decision_score=float(getattr(decision, "decision_score", 0.0) or 0.0),
        quality_fallback_available=quality_fallback_available,
    )
    risk = _quality_route_risk(prompt, preset_name, quality_fallback_available)
    policy = {
        **policy,
        "verified_route_floor": VERIFIED_ROUTE_SAVINGS_FLOOR,
        "quality_risk_state": risk["state"],
        "quality_risk_terms": risk["terms"],
        "expected_latency_delta_ms": _expected_route_latency_delta_ms(prompt, savings_pct),
    }
    if risk["state"] == "blocked":
        policy["selected_policy"] = "precision"
        policy["blocked_reason"] = risk["reason"]
    policy = _force_verified_savings_policy(policy, preset_name, savings_pct, quality_fallback_available)
    if policy["selected_policy"] == "efficiency" and decision.selected_alias == baseline_alias.alias:
        decision = replace(decision, selected_alias=efficiency_alias.alias, selected_lane="efficiency", threshold=1.0)
    elif policy["selected_policy"] == "precision" and decision.selected_alias == efficiency_alias.alias:
        decision = replace(decision, selected_alias=baseline_alias.alias, selected_lane="precision", threshold=0.0)
    await record_router_decision_fn(session, decision, surface)
    return decision, baseline_alias, policy


async def _verified_savings_pct(
    session: Any,
    prompt: str,
    baseline_alias: ByteAlias,
    efficiency_alias: ByteAlias,
    billing_quote_for_alias_fn: Callable[..., Awaitable[dict[str, Any]]],
) -> float:
    prompt_tokens = approx_tokens(prompt)
    expected_output_tokens = max(16, min(2048, int(prompt_tokens * 0.65) or 16))
    baseline_quote = await billing_quote_for_alias_fn(session, prompt_tokens, expected_output_tokens, baseline_alias)
    efficiency_quote = await billing_quote_for_alias_fn(session, prompt_tokens, expected_output_tokens, efficiency_alias)
    if baseline_quote["pricing_status"] != "verified" or efficiency_quote["pricing_status"] != "verified":
        raise LookupError("BYTE_ALIAS_SAVINGS_PRICE_PENDING")
    baseline_cost = float(baseline_quote["cost_usd"])
    efficiency_cost = float(efficiency_quote["cost_usd"])
    if efficiency_cost >= baseline_cost:
        raise LookupError("BYTE_ALIAS_SAVINGS_NO_SAVINGS")
    return ((baseline_cost - efficiency_cost) / baseline_cost) if baseline_cost > 0 else 0.0


def _savings_floor(preset_name: str) -> float:
    if preset_name in {"balanced", "max_savings", "lowest_latency", "maximum"}:
        return VERIFIED_ROUTE_SAVINGS_FLOOR
    return 1.0


def _force_verified_savings_policy(policy: dict[str, Any], preset_name: str, savings_pct: float, quality_fallback_available: bool) -> dict[str, Any]:
    if policy.get("quality_risk_state") == "blocked":
        return policy
    if savings_pct < VERIFIED_ROUTE_SAVINGS_FLOOR:
        return {**policy, "selected_policy": "precision", "blocked_reason": "verified savings below 25 percent"}
    if preset_name in {"max_savings", "maximum"} and quality_fallback_available:
        return {**policy, "selected_policy": "efficiency", "forced_reason": "verified_25pct_savings_with_quality_fallback"}
    if preset_name == "lowest_latency":
        return {**policy, "selected_policy": "efficiency", "forced_reason": "verified_25pct_savings_latency_lane"}
    return policy


def _quality_route_risk(prompt: str, preset_name: str, quality_fallback_available: bool) -> dict[str, Any]:
    lowered = str(prompt or "").lower()
    high_risk_terms = (
        "verbatim",
        "exactly",
        "do not change",
        "must not change",
        "legal",
        "medical",
        "financial",
        "security incident",
        "migration",
        "production",
        "json",
        "schema",
        "complete file",
        "full code",
        "entire code",
    )
    hits = [term for term in high_risk_terms if term in lowered]
    if hits and not quality_fallback_available:
        return {"state": "blocked", "reason": "quality fallback unavailable for high-risk route", "terms": hits[:8]}
    if preset_name == "balanced" and len(hits) >= 3:
        return {"state": "blocked", "reason": "balanced mode kept high-risk request on precision lane", "terms": hits[:8]}
    return {"state": "guarded" if hits else "clear", "reason": "", "terms": hits[:8]}


def _expected_route_latency_delta_ms(prompt: str, savings_pct: float) -> int:
    tokens = approx_tokens(prompt)
    return -max(20, min(900, int(tokens * 0.35) + int(max(0.0, savings_pct) * 160)))


def apply_mode_runtime_defaults(settings: Any, preset_name: str) -> None:
    if preset_name not in {"balanced", "max_savings", "lowest_latency", "reliability_first", "maximum"}:
        return
    for field in (
        "compression_enabled",
        "routing_enabled",
        "multi_model_routing_enabled",
        "provider_fallback_enabled",
        "quality_guard_enabled",
        "verified_reuse_enabled",
        "response_cache_enabled",
        "semantic_reuse_enabled",
        "context_reuse_enabled",
        "provider_cache_signals_enabled",
        "native_outcomes_enabled",
        "prefix_cache_enabled",
        "rag_budget_controller_enabled",
        "tool_contract_gate_enabled",
        "repair_not_retry_enabled",
        "gateway_slo_scheduler_enabled",
        "batch_offline_enabled",
        "runtime_evidence_enabled",
        "provider_payload_compiler_enabled",
        "session_memory_enabled",
        "verifier_receipts_v2_enabled",
        "streaming_coalescing_enabled",
        "tool_result_cache_enabled",
        "adaptive_calibration_enabled",
        "capability_route_planner_enabled",
        "output_contract_compiler_enabled",
        "typed_context_enabled",
        "tool_contract_enabled",
        "output_contract_enabled",
        "reasoning_governor_enabled",
    ):
        setattr(settings, field, True)
    settings.cache_mode = "normal" if preset_name == "reliability_first" else "hybrid"
    settings.context_distill_enabled = preset_name in {"balanced", "max_savings", "maximum"}
    settings.output_bound_enabled = preset_name != "reliability_first"
    settings.claim_level_cascade_enabled = preset_name in {"max_savings", "maximum"}
    settings.reasoning_budget_gate_enabled = preset_name in {"max_savings", "maximum"}
    settings.prediction_prepared_tokens_enabled = preset_name in {"max_savings", "maximum"}
    settings.code_delta_enabled = preset_name in {"max_savings", "maximum"}
    if preset_name == "lowest_latency":
        settings.output_bound_enabled = True
        settings.reasoning_governor_enabled = True
        settings.code_delta_enabled = True


def apply_simple_cache_first_path(
    *,
    prompt: str,
    preset: str,
    optimizations: dict[str, Any],
    explicit_overrides: set[str],
    has_external_context: bool,
    protected: bool,
) -> None:
    if preset == "manual" or approx_tokens(prompt) > 96 or has_external_context or protected:
        optimizations["byte_fast_path_state"] = "not_applicable"
        return
    disabled = []
    for key in (
        "deep_context",
        "typed_context",
        "session_memory",
        "tool_result_cache",
        "rag_budget_controller",
        "tool_contract_gate",
        "work_graph",
        "answer_change_detector",
        "claim_level_cascade",
        "deterministic_verifier",
        "reasoning_budget_gate",
        "reasoning_governor",
    ):
        if key in explicit_overrides:
            continue
        if optimizations.get(key):
            optimizations[key] = False
            disabled.append(key)
    optimizations["byte_fast_path_state"] = "simple_cache_first"
    optimizations["byte_fast_path_disabled_layers"] = disabled


def apply_simple_cache_first_path_for_request(
    *,
    request: Any,
    optimizations: dict[str, Any],
    explicit_overrides: set[str],
    request_prompt_fn: Callable[[Any], str],
    metadata_rag_chunks_fn: Callable[[dict[str, Any]], list[dict[str, str]]],
    protected_generation_fn: Callable[[Any], bool],
) -> None:
    metadata = request.metadata or {}
    apply_simple_cache_first_path(
        prompt=request_prompt_fn(request),
        preset=str(optimizations.get("preset") or "balanced"),
        optimizations=optimizations,
        explicit_overrides=explicit_overrides,
        has_external_context=bool(metadata_rag_chunks_fn(metadata)) or bool(request.tools) or bool(request.tool_choice),
        protected=protected_generation_fn(request) or bool(request.response_format),
    )


async def routing_baseline_alias(
    *,
    session: Any,
    org_id: int,
    decision: Any,
    optimizations: dict[str, Any],
    auto_router_profile: str,
    auto_pair_status_fn: Callable[..., Awaitable[dict[str, Any]]],
    resolve_alias_fn: Callable[..., Awaitable[tuple[ByteAlias, Any]]],
) -> ByteAlias | None:
    profile_slug = str(getattr(decision, "profile_slug", "") or "")
    if profile_slug == auto_router_profile:
        status = await auto_pair_status_fn(session, org_id)
        return status["baseline_alias"] if status.get("ready") else None
    if profile_slug == ALIAS_SAVINGS_ROUTER_PROFILE:
        baseline_alias_name = str(optimizations.get("routing_baseline_alias") or "")
        if baseline_alias_name:
            try:
                baseline_alias, _ = await resolve_alias_fn(session, baseline_alias_name, org_id=org_id)
                return baseline_alias
            except Exception:
                return None
    return None


async def complete_routing_error_fallback(
    *,
    session: Any,
    org_id: int,
    request: Any,
    original_alias: ByteAlias,
    error_code: str,
    fallback: dict[str, Any],
    optimizations: dict[str, Any],
    resolve_alias_fn: Callable[..., Awaitable[tuple[ByteAlias, Any]]],
    direct_payload_for_alias_fn: Callable[..., dict[str, Any]],
    native_complete_fn: Callable[..., Awaitable[Any]],
    timeout_seconds: float,
) -> tuple[str, dict[str, Any], str, dict[str, Any], ByteAlias] | None:
    baseline_alias_name = str(optimizations.get("routing_baseline_alias") or "")
    if not baseline_alias_name or baseline_alias_name == original_alias.alias:
        return None
    try:
        baseline_alias, endpoint = await resolve_alias_fn(session, baseline_alias_name, org_id=org_id)
        result = await native_complete_fn(direct_payload_for_alias_fn(request, baseline_alias, endpoint), timeout_seconds)
    except Exception:
        return None
    if not str(getattr(result, "content", "") or "").strip():
        return None
    telemetry = dict(getattr(result, "usage", {}) or {})
    finish_reason = str(getattr(result, "finish_reason", "") or "")
    if finish_reason:
        telemetry["finish_reason"] = finish_reason
    fallback.update({"attempts": int(fallback.get("attempts") or 0) + 1, "alias": baseline_alias.alias, "reason": error_code, "status": "used"})
    optimizations["quality_fallback_state"] = "used"
    optimizations["quality_fallback_reason"] = error_code
    optimizations["routing_status"] = "provider_error_fallback"
    optimizations["decision_reason"] = "efficient route failed provider call; direct baseline used"
    return str(result.content), telemetry, "", fallback, baseline_alias


# Known double-count relationships between savings layers. Each pair is
# (higher, lower): the two labels can credit the same underlying tokens, so the
# overlap is subtracted ONCE from the naive sum. Dedup can only LOWER the claim.
LEDGER_OVERLAP_PAIRS: tuple[tuple[str, str], ...] = (
    ("context_distill", "prompt_module"),
    ("section_reuse", "context_distill"),
    ("provider_cached_tokens", "input_tokens_removed"),
)


def _safe_int(value: Any) -> int:
    """Coerce any value to a non-negative-safe int; never raise on bad input."""
    try:
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            return 0 if value != value else int(value)  # NaN -> 0
        return int(float(str(value).strip()))
    except (TypeError, ValueError):
        return 0


def deduped_token_delta(
    sources: dict[str, int],
    overlaps: list[tuple[str, str]] | None = None,
) -> tuple[int, dict[str, int]]:
    """Sum per-layer token savings, then remove known double-counts so two layers
    can never bank the same tokens.

    ``sources`` maps a layer label to its claimed token saving. Negative or
    non-numeric claims are floored at zero. The naive total is the sum of those
    floored claims. For each ``(higher, lower)`` overlap pair the shared amount
    ``min(credit[higher], credit[lower])`` is subtracted once. The returned total
    is ``max(0, naive - Sigma overlaps)`` and is guaranteed ``<= naive`` so the
    dedup can only ever lower the claim, never inflate it.

    Returns ``(total, attribution)`` where ``attribution`` is each label's credited
    contribution after the floored, deduped accounting. Never raises.
    """
    if not isinstance(sources, dict):
        return 0, {}
    credited: dict[str, int] = {str(label): max(0, _safe_int(value)) for label, value in sources.items()}
    naive = sum(credited.values())
    pairs = LEDGER_OVERLAP_PAIRS if overlaps is None else overlaps
    attribution = dict(credited)
    overlap_total = 0
    try:
        pair_iter = list(pairs)
    except TypeError:
        pair_iter = []
    for pair in pair_iter:
        try:
            higher, lower = pair
        except (TypeError, ValueError):
            continue
        shared = min(credited.get(str(higher), 0), credited.get(str(lower), 0))
        if shared <= 0:
            continue
        overlap_total += shared
        # Charge the removed overlap to the lower-priority layer so the credited
        # attribution reflects which layer ceded the double-counted tokens.
        attribution[str(lower)] = max(0, attribution.get(str(lower), 0) - shared)
    total = max(0, naive - overlap_total)
    return total, attribution


def honest_cache_latency_delta(
    measured_ms: int,
    projected_ms: int,
    response_tokens: int,
) -> tuple[int, str]:
    """Credit a defensible, least-generous latency saving for a cache hit.

    Byte must not inflate latency wins with an unvalidated projection. A real
    measurement (``measured_ms < 0``) is always honored as the truth. Otherwise a
    projection is credited only up to a conservative ``token_floor`` of
    ``-(25 + max(0, response_tokens))`` (negative means a saving), and when no
    signal is trustworthy the floor itself is used.

    Returns ``(credited_ms, basis)`` where ``basis`` is one of ``"measured"``,
    ``"bounded_projection"`` or ``"token_floor"``. The credit is never more
    negative (more generous) than ``token_floor`` unless a real measurement
    justifies it. Never raises.
    """
    measured = _safe_int(measured_ms)
    projected = _safe_int(projected_ms)
    tokens = max(0, _safe_int(response_tokens))
    token_floor = -(25 + tokens)
    if measured < 0:
        return measured, "measured"
    if projected < 0:
        # Honor the projection only up to the floor: never more generous than it.
        return max(projected, token_floor), "bounded_projection"
    return token_floor, "token_floor"


def sign_ledger_entry(
    org_id: int,
    prev_hash: str,
    fields: dict,
    key: str,
) -> tuple[str, str]:
    """Hash and HMAC-sign one Savings Ledger entry, chaining from ``prev_hash``.

    ``entry_hash`` is the SHA-256 of ``prev_hash`` concatenated with the canonical
    JSON of ``fields`` (sorted keys, ``default=str`` so any value serializes). The
    signature is an HMAC-SHA256 of that hash under ``key`` when ``key`` is
    non-empty, else an empty string. Pure and deterministic: identical inputs
    always yield the identical pair, and tampering any field changes the hash.

    The org binding is carried via the chained ``prev_hash`` (the first entry seeds
    it per-org), keeping the hash formula stable and replay-safe.

    Returns ``(entry_hash, signature)``. Never raises.
    """
    prev = "" if prev_hash is None else str(prev_hash)
    try:
        payload = json.dumps(fields, sort_keys=True, default=str)
    except (TypeError, ValueError):
        payload = json.dumps(str(fields), default=str)
    entry_hash = hashlib.sha256((prev + payload).encode()).hexdigest()
    key_str = "" if key is None else str(key)
    signature = hmac.new(key_str.encode(), entry_hash.encode(), hashlib.sha256).hexdigest() if key_str else ""
    return entry_hash, signature
