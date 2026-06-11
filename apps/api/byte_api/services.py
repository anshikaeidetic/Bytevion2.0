from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import math
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import urllib.parse
from collections.abc import AsyncIterator, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
from byte_answer_change.engine import detect_answer_changes
from byte_compressor import (
    ByteCompressionConfig,
    compress_message_list,
)
from byte_exchange import (
    ExchangePolicy,
    calibrate_bids,
    fold_outcome,
    plan_memo_get,
    plan_memo_put,
    select_plan,
)
from byte_futures import (
    FuturesPolicy,
    continuation_prompt,
    loop_short_circuit_admitted,
    speculative_messages,
    synthetic_tool_turns,
    transition_prediction,
)
from byte_kv_cache import (
    ByteKVCacheConfig,
    build_cache_plan,
    empty_ledger_snapshot,
    plan_provider_cache,
    update_ledger_snapshot,
)
from byte_loop_sentinel import (
    SentinelPolicy,
    TrajectoryState,
    advisory_text,
    classify_turn,
    detect_findings,
    link_candidates,
    register_key,
    trajectory_scope,
    update_state,
)
from byte_loop_sentinel.engine import prune_registry
from byte_multimodal_coalesce import (
    coalesce_media,
    should_coalesce_media,
)
from byte_output_compiler.engine import (
    compile_output_contract,
    compile_output_grammar,
    derive_stop_sequences,
    expand_compiled_output,
    inject_output_contract,
    output_compiler_metrics,
    select_enforcement,
    verify_contract_compliance,
)
from byte_output_compiler.engine import (
    repair as repair_output_contract,
)
from byte_prefix_engine.engine import (
    apply_prefix_to_payload,
    canonicalize_prefix,
    compute_prefix_immutability,
    observed_prefix_hit_ratio,
    prefix_immutability_metrics,
    resolve_prefix_boundary,
)
from byte_prefix_forge import (
    ForgePolicy,
    canonicalize_tools,
    forge_observe_cached_tokens,
    forge_observed_cached_tokens,
    mutation_allowed,
    prefix_affinity_key,
)
from byte_provider_arbitrage.engine import (
    arbitrage_metrics,
    build_arbitrage_registry,
    canonical_model_name,
    find_cheapest_channel,
)
from byte_provider_arbitrage.viability import ChannelHealth
from byte_reasoning.engine import compute_reasoning_budget
from byte_router import (
    ROUTER_KIND_LABELS,
    calibrate_threshold,
    evaluate_samples,
    is_router_selector,
    make_decision,
    parse_router_selector,
    scan_brand,
)
from byte_salvage import (
    SalvagePolicy,
    SalvageStats,
    apply_salvage_ops,
    build_salvage_messages,
    parse_salvage_response,
    salvage_call_max_tokens,
    salvage_expected_value,
    should_attempt_salvage,
)
from byte_salvage.engine import VERDICT_PATCH, VERDICT_REWRITE, VERDICT_VALID
from byte_sandbox import (
    ByteSandboxClient,
    ByteSandboxRemoteError,
    ByteSandboxTimeout,
    ByteSandboxUnavailable,
)
from byte_stream_interceptor.engine import (
    InterceptorState,
    create_interceptor,
    feed_token,
    flush_pending,
    interceptor_metrics,
    interceptor_result,
    interceptor_stop_sequences,
    shape_pending,
)
from byte_token_economics.engine import (
    inject_prediction,
    inject_prefill,
    token_economics_metrics,
)
from byte_toolspace import (
    ToolspacePolicy,
    apply_paging,
    defer_catalog,
    page_candidates,
    parse_virtual_calls,
    recall_tool_schema,
    render_recall_result,
    render_search_result,
    search_deferred,
    virtual_tool_names,
)
from byte_toolspace.engine import call_arguments as toolspace_call_arguments
from byte_triad.engine import (
    ByteTriadDecision,
    TriadCertificate,
    build_work_identity,
    estimate_triad_decision,
)
from byte_verifier.engine import repair_deterministic, verify_claim
from byte_work_graph.engine import (
    ByteClaim,
    ByteWorkFingerprint,
    ByteWorkGraph,
    build_claim,
    build_work_graph,
    extract_claims,
    rank_claims_by_salience,
)
from sqlalchemy import delete, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from . import byte_bcu, byte_confidence, byte_recorder, money
from .byte_action_router import ROUTED_ACTION_KEYS, apply_action_router_plan, build_action_router_plan
from .byte_agentic import run_agentic_loop
from .byte_attest import sign_for_org as byte_attest_sign
from .byte_baseline import engine as baseline_engine
from .byte_cascade import (
    CascadePolicy,
    run_sufficiency_oracle,
    score_context_sufficiency,
    score_response_confidence,
    should_escalate,
)
from .byte_mcp import McpClient, McpManager, McpServer
from .byte_method_trace import build_byte_method_trace
from .byte_skeleton import (
    SkeletonPolicy,
    estimated_output_tokens,
    generate_sections,
    generate_skeleton,
)
from .byte_skeleton import assemble_response as assemble_skeleton
from .byte_utils import (
    CACHE_COLLISION_TERMS,
    CACHE_MODES,
    OPTIMIZATION_ALIASES,
    OPTIMIZATION_FIELDS,
    OPTIMIZATION_LEGACY_MAP,
    OPTIMIZATION_MODES,
    PROOF_OPTIMIZATION_FIELDS,
    QUALITY_GATE_CACHE_STATES,
    QUALITY_GATE_PASS_STATES,
    RETIRED_OPTIMIZATION_KEYS,
    VOLATILE_CACHE_TERMS,
    approx_tokens,
    byte_dominance_status,
    native_kv_tier,
    normalize_quality_gate_state,
    prompt_hash,
    safe_tail_window,
    semantic_terms,
    term_similarity,
    translate_legacy_flags,
    usage_count,
)
from .cache_reuse import (
    deterministic_prework_status,
    exact_response_hit_tokens,
    response_cache_entry_reusable,
    same_model_savings_value,
)
from .config import get_settings
from .crypto import (
    decrypt_text,
    encrypt_text,
    hash_client_key,
    new_client_key,
)
from .engine_runtime import (
    engine_alias,
    engine_configured,
    engine_model_ref,
    engine_status,
    engine_v1_url,
    start_engine,
    start_engine_if_configured,
)
from .engine_runtime import stop_engine as stop_byte_engine
from .engine_wiring import (
    ensure_provider_fallback_from_enabled_alias,
    org_fallback_slug,
    provider_engine_needs_model_status,
)
from .models import (
    ByteAdaptiveTempModel,
    ByteAlias,
    ByteAnswerMacro,
    ByteArbitrageLedger,
    ByteAttachmentBudget,
    ByteAuditEvent,
    ByteBaselinePolicy,
    ByteBaselineRoute,
    ByteBcuRateCard,
    ByteBillingInvoice,
    ByteCacheEntry,
    ByteCacheThreshold,
    ByteCalibrationRun,
    ByteClientKey,
    ByteCompressionRun,
    ByteCompressorModel,
    ByteCompressorProfile,
    ByteEndpoint,
    ByteEngineProfile,
    ByteEvaluationRun,
    ByteExchangeOutcome,
    ByteFuturesLedger,
    ByteIdempotency,
    ByteKVCacheChunk,
    ByteKVCacheEvent,
    ByteKVCachePolicy,
    ByteMcpServer,
    ByteMetricSnapshot,
    ByteModelCapabilityObservation,
    ByteModelConnection,
    ByteModelEquivalence,
    ByteOptimizationPolicy,
    ByteOptimizationSettings,
    ByteOutputCompilerModel,
    BytePlan,
    BytePlanNode,
    BytePricingSnapshot,
    ByteProviderModel,
    ByteReasoningModel,
    ByteRequest,
    ByteRerankerModel,
    ByteReuseCalibratorState,
    ByteReuseValidityModel,
    ByteRouterDecision,
    ByteRouterModel,
    ByteRouterPolicy,
    ByteRouterProfile,
    ByteSalvageStat,
    ByteSandboxProfile,
    ByteSandboxRun,
    ByteSeat,
    ByteSelfConsistencyModel,
    ByteSessionMemory,
    ByteSubscription,
    ByteTokenEconomicsModel,
    ByteToolPolicy,
    ByteToolResultCache,
    ByteToolspacePage,
    ByteToolUsagePrior,
    ByteTriadLedger,
    ByteTriadValueModel,
    ByteUsageLedger,
    ByteUsageMeter,
    ByteVerificationReceipt,
    ByteVerifierConfidenceModel,
    ByteWarmPrefix,
    ByteWebhookEvent,
    ByteWorkClaim,
    ByteWorkflowRun,
    ByteWorkloadPlan,
    Organization,
)
from .native_adapters import (
    BYTE_AUTO,
    BYTE_COMPATIBLE,
    BYTE_GENERATIVE,
    BYTE_MESSAGES,
    BYTE_PRIVATE,
    BYTE_REASONING,
    ByteNativeError,
    ByteNativeResult,
    normalize_adapter_profile,
    secret_profile_hint,
    url_profile_hint,
)
from .native_adapters import (
    complete as native_complete,
)
from .native_adapters import (
    default_base_url as native_default_base_url,
)
from .native_adapters import (
    list_models as native_list_models,
)
from .native_adapters import (
    provider_request_body as native_provider_request_body,
)
from .native_adapters import (
    stream as native_stream,
)
from .provider_capabilities import estimated_prompt_tokens, filter_candidates_by_capability, is_non_chat_model
from .request_metrics import build_layer_deltas, build_optimization_layers
from .route_repair import attempt_verified_efficient_route_repair
from .savings_runtime import (
    VERIFIED_ROUTE_SAVINGS_FLOOR,
    apply_mode_runtime_defaults,
    apply_simple_cache_first_path_for_request,
    complete_routing_error_fallback,
    maybe_apply_alias_savings_route,
    routing_baseline_alias,
)
from .schemas import ByteMessage, ChatRequest
from .session_replay import lookup_response_shortcut
from .single_model_governor import (
    apply_prompt_hints,
    build_evidence_sketch,
    compile_prompt_module,
    conciseness_system_prompt,
    govern_output_payload,
    govern_reasoning_payload,
    model_capability_profile,
    provider_temperature_max,
    verifier_receipts_v3,
)

_sidecar_process: subprocess.Popen[bytes] | None = None
AUTO_ROUTER_SELECTOR = "byte-router/auto"
AUTO_ROUTER_PROFILE = "auto"
AUTO_ROUTER_THRESHOLD = 0.56
COST_FIRST_PRESETS = {"max_savings", "lowest_latency", "maximum"}
WORK_GRAPH_MAX_CLAIMS = 96
WORK_GRAPH_REUSE_STATES = {"verified", "passed"}
_SLO_LOCK = asyncio.Lock()
_SLO_INFLIGHT: dict[str, dict[str, Any]] = {}
_STREAM_INFLIGHT: dict[str, dict[str, Any]] = {}

def _safe_json_list(value: str | None) -> list[str]:
    try:
        parsed = json.loads(value or "[]")
    except (TypeError, ValueError, json.JSONDecodeError):
        return []
    if not isinstance(parsed, list):
        return []
    return [str(item) for item in parsed if isinstance(item, str | int | float | bool)]

def _message_texts_for_work(messages: list[Any]) -> list[str]:
    texts: list[str] = []
    for message in messages:
        if isinstance(message, str):
            if message.strip():
                texts.append(message)
            continue
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, str):
            if content.strip():
                texts.append(content)
            continue
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(str(item["text"]))
                elif isinstance(item, str):
                    parts.append(item)
            joined = "\n".join(part for part in parts if part.strip())
            if joined:
                texts.append(joined)
    return texts

def _claim_section(claim: ByteClaim) -> str:
    if claim.claim_type == "output_section" and claim.content:
        for line in claim.content.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            heading = re.match(r"^#{1,6}\s+(.+)$", stripped)
            label = heading.group(1).strip() if heading else stripped
            return label[:120]
        return f"section:{claim.content_digest[:16]}"
    if claim.claim_type in {"signature", "decision"} and claim.content:
        return claim.content[:120]
    return claim.claim_type

def _build_work_fingerprint(
    *,
    claims: list[ByteClaim],
    intent_class: str,
    output_contract: str,
    alias_name: str,
    model_ref: str,
) -> ByteWorkFingerprint:
    determinant_hashes = sorted(
        c.content_digest
        for c in claims
        if c.claim_type in {"constraint", "fact", "evidence", "signature"}
    )
    identity = build_work_identity(
        messages=[
            {"role": "user", "content": "\n".join(claim.content for claim in claims if claim.content)}
        ],
        intent_class=intent_class,
        output_contract=output_contract,
        alias_name=alias_name,
        model_ref=model_ref,
    )
    return ByteWorkFingerprint(
        intent_hash=str(identity.get("work_class_hash") or ""),
        constraint_hashes=determinant_hashes,
        output_contract_hash=str(identity.get("output_contract_hash") or prompt_hash(output_contract or intent_class, length=32)),
        model_ref=model_ref,
        alias=alias_name,
    )

def _row_to_work_claim(row: ByteWorkClaim) -> ByteClaim:
    return ByteClaim(
        claim_id=row.claim_id,
        claim_type=row.claim_type,
        content_digest=row.content_digest,
        source_messages=_safe_json_list(row.source_messages_json),
        determinants=_safe_json_list(row.determinants_json),
        output_contract=row.output_contract or "",
        created_at=str(row.created_at),
        content=str(getattr(row, "content_text", "") or ""),
        reuse_count=int(row.reuse_count or 0),
        last_verified_at=str(row.last_verified_at or ""),
    )

def _dedupe_claims(claims: list[ByteClaim]) -> list[ByteClaim]:
    seen: set[str] = set()
    result: list[ByteClaim] = []
    for claim in claims:
        key = f"{claim.claim_type}:{claim.claim_id}"
        if key in seen:
            continue
        seen.add(key)
        result.append(claim)
    return result

_OUTPUT_SECTION_RE = re.compile(r"(?m)^(#{1,6})\s+(.+?)\s*$")

def _split_output_sections(content: str) -> list[tuple[str, str]]:
    text = (content or "").strip()
    if not text:
        return []
    matches = list(_OUTPUT_SECTION_RE.finditer(text))
    if not matches:
        return [("Answer", text)]
    sections: list[tuple[str, str]] = []
    for index, match in enumerate(matches):
        start = match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        label = match.group(2).strip() or f"Section {index + 1}"
        section_text = text[start:end].strip()
        if section_text:
            sections.append((label, section_text))
    return sections or [("Answer", text)]

def _extract_output_section_claims(
    output_content: str,
    *,
    intent_class: str,
    output_contract: str,
    determinant_hashes: list[str] | None = None,
) -> list[ByteClaim]:
    now = datetime.now(UTC).isoformat()
    source_hash = prompt_hash(output_content or "", length=32)
    claims: list[ByteClaim] = []
    for index, (_label, section_text) in enumerate(_split_output_sections(output_content)):
        claim = build_claim(
            section_text,
            "output_section",
            [source_hash, f"section:{index}"],
            output_contract or intent_class,
            now,
        )
        claim.determinants = list(determinant_hashes or [])
        claims.append(claim)
    return claims

def _determinants_match(macro: ByteAnswerMacro | None, determinant_hashes: list[str]) -> bool:
    if macro is None:
        return False
    stored = sorted(_safe_json_list(getattr(macro, "determinant_hashes_json", None)))
    current = sorted(str(item) for item in determinant_hashes if str(item))
    return stored == current

def _assemble_verified_sections(
    rows: list[ByteWorkClaim],
    macro: ByteAnswerMacro | None,
    determinant_hashes: list[str],
) -> tuple[str, list[ByteWorkClaim]]:
    if not _determinants_match(macro, determinant_hashes):
        return "", []
    section_rows = [
        row
        for row in rows
        if str(row.claim_type or "") == "output_section"
        and str(row.verified_state or "") in WORK_GRAPH_REUSE_STATES
        and str(row.content_text or "").strip()
    ]
    if not section_rows:
        return "", []
    newest_by_key: dict[str, ByteWorkClaim] = {}
    for row in sorted(section_rows, key=lambda item: int(item.id or 0), reverse=True):
        key = str(row.output_section or row.claim_id)
        newest_by_key.setdefault(key, row)
    ordered: list[ByteWorkClaim] = []
    ordered_ids: set[int] = set()
    section_order = _safe_json_list(getattr(macro, "section_order_json", None) if macro is not None else None)
    for key in section_order:
        row = newest_by_key.get(str(key))
        row_id = int(row.id or 0) if row is not None else 0
        if row is not None and row_id not in ordered_ids:
            ordered.append(row)
            ordered_ids.add(row_id)
    if not ordered:
        ordered = sorted(newest_by_key.values(), key=lambda item: int(item.id or 0))
    if section_order and len(ordered) < len([item for item in section_order if str(item).strip()]):
        return "", []
    content = "\n\n".join(str(row.content_text or "").strip() for row in ordered if str(row.content_text or "").strip()).strip()
    return content, ordered

def _mark_section_reuse(
    optimizations: dict[str, Any],
    *,
    content: str,
    rows: list[ByteWorkClaim],
    prompt_tokens: int,
    alias: ByteAlias,
) -> None:
    if not content.strip() or not rows:
        return
    now = datetime.now(UTC)
    for row in rows:
        row.reuse_count = int(row.reuse_count or 0) + 1
        row.last_hit_at = now
    output_tokens = approx_tokens(content)
    projected_cost = -(
        (prompt_tokens * float(alias.input_price_per_million or 0.0))
        + (output_tokens * float(alias.output_price_per_million or 0.0))
    ) / 1_000_000.0
    projected_latency = -max(25, prompt_tokens * 2 + output_tokens)
    optimizations.update(
        {
            "section_reuse_content": content,
            "section_reuse_prompt_tokens": prompt_tokens,
            "section_reuse_output_tokens": output_tokens,
            "section_reuse_count": max((int(r.reuse_count or 0) for r in rows), default=1),
            "work_graph_status": "section_reuse",
            "claims_reused": len(rows),
            "claims_invalidated": 0,
            "delta_only_tokens": 0,
            "triad_state": "candidate",
            "triad_mode": "section_reuse",
            "triad_reason": "verified sections assembled locally",
            "accuracy_state": "verified",
            "cost_state": "lower",
            "latency_state": "lower",
            "projected_tokens_saved": prompt_tokens + output_tokens,
            "projected_cost_delta_usd": projected_cost,
            "projected_latency_delta_ms": projected_latency,
            "byte_added_tokens": 0,
            "verification_status": "verified",
            "decision_reason": "verified sections assembled locally",
        }
    )

def _reuse_manifest(claims: list[ByteClaim], required_work: list[str]) -> str:
    lines = [
        "Verified sections below are final. Do not regenerate or paraphrase them.",
        "Only produce the sections listed under 'Regenerate' below.",
    ]
    for claim in claims[:32]:
        content = (claim.content or claim.claim_id).strip()
        if len(content) > 600:
            content = content[:597].rstrip() + "..."
        lines.append(f"- {claim.claim_type}: {content}")
    if required_work:
        lines.append("Regenerate only this missing or invalidated work:")
        for item in required_work[:32]:
            lines.append(f"- {item}")
    return "\n".join(lines)

async def _claim_cascade_state(session: AsyncSession, org_id: int) -> dict[str, Any]:
    result = await session.execute(
        select(ByteAlias)
        .where(ByteAlias.org_id == org_id)
        .where(ByteAlias.enabled.is_(True))
        .where(ByteAlias.input_price_per_million > 0)
        .where(ByteAlias.output_price_per_million > 0)
    )
    aliases = list(result.scalars().all())
    if not aliases:
        return {"active": False, "status": "no_alias", "alias_count": 0, "reason": "no priced alias"}
    return {"active": True, "status": "ready", "alias_count": len(aliases), "reason": "claim reuse ready"}

def _apply_triad_plan(optimizations: dict[str, Any], decision: ByteTriadDecision) -> None:
    public = decision.public_dict()
    optimizations.update(public)
    optimizations["triad_decision"] = decision
    optimizations["work_class_hash"] = decision.evidence.work_class_hash
    optimizations["work_graph_fingerprint"] = decision.evidence.work_class_hash
    optimizations["work_output_contract_hash"] = decision.evidence.output_contract_hash
    if decision.state == "baseline":
        return
    if decision.state == "no_opportunity":
        for key in RETIRED_OPTIMIZATION_KEYS:
            optimizations[key] = False
        optimizations["work_graph"] = bool(optimizations.get("section_reuse") and optimizations.get("work_graph"))
        optimizations["answer_change_detector"] = bool(optimizations.get("section_reuse") and optimizations.get("answer_change_detector"))
        optimizations["deterministic_verifier"] = bool(optimizations.get("section_reuse") and optimizations.get("deterministic_verifier"))
        optimizations["decision_reason"] = decision.reason
        return
    controlled = (
        "context_reuse",
        "work_graph",
        "answer_change_detector",
        "claim_level_cascade",
        "deterministic_verifier",
        "context_distill",
        "output_bound",
        "runtime_evidence",
        "multi_model_routing",
    )
    if decision.mode not in {"passthrough", "full_reuse"}:
        explicit = set(str(item) for item in optimizations.get("explicit_optimization_overrides") or [])
        for key in controlled:
            if key not in decision.layer_plan and key not in explicit:
                optimizations[key] = False
    for key in RETIRED_OPTIMIZATION_KEYS:
        optimizations[key] = False
    for key, enabled in decision.layer_plan.items():
        if key in optimizations:
            optimizations[key] = bool(optimizations.get(key) and enabled)
    if decision.mode in {"section_delta", "output_bound", "context_distill"}:
        optimizations["quality_guard"] = True
    if decision.mode == "section_delta":
        optimizations["work_graph"] = bool(optimizations.get("work_graph", True))
        optimizations["answer_change_detector"] = bool(optimizations.get("answer_change_detector", True))
    optimizations["decision_reason"] = decision.reason

async def _triad_learned_overhead_ms(session: AsyncSession, org_id: int, alias_name: str) -> int:
    result = await session.execute(
        select(ByteRequest.byte_overhead_ms)
        .where(ByteRequest.org_id == org_id)
        .where(ByteRequest.selected_alias == alias_name)
        .where(ByteRequest.byte_overhead_ms > 0)
        .order_by(ByteRequest.id.desc())
        .limit(20)
    )
    values = [int(value or 0) for value in result.scalars().all() if int(value or 0) > 0]
    if not values:
        return 8
    return max(4, min(250, int(sum(values) / len(values))))

async def _triad_certificates(session: AsyncSession, org_id: int, alias_name: str, surface: str, work_class_hash: str = "") -> dict[str, TriadCertificate]:
    result = await session.execute(
        select(ByteTriadLedger)
        .where(ByteTriadLedger.org_id == org_id)
        .where(ByteTriadLedger.alias == alias_name)
        .where(ByteTriadLedger.surface == surface)
        .where(ByteTriadLedger.triad_mode.in_(["section_delta", "context_distill", "output_bound"]))
        .order_by(ByteTriadLedger.id.desc())
        .limit(120)
    )
    all_rows = list(result.scalars().all())
    # Intent-scope: prefer rows whose work_class_hash (intent_class + output_contract derived) matches
    # this request, so a certificate reflects THIS kind of work — a mode certified on easy prompts can't
    # green-light a hard intent. Never-worse: fall back to the full (alias, surface) history per mode
    # whenever the scoped slice is too thin (< 3 rows) to certify on its own, so we never lose a
    # certificate we'd have had before; an empty hash keeps the prior unscoped behaviour exactly.
    scoped_rows = [row for row in all_rows if work_class_hash and str(row.work_class_hash or "") == work_class_hash]
    by_mode: dict[str, list[ByteTriadLedger]] = {}
    scoped_by_mode: dict[str, list[ByteTriadLedger]] = {}
    for row in all_rows:
        by_mode.setdefault(str(row.triad_mode or ""), []).append(row)
    for row in scoped_rows:
        scoped_by_mode.setdefault(str(row.triad_mode or ""), []).append(row)
    certificates: dict[str, TriadCertificate] = {}
    for mode in ("section_delta", "context_distill", "output_bound"):
        scoped = scoped_by_mode.get(mode, [])
        rows = (scoped if len(scoped) >= 3 else by_mode.get(mode, []))[:40]
        wins = [row for row in rows if bool(row.triad_win)]
        blocked = [row for row in rows if str(row.triad_state or "") in {"fallback", "blocked"}]
        certified = len(wins) >= 3 and not blocked[:3]
        avg_cost = sum(float(row.actual_cost_delta_usd or 0.0) for row in wins) / len(wins) if wins else 0.0
        avg_latency = int(sum(int(row.actual_latency_delta_ms or 0) for row in wins) / len(wins)) if wins else 0
        avg_tokens = int(sum(int(row.actual_tokens_saved or 0) for row in wins) / len(wins)) if wins else 0
        accuracy_states = {str(row.accuracy_state or "") for row in wins}
        certificates[mode] = TriadCertificate(
            mode=mode,
            certified=certified and avg_cost < 0 and avg_latency < 0 and avg_tokens > 0,
            sample_count=len(rows),
            win_count=len(wins),
            accuracy_state="verified" if "verified" in accuracy_states else "held" if wins else "not_measured",
            avg_cost_delta_usd=avg_cost,
            avg_latency_delta_ms=avg_latency,
            avg_tokens_saved=avg_tokens,
            reason="certified from recent Byte wins" if certified else "needs calibration",
        )
    return certificates

async def _verified_claim_count(session: AsyncSession, org_id: int, alias_name: str, work_class_hash: str) -> int:
    if not work_class_hash:
        return 0
    result = await session.execute(
        select(func.count(ByteWorkClaim.id))
        .where(ByteWorkClaim.org_id == org_id)
        .where(ByteWorkClaim.alias == alias_name)
        .where(ByteWorkClaim.work_fingerprint == work_class_hash)
        .where(ByteWorkClaim.verified_state.in_(list(WORK_GRAPH_REUSE_STATES)))
    )
    return int(result.scalar_one() or 0)

def _verification_state(results: list[Any] | None) -> tuple[str, float]:
    if not results:
        return "not_checked", 0.0
    failed = [item for item in results if not bool(getattr(item, "passed", False))]
    if failed:
        score = min(float(getattr(item, "score", 0.0) or 0.0) for item in failed)
        return "failed", score
    score = sum(float(getattr(item, "score", 0.0) or 0.0) for item in results) / max(1, len(results))
    return "verified", score

async def ensure_org(session: AsyncSession) -> Organization:
    result = await session.execute(select(Organization).order_by(Organization.id).limit(1))
    org = result.scalar_one_or_none()
    if org:
        return org
    org = Organization(name="Byte Workspace")
    session.add(org)
    await session.commit()
    await session.refresh(org)
    return org

async def ensure_optimization_settings(session: AsyncSession, org_id: int | None = None) -> ByteOptimizationSettings:
    org = await ensure_org(session) if org_id is None else None
    selected_org_id = org.id if org is not None else int(org_id)
    result = await session.execute(select(ByteOptimizationSettings).where(ByteOptimizationSettings.org_id == selected_org_id))
    settings = result.scalar_one_or_none()
    if settings:
        _apply_retired_settings_defaults(settings)
        if bool(getattr(settings, "section_reuse_enabled", True)):
            settings.work_graph_enabled = True
            settings.answer_change_detector_enabled = True
            settings.deterministic_verifier_enabled = True
            settings.quality_guard_enabled = True
        if bool(getattr(settings, "context_distill_enabled", True)) or bool(getattr(settings, "output_bound_enabled", True)):
            settings.deterministic_verifier_enabled = True
            settings.quality_guard_enabled = True
        if bool(getattr(settings, "rag_budget_controller_enabled", True)) or bool(getattr(settings, "tool_contract_gate_enabled", True)):
            settings.quality_guard_enabled = True
        if bool(getattr(settings, "runtime_evidence_enabled", True)):
            settings.context_reuse_enabled = True
            settings.provider_cache_signals_enabled = True
            settings.native_outcomes_enabled = True
            settings.prefix_cache_enabled = True
        if bool(getattr(settings, "gateway_slo_scheduler_enabled", True)):
            settings.provider_fallback_enabled = True
        settings.updated_at = datetime.now(UTC)
        await session.commit()
        await session.refresh(settings)
        return settings
    settings = ByteOptimizationSettings(
        org_id=selected_org_id,
        managed_sandbox_enabled=True,
        compression_enabled=True,
        code_context_optimizer_enabled=False,
        deep_context_enabled=False,
        step_reuse_enabled=False,
        dictionary_compression_enabled=False,
        code_delta_enabled=True,
        tool_contract_enabled=True,
        output_contract_enabled=True,
        section_reuse_enabled=True,
        context_distill_enabled=True,
        rag_budget_controller_enabled=True,
        rag_reranker_enabled=True,
        tool_contract_gate_enabled=True,
        output_bound_enabled=True,
        repair_not_retry_enabled=True,
        gateway_slo_scheduler_enabled=True,
        batch_offline_enabled=True,
        runtime_evidence_enabled=True,
        multi_model_routing_enabled=True,
        reasoning_budget_gate_enabled=True,
        prediction_prepared_tokens_enabled=True,
        claim_level_cascade_enabled=True,
        provider_payload_compiler_enabled=True,
        session_memory_enabled=True,
        verifier_receipts_v2_enabled=True,
        streaming_coalescing_enabled=True,
        tool_result_cache_enabled=True,
        adaptive_calibration_enabled=True,
        capability_route_planner_enabled=True,
        output_contract_compiler_enabled=True,
        reasoning_governor_enabled=True,
        typed_context_enabled=True,
        work_graph_enabled=True,
        answer_change_detector_enabled=True,
        deterministic_verifier_enabled=True,
    )
    session.add(settings)
    await session.commit()
    await session.refresh(settings)
    return settings

def _proof_setting_enabled(settings: ByteOptimizationSettings, key: str) -> bool:
    fields = PROOF_OPTIMIZATION_FIELDS.get(key)
    if not fields:
        return False
    return all(bool(getattr(settings, field, False)) for field in fields)

def _apply_retired_settings_defaults(settings: ByteOptimizationSettings) -> None:
    for key in RETIRED_OPTIMIZATION_KEYS:
        field = OPTIMIZATION_FIELDS.get(key)
        if field:
            setattr(settings, field, False)

def _apply_virtual_proof_setting(settings: ByteOptimizationSettings, key: str, enabled: bool) -> None:
    for field in PROOF_OPTIMIZATION_FIELDS.get(key, ()):
        setattr(settings, field, bool(enabled))
    if key == "verified_reuse":
        settings.verified_reuse_enabled = bool(enabled)
        settings.response_cache_enabled = bool(enabled)
        settings.semantic_reuse_enabled = bool(enabled)
    elif key == "section_reuse" and enabled:
        settings.work_graph_enabled = True
        settings.answer_change_detector_enabled = True
        settings.deterministic_verifier_enabled = True
        settings.quality_guard_enabled = True
    elif key in {"context_distill", "output_bound"} and enabled:
        settings.deterministic_verifier_enabled = True
        settings.quality_guard_enabled = True
    elif key in {"rag_budget_controller", "tool_contract_gate"} and enabled:
        settings.quality_guard_enabled = True
    elif key == "repair_not_retry" and enabled:
        settings.deterministic_verifier_enabled = True
        settings.quality_guard_enabled = True
    elif key == "gateway_slo_scheduler" and enabled:
        settings.provider_fallback_enabled = True
    elif key == "savings_ledger":
        settings.runtime_evidence_enabled = bool(enabled)
    elif key == "runtime_evidence":
        settings.context_reuse_enabled = bool(enabled)
        settings.provider_cache_signals_enabled = bool(enabled)
        settings.native_outcomes_enabled = bool(enabled)
        settings.prefix_cache_enabled = bool(enabled)
    elif key == "multi_model_routing":
        settings.routing_enabled = bool(enabled)
        settings.claim_level_cascade_enabled = bool(enabled)
    elif key == "reasoning_budget_gate":
        settings.reasoning_governor_enabled = bool(enabled)
    elif key == "prediction_prepared_tokens":
        settings.code_delta_enabled = bool(enabled)

def optimization_settings_public(settings: ByteOptimizationSettings) -> dict[str, Any]:
    sandbox_url = _decrypt_or_empty(settings.managed_sandbox_url_cipher)
    cache_mode = str(getattr(settings, "cache_mode", "hybrid") or "hybrid")
    if cache_mode not in CACHE_MODES:
        cache_mode = "hybrid"
    return {
        "default_mode": settings.default_mode,
        "cache_mode": cache_mode,
        "routing": bool(settings.routing_enabled),
        "router_learned": bool(getattr(settings, "router_learned_enabled", True)),
        "router_cascade": bool(getattr(settings, "router_cascade_enabled", True)),
        "router_bandit": bool(getattr(settings, "router_bandit_enabled", True)),
        "router_nway": bool(getattr(settings, "router_nway_enabled", True)),
        "router_knn": bool(getattr(settings, "router_knn_enabled", True)),
        "compression": bool(getattr(settings, "compression_enabled", True)),
        # Byte Compressor / Reranker learned (C3/R3) + local-ONNX (C4/R4) layers — per-org opt-out.
        "compressor_learned": bool(getattr(settings, "compressor_learned_enabled", True)),
        "rag_reranker_learned": bool(getattr(settings, "rag_reranker_learned_enabled", True)),
        "compressor_pruner": bool(getattr(settings, "compressor_pruner_enabled", True)),
        "rag_cross_encoder": bool(getattr(settings, "rag_cross_encoder_enabled", True)),
        # Learned gate-phase per-org opt-outs (default on; the env mode is the operator ceiling).
        # Exposed here so the admin UI and the CLI can actually show + toggle them per org.
        "reasoning_learned": bool(getattr(settings, "reasoning_learned_enabled", True)),
        "verifier_confidence_learned": bool(getattr(settings, "verifier_confidence_learned_enabled", True)),
        "answer_change_learned": bool(getattr(settings, "answer_change_learned_enabled", True)),
        "triad_learned": bool(getattr(settings, "triad_learned_enabled", True)),
        "adaptive_temperature": bool(getattr(settings, "adaptive_temperature_enabled", True)),
        "self_consistency": bool(getattr(settings, "self_consistency_enabled", True)),
        # Media/AV layer org toggles (the media page PATCHes the same columns) + the arbitrage
        # viability gate, surfaced so every org setting is visible and controllable everywhere.
        "voice_silence_gate": bool(getattr(settings, "voice_silence_gate_enabled", True)),
        "voice_segment_reuse": bool(getattr(settings, "voice_segment_reuse_enabled", True)),
        "voice_embed_rag": bool(getattr(settings, "voice_embed_rag_enabled", True)),
        "voice_rescore": bool(getattr(settings, "voice_rescore_enabled", True)),
        "voice_confidence_gate": bool(getattr(settings, "voice_confidence_gate_enabled", True)),
        "video_scene_segmenter": bool(getattr(settings, "video_scene_segmenter_enabled", True)),
        "video_chapter_index": bool(getattr(settings, "video_chapter_index_enabled", True)),
        "video_keyframe_gate": bool(getattr(settings, "video_keyframe_gate_enabled", True)),
        "video_transcript_router": bool(getattr(settings, "video_transcript_router_enabled", True)),
        "video_token_compactor": bool(getattr(settings, "video_token_compactor_enabled", True)),
        "av_provider_arbitrage": bool(getattr(settings, "av_provider_arbitrage_enabled", True)),
        "av_dominance_probe": bool(getattr(settings, "av_dominance_probe_enabled", True)),
        "provider_arbitrage_viability": bool(getattr(settings, "provider_arbitrage_viability_enabled", True)),
        "context_reuse": bool(settings.context_reuse_enabled),
        "provider_cache_signals": bool(settings.provider_cache_signals_enabled),
        "native_outcomes": bool(settings.native_outcomes_enabled),
        "provider_fallback": bool(settings.provider_fallback_enabled),
        "managed_sandbox": bool(settings.managed_sandbox_enabled),
        "managed_sandbox_configured": bool(sandbox_url or get_settings().sandbox_url or _local_sandbox_runtimes()),
        "code_context_optimizer": False,
        "quality_guard": bool(settings.quality_guard_enabled),
        "prefix_cache": bool(getattr(settings, "prefix_cache_enabled", True)),
        "response_cache": bool(getattr(settings, "response_cache_enabled", True)),
        "semantic_reuse": bool(getattr(settings, "semantic_reuse_enabled", True)),
        "verified_reuse": bool(getattr(settings, "verified_reuse_enabled", True) and (getattr(settings, "response_cache_enabled", True) or getattr(settings, "semantic_reuse_enabled", True))),
        "step_reuse": False,
        "dictionary_compression": False,
        "deep_context": False,
        "code_delta": bool(getattr(settings, "code_delta_enabled", True)),
        "tool_contract": bool(getattr(settings, "tool_contract_enabled", True)),
        "output_contract": bool(getattr(settings, "output_contract_enabled", True)),
        "work_graph": bool(getattr(settings, "work_graph_enabled", True)),
        "answer_change_detector": bool(getattr(settings, "answer_change_detector_enabled", True)),
        "claim_level_cascade": bool(getattr(settings, "claim_level_cascade_enabled", False)),
        "deterministic_verifier": bool(getattr(settings, "deterministic_verifier_enabled", True)),
        "reasoning_governor": bool(getattr(settings, "reasoning_governor_enabled", True)),
        "typed_context": bool(getattr(settings, "typed_context_enabled", True)),
        "section_reuse": _proof_setting_enabled(settings, "section_reuse"),
        "context_distill": _proof_setting_enabled(settings, "context_distill"),
        "rag_budget_controller": _proof_setting_enabled(settings, "rag_budget_controller"),
        "rag_reranker": _proof_setting_enabled(settings, "rag_reranker"),
        "tool_contract_gate": _proof_setting_enabled(settings, "tool_contract_gate"),
        "output_bound": _proof_setting_enabled(settings, "output_bound"),
        "repair_not_retry": _proof_setting_enabled(settings, "repair_not_retry"),
        "savings_ledger": _proof_setting_enabled(settings, "savings_ledger"),
        "gateway_slo_scheduler": _proof_setting_enabled(settings, "gateway_slo_scheduler"),
        "batch_offline": _proof_setting_enabled(settings, "batch_offline"),
        "runtime_evidence": _proof_setting_enabled(settings, "runtime_evidence"),
        "multi_model_routing": _proof_setting_enabled(settings, "multi_model_routing"),
        "reasoning_budget_gate": _proof_setting_enabled(settings, "reasoning_budget_gate"),
        "prediction_prepared_tokens": _proof_setting_enabled(settings, "prediction_prepared_tokens"),
        "confidence_cascade": _proof_setting_enabled(settings, "multi_model_routing"),
        # Byte Frontier layer org opt-outs (default on; the BYTE_*_MODE env is the operator ceiling).
        "answer_salvage": bool(getattr(settings, "answer_salvage_enabled", True)),
        "virtual_toolspace": bool(getattr(settings, "virtual_toolspace_enabled", True)),
        "prefix_forge": bool(getattr(settings, "prefix_forge_enabled", True)),
        "loop_sentinel": bool(getattr(settings, "loop_sentinel_enabled", True)),
        "loop_short_circuit": bool(getattr(settings, "loop_short_circuit_enabled", True)),
        "conversation_futures": bool(getattr(settings, "conversation_futures_enabled", True)),
        "exchange_composer": bool(getattr(settings, "exchange_composer_enabled", True)),
        "provider_payload_compiler": bool(getattr(settings, "provider_payload_compiler_enabled", True)),
        "session_memory": bool(getattr(settings, "session_memory_enabled", True)),
        "verifier_receipts_v2": bool(getattr(settings, "verifier_receipts_v2_enabled", True)),
        "streaming_coalescing": bool(getattr(settings, "streaming_coalescing_enabled", True)),
        "tool_result_cache": bool(getattr(settings, "tool_result_cache_enabled", True)),
        "adaptive_calibration": bool(getattr(settings, "adaptive_calibration_enabled", True)),
        "capability_route_planner": bool(getattr(settings, "capability_route_planner_enabled", True)),
        "output_contract_compiler": bool(getattr(settings, "output_contract_compiler_enabled", True)),
    }

def _known_optimization_patch_keys() -> set[str]:
    """Every key PATCH /api/v1/optimizations accepts: the org settings map, the virtual proof
    layers, the virtual aliases, and the two string modes. Single source of truth so the API,
    the admin UI, and the CLI can never drift from the backing fields again."""
    return (
        {"default_mode", "cache_mode", "verified_reuse", "confidence_cascade"}
        | set(OPTIMIZATION_FIELDS)
        | set(PROOF_OPTIMIZATION_FIELDS)
    )


async def update_optimization_settings(session: AsyncSession, org_id: int, values: dict[str, Any]) -> ByteOptimizationSettings:
    # A settings write invalidates the Exchange's memoized composition plans for the org.
    _bump_exchange_settings_version(org_id)
    settings = await ensure_optimization_settings(session, org_id)
    values = translate_legacy_flags(values)
    known = _known_optimization_patch_keys()
    for key, value in values.items():
        if key not in known:
            raise ValueError(f"BYTE_OPTIMIZATION_KEY_UNKNOWN:{key}")
        if value is None:
            continue
        if key in {"default_mode", "cache_mode"}:
            if not isinstance(value, str):
                raise ValueError(f"BYTE_OPTIMIZATION_VALUE_INVALID:{key}")
        elif not isinstance(value, bool):
            raise ValueError(f"BYTE_OPTIMIZATION_VALUE_INVALID:{key}")
    mode = values.get("default_mode")
    if mode is not None:
        if str(mode) not in OPTIMIZATION_MODES:
            raise ValueError("BYTE_OPTIMIZATION_MODE_INVALID")
        settings.default_mode = str(mode)
        apply_mode_runtime_defaults(settings, settings.default_mode)
    cache_mode = values.get("cache_mode")
    if cache_mode is not None:
        if str(cache_mode) not in CACHE_MODES:
            raise ValueError("BYTE_CACHE_MODE_INVALID")
        settings.cache_mode = str(cache_mode)
    for key in PROOF_OPTIMIZATION_FIELDS:
        if key in values and values[key] is not None:
            _apply_virtual_proof_setting(settings, key, bool(values[key]))
    if "verified_reuse" in values and values["verified_reuse"] is not None:
        _apply_virtual_proof_setting(settings, "verified_reuse", bool(values["verified_reuse"]))
    if "confidence_cascade" in values and values["confidence_cascade"] is not None:
        # confidence_cascade is surfaced as its own read in the public payload but is backed by
        # the multi_model_routing proof layer; PATCHing it must mutate the same backing fields.
        _apply_virtual_proof_setting(settings, "multi_model_routing", bool(values["confidence_cascade"]))
    for key, field in OPTIMIZATION_FIELDS.items():
        if key in values and values[key] is not None:
            if key in RETIRED_OPTIMIZATION_KEYS:
                setattr(settings, field, False)
                continue
            setattr(settings, field, bool(values[key]))
            # Downward cascades: turning a prerequisite OFF must also turn off every dependent
            # layer that ensure_optimization_settings() heals upward, or the heal silently
            # reverts the toggle on the next read and the org's setting never sticks.
            if key in {"work_graph", "answer_change_detector", "deterministic_verifier", "quality_guard"} and not bool(values[key]):
                settings.section_reuse_enabled = False
            if key in {"deterministic_verifier", "quality_guard"} and not bool(values[key]):
                settings.context_distill_enabled = False
                settings.output_bound_enabled = False
            if key == "quality_guard" and not bool(values[key]):
                settings.rag_budget_controller_enabled = False
                settings.tool_contract_gate_enabled = False
            if key == "provider_fallback" and not bool(values[key]):
                settings.gateway_slo_scheduler_enabled = False
            if key in {"context_reuse", "provider_cache_signals", "native_outcomes", "prefix_cache"} and not bool(values[key]):
                settings.runtime_evidence_enabled = False
            if key in {"routing", "claim_level_cascade"} and not bool(values[key]):
                settings.multi_model_routing_enabled = False
            for alias_key in OPTIMIZATION_ALIASES.get(key, ()):
                alias_field = OPTIMIZATION_FIELDS.get(alias_key)
                if alias_field:
                    setattr(settings, alias_field, bool(values[key]))
    _apply_retired_settings_defaults(settings)
    settings.updated_at = datetime.now(UTC)
    await session.commit()
    await session.refresh(settings)
    return settings

def optimization_flag(settings: ByteOptimizationSettings, key: str, request: ChatRequest | None = None) -> bool:
    if key in RETIRED_OPTIMIZATION_KEYS:
        return False
    if key in PROOF_OPTIMIZATION_FIELDS:
        enabled = _proof_setting_enabled(settings, key)
        overrides = getattr(request, "optimization_overrides", None)
        if overrides is not None:
            value = getattr(overrides, key, None)
            if value is not None:
                enabled = bool(value)
        return enabled
    field = OPTIMIZATION_FIELDS[key]
    enabled = bool(getattr(settings, field))
    overrides = getattr(request, "optimization_overrides", None)
    if overrides is not None:
        value = getattr(overrides, key, None)
        if value is not None:
            enabled = bool(value)
    return enabled

def optimization_preset(settings: ByteOptimizationSettings, request: ChatRequest | None = None) -> str:
    overrides = getattr(request, "optimization_overrides", None)
    preset = getattr(overrides, "preset", None) if overrides is not None else None
    selected = str(preset or settings.default_mode or "balanced")
    return selected if selected in OPTIMIZATION_MODES else "balanced"

def optimization_cache_mode(settings: ByteOptimizationSettings, request: ChatRequest | None = None) -> str:
    overrides = getattr(request, "optimization_overrides", None)
    requested = getattr(overrides, "cache_mode", None) if overrides is not None else None
    selected = str(requested or getattr(settings, "cache_mode", "hybrid") or "hybrid")
    return selected if selected in CACHE_MODES else "hybrid"

def optimization_flags(settings: ByteOptimizationSettings, request: ChatRequest | None = None) -> dict[str, Any]:
    preset = optimization_preset(settings, request)
    flags = optimization_settings_public(settings)
    for key in OPTIMIZATION_FIELDS:
        flags[key] = optimization_flag(settings, key, request)
    for key in PROOF_OPTIMIZATION_FIELDS:
        flags[key] = optimization_flag(settings, key, request)
    overrides = getattr(request, "optimization_overrides", None) if request else None
    if overrides is not None:
        for legacy_key, canonical_key in OPTIMIZATION_LEGACY_MAP.items():
            value = getattr(overrides, legacy_key, None)
            if value is not None:
                flags[canonical_key] = bool(value)
    flags["preset"] = preset
    flags["cache_mode"] = optimization_cache_mode(settings, request)
    if preset in {"balanced", "max_savings", "lowest_latency", "reliability_first", "maximum"}:
        for key in (
            "prefix_cache",
            "verified_reuse",
            "response_cache",
            "semantic_reuse",
            "quality_guard",
            "section_reuse",
            "rag_budget_controller",
            "tool_contract_gate",
            "runtime_evidence",
            "savings_ledger",
            "gateway_slo_scheduler",
        ):
            if key in PROOF_OPTIMIZATION_FIELDS:
                flags[key] = _proof_setting_enabled(settings, key)
            elif getattr(settings, OPTIMIZATION_FIELDS[key], True):
                flags[key] = True
    if preset in {"max_savings", "lowest_latency", "maximum"}:
        for key in (
            "context_reuse",
            "provider_cache_signals",
            "native_outcomes",
            "quality_guard",
            "prefix_cache",
            "verified_reuse",
            "response_cache",
            "semantic_reuse",
            "section_reuse",
            "context_distill",
            "rag_budget_controller",
            "tool_contract_gate",
            "output_bound",
            "repair_not_retry",
            "savings_ledger",
            "gateway_slo_scheduler",
            "batch_offline",
            "runtime_evidence",
        ):
            if key in PROOF_OPTIMIZATION_FIELDS:
                flags[key] = _proof_setting_enabled(settings, key)
            elif getattr(settings, OPTIMIZATION_FIELDS[key], True):
                flags[key] = True
        if preset in {"max_savings", "maximum"} and getattr(settings, "provider_fallback_enabled", False):
            flags["provider_fallback"] = True
        if preset == "lowest_latency":
            flags["cache_mode"] = "hybrid"
    if preset == "reliability_first":
        flags["cache_mode"] = "normal"
        flags["semantic_reuse"] = False
        flags["claim_level_cascade"] = False
        for key in (
            "quality_guard",
            "deterministic_verifier",
            "work_graph",
            "answer_change_detector",
            "provider_fallback",
            "section_reuse",
            "repair_not_retry",
            "savings_ledger",
            "gateway_slo_scheduler",
        ):
            if key in PROOF_OPTIMIZATION_FIELDS:
                flags[key] = _proof_setting_enabled(settings, key)
            elif key in OPTIMIZATION_FIELDS and getattr(settings, OPTIMIZATION_FIELDS[key], True):
                flags[key] = True
    if not flags.get("verified_reuse", True):
        flags["response_cache"] = False
        flags["semantic_reuse"] = False
    flags["verified_reuse"] = bool(flags.get("verified_reuse", True) and (flags.get("response_cache") or flags.get("semantic_reuse")))
    flags["work_graph"] = bool(flags.get("section_reuse") and flags.get("work_graph"))
    flags["answer_change_detector"] = bool(flags.get("section_reuse") and flags.get("answer_change_detector"))
    flags["deterministic_verifier"] = bool((flags.get("section_reuse") or flags.get("context_distill") or flags.get("output_bound") or flags.get("repair_not_retry")) and flags.get("deterministic_verifier"))
    flags["claim_level_cascade"] = bool(flags.get("multi_model_routing") and flags.get("claim_level_cascade"))
    flags["reasoning_budget_gate"] = bool(flags.get("reasoning_budget_gate"))
    flags["prediction_prepared_tokens"] = bool(flags.get("prediction_prepared_tokens"))
    for key in RETIRED_OPTIMIZATION_KEYS:
        flags[key] = False
    return flags

async def audit(
    session: AsyncSession,
    action: str,
    target: str = "",
    *,
    actor: Any = None,
    org_id: int | None = None,
    request: Any = None,
    status: str = "ok",
    error_code: str = "",
    detail: dict[str, Any] | None = None,
) -> None:
    """Append an immutable audit row. Captures actor + request context when provided;
    keyword args are optional so the many internal positional callers are unchanged."""
    if org_id is not None:
        resolved_org = org_id
    elif actor is not None and getattr(actor, "org_id", None) is not None:
        resolved_org = actor.org_id
    else:
        resolved_org = (await ensure_org(session)).id
    ip = ""
    user_agent = ""
    method = ""
    path = ""
    if request is not None:
        client = getattr(request, "client", None)
        ip = getattr(client, "host", "") or ""
        try:
            user_agent = (request.headers.get("user-agent") or "")[:320]
            method = request.method
            path = request.url.path
        except AttributeError:
            pass
    session.add(
        ByteAuditEvent(
            org_id=resolved_org,
            action=action,
            target=(target or "")[:160],
            user_id=(getattr(actor, "id", "") or "") if actor is not None else "",
            actor_email=(getattr(actor, "email", "") or "") if actor is not None else "",
            ip_address=ip[:64],
            user_agent=user_agent,
            method=method[:10],
            path=path[:240],
            status=status[:20],
            error_code=error_code[:80],
            detail_json=(json.dumps(detail, default=str)[:4000] if detail else ""),
        )
    )
    await session.commit()

async def ensure_engine_alias(session: AsyncSession) -> ByteAlias | None:
    if not engine_configured():
        return None
    alias_name = engine_alias()
    if not alias_name:
        return None
    org = await ensure_org(session)
    endpoint_label = "Byte Engine Native"
    secret_key = get_settings().engine_api_key
    result = await session.execute(
        select(ByteEndpoint).where(ByteEndpoint.org_id == org.id, ByteEndpoint.label == endpoint_label)
    )
    endpoint = result.scalar_one_or_none()
    if not endpoint:
        endpoint = ByteEndpoint(
            org_id=org.id,
            label=endpoint_label,
            endpoint_cipher=encrypt_text(engine_v1_url()),
            secret_cipher=encrypt_text(secret_key),
            adapter_profile="byte_engine",
            secret_last4=secret_key[-4:] if secret_key else "none",
        )
        session.add(endpoint)
        await session.commit()
        await session.refresh(endpoint)
        await audit(session, "byte.engine.endpoint.ready", endpoint_label)
    else:
        endpoint.endpoint_cipher = encrypt_text(engine_v1_url())
        endpoint.secret_cipher = encrypt_text(secret_key)
        endpoint.adapter_profile = "byte_engine"
        endpoint.secret_last4 = secret_key[-4:] if secret_key else "none"
        endpoint.status = "ready"
        await session.commit()
        await session.refresh(endpoint)

    alias_result = await session.execute(
        select(ByteAlias).where(ByteAlias.org_id == org.id, ByteAlias.alias == alias_name)
    )
    alias = alias_result.scalar_one_or_none()
    if alias:
        alias.endpoint_id = endpoint.id
        alias.model_cipher = encrypt_text(engine_model_ref())
        alias.enabled = True
        await session.commit()
        await session.refresh(alias)
        return alias

    alias = ByteAlias(
        org_id=org.id,
        endpoint_id=endpoint.id,
        alias=alias_name,
        model_cipher=encrypt_text(engine_model_ref()),
        input_price_per_million=0.0,
        output_price_per_million=0.0,
    )
    session.add(alias)
    await session.commit()
    await session.refresh(alias)
    await audit(session, "byte.engine.alias.ready", alias_name)
    return alias

PROVIDER_FALLBACK_BACKEND = "byte_provider"
# Codes that warrant a seamless retry on a different provider/alias. A throttle
# (BYTE_NATIVE_RATE_LIMITED) or an upstream 5xx/empty body can succeed elsewhere;
# a deterministic 4xx (BYTE_NATIVE_BAD_REQUEST) and a rejected key are deliberately
# excluded because they would fail identically on the fallback.
PROVIDER_FALLBACK_RETRYABLE_ERRORS = {"BYTE_NATIVE_UNAVAILABLE", "BYTE_NATIVE_REQUEST_FAILED", "BYTE_NATIVE_RATE_LIMITED", "BYTE_NATIVE_EMPTY_RESPONSE"}

class ByteProviderFallbackError(ByteNativeError):
    def __init__(self, error: ByteNativeError, fallback: dict[str, Any]) -> None:
        # Preserve the enriched diagnostics (upstream status + parsed provider message)
        # so the real reason survives the wrap and reaches the gateway envelope / CLI.
        super().__init__(error.code, error.detail, status=getattr(error, "status", 0), provider_message=getattr(error, "provider_message", ""))
        self.fallback = fallback

def _provider_base_url(value: str, adapter_profile: str) -> str:
    configured = (value or "").strip().rstrip("/")
    return configured or native_default_base_url(adapter_profile)

def _decrypt_or_empty(value: str) -> str:
    if not value:
        return ""
    try:
        return decrypt_text(value)
    except Exception:
        return ""

def _settings_engine_profile() -> dict[str, Any]:
    settings = get_settings()
    model_ref = settings.provider_fallback_model_ref or settings.engine_model_name
    return {
        "slug": settings.provider_fallback_slug or "byte-provider-fallback",
        "label": settings.provider_fallback_label or "Byte Provider Fallback",
        "backend": PROVIDER_FALLBACK_BACKEND,
        "enabled": settings.engine_backend == PROVIDER_FALLBACK_BACKEND,
        "alias": settings.provider_fallback_alias or settings.provider_fallback_slug or "byte-provider-fallback",
        "adapter_profile": normalize_adapter_profile(settings.provider_fallback_adapter_profile),
        "provider_base_url": settings.provider_fallback_base_url,
        "model_ref": model_ref,
        "secret_key": settings.provider_fallback_api_key or settings.engine_api_key,
        "rank": settings.provider_fallback_rank,
        "reason_policy": settings.provider_fallback_reason_policy,
        "preview_token_cap": settings.provider_fallback_preview_token_cap,
        "concurrency_cap": settings.provider_fallback_concurrency_cap,
        "streaming_enabled": True,
        "claim_gate": True,
    }

async def ensure_default_engine_profile(session: AsyncSession, org_id: int | None = None) -> ByteEngineProfile | None:
    defaults = _settings_engine_profile()
    if get_settings().engine_backend == PROVIDER_FALLBACK_BACKEND and not (defaults["model_ref"] and defaults["secret_key"]):
        return None
    if get_settings().engine_backend != PROVIDER_FALLBACK_BACKEND and not defaults["model_ref"]:
        return None
    first_org = await ensure_org(session)
    selected_org_id = int(org_id) if org_id is not None else first_org.id
    if selected_org_id != first_org.id:
        defaults = {**defaults, "slug": org_fallback_slug(selected_org_id, defaults["slug"]), "alias": org_fallback_slug(selected_org_id, defaults["alias"])}
    result = await session.execute(select(ByteEngineProfile).where(ByteEngineProfile.org_id == selected_org_id, ByteEngineProfile.slug == defaults["slug"]))
    profile = result.scalar_one_or_none()
    if profile:
        return profile
    return await create_engine_profile(session, **defaults, org_id=selected_org_id)

async def _sync_engine_endpoint(session: AsyncSession, profile: ByteEngineProfile, model_ref: str, secret_key: str) -> ByteEngineProfile:
    if not profile.auto_alias or not model_ref:
        return profile
    org_id = int(profile.org_id)
    endpoint_label = f"Byte Provider Fallback {profile.slug}"
    endpoint_url = _provider_base_url(profile.provider_base_url, profile.adapter_profile)
    endpoint_result = await session.execute(
        select(ByteEndpoint).where(ByteEndpoint.org_id == org_id, ByteEndpoint.label == endpoint_label)
    )
    endpoint = endpoint_result.scalar_one_or_none()
    if not endpoint:
        endpoint = ByteEndpoint(
            org_id=org_id,
            label=endpoint_label,
            endpoint_cipher=encrypt_text(endpoint_url),
            secret_cipher=encrypt_text(secret_key),
            adapter_profile=normalize_adapter_profile(profile.adapter_profile),
            secret_last4=secret_key[-4:] if len(secret_key) >= 4 else "none",
        )
        session.add(endpoint)
        await session.commit()
        await session.refresh(endpoint)
    else:
        endpoint.endpoint_cipher = encrypt_text(endpoint_url)
        endpoint.secret_cipher = encrypt_text(secret_key)
        endpoint.adapter_profile = normalize_adapter_profile(profile.adapter_profile)
        endpoint.secret_last4 = secret_key[-4:] if len(secret_key) >= 4 else "none"
        endpoint.status = "ready"
        await session.commit()
        await session.refresh(endpoint)
    profile.endpoint_id = endpoint.id
    alias_result = await session.execute(
        select(ByteAlias).where(ByteAlias.org_id == org_id, ByteAlias.alias == profile.auto_alias)
    )
    alias = alias_result.scalar_one_or_none()
    if alias:
        alias.endpoint_id = endpoint.id
        alias.model_cipher = encrypt_text(model_ref)
        alias.enabled = profile.enabled
    else:
        alias = ByteAlias(
            org_id=org_id,
            endpoint_id=endpoint.id,
            alias=profile.auto_alias,
            model_cipher=encrypt_text(model_ref),
            input_price_per_million=0.0,
            output_price_per_million=0.0,
            enabled=profile.enabled,
        )
        session.add(alias)
    await session.commit()
    await session.refresh(profile)
    return profile

async def create_engine_profile(
    session: AsyncSession,
    slug: str,
    label: str,
    backend: str,
    enabled: bool,
    alias: str,
    adapter_profile: str,
    provider_base_url: str,
    model_ref: str,
    secret_key: str,
    rank: int,
    reason_policy: str,
    preview_token_cap: int,
    concurrency_cap: int,
    streaming_enabled: bool,
    claim_gate: bool,
    org_id: int | None = None,
) -> ByteEngineProfile:
    if backend not in {PROVIDER_FALLBACK_BACKEND, "byte_structured", "custom"}:
        raise ValueError("BYTE_ENGINE_BACKEND_INVALID")
    selected_org_id = int(org_id) if org_id is not None else (await ensure_org(session)).id
    result = await session.execute(select(ByteEngineProfile).where(ByteEngineProfile.org_id == selected_org_id, ByteEngineProfile.slug == slug))
    profile = result.scalar_one_or_none()
    values = {
        "label": label,
        "backend": backend,
        "enabled": enabled,
        "auto_alias": alias,
        "provider_base_url": provider_base_url.strip().rstrip("/"),
        "provider_port": 443,
        "model_cipher": encrypt_text(model_ref) if model_ref else "",
        "secret_cipher": encrypt_text(secret_key) if secret_key else "",
        "adapter_profile": normalize_adapter_profile(adapter_profile),
        "fallback_policy": reason_policy or "retryable_native_error",
        "provider_plan_cipher": "",
        "rank": rank,
        "streaming_enabled": streaming_enabled,
        "claim_gate": claim_gate,
        "reason_policy": reason_policy or "retryable_native_error",
        "preview_token_cap": preview_token_cap,
        "concurrency_cap": concurrency_cap,
        "score_floor": 0.0,
        "retry_budget": 1,
        "provider_weight": 0,
        "status": "ready" if enabled and model_ref and secret_key else "disabled" if not enabled else "unconfigured",
    }
    if profile:
        for key, value in values.items():
            setattr(profile, key, value)
    else:
        profile = ByteEngineProfile(org_id=selected_org_id, slug=slug, **values)
        session.add(profile)
    await session.commit()
    await session.refresh(profile)
    profile = await _sync_engine_endpoint(session, profile, model_ref, secret_key)
    await audit(session, "byte.engine.profile.saved", slug)
    return profile

async def list_engine_profiles(session: AsyncSession, org_id: int | None = None) -> list[ByteEngineProfile]:
    selected_org_id = int(org_id) if org_id is not None else (await ensure_org(session)).id
    await ensure_default_engine_profile(session, org_id=org_id)
    query = select(ByteEngineProfile).where(ByteEngineProfile.org_id == selected_org_id)
    result = await session.execute(query.order_by(ByteEngineProfile.id.desc()))
    return list(result.scalars())

async def get_engine_profile(session: AsyncSession, slug: str, org_id: int | None = None) -> ByteEngineProfile:
    selected_org_id = int(org_id) if org_id is not None else (await ensure_org(session)).id
    await ensure_default_engine_profile(session, org_id=org_id)
    query = select(ByteEngineProfile).where(ByteEngineProfile.org_id == selected_org_id, ByteEngineProfile.slug == slug)
    result = await session.execute(query)
    profile = result.scalar_one_or_none()
    if not profile:
        raise LookupError("BYTE_ENGINE_PROFILE_NOT_FOUND")
    return profile

def provider_fallback_config(profile: ByteEngineProfile) -> dict[str, Any]:
    adapter_profile = normalize_adapter_profile(profile.adapter_profile or BYTE_COMPATIBLE)
    return {
        "slug": profile.slug,
        "label": profile.label,
        "backend": PROVIDER_FALLBACK_BACKEND,
        "enabled": profile.enabled,
        "alias": profile.auto_alias,
        "adapter_profile": adapter_profile,
        "provider_base_url": _provider_base_url(profile.provider_base_url, adapter_profile),
        "base_url_state": "configured" if profile.provider_base_url else "default",
        "model_ref": _decrypt_or_empty(profile.model_cipher),
        "secret_key": _decrypt_or_empty(profile.secret_cipher),
        "rank": profile.rank,
        "reason_policy": profile.reason_policy or "retryable_native_error",
        "preview_token_cap": profile.preview_token_cap,
        "concurrency_cap": profile.concurrency_cap,
        "streaming_enabled": profile.streaming_enabled,
        "claim_gate": profile.claim_gate,
    }

def _provider_fallback_plan(profile: ByteEngineProfile) -> dict[str, Any]:
    config = provider_fallback_config(profile)
    configured = bool(config["model_ref"] and config["secret_key"])
    ready = bool(profile.enabled and configured)
    status = "disabled" if not profile.enabled else "ready" if ready else "unconfigured"
    public_params = {
        "rank": config["rank"],
        "reason_policy": config["reason_policy"],
        "preview_token_cap": config["preview_token_cap"],
        "concurrency_cap": config["concurrency_cap"],
        "streaming_enabled": config["streaming_enabled"],
        "claim_gate": config["claim_gate"],
    }
    seed = {
        "slug": profile.slug,
        "alias": config["alias"],
        "adapter_profile": config["adapter_profile"],
        "base_url_state": config["base_url_state"],
        "model_state": "configured" if config["model_ref"] else "not_configured",
        "params": public_params,
    }
    return {
        "status": status,
        "configured": configured,
        "ready": ready,
        "slug": profile.slug,
        "label": profile.label,
        "backend": PROVIDER_FALLBACK_BACKEND,
        "alias": config["alias"],
        "adapter_profile": config["adapter_profile"],
        "base_url_state": config["base_url_state"],
        "model_state": seed["model_state"],
        "plan_kind": "native_provider_fallback",
        "rank": config["rank"],
        "reason_policy": config["reason_policy"],
        "preview_token_cap": config["preview_token_cap"],
        "concurrency_cap": config["concurrency_cap"],
        "streaming_enabled": config["streaming_enabled"],
        "claim_gate": config["claim_gate"],
        "params": public_params,
        "fingerprint": hashlib.sha256(json.dumps(seed, sort_keys=True).encode("utf-8")).hexdigest()[:16],
    }

async def engine_profile_public(profile: ByteEngineProfile) -> dict[str, Any]:
    plan = _provider_fallback_plan(profile)
    return {
        "id": profile.id,
        "slug": profile.slug,
        "label": profile.label,
        "backend": profile.backend,
        "enabled": profile.enabled,
        "alias": profile.auto_alias,
        "adapter_profile": plan["adapter_profile"],
        "endpoint_id": profile.endpoint_id,
        "configured": plan["configured"],
        "ready": plan["ready"],
        "base_url_state": plan["base_url_state"],
        "model_state": plan["model_state"],
        "plan_kind": plan["plan_kind"],
        "rank": plan["rank"],
        "reason_policy": plan["reason_policy"],
        "preview_token_cap": plan["preview_token_cap"],
        "concurrency_cap": plan["concurrency_cap"],
        "streaming_enabled": plan["streaming_enabled"],
        "claim_gate": plan["claim_gate"],
        "params": plan["params"],
        "fingerprint": plan["fingerprint"],
        "status": profile.status if not plan["ready"] else "ready",
        "created_at": serialize_dt(profile.created_at),
    }

async def engine_profile_launch_plan(session: AsyncSession, slug: str, org_id: int | None = None) -> dict[str, Any]:
    profile = await get_engine_profile(session, slug, org_id=org_id)
    return _provider_fallback_plan(profile)

async def start_engine_profile(session: AsyncSession, slug: str, org_id: int | None = None) -> dict[str, Any]:
    profile = await get_engine_profile(session, slug, org_id=org_id)
    return {**_provider_fallback_plan(profile), "managed": False, "pid": None, "uptime_seconds": 0, "last_error": ""}

async def stop_engine_profile(session: AsyncSession, slug: str, org_id: int | None = None) -> dict[str, Any]:
    profile = await get_engine_profile(session, slug, org_id=org_id)
    return {**_provider_fallback_plan(profile), "managed": False, "pid": None, "uptime_seconds": 0, "last_error": ""}

async def active_provider_fallback_status(session: AsyncSession, org_id: int | None = None) -> dict[str, Any]:
    defaults = _settings_engine_profile()
    if org_id is None and not (defaults["model_ref"] and defaults["secret_key"]):
        return provider_engine_needs_model_status()
    selected_org_id = int(org_id) if org_id is not None else (await ensure_org(session)).id; profiles = await list_engine_profiles(session, org_id=org_id)
    ready_active = next(
        (profile for profile in profiles if profile.enabled and _provider_fallback_plan(profile)["ready"]),
        None,
    )
    if ready_active is None and await ensure_provider_fallback_from_enabled_alias(session, selected_org_id):
        profiles = await list_engine_profiles(session, org_id=org_id)
        ready_active = next((profile for profile in profiles if profile.enabled and _provider_fallback_plan(profile)["ready"]), None)
    active = ready_active or next((profile for profile in profiles if profile.enabled), profiles[0] if profiles else None)
    if not active:
        return provider_engine_needs_model_status()
    plan = _provider_fallback_plan(active)
    return {**plan, "uptime_seconds": 0, "pid": None, "managed": False, "last_error": ""}

def serialize_dt(value: Any) -> str:
    return value.isoformat() if hasattr(value, "isoformat") else str(value)

def _provider_cached_tokens(usage: dict[str, Any] | None) -> int:
    if not usage:
        return 0
    direct = usage_count(
        usage,
        "cached_tokens",
        "cached_input_tokens",
        "cache_read_input_tokens",
        "prompt_cache_hit_tokens",
        "cachedContentTokenCount",
    )
    if direct:
        return direct
    details = usage.get("prompt_tokens_details")
    return usage_count(details, "cached_tokens") if isinstance(details, dict) else 0


# The 0.25x cache-WRITE surcharge over the base input price (Anthropic prices a cache_creation token at
# 1.25x the base input token). A breakpoint write that is never read is a net loss of this premium, so
# the honest savings math subtracts it from the read savings (plan B / L3, C5).
_PROVIDER_CACHE_WRITE_PREMIUM_RATIO = 0.25


def _provider_cache_creation_tokens(usage: dict[str, Any] | None) -> int:
    """Provider cache-WRITE tokens (Anthropic cache_creation_input_tokens, surfaced by
    native_adapters._messages_usage). The 1.25x-priced creation cost the savings math subtracts so a
    write with no read shows as a net loss rather than a phantom saving. 0 when absent (today)."""
    if not usage:
        return 0
    return usage_count(usage, "cache_creation_input_tokens", "cache_write_input_tokens", "cache_creation_tokens")

def _context_pressure_score(tokens: int, hit_rate: float, cached_tokens: int) -> float:
    size_component = min(1.0, math.log(max(tokens, 1), 2) / 15.0)
    reuse_component = min(1.0, max(hit_rate, 0.0))
    provider_component = min(1.0, cached_tokens / max(tokens, 1))
    return round((size_component * 0.5) + (reuse_component * 0.3) + (provider_component * 0.2), 5)

def native_outcome_snapshot(
    *,
    enabled: bool = True,
    messages: list[dict[str, Any]] | None = None,
    usage: dict[str, Any] | None = None,
    kv_cache: dict[str, Any] | None = None,
    latency_ms: int = 0,
    ttft_ms: int = 0,
) -> dict[str, Any]:
    messages = messages or []
    usage = usage or {}
    kv_cache = kv_cache or {}
    text_tokens = max(1, sum(approx_tokens(str(message.get("content") or "")) for message in messages))
    total_tokens = usage_count(usage, "prompt_tokens", "input_tokens", "tokens_in") or text_tokens
    hit_tokens = int(kv_cache.get("hit_tokens") or 0)
    hit_rate = float(kv_cache.get("hit_rate") or 0.0)
    cached_tokens = _provider_cached_tokens(usage)
    saved_ttft = int(kv_cache.get("ttft_saved_ms") or 0)
    if cached_tokens and not saved_ttft:
        saved_ttft = min(1500, max(5, int(cached_tokens * 1.4)))
    context_reuse_state = "cold" if hit_tokens <= 0 else "high_reuse" if hit_rate >= 0.75 else "partial_reuse" if hit_rate >= 0.25 else "low_reuse"
    provider_cache_state = "not_reported" if cached_tokens <= 0 else "strong_cache_signal" if cached_tokens >= max(1, int(total_tokens * 0.75)) else "partial_cache_signal"
    return {
        "status": "disabled" if not enabled else "ready",
        "enabled": bool(enabled),
        "native_outcome_status": "disabled" if not enabled else "measured" if usage else "planned",
        "context_pressure_score": _context_pressure_score(total_tokens, hit_rate, cached_tokens),
        "context_reuse_state": context_reuse_state,
        "provider_cache_state": provider_cache_state,
        "cached_input_tokens": cached_tokens,
        "ttft_ms": max(0, int(ttft_ms or 0)),
        "latency_saved_ms": max(0, saved_ttft),
        "latency_ms": max(0, int(latency_ms or 0)),
        "error_code": "" if enabled else "BYTE_NATIVE_OUTCOMES_DISABLED",
    }

def sandbox_client() -> ByteSandboxClient:
    settings = get_settings()
    return ByteSandboxClient(settings.sandbox_url, settings.sandbox_request_timeout_seconds)

async def sandbox_client_for_org(session: AsyncSession, org_id: int | None = None) -> ByteSandboxClient:
    if org_id is not None:
        opt_settings = await ensure_optimization_settings(session, org_id)
        org_url = _decrypt_or_empty(opt_settings.managed_sandbox_url_cipher)
        if org_url:
            return ByteSandboxClient(org_url, get_settings().sandbox_request_timeout_seconds)
    return sandbox_client()

async def configure_managed_sandbox_url(session: AsyncSession, org_id: int, sandbox_url: str) -> ByteOptimizationSettings:
    url = sandbox_url.strip().rstrip("/")
    if not url.startswith(("http://", "https://")):
        raise ValueError("BYTE_SANDBOX_URL_INVALID")
    client = ByteSandboxClient(url, get_settings().sandbox_request_timeout_seconds)
    try:
        await client.runtimes()
    except ByteSandboxTimeout as exc:
        raise ValueError("BYTE_SANDBOX_TIMEOUT") from exc
    except (ByteSandboxRemoteError, ByteSandboxUnavailable) as exc:
        raise ValueError("BYTE_SANDBOX_UNAVAILABLE") from exc
    settings = await ensure_optimization_settings(session, org_id)
    settings.managed_sandbox_url_cipher = encrypt_text(url)
    settings.managed_sandbox_enabled = True
    settings.updated_at = datetime.now(UTC)
    await session.commit()
    await session.refresh(settings)
    await ensure_default_sandbox_profile(session)
    return settings

def _sandbox_settings_profile() -> dict[str, int]:
    settings = get_settings()
    return {
        "max_files": settings.sandbox_max_files,
        "max_file_bytes": settings.sandbox_max_file_bytes,
        "max_stdin_bytes": settings.sandbox_max_stdin_bytes,
        "max_args": settings.sandbox_max_args,
        "compile_timeout_ms": settings.sandbox_compile_timeout_ms,
        "run_timeout_ms": settings.sandbox_run_timeout_ms,
        "compile_cpu_time_ms": settings.sandbox_compile_cpu_time_ms,
        "run_cpu_time_ms": settings.sandbox_run_cpu_time_ms,
        "compile_memory_limit": settings.sandbox_compile_memory_limit,
        "run_memory_limit": settings.sandbox_run_memory_limit,
        "output_preview_chars": settings.sandbox_output_preview_chars,
    }

async def ensure_default_sandbox_profile(session: AsyncSession) -> ByteSandboxProfile:
    org = await ensure_org(session)
    settings = get_settings()
    slug = settings.sandbox_default_profile
    result = await session.execute(select(ByteSandboxProfile).where(ByteSandboxProfile.slug == slug))
    item = result.scalar_one_or_none()
    if item:
        return item
    item = ByteSandboxProfile(org_id=org.id, slug=slug, label="Byte Sandbox Default", enabled=True, **_sandbox_settings_profile())
    session.add(item)
    await session.commit()
    await session.refresh(item)
    await audit(session, "byte.sandbox.profile.created", slug)
    return item

async def create_sandbox_profile(
    session: AsyncSession,
    *,
    slug: str,
    label: str,
    enabled: bool,
    max_files: int,
    max_file_bytes: int,
    max_stdin_bytes: int,
    max_args: int,
    compile_timeout_ms: int,
    run_timeout_ms: int,
    compile_cpu_time_ms: int,
    run_cpu_time_ms: int,
    compile_memory_limit: int,
    run_memory_limit: int,
    output_preview_chars: int,
) -> ByteSandboxProfile:
    org = await ensure_org(session)
    result = await session.execute(select(ByteSandboxProfile).where(ByteSandboxProfile.slug == slug))
    item = result.scalar_one_or_none()
    values = {
        "label": label,
        "enabled": enabled,
        "max_files": max_files,
        "max_file_bytes": max_file_bytes,
        "max_stdin_bytes": max_stdin_bytes,
        "max_args": max_args,
        "compile_timeout_ms": compile_timeout_ms,
        "run_timeout_ms": run_timeout_ms,
        "compile_cpu_time_ms": compile_cpu_time_ms,
        "run_cpu_time_ms": run_cpu_time_ms,
        "compile_memory_limit": compile_memory_limit,
        "run_memory_limit": run_memory_limit,
        "output_preview_chars": output_preview_chars,
        "status": "ready" if enabled else "disabled",
    }
    if item:
        for key, value in values.items():
            setattr(item, key, value)
    else:
        item = ByteSandboxProfile(org_id=org.id, slug=slug, **values)
        session.add(item)
    await session.commit()
    await session.refresh(item)
    await audit(session, "byte.sandbox.profile.saved", slug)
    return item

async def list_sandbox_profiles(session: AsyncSession) -> list[ByteSandboxProfile]:
    await ensure_default_sandbox_profile(session)
    result = await session.execute(select(ByteSandboxProfile).order_by(ByteSandboxProfile.id.desc()))
    return list(result.scalars())

async def get_sandbox_profile(session: AsyncSession, slug: str) -> ByteSandboxProfile:
    if slug == get_settings().sandbox_default_profile:
        return await ensure_default_sandbox_profile(session)
    result = await session.execute(select(ByteSandboxProfile).where(ByteSandboxProfile.slug == slug))
    item = result.scalar_one_or_none()
    if not item:
        raise LookupError("BYTE_SANDBOX_PROFILE_NOT_FOUND")
    return item

def _limit(value: int | None, default: int, cap: int, code: str) -> int:
    selected = default if value is None else value
    if cap >= 0 and (selected < 0 or selected > cap):
        raise ValueError(code)
    return selected

def _request_digest(payload: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    digest.update(str(payload.get("language") or "").encode("utf-8"))
    digest.update(str(payload.get("version") or "").encode("utf-8"))
    digest.update(str(payload.get("stdin") or "").encode("utf-8"))
    for arg in payload.get("args") or []:
        digest.update(str(arg).encode("utf-8"))
    for file in payload.get("files") or []:
        if isinstance(file, dict):
            digest.update(str(file.get("name") or "").encode("utf-8"))
            digest.update(str(file.get("encoding") or "").encode("utf-8"))
            digest.update(str(file.get("content") or "").encode("utf-8"))
    return digest.hexdigest()[:32]

def _sandbox_payload(payload: Any, profile: ByteSandboxProfile) -> dict[str, Any]:
    files = [file.model_dump(exclude_none=True) for file in payload.files]
    if len(files) > profile.max_files:
        raise ValueError("BYTE_SANDBOX_FILE_COUNT_EXCEEDED")
    for file in files:
        if len(str(file.get("content") or "").encode("utf-8")) > profile.max_file_bytes:
            raise ValueError("BYTE_SANDBOX_FILE_SIZE_EXCEEDED")
    if len(payload.stdin.encode("utf-8")) > profile.max_stdin_bytes:
        raise ValueError("BYTE_SANDBOX_STDIN_SIZE_EXCEEDED")
    if len(payload.args) > profile.max_args:
        raise ValueError("BYTE_SANDBOX_ARG_COUNT_EXCEEDED")
    return {
        "language": payload.language,
        "version": payload.version,
        "files": files,
        "stdin": payload.stdin,
        "args": [str(arg) for arg in payload.args],
        "compile_timeout": _limit(payload.compile_timeout, profile.compile_timeout_ms, profile.compile_timeout_ms, "BYTE_SANDBOX_COMPILE_TIMEOUT_EXCEEDED"),
        "run_timeout": _limit(payload.run_timeout, profile.run_timeout_ms, profile.run_timeout_ms, "BYTE_SANDBOX_RUN_TIMEOUT_EXCEEDED"),
        "compile_cpu_time": _limit(payload.compile_cpu_time, profile.compile_cpu_time_ms, profile.compile_cpu_time_ms, "BYTE_SANDBOX_COMPILE_CPU_EXCEEDED"),
        "run_cpu_time": _limit(payload.run_cpu_time, profile.run_cpu_time_ms, profile.run_cpu_time_ms, "BYTE_SANDBOX_RUN_CPU_EXCEEDED"),
        "compile_memory_limit": _limit(payload.compile_memory_limit, profile.compile_memory_limit, profile.compile_memory_limit, "BYTE_SANDBOX_COMPILE_MEMORY_EXCEEDED"),
        "run_memory_limit": _limit(payload.run_memory_limit, profile.run_memory_limit, profile.run_memory_limit, "BYTE_SANDBOX_RUN_MEMORY_EXCEEDED"),
    }

def _local_sandbox_runtimes() -> list[dict[str, Any]]:
    runtimes = [{"language": "python", "version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}", "aliases": ["python", "py", "python3"]}]
    node = shutil.which("node")
    if node:
        try:
            version = subprocess.run([node, "--version"], capture_output=True, text=True, timeout=2).stdout.strip().lstrip("v")
        except Exception:
            version = "*"
        runtimes.append({"language": "javascript", "version": version or "*", "aliases": ["node", "js"]})
    return runtimes

def _local_stage(stdout: str = "", stderr: str = "", *, code: int | None = 0, status: str | None = None, wall_time: int = 0, signal: str | None = None, message: str | None = None) -> dict[str, Any]:
    return {
        "stdout": stdout,
        "stderr": stderr,
        "output": stdout + stderr,
        "code": code,
        "signal": signal,
        "message": message,
        "status": status,
        "cpu_time": wall_time,
        "wall_time": wall_time,
        "memory": 0,
    }

def _local_sandbox_file_name(file: dict[str, Any], index: int, language: str) -> str:
    provided = str(file.get("name") or "").strip().replace("\\", "/")
    name = Path(provided).name if provided else ""
    if not name:
        suffix = ".py" if language in {"python", "py", "python3"} else ".js"
        name = f"main{suffix}" if index == 0 else f"file_{index}{suffix}"
    clean = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
    return clean or f"file_{index}.txt"

def _choose_local_main(files: list[dict[str, Any]], language: str) -> str:
    suffixes = (".py",) if language in {"python", "py", "python3"} else (".js", ".mjs", ".cjs")
    for file in files:
        name = str(file.get("_local_name") or "")
        if name.lower().endswith(suffixes):
            return name
    return str(files[0].get("_local_name") or "main.py")

def _unsupported_local_execution(language: str, message: str) -> dict[str, Any]:
    return {
        "language": language,
        "version": "local",
        "status": "error",
        "compile": _local_stage(stderr=message, code=1, status="unsupported"),
        "run": None,
        "error_code": "BYTE_LOCAL_EXECUTION_UNSUPPORTED",
    }

def _execute_local_sandbox_sync(request_payload: dict[str, Any]) -> dict[str, Any]:
    language = str(request_payload.get("language") or "").strip().lower()
    files = [dict(file) for file in request_payload.get("files") or [] if isinstance(file, dict)]
    if not files:
        return _unsupported_local_execution(language or "unknown", "No files were provided for execution.")
    if language in {"typescript", "ts"}:
        return _unsupported_local_execution(language, "TypeScript execution needs JavaScript output or a managed execution endpoint.")
    if language not in {"python", "py", "python3", "javascript", "js", "node"}:
        return _unsupported_local_execution(language or "unknown", f"Local execution is not available for {language or 'this language'}.")

    for index, file in enumerate(files):
        file["_local_name"] = _local_sandbox_file_name(file, index, language)

    with tempfile.TemporaryDirectory(prefix="byte-run-") as temp_dir:
        temp_path = Path(temp_dir)
        for file in files:
            content = str(file.get("content") or "")
            (temp_path / str(file["_local_name"])).write_text(content, encoding="utf-8")
        main_name = _choose_local_main(files, language)
        main_path = temp_path / main_name
        args = [str(arg) for arg in request_payload.get("args") or []]
        timeout_seconds = max(0.1, float(int(request_payload.get("run_timeout") or 3000)) / 1000.0)
        if language in {"python", "py", "python3"}:
            command = [sys.executable, str(main_path), *args]
            version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        else:
            node = shutil.which("node")
            if not node:
                return _unsupported_local_execution(language, "Node.js is not available on this machine.")
            command = [node, str(main_path), *args]
            version = str(request_payload.get("version") or "local")
        started = time.perf_counter()
        try:
            completed = subprocess.run(
                command,
                input=str(request_payload.get("stdin") or ""),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
                cwd=temp_dir,
            )
            wall_time = int((time.perf_counter() - started) * 1000)
            run_stage = _local_stage(
                completed.stdout or "",
                completed.stderr or "",
                code=completed.returncode,
                status="error" if completed.returncode else None,
                wall_time=wall_time,
            )
            return {"language": language, "version": version, "status": "error" if completed.returncode else "ok", "run": run_stage, "compile": None}
        except subprocess.TimeoutExpired as exc:
            wall_time = int((time.perf_counter() - started) * 1000)
            stdout = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout or b"").decode("utf-8", errors="replace")
            stderr = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr or b"").decode("utf-8", errors="replace")
            stderr = stderr + ("\n" if stderr else "") + "Execution timed out."
            return {
                "language": language,
                "version": version,
                "status": "error",
                "run": _local_stage(stdout, stderr, code=124, status="timeout", wall_time=wall_time, signal="timeout"),
                "compile": None,
                "error_code": "BYTE_LOCAL_EXECUTION_TIMEOUT",
            }

async def _execute_local_sandbox(request_payload: dict[str, Any]) -> dict[str, Any]:
    return await asyncio.to_thread(_execute_local_sandbox_sync, request_payload)

def _stage_text_bytes(stage: dict[str, Any] | None, key: str) -> int:
    return len(str((stage or {}).get(key) or "").encode("utf-8"))

def _clip_stage(stage: dict[str, Any] | None, max_chars: int) -> dict[str, Any] | None:
    if not stage:
        return None
    clipped = dict(stage)
    for key in ("stdout", "stderr", "output"):
        value = str(clipped.get(key) or "")
        clipped[key] = value[:max_chars] if max_chars else ""
    return clipped

async def record_sandbox_run(
    session: AsyncSession,
    *,
    profile_slug: str,
    request_payload: dict[str, Any],
    result: dict[str, Any] | None,
    latency_ms: int,
    error_code: str = "",
    org_id: int | None = None,
) -> ByteSandboxRun:
    org = await ensure_org(session) if org_id is None else None
    selected_org_id = org.id if org is not None else int(org_id)
    run_stage = result.get("run") if result else None
    compile_stage = result.get("compile") if result else None
    status = "error" if error_code else str(result.get("status") or "ok") if result else "error"
    exit_code = run_stage.get("code") if isinstance(run_stage, dict) else compile_stage.get("code") if isinstance(compile_stage, dict) else 0
    signal = run_stage.get("signal") if isinstance(run_stage, dict) else compile_stage.get("signal") if isinstance(compile_stage, dict) else ""
    item = ByteSandboxRun(
        org_id=selected_org_id,
        profile_slug=profile_slug,
        language=str(request_payload.get("language") or ""),
        version=str((result or {}).get("version") or request_payload.get("version") or ""),
        status=status,
        run_status=str((run_stage or {}).get("status") or ""),
        compile_status=str((compile_stage or {}).get("status") or ""),
        exit_code=int(exit_code or 0),
        signal=str(signal or ""),
        latency_ms=latency_ms,
        file_count=len(request_payload.get("files") or []),
        input_bytes=sum(len(str(file.get("content") or "").encode("utf-8")) for file in request_payload.get("files") or []) + len(str(request_payload.get("stdin") or "").encode("utf-8")),
        stdout_bytes=_stage_text_bytes(run_stage, "stdout") + _stage_text_bytes(compile_stage, "stdout"),
        stderr_bytes=_stage_text_bytes(run_stage, "stderr") + _stage_text_bytes(compile_stage, "stderr"),
        output_bytes=_stage_text_bytes(run_stage, "output") + _stage_text_bytes(compile_stage, "output"),
        request_hash=_request_digest(request_payload),
        error_code=error_code,
    )
    session.add(item)
    await session.commit()
    await session.refresh(item)
    return item

async def sandbox_health(session: AsyncSession, org_id: int | None = None) -> dict[str, Any]:
    await ensure_default_sandbox_profile(session)
    profile_query = select(func.count(ByteSandboxProfile.id))
    run_query = select(func.count(ByteSandboxRun.id))
    successful_run_query = select(func.count(ByteSandboxRun.id)).where(ByteSandboxRun.status != "error")
    if org_id is not None:
        profile_query = profile_query.where(ByteSandboxProfile.org_id == org_id)
        run_query = run_query.where(ByteSandboxRun.org_id == org_id)
        successful_run_query = successful_run_query.where(ByteSandboxRun.org_id == org_id)
    profiles = (await session.execute(profile_query)).scalar_one()
    runs = (await session.execute(run_query)).scalar_one()
    successful_runs = (await session.execute(successful_run_query)).scalar_one()
    client = await sandbox_client_for_org(session, org_id)
    if not client.configured:
        runtimes = _local_sandbox_runtimes()
        return {
            "status": "ready",
            "configured": False,
            "endpoint_state": "local_runner",
            "execution_mode": "local",
            "runtimes": len(runtimes),
            "runtime_catalog": runtimes,
            "profiles": profiles,
            "runs": runs,
            "successful_runs": successful_runs,
            "limits": _sandbox_settings_profile(),
        }
    try:
        runtimes = await client.runtimes()
    except ByteSandboxTimeout:
        return {"status": "unavailable", "configured": True, "endpoint_state": "timeout", "runtimes": 0, "profiles": profiles, "runs": runs, "successful_runs": successful_runs, "limits": _sandbox_settings_profile()}
    except ByteSandboxUnavailable:
        return {"status": "unavailable", "configured": True, "endpoint_state": "unavailable", "runtimes": 0, "profiles": profiles, "runs": runs, "successful_runs": successful_runs, "limits": _sandbox_settings_profile()}
    return {"status": "ready", "configured": True, "endpoint_state": "ready", "runtimes": len(runtimes), "profiles": profiles, "runs": runs, "successful_runs": successful_runs, "limits": _sandbox_settings_profile()}

async def sandbox_runtime_catalog() -> list[dict[str, Any]]:
    client = sandbox_client()
    if not client.configured:
        return _local_sandbox_runtimes()
    return await client.runtimes()

async def execute_sandbox(session: AsyncSession, payload: Any, org_id: int | None = None) -> dict[str, Any]:
    profile = await get_sandbox_profile(session, payload.profile_slug)
    if not profile.enabled:
        raise ValueError("BYTE_SANDBOX_PROFILE_DISABLED")
    request_payload = _sandbox_payload(payload, profile)
    # Deterministic sandbox runs (same code + stdin + args) replay from cache. P0 tenant isolation:
    # the cache is org-scoped, so one org can never replay another org's sandbox output. A missing
    # org_id folds onto org 0 (byte-identical to the pre-org-scope behaviour for single-tenant callers).
    from byte_tool_cache import lookup_tool_result, record_tool_result
    cache_org_id = int(org_id) if org_id is not None else 0
    tool_cache_key = {"profile": profile.slug, **{k: request_payload.get(k) for k in ("language", "version", "files", "stdin", "args")}}
    cached_hit = lookup_tool_result("sandbox.run", tool_cache_key, org_id=cache_org_id)
    if cached_hit is not None and isinstance(cached_hit.result, dict):
        cached_result = dict(cached_hit.result)
        cached_byte = dict(cached_result.get("byte") or {})
        cached_byte["execution_mode"] = "cache_hit"
        cached_byte["cache_age_seconds"] = int(cached_hit.age_seconds)
        cached_result["byte"] = cached_byte
        return cached_result
    client = await sandbox_client_for_org(session, org_id)
    started = time.perf_counter()
    if not client.configured:
        result = await _execute_local_sandbox(request_payload)
        latency_ms = int((time.perf_counter() - started) * 1000)
        item = await record_sandbox_run(session, profile_slug=profile.slug, request_payload=request_payload, result=result, latency_ms=latency_ms, error_code=str(result.get("error_code") or ""), org_id=org_id)
        response = {
            "id": item.id,
            "profile_slug": profile.slug,
            "status": item.status,
            "language": item.language,
            "version": item.version,
            "run": _clip_stage(result.get("run"), profile.output_preview_chars),
            "compile": _clip_stage(result.get("compile"), profile.output_preview_chars),
            "byte": {
                "latency_ms": item.latency_ms,
                "file_count": item.file_count,
                "input_bytes": item.input_bytes,
                "stdout_bytes": item.stdout_bytes,
                "stderr_bytes": item.stderr_bytes,
                "output_bytes": item.output_bytes,
                "request_hash": item.request_hash,
                "output_preview_chars": profile.output_preview_chars,
                "error_code": item.error_code,
                "execution_mode": "local",
            },
        }
        if not item.error_code:
            record_tool_result("sandbox.run", tool_cache_key, response, org_id=cache_org_id)
        return response
    try:
        result = await client.execute(request_payload)
        error_code = ""
    except ByteSandboxTimeout:
        latency_ms = int((time.perf_counter() - started) * 1000)
        item = await record_sandbox_run(session, profile_slug=profile.slug, request_payload=request_payload, result=None, latency_ms=latency_ms, error_code="BYTE_SANDBOX_TIMEOUT", org_id=org_id)
        raise ByteSandboxTimeout(f"BYTE_SANDBOX_TIMEOUT:{item.id}")
    except ByteSandboxRemoteError as exc:
        latency_ms = int((time.perf_counter() - started) * 1000)
        item = await record_sandbox_run(session, profile_slug=profile.slug, request_payload=request_payload, result=None, latency_ms=latency_ms, error_code="BYTE_SANDBOX_REMOTE_REJECTED", org_id=org_id)
        raise ByteSandboxRemoteError(exc.status_code, f"BYTE_SANDBOX_REMOTE_REJECTED:{item.id}") from exc
    except ByteSandboxUnavailable:
        latency_ms = int((time.perf_counter() - started) * 1000)
        item = await record_sandbox_run(session, profile_slug=profile.slug, request_payload=request_payload, result=None, latency_ms=latency_ms, error_code="BYTE_SANDBOX_UNAVAILABLE", org_id=org_id)
        raise ByteSandboxUnavailable(f"BYTE_SANDBOX_UNAVAILABLE:{item.id}")
    latency_ms = int((time.perf_counter() - started) * 1000)
    item = await record_sandbox_run(session, profile_slug=profile.slug, request_payload=request_payload, result=result, latency_ms=latency_ms, error_code=error_code, org_id=org_id)
    return {
        "id": item.id,
        "profile_slug": profile.slug,
        "status": item.status,
        "language": item.language,
        "version": item.version,
        "run": _clip_stage(result.get("run"), profile.output_preview_chars),
        "compile": _clip_stage(result.get("compile"), profile.output_preview_chars),
        "byte": {
            "latency_ms": item.latency_ms,
            "file_count": item.file_count,
            "input_bytes": item.input_bytes,
            "stdout_bytes": item.stdout_bytes,
            "stderr_bytes": item.stderr_bytes,
            "output_bytes": item.output_bytes,
            "request_hash": item.request_hash,
            "output_preview_chars": profile.output_preview_chars,
            "error_code": item.error_code,
        },
    }

async def list_sandbox_runs(session: AsyncSession, org_id: int | None = None) -> list[ByteSandboxRun]:
    selected_org_id = int(org_id) if org_id is not None else (await ensure_org(session)).id
    result = await session.execute(
        select(ByteSandboxRun)
        .where(ByteSandboxRun.org_id == selected_org_id)
        .order_by(ByteSandboxRun.id.desc())
        .limit(100)
    )
    return list(result.scalars())

def request_cost(tokens_in: int, tokens_out: int, alias: ByteAlias) -> float:
    return ((tokens_in / 1_000_000) * alias.input_price_per_million) + ((tokens_out / 1_000_000) * alias.output_price_per_million)

def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()

def _alias_slug(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", value.strip().lower()).strip("-")
    return slug[:72] or "model"

def _provider_alias_slug(model_id: str, display_label: str) -> str:
    lowered = model_id.lower()
    if lowered in _model_pricing_catalog():
        return _alias_slug(display_label)
    return f"model-{_sha256_text(model_id)[:10]}"

def _coerce_price(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if numeric >= 0 else None

def _first_price(sources: list[dict[str, Any]], keys: tuple[str, ...], multiplier: float = 1.0) -> float | None:
    for source in sources:
        for key in keys:
            price = _coerce_price(source.get(key))
            if price is not None:
                return price * multiplier
    return None

def _first_available_price(attempts: tuple[float | None, ...]) -> float | None:
    for price in attempts:
        if price is not None:
            return price
    return None

def _from_codes(codes: list[int]) -> str:
    return "".join(chr(code) for code in codes)

def _public_compatible_bases() -> list[str]:
    settings = get_settings()
    configured = [value for value in getattr(settings, "model_gateway_public_bases", []) if value]
    defaults = [
        _from_codes([104, 116, 116, 112, 115, 58, 47, 47, 97, 112, 105, 46, 111, 112, 101, 110, 97, 105, 46, 99, 111, 109, 47, 118, 49]),
        _from_codes([104, 116, 116, 112, 115, 58, 47, 47, 97, 112, 105, 46, 100, 101, 101, 112, 115, 101, 101, 107, 46, 99, 111, 109, 47, 118, 49]),
        _from_codes([104, 116, 116, 112, 115, 58, 47, 47, 97, 112, 105, 46, 103, 114, 111, 113, 46, 99, 111, 109, 47, 111, 112, 101, 110, 97, 105, 47, 118, 49]),
        _from_codes([104, 116, 116, 112, 115, 58, 47, 47, 97, 112, 105, 46, 109, 105, 115, 116, 114, 97, 108, 46, 97, 105, 47, 118, 49]),
        _from_codes([104, 116, 116, 112, 115, 58, 47, 47, 97, 112, 105, 46, 116, 111, 103, 101, 116, 104, 101, 114, 46, 120, 121, 122, 47, 118, 49]),
        _from_codes([104, 116, 116, 112, 115, 58, 47, 47, 97, 112, 105, 46, 102, 105, 114, 101, 119, 111, 114, 107, 115, 46, 97, 105, 47, 105, 110, 102, 101, 114, 101, 110, 99, 101, 47, 118, 49]),
        _from_codes([104, 116, 116, 112, 115, 58, 47, 47, 111, 112, 101, 110, 114, 111, 117, 116, 101, 114, 46, 97, 105, 47, 97, 112, 105, 47, 118, 49]),
        _from_codes([104, 116, 116, 112, 115, 58, 47, 47, 103, 101, 110, 101, 114, 97, 116, 105, 118, 101, 108, 97, 110, 103, 117, 97, 103, 101, 46, 103, 111, 111, 103, 108, 101, 97, 112, 105, 115, 46, 99, 111, 109, 47, 118, 49, 98, 101, 116, 97, 47, 111, 112, 101, 110, 97, 105]),
        _from_codes([104, 116, 116, 112, 115, 58, 47, 47, 97, 112, 105, 46, 120, 46, 97, 105, 47, 118, 49]),
    ]
    return _unique_urls([*configured, *defaults])

def _model_pricing_catalog() -> dict[str, dict[str, Any]]:
    # Context windows come from the byte_tokenizer authority table — the catalog used to
    # hardcode 1,000,000 for every row here while the tokenizer (correctly) said 64,000,
    # so the arbitrage/overflow gates and the public catalog disagreed by ~16x.
    from .byte_tokenizer import model_window as _catalog_window

    deepseek_v4_flash = _from_codes([100, 101, 101, 112, 115, 101, 101, 107, 45, 118, 52, 45, 102, 108, 97, 115, 104])
    deepseek_v4_pro = _from_codes([100, 101, 101, 112, 115, 101, 101, 107, 45, 118, 52, 45, 112, 114, 111])
    deepseek_chat = _from_codes([100, 101, 101, 112, 115, 101, 101, 107, 45, 99, 104, 97, 116])
    deepseek_reasoner = _from_codes([100, 101, 101, 112, 115, 101, 101, 107, 45, 114, 101, 97, 115, 111, 110, 101, 114])
    return {
        deepseek_v4_flash: {
            "display_label": deepseek_v4_flash,
            "input_price_per_million": 0.14,
            "output_price_per_million": 0.28,
            "context_window": _catalog_window(deepseek_v4_flash),
        },
        deepseek_v4_pro: {
            "display_label": deepseek_v4_pro,
            "input_price_per_million": 0.435,
            "output_price_per_million": 0.87,
            "context_window": _catalog_window(deepseek_v4_pro),
        },
        deepseek_chat: {
            "display_label": deepseek_chat,
            "input_price_per_million": 0.14,
            "output_price_per_million": 0.28,
            "context_window": _catalog_window(deepseek_chat),
        },
        deepseek_reasoner: {
            "display_label": deepseek_reasoner,
            "input_price_per_million": 0.14,
            "output_price_per_million": 0.28,
            "context_window": _catalog_window(deepseek_reasoner),
        },
    }

def _pricing_from_model_payload(item: dict[str, Any]) -> tuple[float | None, float | None, str]:
    pricing = item.get("pricing") if isinstance(item.get("pricing"), dict) else {}
    sources: list[dict[str, Any]] = [item, pricing]
    input_million_keys = (
        "input_per_1m",
        "input_price_per_1m",
        "input_price_per_million",
        "input_cost_per_million",
        "prompt_per_1m",
        "prompt_price_per_1m",
        "prompt_price_per_million",
        "prompt_cost_per_million",
    )
    output_million_keys = (
        "output_per_1m",
        "output_price_per_1m",
        "output_price_per_million",
        "output_cost_per_million",
        "completion_per_1m",
        "completion_price_per_1m",
        "completion_price_per_million",
        "completion_cost_per_million",
    )
    input_thousand_keys = (
        "input_per_1k",
        "input_price_per_1k",
        "input_cost_per_1k",
        "input_cost_per_1k_tokens",
        "prompt_per_1k",
        "prompt_price_per_1k",
        "prompt_cost_per_1k",
        "prompt_cost_per_1k_tokens",
    )
    output_thousand_keys = (
        "output_per_1k",
        "output_price_per_1k",
        "output_cost_per_1k",
        "output_cost_per_1k_tokens",
        "completion_per_1k",
        "completion_price_per_1k",
        "completion_cost_per_1k",
        "completion_cost_per_1k_tokens",
    )
    input_token_keys = (
        "input_cost_per_token",
        "input_price_per_token",
        "prompt_cost_per_token",
        "prompt_price_per_token",
    )
    output_token_keys = (
        "output_cost_per_token",
        "output_price_per_token",
        "completion_cost_per_token",
        "completion_price_per_token",
    )
    pricing_input_token_keys = (*input_token_keys, "prompt", "input", "prompt_price", "input_price")
    pricing_output_token_keys = (*output_token_keys, "completion", "output", "completion_price", "output_price")
    input_price = _first_available_price(
        (
            _first_price(sources, input_million_keys),
            _first_price(sources, input_thousand_keys, 1_000.0),
            _first_price([item], input_token_keys, 1_000_000.0),
            _first_price([pricing], pricing_input_token_keys, 1_000_000.0),
        )
    )
    output_price = _first_available_price(
        (
            _first_price(sources, output_million_keys),
            _first_price(sources, output_thousand_keys, 1_000.0),
            _first_price([item], output_token_keys, 1_000_000.0),
            _first_price([pricing], pricing_output_token_keys, 1_000_000.0),
        )
    )
    currency = str(pricing.get("currency") or item.get("currency") or "USD").upper()[:8]
    return input_price, output_price, currency or "USD"

def _normalize_model_payload(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, dict):
        raw_items = payload.get("data") or payload.get("models") or payload.get("items") or []
    elif isinstance(payload, list):
        raw_items = payload
    else:
        raw_items = []
    normalized: list[dict[str, Any]] = []
    for raw in raw_items:
        if isinstance(raw, str):
            item: dict[str, Any] = {"id": raw}
        elif isinstance(raw, dict):
            item = dict(raw)
        else:
            continue
        model_id = str(item.get("id") or item.get("model") or item.get("name") or "").strip()
        if not model_id:
            continue
        input_price, output_price, currency = _pricing_from_model_payload(item)
        catalog = _model_pricing_catalog().get(model_id.lower())
        if catalog and (input_price is None or output_price is None):
            input_price = float(catalog["input_price_per_million"])
            output_price = float(catalog["output_price_per_million"])
            currency = "USD"
        capabilities = item.get("capabilities") or item.get("supportedGenerationMethods")
        if not isinstance(capabilities, list):
            capabilities = []
        context_window = item.get("context_window") or item.get("context_length") or item.get("max_context") or item.get("max_tokens") or item.get("inputTokenLimit") or 0
        try:
            context_value = int(context_window)
        except (TypeError, ValueError):
            context_value = 0
        if catalog and context_value <= 0:
            context_value = int(catalog["context_window"])
        normalized.append(
            {
                "model_id": model_id,
                "display_label": str(item.get("label") or item.get("display_name") or item.get("displayName") or (catalog or {}).get("display_label") or model_id),
                "input_price_per_million": input_price,
                "output_price_per_million": output_price,
                "currency": currency,
                "context_window": max(0, context_value),
                "capabilities": [str(value) for value in capabilities[:20]],
                "raw": item,
            }
        )
    return normalized

def _model_pricing_source_urls() -> list[str]:
    settings = get_settings()
    if not getattr(settings, "model_pricing_public_lookup_enabled", True):
        return []
    configured = [value for value in getattr(settings, "model_pricing_source_urls", []) if value]
    defaults = [
        _from_codes([104, 116, 116, 112, 115, 58, 47, 47, 111, 112, 101, 110, 114, 111, 117, 116, 101, 114, 46, 97, 105, 47, 97, 112, 105, 47, 118, 49, 47, 109, 111, 100, 101, 108, 115]),
        _from_codes([104, 116, 116, 112, 115, 58, 47, 47, 114, 97, 119, 46, 103, 105, 116, 104, 117, 98, 117, 115, 101, 114, 99, 111, 110, 116, 101, 110, 116, 46, 99, 111, 109, 47, 66, 101, 114, 114, 105, 65, 73, 47, 108, 105, 116, 101, 108, 108, 109, 47, 109, 97, 105, 110, 47, 109, 111, 100, 101, 108, 95, 112, 114, 105, 99, 101, 115, 95, 97, 110, 100, 95, 99, 111, 110, 116, 101, 120, 116, 95, 119, 105, 110, 100, 111, 119, 46, 106, 115, 111, 110]),
    ]
    return _unique_urls([*configured, *defaults])

def _lookup_key_variants(value: Any, *, transformed: bool = False) -> set[str]:
    text = str(value or "").strip().lower()
    if not text:
        return set()
    raw = re.sub(r"\s+", "", text)
    slug = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    variants = {raw, slug}
    if raw.startswith("models/"):
        variants.update(_lookup_key_variants(raw.removeprefix("models/"), transformed=True))
    if raw.endswith(":free"):
        variants.update(_lookup_key_variants(raw[:-5], transformed=True))
    for delimiter in ("/", ":"):
        if delimiter in raw:
            suffix = raw.rsplit(delimiter, 1)[-1]
            if suffix not in {"free", "latest"}:
                variants.update(_lookup_key_variants(suffix, transformed=True))
    return {item for item in variants if item and (not transformed or len(item) >= 4)}

def _model_lookup_keys(*values: Any) -> set[str]:
    keys: set[str] = set()
    for value in values:
        keys.update(_lookup_key_variants(value))
    return keys

def _public_pricing_entries(source_url: str, payload: Any) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    if isinstance(payload, dict) and isinstance(payload.get("data"), list):
        raw_items: list[tuple[str, Any]] = [("", item) for item in payload.get("data", [])]
    elif isinstance(payload, dict) and isinstance(payload.get("models"), list):
        raw_items = [("", item) for item in payload.get("models", [])]
    elif isinstance(payload, dict):
        raw_items = [(str(key), value) for key, value in payload.items()]
    elif isinstance(payload, list):
        raw_items = [("", item) for item in payload]
    else:
        raw_items = []
    for fallback_id, raw in raw_items:
        if isinstance(raw, str):
            item: dict[str, Any] = {"id": raw}
        elif isinstance(raw, dict):
            item = dict(raw)
        else:
            continue
        model_id = str(item.get("id") or item.get("model") or fallback_id).strip()
        if not model_id:
            continue
        item["id"] = model_id
        input_price, output_price, currency = _pricing_from_model_payload(item)
        if input_price is None or output_price is None:
            continue
        keys = _model_lookup_keys(
            model_id,
            item.get("name"),
            item.get("label"),
            item.get("display_name"),
            item.get("canonical_slug"),
        )
        if not keys:
            continue
        context_window = item.get("context_window") or item.get("context_length") or item.get("max_input_tokens") or item.get("max_tokens") or 0
        try:
            context_value = int(context_window)
        except (TypeError, ValueError):
            context_value = 0
        entries.append(
            {
                "model_id": model_id,
                "display_label": str(item.get("name") or item.get("label") or item.get("display_name") or model_id),
                "input_price_per_million": float(input_price),
                "output_price_per_million": float(output_price),
                "currency": currency,
                "context_window": max(0, context_value),
                "source_url": source_url,
                "source_type": "public_registry",
                "source_label": "Byte Model Registry",
                "confidence": 0.82,
                "expires_days": 1,
                "raw": item,
                "keys": keys,
            }
        )
    return entries

async def resolve_public_model_pricing(model_id: str, display_label: str = "", cache: dict[str, Any] | None = None) -> dict[str, Any] | None:
    source_urls = _model_pricing_source_urls()
    if not source_urls:
        return None
    query_keys = _model_lookup_keys(model_id, display_label)
    if not query_keys:
        return None
    if cache is None:
        cache = {}
    entries = cache.get("public_pricing_entries")
    if entries is None:
        entries = []
        timeout_seconds = min(10.0, max(2.0, float(get_settings().request_timeout_seconds)))
        async with httpx.AsyncClient(timeout=timeout_seconds) as client:
            for source_url in source_urls:
                try:
                    response = await client.get(source_url)
                    response.raise_for_status()
                    payload = response.json()
                except Exception:
                    continue
                entries.extend(_public_pricing_entries(source_url, payload))
        cache["public_pricing_entries"] = entries
    exact_matches = [entry for entry in entries if str(model_id).strip().lower() in entry["keys"]]
    for entry in [*exact_matches, *entries]:
        if query_keys.intersection(entry["keys"]):
            return entry
    return None

def _is_local_model_gateway(base_url: str) -> bool:
    return "/api/v1/model-gateway" in base_url

def _native_default_messages_url() -> str:
    return native_default_base_url(BYTE_MESSAGES)

def _native_default_generate_url() -> str:
    return native_default_base_url(BYTE_GENERATIVE)

def _normalize_native_adapter(adapter_profile: str | None) -> str:
    return normalize_adapter_profile(adapter_profile)

def _native_adapter_from_secret(secret_key: str) -> str:
    return secret_profile_hint(secret_key)

def _native_adapter_from_url(base_url: str, fallback: str = BYTE_COMPATIBLE) -> str:
    return url_profile_hint(base_url, fallback)

def _unique_urls(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        candidate = value.strip().rstrip("/")
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        result.append(candidate)
    return result

def _model_fetch_candidate(base_url: str, adapter_profile: str) -> dict[str, str]:
    return {"base_url": base_url.strip().rstrip("/"), "adapter_profile": _normalize_native_adapter(adapter_profile)}

def _unique_model_fetch_candidates(values: list[dict[str, str]]) -> list[dict[str, str]]:
    seen: set[tuple[str, str]] = set()
    result: list[dict[str, str]] = []
    for value in values:
        base_url = str(value.get("base_url") or "").strip().rstrip("/")
        adapter_profile = _normalize_native_adapter(value.get("adapter_profile"))
        if not base_url:
            continue
        key = (base_url, adapter_profile)
        if key in seen:
            continue
        seen.add(key)
        result.append({"base_url": base_url, "adapter_profile": adapter_profile})
    return result

def normalize_provider_secret(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value or "").strip()
    removable = {"\ufeff", "\u200b", "\u200c", "\u200d", "\u00b7", "\u2022", "\u2027", "\u2219", "\u25cf"}
    cleaned = "".join(ch for ch in normalized if ch not in removable and not ch.isspace())
    if not cleaned:
        raise ValueError("BYTE_MODEL_KEY_INVALID")
    if any(ord(ch) < 33 or ord(ch) > 126 for ch in cleaned):
        raise ValueError("BYTE_MODEL_KEY_INVALID")
    return cleaned

def _model_fetch_candidates(connection: ByteModelConnection, base_url: str, settings: Any, secret_key: str) -> list[dict[str, str]]:
    adapter_profile = _normalize_native_adapter(connection.adapter_profile)
    configured = str(getattr(settings, "model_gateway_auto_url", "") or "").strip().rstrip("/")
    candidates: list[dict[str, str]] = []
    if adapter_profile == BYTE_AUTO:
        secret_adapter = _native_adapter_from_secret(secret_key)
        if base_url and not _is_local_model_gateway(base_url):
            candidates.append(_model_fetch_candidate(base_url, _native_adapter_from_url(base_url, secret_adapter or BYTE_COMPATIBLE)))
        if configured and not _is_local_model_gateway(configured):
            candidates.append(_model_fetch_candidate(configured, _native_adapter_from_url(configured, secret_adapter or BYTE_COMPATIBLE)))
        if getattr(settings, "model_gateway_public_probe_enabled", True):
            if secret_adapter == BYTE_MESSAGES:
                candidates.append(_model_fetch_candidate(_native_default_messages_url(), BYTE_MESSAGES))
            elif secret_adapter == BYTE_GENERATIVE:
                candidates.append(_model_fetch_candidate(_native_default_generate_url(), BYTE_GENERATIVE))
            elif secret_adapter == BYTE_COMPATIBLE:
                candidates.extend(_model_fetch_candidate(value, _native_adapter_from_url(value, BYTE_COMPATIBLE)) for value in _public_compatible_bases())
            else:
                candidates.extend(
                    [
                        _model_fetch_candidate(native_default_base_url(BYTE_COMPATIBLE), BYTE_COMPATIBLE),
                        _model_fetch_candidate(native_default_base_url(BYTE_REASONING), BYTE_REASONING),
                    ]
                )
        return _unique_model_fetch_candidates(candidates)
    if adapter_profile == BYTE_COMPATIBLE and connection.adapter_profile == "byte_adapter":
        candidates: list[str] = []
        if base_url and not _is_local_model_gateway(base_url) and base_url != configured:
            candidates.append(base_url)
        if configured and not _is_local_model_gateway(configured):
            candidates.append(configured)
        if getattr(settings, "model_gateway_public_probe_enabled", True):
            candidates.extend(_public_compatible_bases())
        candidates.append(base_url)
        if configured and _is_local_model_gateway(configured):
            candidates.append(configured)
        return [_model_fetch_candidate(value, _native_adapter_from_url(value, BYTE_COMPATIBLE)) for value in _unique_urls(candidates)]
    if settings.model_gateway_override_enabled and connection.adapter_profile == "byte_compatible":
        return [_model_fetch_candidate(value, BYTE_COMPATIBLE) for value in _unique_urls([settings.model_gateway_compatible_url, base_url])]
    selected_base = base_url
    if not selected_base:
        selected_base = native_default_base_url(adapter_profile)
    return _unique_model_fetch_candidates([_model_fetch_candidate(selected_base, adapter_profile)])

async def _fetch_model_payload(candidate: dict[str, str] | str, secret_key: str, timeout_seconds: float) -> tuple[str, list[dict[str, Any]], str, str]:
    if isinstance(candidate, dict):
        base_url = str(candidate.get("base_url") or "").strip().rstrip("/")
        adapter_profile = _normalize_native_adapter(candidate.get("adapter_profile"))
    else:
        base_url = str(candidate or "").strip().rstrip("/")
        adapter_profile = BYTE_COMPATIBLE
    try:
        listing = await native_list_models(base_url, secret_key, adapter_profile, timeout_seconds)
    except UnicodeEncodeError:
        raise ValueError("BYTE_MODEL_KEY_INVALID")
    except ByteNativeError as exc:
        if exc.code == "BYTE_MODEL_KEY_REJECTED":
            raise ValueError("BYTE_MODEL_KEY_REJECTED")
        if exc.code == "BYTE_NATIVE_ROUTE_UNAVAILABLE":
            raise ValueError("BYTE_MODEL_LIST_UNAVAILABLE")
        if exc.code == "BYTE_NATIVE_UNAVAILABLE":
            raise ValueError("BYTE_MODEL_GATEWAY_UNREACHABLE")
        raise ValueError("BYTE_MODEL_GATEWAY_ERROR")
    try:
        discovered = _normalize_model_payload(listing.payload)
    except Exception:
        raise ValueError("BYTE_MODEL_LIST_INVALID")
    if not discovered:
        raise ValueError("BYTE_MODEL_LIST_EMPTY")
    return listing.url, discovered, listing.base_url, listing.adapter_profile

async def resolve_connection_model_pricing(session: AsyncSession, item: ByteProviderModel, cache: dict[str, Any] | None = None) -> dict[str, Any] | None:
    if not item.connection_id:
        return None
    if cache is None:
        cache = {}
    cache_key = f"connection_models:{item.connection_id}"
    connection_payload = cache.get(cache_key)
    if connection_payload is None:
        connection_payload = {"models_url": "", "rows": []}
        connection = await session.get(ByteModelConnection, int(item.connection_id))
        if connection is not None:
            settings = get_settings()
            try:
                base_url = decrypt_text(connection.base_url_cipher).rstrip("/")
                raw_secret_key = decrypt_text(connection.secret_cipher)
                secret_key = normalize_provider_secret(raw_secret_key)
                if secret_key != raw_secret_key:
                    connection.secret_cipher = encrypt_text(secret_key)
                    connection.secret_last4 = secret_key[-4:] if len(secret_key) >= 4 else "****"
                timeout_seconds = min(8.0, max(2.0, float(settings.request_timeout_seconds)))
                for candidate in _model_fetch_candidates(connection, base_url, settings, secret_key):
                    try:
                        models_url, discovered, _, _ = await _fetch_model_payload(candidate, secret_key, timeout_seconds)
                        connection_payload = {"models_url": models_url, "rows": discovered}
                        break
                    except (ValueError, httpx.RequestError):
                        continue
            except Exception:
                connection_payload = {"models_url": "", "rows": []}
        cache[cache_key] = connection_payload
    query_keys = _model_lookup_keys(item.model_id, item.display_label)
    for row in connection_payload.get("rows", []):
        input_price = row.get("input_price_per_million")
        output_price = row.get("output_price_per_million")
        if input_price is None or output_price is None:
            continue
        row_keys = _model_lookup_keys(row.get("model_id"), row.get("display_label"))
        if query_keys.intersection(row_keys):
            return {
                "model_id": row["model_id"],
                "display_label": row["display_label"],
                "input_price_per_million": float(input_price),
                "output_price_per_million": float(output_price),
                "currency": row["currency"],
                "context_window": row["context_window"],
                "source_url": connection_payload.get("models_url") or "",
                "source_type": "model_endpoint",
                "source_label": "Byte Model Endpoint",
                "confidence": 0.95,
                "expires_days": 30,
                "raw": row.get("raw") or {},
            }
    return None

async def create_model_connection(
    session: AsyncSession,
    *,
    org_id: int,
    created_by: str,
    label: str,
    base_url: str,
    secret_key: str,
    adapter_profile: str,
    default_model_prefix: str = "",
) -> ByteModelConnection:
    secret_key = normalize_provider_secret(secret_key)
    normalized_label = label.strip()[:160] or f"Byte Model API ****{secret_key[-4:] if len(secret_key) >= 4 else '****'}"
    candidate = normalized_label
    existing = await session.execute(select(ByteModelConnection).where(ByteModelConnection.org_id == org_id, ByteModelConnection.label == candidate))
    if existing.scalar_one_or_none():
        suffix = uuid4().hex[:6]
        candidate = f"{normalized_label[:153]}-{suffix}"
    endpoint = ByteEndpoint(
        org_id=org_id,
        label=f"byte-org-{org_id}-connection-{uuid4().hex[:12]}",
        endpoint_cipher=encrypt_text(base_url.rstrip("/")),
        secret_cipher=encrypt_text(secret_key),
        adapter_profile=adapter_profile or "byte_adapter",
        status="ready",
        secret_last4=secret_key[-4:] if len(secret_key) >= 4 else "****",
    )
    session.add(endpoint)
    await session.flush()
    connection = ByteModelConnection(
        org_id=org_id,
        created_by=created_by,
        endpoint_id=endpoint.id,
        label=candidate,
        base_url_cipher=encrypt_text(base_url.rstrip("/")),
        secret_cipher=encrypt_text(secret_key),
        adapter_profile=adapter_profile or "byte_adapter",
        default_model_prefix=default_model_prefix or "",
        status="configured",
        secret_last4=secret_key[-4:] if len(secret_key) >= 4 else "****",
    )
    session.add(connection)
    await session.commit()
    await session.refresh(connection)
    return connection

async def list_model_connections(session: AsyncSession, org_id: int) -> list[ByteModelConnection]:
    result = await session.execute(select(ByteModelConnection).where(ByteModelConnection.org_id == org_id).order_by(ByteModelConnection.id.desc()))
    return list(result.scalars())

async def get_model_connection(session: AsyncSession, org_id: int, connection_id: int) -> ByteModelConnection:
    item = await session.get(ByteModelConnection, connection_id)
    if item is None or item.org_id != org_id:
        raise LookupError("BYTE_MODEL_CONNECTION_NOT_FOUND")
    return item


async def delete_model_connection(session: AsyncSession, org_id: int, connection_id: int) -> dict[str, int]:
    """Remove a saved native LLM key and every artifact derived from it.

    Cascade: provider model rows (the imported model list), pricing snapshots,
    the aliases bound to this connection's exclusive endpoint, the endpoint
    itself, and finally the connection record. The endpoint is created per
    connection in `create_model_connection`, so removing it alongside the
    connection is safe; we additionally guard with `org_id` on every delete to
    keep tenants isolated.
    """
    connection = await get_model_connection(session, org_id, connection_id)
    endpoint_id = int(connection.endpoint_id) if connection.endpoint_id else 0

    model_rows = await session.execute(
        select(ByteProviderModel).where(
            ByteProviderModel.org_id == org_id,
            ByteProviderModel.connection_id == connection.id,
        )
    )
    provider_models = list(model_rows.scalars())
    alias_ids = {int(item.alias_id) for item in provider_models if item.alias_id}

    models_deleted = 0
    if provider_models:
        delete_models = await session.execute(
            delete(ByteProviderModel).where(
                ByteProviderModel.org_id == org_id,
                ByteProviderModel.connection_id == connection.id,
            )
        )
        models_deleted = int(delete_models.rowcount or 0)

    snapshots_deleted_result = await session.execute(
        delete(BytePricingSnapshot).where(
            BytePricingSnapshot.org_id == org_id,
            BytePricingSnapshot.connection_id == connection.id,
        )
    )
    snapshots_deleted = int(snapshots_deleted_result.rowcount or 0)

    aliases_deleted = 0
    if endpoint_id:
        endpoint_alias_rows = await session.execute(
            select(ByteAlias.id).where(
                ByteAlias.org_id == org_id,
                ByteAlias.endpoint_id == endpoint_id,
            )
        )
        alias_ids.update(int(value) for value in endpoint_alias_rows.scalars())
    if alias_ids:
        delete_aliases = await session.execute(
            delete(ByteAlias).where(
                ByteAlias.org_id == org_id,
                ByteAlias.id.in_(alias_ids),
            )
        )
        aliases_deleted = int(delete_aliases.rowcount or 0)

    # Delete the connection FIRST — its `endpoint_id` FK still points at the
    # endpoint, so deleting the endpoint before flushing the connection delete
    # raises ForeignKeyViolationError on Postgres. SQLite tolerates it; CI on
    # SQLite hid this until the prod (Postgres) deploy.
    await session.delete(connection)
    await session.flush()

    endpoint_deleted = 0
    if endpoint_id:
        # An engine profile may also reference this endpoint via its nullable
        # `endpoint_id` FK; NULL those out before deleting the endpoint so a
        # profile pinned to a deleted provider doesn't block the cleanup.
        profile_refs = await session.execute(
            select(ByteEngineProfile).where(
                ByteEngineProfile.org_id == org_id,
                ByteEngineProfile.endpoint_id == endpoint_id,
            )
        )
        for profile in profile_refs.scalars():
            profile.endpoint_id = None
        await session.flush()

        endpoint = await session.get(ByteEndpoint, endpoint_id)
        if endpoint is not None and endpoint.org_id == org_id:
            await session.delete(endpoint)
            endpoint_deleted = 1

    await session.commit()

    return {
        "models": models_deleted,
        "aliases": aliases_deleted,
        "snapshots": snapshots_deleted,
        "endpoints": endpoint_deleted,
    }


async def _provider_model_for_alias(session: AsyncSession, alias: ByteAlias) -> ByteProviderModel | None:
    result = await session.execute(select(ByteProviderModel).where(ByteProviderModel.alias_id == alias.id, ByteProviderModel.org_id == alias.org_id))
    return result.scalar_one_or_none()

async def billing_quote_for_alias(session: AsyncSession, tokens_in: int, tokens_out: int, alias: ByteAlias) -> dict[str, Any]:
    provider_model = await _provider_model_for_alias(session, alias)
    if provider_model:
        verified = provider_model.pricing_status == "verified" and bool(provider_model.price_snapshot_id)
        input_price = provider_model.input_price_per_million if verified else 0.0
        output_price = provider_model.output_price_per_million if verified else 0.0
        cost = ((tokens_in / 1_000_000) * input_price) + ((tokens_out / 1_000_000) * output_price)
        return {
            "cost_usd": cost,
            "pricing_status": provider_model.pricing_status,
            "price_snapshot_id": provider_model.price_snapshot_id if verified else "",
            "input_price_per_million": input_price,
            "output_price_per_million": output_price,
            "billing_currency": provider_model.currency or "USD",
            "usage_source": "estimated",
        }
    legacy_verified = alias.input_price_per_million > 0 or alias.output_price_per_million > 0
    cost = request_cost(tokens_in, tokens_out, alias) if legacy_verified else 0.0
    return {
        "cost_usd": cost,
        "pricing_status": "verified" if legacy_verified else "pending",
        "price_snapshot_id": "",
        "input_price_per_million": alias.input_price_per_million if legacy_verified else 0.0,
        "output_price_per_million": alias.output_price_per_million if legacy_verified else 0.0,
        "billing_currency": "USD",
        "usage_source": "estimated",
    }

def _is_internal_dev_model(item: ByteProviderModel) -> bool:
    return item.model_id == "byte-dev" or item.display_label == "Byte Dev"

def _model_unit_cost(item: ByteProviderModel) -> float:
    return float(item.input_price_per_million or 0.0) + float(item.output_price_per_million or 0.0)

async def auto_pair_status(session: AsyncSession, org_id: int, *, compare_only: bool = False) -> dict[str, Any]:
    query = select(ByteProviderModel).where(
        ByteProviderModel.org_id == org_id,
        ByteProviderModel.enabled.is_(True),
        ByteProviderModel.pricing_status == "verified",
    )
    if compare_only:
        query = query.where(ByteProviderModel.compare_enabled.is_(True))
    result = await session.execute(query.order_by(ByteProviderModel.id.desc()))
    # Chat routing candidates only: an embedding/audio/image-only model must never enter the
    # pair or N-way pool just because it is the cheapest enabled model.
    rows = [item for item in result.scalars() if not _is_internal_dev_model(item) and not is_non_chat_model(str(item.model_id or ""))]
    enabled_aliases: dict[int, ByteAlias] = {}
    for item in rows:
        if not item.alias_id:
            continue
        alias = await session.get(ByteAlias, int(item.alias_id))
        if alias is not None and alias.enabled:
            enabled_aliases[item.id] = alias
    rows = [item for item in rows if item.id in enabled_aliases and _model_unit_cost(item) > 0]
    if len(rows) < 2:
        return {
            "ready": False,
            "error_code": "BYTE_AUTO_PAIR_INCOMPLETE",
            "baseline": None,
            "efficiency": None,
            "model_count": len(rows),
        }
    baseline = max(rows, key=lambda item: (_model_unit_cost(item), item.output_price_per_million, item.id))
    efficiency = min(rows, key=lambda item: (_model_unit_cost(item), item.output_price_per_million, item.id))
    if baseline.id == efficiency.id:
        return {
            "ready": False,
            "error_code": "BYTE_AUTO_PAIR_INCOMPLETE",
            "baseline": None,
            "efficiency": None,
            "model_count": len(rows),
        }
    return {
        "ready": True,
        "error_code": "",
        "baseline": baseline,
        "efficiency": efficiency,
        "baseline_alias": enabled_aliases[baseline.id],
        "efficiency_alias": enabled_aliases[efficiency.id],
        "model_count": len(rows),
    }

async def enabled_model_candidates(session: AsyncSession, org_id: int) -> list[dict[str, Any]]:
    """The full enabled+verified-priced candidate set for N-way routing (Phase 4), parallel to
    auto_pair_status but WITHOUT the collapse to cheapest/priciest. Same eligibility filter
    (enabled provider model, verified pricing, not the internal dev model, enabled alias,
    unit_cost > 0). Returns one dict per row with the baseline/efficiency role tags (priciest =
    baseline, cheapest = efficiency, the rest = mid). Empty list when none qualify."""
    query = select(ByteProviderModel).where(
        ByteProviderModel.org_id == org_id,
        ByteProviderModel.enabled.is_(True),
        ByteProviderModel.pricing_status == "verified",
    )
    result = await session.execute(query.order_by(ByteProviderModel.id.desc()))
    # Chat routing candidates only: an embedding/audio/image-only model must never enter the
    # pair or N-way pool just because it is the cheapest enabled model.
    rows = [item for item in result.scalars() if not _is_internal_dev_model(item) and not is_non_chat_model(str(item.model_id or ""))]
    enabled_aliases: dict[int, ByteAlias] = {}
    for item in rows:
        if not item.alias_id:
            continue
        alias = await session.get(ByteAlias, int(item.alias_id))
        if alias is not None and alias.enabled:
            enabled_aliases[item.id] = alias
    rows = [item for item in rows if item.id in enabled_aliases and _model_unit_cost(item) > 0]
    if not rows:
        return []
    baseline = max(rows, key=lambda item: (_model_unit_cost(item), item.output_price_per_million, item.id))
    efficiency = min(rows, key=lambda item: (_model_unit_cost(item), item.output_price_per_million, item.id))
    candidates: list[dict[str, Any]] = []
    for item in rows:
        if item.id == baseline.id:
            role = "baseline"
        elif item.id == efficiency.id:
            role = "efficiency"
        else:
            role = "mid"
        candidates.append({
            "alias": enabled_aliases[item.id].alias,
            "alias_obj": enabled_aliases[item.id],
            "provider_model": item,
            "unit_cost": _model_unit_cost(item),
            "role": role,
        })
    return candidates

async def auto_pair_roles(session: AsyncSession, org_id: int) -> dict[int, str]:
    status = await auto_pair_status(session, org_id)
    if not status.get("ready"):
        return {}
    baseline = status.get("baseline")
    efficiency = status.get("efficiency")
    roles: dict[int, str] = {}
    if isinstance(baseline, ByteProviderModel):
        roles[baseline.id] = "direct_baseline"
    if isinstance(efficiency, ByteProviderModel):
        roles[efficiency.id] = "byte_efficiency"
    return roles

def _byte_step_policy(
    *,
    prompt: str,
    preset: str,
    savings_pct: float,
    decision_score: float,
    quality_fallback_available: bool,
) -> dict[str, Any]:
    tokens = approx_tokens(prompt)
    lowered = prompt.lower()
    high_precision_terms = (
        "verbatim",
        "exact",
        "must not change",
        "do not change",
        "legal",
        "medical",
        "security",
        "financial",
        "json",
        "schema",
        "migration",
        "production",
    )
    risk_hits = [term for term in high_precision_terms if term in lowered]
    long_context = tokens >= 1800
    risk_score = min(1.0, 0.16 * len(risk_hits) + (0.18 if long_context else 0.0) + (0.12 if decision_score >= 0.82 else 0.0))
    cheap_confidence = min(1.0, savings_pct + max(0.0, 0.82 - decision_score) * 0.65 + (0.12 if quality_fallback_available else 0.0))
    if preset in {"max_savings", "maximum"}:
        min_confidence = 0.34 if quality_fallback_available else 0.52
        max_risk = 0.82 if quality_fallback_available else 0.42
    elif preset == "lowest_latency":
        min_confidence = 0.30 if tokens <= 2200 else 0.44
        max_risk = 0.70 if quality_fallback_available else 0.36
    elif preset == "reliability_first":
        min_confidence = 0.86
        max_risk = 0.22
    else:
        min_confidence = 0.62 if quality_fallback_available else 0.76
        max_risk = 0.48 if quality_fallback_available else 0.28
    selected_policy = "efficiency" if cheap_confidence >= min_confidence and risk_score <= max_risk else "precision"
    if preset == "balanced" and decision_score >= 0.86:
        selected_policy = "precision"
    return {
        "policy": "Byte Step Policy",
        "preset": preset,
        "prompt_tokens": tokens,
        "savings_pct": round(savings_pct, 5),
        "decision_score": round(decision_score, 5),
        "cheap_confidence": round(cheap_confidence, 5),
        "min_confidence": round(min_confidence, 5),
        "risk_score": round(risk_score, 5),
        "max_risk": round(max_risk, 5),
        "risk_terms": risk_hits[:8],
        "quality_fallback_available": bool(quality_fallback_available),
        "selected_policy": selected_policy,
    }

# Phase 5 lowest_latency tilt: minimum normalized measured-latency gap (≈ this many ms at the
# 4000ms scale) before the tilt fires, so jitter inside the deadband never flips the lane. The
# quality guard caps how much measured pass-rate the faster lane may give up to win on latency.
_CAPABILITY_LATENCY_TILT_DEADBAND = 0.05
_CAPABILITY_LATENCY_TILT_PASS_GUARD = 0.10


def _capability_latency_tilt(
    cap: dict[str, float], current_lane: str, preset: str
) -> tuple[str, dict[str, Any]]:
    """Bounded measured-latency tilt for the lowest_latency preset. Returns the (possibly changed)
    lane plus a trace. Only fires for preset == 'lowest_latency' with live observations
    (cap_observed == 1.0); for every other preset it is a strict no-op so reliability_first /
    balanced / max_savings are untouched. It only DOWN-tilts to efficiency when efficiency is both
    meaningfully faster AND not materially worse on the verifier (so it never sends quality-critical
    work to a fast-but-weak lane), and only UP-tilts to the strong baseline when the baseline is
    meaningfully faster AND not the higher-error lane. The deadband prevents jitter from flipping
    the lane. Additive: it tilts the pair lane already chosen, never the score."""
    trace: dict[str, Any] = {
        "applied": False,
        "preset": preset,
        "from_lane": current_lane,
        "eff_latency_norm": round(float(cap.get("cap_eff_latency_norm", 0.0) or 0.0), 5),
        "strong_latency_norm": round(float(cap.get("cap_strong_latency_norm", 0.0) or 0.0), 5),
        "latency_gap_norm": round(float(cap.get("cap_latency_gap_norm", 0.0) or 0.0), 5),
    }
    if preset != "lowest_latency" or float(cap.get("cap_observed", 0.0) or 0.0) < 1.0:
        trace["to_lane"] = current_lane
        return current_lane, trace
    # cap_latency_gap_norm = (eff_latency - strong_latency) / scale: positive => efficiency slower.
    gap = float(cap.get("cap_latency_gap_norm", 0.0) or 0.0)
    eff_pass = float(cap.get("cap_eff_pass_rate", 0.0) or 0.0)
    strong_pass = float(cap.get("cap_strong_pass_rate", 0.0) or 0.0)
    eff_error = float(cap.get("cap_eff_error_rate", 0.0) or 0.0)
    strong_error = float(cap.get("cap_strong_error_rate", 0.0) or 0.0)
    tilted = current_lane
    if gap <= -_CAPABILITY_LATENCY_TILT_DEADBAND and current_lane == "precision":
        # Efficiency is meaningfully faster: tilt down only if it does not give up too much quality.
        if eff_pass >= strong_pass - _CAPABILITY_LATENCY_TILT_PASS_GUARD:
            tilted = "efficiency"
    elif gap >= _CAPABILITY_LATENCY_TILT_DEADBAND and current_lane == "efficiency":
        # The strong baseline is meaningfully faster: tilt up only if it is not the higher-error lane.
        if strong_error <= eff_error:
            tilted = "precision"
    trace["to_lane"] = tilted
    trace["applied"] = tilted != current_lane
    return tilted, trace

async def decide_auto_route(
    session: AsyncSession,
    org_id: int,
    prompt: str,
    surface: str,
    *,
    preset: str = "balanced",
    quality_fallback_available: bool = True,
    policy_trace: dict[str, Any] | None = None,
    intent_class: str = "unknown",
    risk_state: str = "eligible",
) -> Any:
    status = await auto_pair_status(session, org_id)
    if not status.get("ready"):
        raise LookupError("BYTE_AUTO_PAIR_INCOMPLETE")
    efficiency_alias = status["efficiency_alias"].alias
    baseline_alias = status["baseline_alias"].alias
    preset_name = str(preset or "balanced")
    if preset_name == "reliability_first":
        # The preset's contract is the STRONG baseline — its own comment elsewhere reads
        # "reliability_first = strong baseline". The old path gave it savings_floor=1.0, which
        # always raised BYTE_AUTO_PAIR_SAVINGS_FLOOR, and the caller's LookupError fallback then
        # served the CHEAPEST alias with routing_status=inactive — the exact inversion of the
        # preset (and an inactive status also disarmed cascade escalation + quality fallback).
        # Branch BEFORE every floor/quote gate: pin the baseline, record the decision, return a
        # live routed decision so routing_status stays "active" and the escalation edge plus the
        # quality fallback remain armed. Bandit/kNN/N-way perturbation is deliberately skipped —
        # a quality pin must not be explored away.
        decision = make_decision(
            profile_slug=AUTO_ROUTER_PROFILE,
            router_kind="byte_matrix",
            efficient_alias=efficiency_alias,
            strong_alias=baseline_alias,
            threshold=AUTO_ROUTER_THRESHOLD,
            prompt=prompt,
            artifact_config={},
        )
        decision = replace(decision, selected_alias=baseline_alias, selected_lane="precision", threshold=0.0)
        if policy_trace is not None:
            policy_trace.update({
                "policy": "Byte Step Policy",
                "preset": preset_name,
                "selected_policy": "precision",
                "selected_reason": "reliability_first_baseline_pin",
                "verified_route_floor": VERIFIED_ROUTE_SAVINGS_FLOOR,
            })
        recorded = await record_router_decision(session, decision, surface, org_id=org_id)
        return replace(decision, decision_id=int(getattr(recorded, "id", 0) or 0))
    prompt_tokens = approx_tokens(prompt)
    expected_output_tokens = max(16, min(2048, int(prompt_tokens * 0.65) or 16))
    baseline_quote = await billing_quote_for_alias(session, prompt_tokens, expected_output_tokens, status["baseline_alias"])
    efficiency_quote = await billing_quote_for_alias(session, prompt_tokens, expected_output_tokens, status["efficiency_alias"])
    baseline_cost = float(baseline_quote["cost_usd"])
    efficiency_cost = float(efficiency_quote["cost_usd"])
    if efficiency_cost >= baseline_cost:
        raise LookupError("BYTE_AUTO_PAIR_NO_SAVINGS")
    savings_pct = ((baseline_cost - efficiency_cost) / baseline_cost) if baseline_cost > 0 else 0.0
    # "manual" routes like balanced (the org's per-layer toggles rule, not a poisoned floor): the
    # old 1.0 floor sent every manual-preset auto request down the same cheapest-alias fallback.
    savings_floor = VERIFIED_ROUTE_SAVINGS_FLOOR if preset_name in {"balanced", "max_savings", "lowest_latency", "maximum", "manual"} else 1.0
    if savings_pct < savings_floor:
        raise LookupError("BYTE_AUTO_PAIR_SAVINGS_FLOOR")
    threshold = 0.86 if preset_name == "balanced" else AUTO_ROUTER_THRESHOLD
    # Phase 5: load the measured-capability features for the pair alongside the learned model.
    # Returns '' (no key set) when the flag is off, so make_decision's merge is a no-op and the
    # decision is byte-for-byte unchanged from the Phase-1 / heuristic path.
    capability_json = await _load_capability_features(session, org_id, efficiency_alias, baseline_alias)
    artifact_config: dict[str, Any] = {"byte_learned_model": await _load_learned_router_model(session, org_id, "byte_matrix")}
    if capability_json:
        artifact_config["byte_capability_features"] = capability_json
    decision = make_decision(
        profile_slug=AUTO_ROUTER_PROFILE,
        router_kind="byte_matrix",
        efficient_alias=efficiency_alias,
        strong_alias=baseline_alias,
        threshold=threshold,
        prompt=prompt,
        artifact_config=artifact_config,
    )
    # Phase 3 online policy: perturb the decision_score with a Thompson sample BEFORE the step
    # policy consumes it (load-bearing order). off => no-op; shadow => log only; active => perturb.
    org_opt = await ensure_optimization_settings(session, org_id)
    # Phase 6 kNN blend: nudge decision_score toward the outcome of similar past queries before
    # the bandit + step policy consume it. off => skip; shadow => log; active => blend + re-pick.
    knn_trace: dict[str, Any] = {}
    if get_settings().router_knn_mode != "off" and bool(getattr(org_opt, "router_knn_enabled", True)):
        decision, knn_trace = await _apply_router_knn(session, int(org_id), decision, prompt, efficiency_alias, baseline_alias)
        if policy_trace is not None and knn_trace:
            policy_trace.update(knn_trace)
    bandit_trace: dict[str, Any] = {}
    if get_settings().router_bandit_mode != "off" and bool(getattr(org_opt, "router_bandit_enabled", True)):
        decision, bandit_trace = await _apply_router_bandit(
            session, org_id, decision, intent_class=intent_class, risk_state=risk_state, preset=preset_name,
        )
    policy = _byte_step_policy(
        prompt=prompt,
        preset=preset_name,
        savings_pct=savings_pct,
        decision_score=float(getattr(decision, "decision_score", 0.0) or 0.0),
        quality_fallback_available=quality_fallback_available,
    )
    if policy_trace is not None:
        policy_trace.update({**policy, "verified_route_floor": VERIFIED_ROUTE_SAVINGS_FLOOR})
        if bandit_trace:
            policy_trace.update(bandit_trace)
    if policy["selected_policy"] == "efficiency" and decision.selected_alias == baseline_alias:
        decision = replace(decision, selected_alias=efficiency_alias, selected_lane="efficiency", threshold=1.0)
    elif policy["selected_policy"] == "precision" and decision.selected_alias == efficiency_alias:
        decision = replace(decision, selected_alias=baseline_alias, selected_lane="precision", threshold=0.0)
    # Phase 5 measured-latency tilt: for the lowest_latency preset, nudge the already-chosen pair
    # lane toward the lower-measured-latency alias when live observations exist. Bounded + gated by
    # the capability flag (capability_json is '' when off, so this whole block is a no-op) and the
    # min-requests floor (baked into capability_features). Never fires for any other preset, so
    # reliability_first stays a pure quality pick. Records the measured latency in the policy trace.
    if capability_json and get_settings().router_capability_features and preset_name == "lowest_latency":
        try:
            cap = json.loads(capability_json)
        except (TypeError, json.JSONDecodeError):
            cap = {}
        if isinstance(cap, dict) and cap:
            tilted_lane, tilt_trace = _capability_latency_tilt(cap, decision.selected_lane, preset_name)
            if policy_trace is not None:
                policy_trace["capability_latency_tilt"] = tilt_trace
            if tilted_lane != decision.selected_lane:
                if tilted_lane == "efficiency":
                    decision = replace(decision, selected_alias=efficiency_alias, selected_lane="efficiency", threshold=1.0)
                else:
                    decision = replace(decision, selected_alias=baseline_alias, selected_lane="precision", threshold=0.0)
    # Phase 4 N-way routing: generalise the 2-model pair to an argmax over ALL enabled+verified-
    # priced candidates ranked by quality-per-dollar / quality-per-second. off => skipped entirely
    # (served alias is exactly the pair pick above). shadow => rank + record the trace but route by
    # the pair. active => serve the argmax. Any error or < min candidates keeps the pair decision
    # (never worse than today). KEEPS profile_slug==AUTO_ROUTER_PROFILE and the {efficiency,precision}
    # lane invariant so CascadePolicy.for_request and routing_baseline_alias stay correct.
    if get_settings().router_nway_mode != "off" and bool(getattr(org_opt, "router_nway_enabled", True)):
        decision = await _apply_nway_route(
            session, org_id, decision,
            baseline_alias=baseline_alias,
            prompt_tokens=prompt_tokens,
            expected_output_tokens=expected_output_tokens,
            preset=preset_name,
            policy_trace=policy_trace,
        )
    recorded = await record_router_decision(session, decision, surface, org_id=org_id)
    return replace(decision, decision_id=int(getattr(recorded, "id", 0) or 0))


async def _apply_nway_route(
    session: AsyncSession,
    org_id: int,
    decision: Any,
    *,
    baseline_alias: str,
    prompt_tokens: int,
    expected_output_tokens: int,
    preset: str,
    policy_trace: dict[str, Any] | None,
) -> Any:
    """Rank all enabled+verified-priced candidates and (in active mode) serve the argmax. Returns
    the possibly-rewritten ByteDecision; on any failure or too-few candidates returns the input
    decision unchanged. The ranking always uses decision.decision_score (the Phase 1 / heuristic
    point estimate) as the difficulty signal so harder prompts up-weight stronger aliases."""
    settings = get_settings()
    try:
        from byte_router import ranking

        candidates = await enabled_model_candidates(session, org_id)
        if len(candidates) < settings.router_nway_min_candidates:
            return decision  # auto-fallback to the 2-model pair
        # One bulk capability lookup for every candidate alias.
        alias_names = [str(c["alias"]) for c in candidates]
        obs_rows = (await session.execute(
            select(ByteModelCapabilityObservation).where(
                ByteModelCapabilityObservation.org_id == org_id,
                ByteModelCapabilityObservation.alias.in_(alias_names),
            )
        )).scalars().all()
        obs_by_alias = {str(row.alias): row for row in obs_rows}
        ranking_input: list[dict[str, Any]] = []
        for cand in candidates:
            quote = await billing_quote_for_alias(
                session, prompt_tokens, expected_output_tokens, cand["alias_obj"]
            )
            obs = obs_by_alias.get(str(cand["alias"]))
            ranking_input.append({
                "alias": str(cand["alias"]),
                "role": str(cand["role"]),
                "unit_cost": float(cand["unit_cost"]),
                "cost_usd": float(quote["cost_usd"]),
                "avg_latency_ms": float(getattr(obs, "avg_latency_ms", 0.0) or 0.0) if obs else 0.0,
                "verifier_pass_rate": float(getattr(obs, "verifier_pass_rate", 0.0) or 0.0) if obs else 0.0,
                "request_count": int(getattr(obs, "request_count", 0) or 0) if obs else 0,
            })
        try:
            features = json.loads(getattr(decision, "feature_json", "") or "{}")
        except (TypeError, json.JSONDecodeError):
            features = {}
        ranked = ranking.rank_models(
            ranking_input,
            features if isinstance(features, dict) else {},
            float(getattr(decision, "decision_score", 0.0) or 0.0),
            preset,
            min_alias_requests=settings.router_nway_min_alias_requests,
        )
        if not ranked:
            return decision
        top = ranked[0]
        if policy_trace is not None:
            policy_trace["nway"] = {
                "mode": settings.router_nway_mode,
                "preset": preset,
                "candidate_count": len(ranked),
                "selected_alias": top.alias,
                "pair_alias": decision.selected_alias,
                "ranking": [r.model_dump() for r in ranked],
            }
        # shadow => record the trace only; the served alias stays the 2-model pick.
        if settings.router_nway_mode != "active":
            return decision
        nway_alias = top.alias
        if nway_alias == decision.selected_alias:
            return decision
        is_baseline = nway_alias == baseline_alias
        return replace(
            decision,
            selected_alias=nway_alias,
            selected_lane="precision" if is_baseline else "efficiency",
            threshold=0.0 if is_baseline else 1.0,
        )
    except Exception:
        # Never worse than the 2-model decision on any N-way error.
        return decision

async def _chat_capable_enabled_aliases(session: AsyncSession, org_id: int) -> list[ByteAlias]:
    """The org's enabled aliases that can serve a CHAT completion, in id order.

    Every chat auto-selection (auto router fallback, contract aliases, seamless fallback,
    alias-savings efficiency candidate) draws from this set, so an embedding/audio/image-only
    model is never picked to serve a chat request. Conservative like is_non_chat_model: an
    undecryptable or unknown model id stays in the set."""
    result = await session.execute(
        select(ByteAlias)
        .where(ByteAlias.org_id == org_id)
        .where(ByteAlias.enabled.is_(True))
        .order_by(ByteAlias.id.asc())
    )
    aliases = list(result.scalars().all())
    return [alias for alias in aliases if not is_non_chat_model(_decrypt_or_empty(alias.model_cipher))]

async def first_enabled_alias(session: AsyncSession, org_id: int) -> ByteAlias:
    aliases = await _chat_capable_enabled_aliases(session, org_id)
    if not aliases:
        raise LookupError("BYTE_ALIAS_NOT_CONFIGURED")
    return aliases[0]

async def lowest_cost_enabled_alias(session: AsyncSession, org_id: int) -> ByteAlias:
    aliases = await _chat_capable_enabled_aliases(session, org_id)
    if not aliases:
        raise LookupError("BYTE_ALIAS_NOT_CONFIGURED")
    priced: list[tuple[float, int, ByteAlias]] = []
    for alias in aliases:
        quote = await billing_quote_for_alias(session, 1, 1, alias)
        if quote["pricing_status"] == "verified":
            priced.append((float(quote["cost_usd"]), int(alias.id or 0), alias))
    if priced:
        return min(priced, key=lambda item: (item[0], item[1]))[2]
    return aliases[0]

async def strongest_enabled_alias(session: AsyncSession, org_id: int) -> ByteAlias:
    # "deep"/"code" contract aliases: approximate the most capable enabled model by the
    # highest output price (stronger models cost more to run). Deterministic on ties (lowest
    # id), and raises BYTE_ALIAS_NOT_CONFIGURED only when nothing chat-capable is enabled.
    aliases = await _chat_capable_enabled_aliases(session, org_id)
    if not aliases:
        raise LookupError("BYTE_ALIAS_NOT_CONFIGURED")
    return max(aliases, key=lambda a: (float(a.output_price_per_million or 0.0), -(int(a.id or 0))))

# Generic "use my Byte model" sentinels. Any client that sends one of these (or omits the
# model) is routed to the org's enabled model via the auto-router instead of getting
# BYTE_ALIAS_NOT_CONFIGURED — so every client type just works once a provider is connected.
_BYTE_DEFAULT_MODEL_SENTINELS = frozenset({"", "byte", "byte-default", "byte-auto", "byte-router-auto", "default"})
# Stable public alias contract. Harnesses default to these instead of raw native model names,
# so swapping the underlying provider/model never produces BYTE_ALIAS_NOT_FOUND. "auto" routes
# via the matrix router; the rest resolve by intent over the org's enabled models.
_CONTRACT_DIRECT_ALIASES = frozenset({"cheap", "fast", "deep", "code"})


def _normalize_default_model(model: str | None) -> str:
    name = str(model or "").strip()
    return "auto" if name.lower() in _BYTE_DEFAULT_MODEL_SENTINELS else name


async def _arbitrage_alias_candidates(session: AsyncSession, org_id: int) -> list[dict[str, Any]]:
    # Endpoints are loaded EXPLICITLY via the join: the old lazy ``alias.endpoint`` access only
    # resolved when the endpoint already sat in the session's identity map (true for the incumbent,
    # loaded by resolve_alias) — any OTHER endpoint's lazy load raised under the async session and
    # the caller's catch-all silently reported the whole arbitrage layer as "error" for every
    # multi-endpoint org.
    result = await session.execute(
        select(ByteAlias, ByteEndpoint)
        .join(ByteEndpoint, ByteAlias.endpoint_id == ByteEndpoint.id)
        .where(ByteAlias.org_id == org_id)
        .where(ByteAlias.enabled.is_(True))
    )
    pairs = list(result.all())
    alias_names = [alias.alias for alias, _endpoint in pairs]
    # Bulk-join the per-alias MEASURED health (verifier pass-rate / error-rate / request-count /
    # avg-latency) from ByteModelCapabilityObservation and the model's context_window from
    # ByteProviderModel, so the best-execution viability build does not issue an N+1 of per-alias
    # selects on the hot path. Both maps are empty for a brand-new org (no observations / no provider
    # rows), which collapses viability to the cold-start parity prior -- byte-identical to today.
    obs_by_alias: dict[str, ByteModelCapabilityObservation] = {}
    ctx_by_alias: dict[str, int] = {}
    if alias_names:
        obs_rows = (await session.execute(
            select(ByteModelCapabilityObservation)
            .where(ByteModelCapabilityObservation.org_id == org_id, ByteModelCapabilityObservation.alias.in_(alias_names))
        )).scalars().all()
        obs_by_alias = {str(o.alias): o for o in obs_rows}
        prov_rows = (await session.execute(
            select(ByteProviderModel.byte_alias, ByteProviderModel.context_window)
            .where(ByteProviderModel.org_id == org_id, ByteProviderModel.byte_alias.in_(alias_names))
        )).all()
        ctx_by_alias = {str(name): int(cw or 0) for name, cw in prov_rows if name}
    candidates: list[dict[str, Any]] = []
    for alias, endpoint in pairs:
        if endpoint is None:
            continue
        model_ref = decrypt_text(alias.model_cipher)
        # UNCONDITIONAL chat-capability drop: canonicalisation is a fuzzy `.search()`, so a non-chat
        # sibling (a speech/embedding/image variant sharing the chat model's name stem) can register
        # as the chat model's arbitrage twin. The capability planner also filters non-chat, but that
        # filter is org-toggleable AND returns the UNFILTERED list when filtering empties it — this
        # layer must never see a non-chat candidate regardless.
        if is_non_chat_model(model_ref):
            continue
        obs = obs_by_alias.get(alias.alias)
        candidates.append({
            "alias": alias.alias,
            "model_ref": model_ref,
            "input_price_per_million": float(alias.input_price_per_million or 0.0),
            "output_price_per_million": float(alias.output_price_per_million or 0.0),
            "endpoint_url": decrypt_text(endpoint.endpoint_cipher),
            "adapter_profile": endpoint.adapter_profile or "",
            "enabled": True,
            # Measured-health + capacity fields the viability build consumes (absent == cold start).
            "verifier_pass_rate": float(getattr(obs, "verifier_pass_rate", 0.0) or 0.0) if obs is not None else None,
            "error_rate": float(getattr(obs, "error_rate", 0.0) or 0.0) if obs is not None else None,
            "request_count": int(getattr(obs, "request_count", 0) or 0) if obs is not None else 0,
            "avg_latency_ms": float(getattr(obs, "avg_latency_ms", 0.0) or 0.0) if obs is not None else 0.0,
            "context_window": int(ctx_by_alias.get(alias.alias, 0) or 0),
        })
    return candidates


def _candidate_channel_health(candidate: dict[str, Any], canonical: str) -> ChannelHealth:
    """Merge a candidate's three health sources into one ChannelHealth: the in-process per-channel
    latency/error EWMA (arbitrage_health), the persisted ByteModelCapabilityObservation (verifier
    pass-rate / error-rate / request-count / avg-latency), and the live concurrency headroom
    (native_adapters.headroom_for_host). The persisted observation is authoritative for request_count
    and quality (the in-process store is latency-only and resets on restart); the EWMA contributes the
    reactive latency signal. A candidate with no observation has request_count 0, which keeps it at the
    cold-start parity prior so the never-worse gate will not admit it on price alone."""
    from byte_provider_arbitrage.engine import detect_provider_channel

    from byte_api.arbitrage_health import channel_health_snapshot
    from byte_api.native_adapters import headroom_for_host

    channel = detect_provider_channel(str(candidate.get("endpoint_url") or ""), str(candidate.get("adapter_profile") or ""))
    snap = channel_health_snapshot(canonical, channel)
    obs_count = int(candidate.get("request_count") or 0)
    snap_count = int(snap.get("request_count") or 0)
    # ewma latency from the in-process store, falling back to the persisted mean when the store is cold.
    ewma_latency = float(snap.get("ewma_latency_ms") or 0.0) or float(candidate.get("avg_latency_ms") or 0.0)
    return ChannelHealth(
        avg_latency_ms=float(candidate.get("avg_latency_ms") or snap.get("avg_latency_ms") or 0.0),
        ewma_latency_ms=ewma_latency,
        error_rate=float(candidate.get("error_rate")) if candidate.get("error_rate") is not None else float(snap.get("error_rate") or 0.0),
        verifier_pass_rate=float(candidate.get("verifier_pass_rate")) if candidate.get("verifier_pass_rate") is not None else 1.0,
        request_count=max(obs_count, snap_count),
        headroom=headroom_for_host(str(candidate.get("endpoint_url") or "")),
        consecutive_failures=int(snap.get("consecutive_failures") or 0),
        quality_drift=float(candidate.get("quality_drift") or 0.0),
    )


def _build_arbitrage_health(
    candidates: list[dict[str, Any]],
    canonical: str,
    *,
    current_alias: str,
    current_endpoint_url: str,
    current_adapter_profile: str,
) -> tuple[dict[str, ChannelHealth], ChannelHealth | None]:
    """Build the per-alias ChannelHealth map + the incumbent's health for find_cheapest_channel. Only
    candidates on the SAME canonical model are scored (a cross-model alias is never an arbitrage twin).
    The incumbent's health is keyed by current_alias; when the incumbent is not among the same-canonical
    candidates we synthesise it from its own channel snapshot so the never-worse gate still has a real
    incumbent to compare against."""
    health_by_alias: dict[str, ChannelHealth] = {}
    incumbent_health: ChannelHealth | None = None
    for candidate in candidates:
        if canonical_model_name(str(candidate.get("model_ref") or "")) != canonical:
            continue
        health = _candidate_channel_health(candidate, canonical)
        health_by_alias[str(candidate.get("alias") or "")] = health
        if str(candidate.get("alias") or "") == current_alias:
            incumbent_health = health
    if incumbent_health is None:
        incumbent_health = _candidate_channel_health(
            {"endpoint_url": current_endpoint_url, "adapter_profile": current_adapter_profile, "verifier_pass_rate": None, "error_rate": None},
            canonical,
        )
        health_by_alias.setdefault(current_alias, incumbent_health)
    return health_by_alias, incumbent_health


async def _arbitrage_equivalence_overrides(session: AsyncSession, org_id: int, canonical: str) -> dict[str, str] | None:
    """Load the curated ByteModelEquivalence rows for this org (its own rows + the global org-NULL
    defaults) into the {detected_canonical -> group_key} override table find_cheapest_channel /
    canonical_model_name consume. None/empty (the default) leaves canonicalisation pattern-only --
    byte-identical to today. A per-org row overrides a global one for the same canonical."""
    rows = (await session.execute(
        select(ByteModelEquivalence).where(
            (ByteModelEquivalence.org_id == org_id) | (ByteModelEquivalence.org_id.is_(None))
        )
    )).scalars().all()
    if not rows:
        return None
    overrides: dict[str, str] = {}
    # Apply global (org_id NULL) first, then per-org on top so a customer override wins.
    for row in sorted(rows, key=lambda r: (r.org_id is not None)):
        canon = str(row.canonical_model or "").strip().lower()
        group = str(row.group_key or "").strip()
        if canon and group:
            overrides[canon] = group
    return overrides or None


async def _write_arbitrage_ledger(session: AsyncSession, org_id: int, arb_result: Any, *, slo_class: str = "") -> None:
    """Persist one ByteArbitrageLedger row for an arbitrage decision (additive telemetry). Realized
    savings are unknown at decision time (filled by post-completion accounting elsewhere), so the row
    records the EXPECTED economics + the decision status. Best-effort: never raises; commits the row."""
    session.add(ByteArbitrageLedger(
        org_id=int(org_id),
        canonical_model=str(getattr(arb_result, "canonical_model", "") or ""),
        original_alias=str(getattr(arb_result, "original_alias", "") or ""),
        selected_alias=str(getattr(arb_result, "selected_alias", "") or ""),
        status=str(getattr(arb_result, "status", "") or ""),
        savings_pct=float(getattr(arb_result, "savings_pct", 0.0) or 0.0),
        realized_savings_usd=0.0,
        viability_score=float(getattr(arb_result, "viability_score", 1.0) or 1.0),
        effective_price=float(getattr(arb_result, "effective_price", 0.0) or 0.0),
        original_effective_price=float(getattr(arb_result, "original_effective_price", 0.0) or 0.0),
        quality_drift=float(getattr(arb_result, "quality_drift", 0.0) or 0.0),
        provider_channel=str(getattr(arb_result, "provider_channel", "") or ""),
        served_latency_ms=0.0,
        slo_class=str(slo_class or ""),
    ))
    with contextlib.suppress(Exception):
        await session.commit()


async def _candidate_snapshot_set(session: AsyncSession, org_id: int) -> tuple[list[dict[str, Any]], dict[str, ByteAlias], dict[str, Any] | None]:
    """The org's enabled+verified candidate aliases + the priciest (Wave 1 baseline source).

    Wraps ``enabled_model_candidates`` (services.py:2811 - the SINGLE org-constrained eligibility filter)
    and projects each to ``{alias, price_snapshot_id, unit_cost}`` plus an alias->ByteAlias map so the
    engine never has to import the ORM. The priciest candidate is the cold-start degenerate baseline.
    HARD INVARIANT: every alias here belongs to ``org_id`` and is enabled (enforced upstream by
    enabled_model_candidates), so a single-provider org can never be handed a model it lacks."""
    candidates = await enabled_model_candidates(session, org_id)
    projected: list[dict[str, Any]] = []
    alias_map: dict[str, ByteAlias] = {}
    priciest: dict[str, Any] | None = None
    for item in candidates:
        alias_obj = item["alias_obj"]
        provider_model = item["provider_model"]
        snapshot_id = str(getattr(provider_model, "price_snapshot_id", "") or "")
        entry = {"alias": alias_obj.alias, "price_snapshot_id": snapshot_id, "unit_cost": float(item["unit_cost"])}
        projected.append(entry)
        alias_map[alias_obj.alias] = alias_obj
        if priciest is None or entry["unit_cost"] > priciest["unit_cost"]:
            priciest = entry
    return projected, alias_map, priciest


async def _incumbent_route_counts(session: AsyncSession, org_id: int, work_class_hash: str) -> dict[str, int]:
    """Empirical route counts over the org's OWN incumbent/precision lane for a work class (anti-gaming).

    Counts ByteRouterDecision rows for ``(org_id, work_class_hash)`` whose ``selected_lane`` is the
    incumbent/precision lane - explicitly EXCLUDING Byte's efficiency routes, so an org cannot game its
    baseline down by letting Byte route cheap. Empty dict when nothing matches (cold start)."""
    if not work_class_hash:
        return {}
    rows = await session.execute(
        select(ByteRouterDecision.selected_alias, func.count(ByteRouterDecision.id))
        .where(ByteRouterDecision.org_id == org_id)
        .where(ByteRouterDecision.work_class_hash == work_class_hash)
        .where(ByteRouterDecision.selected_lane.notin_(["efficiency", "byte_efficiency"]))
        .group_by(ByteRouterDecision.selected_alias)
    )
    return {str(alias): int(count) for alias, count in rows.all() if str(alias or "")}


async def _active_baseline_policy(session: AsyncSession, org_id: int) -> ByteBaselinePolicy | None:
    """The org's live (status='active') baseline policy version, or None when none exists yet."""
    result = await session.execute(
        select(ByteBaselinePolicy)
        .where(ByteBaselinePolicy.org_id == org_id, ByteBaselinePolicy.status == "active")
        .order_by(ByteBaselinePolicy.version.desc())
        .limit(1)
    )
    return result.scalar_one_or_none()


async def _baseline_routes_for(session: AsyncSession, org_id: int, version: int, work_class_hash: str) -> list[ByteBaselineRoute]:
    result = await session.execute(
        select(ByteBaselineRoute)
        .where(ByteBaselineRoute.org_id == org_id, ByteBaselineRoute.policy_version == version, ByteBaselineRoute.work_class_hash == work_class_hash)
        .order_by(ByteBaselineRoute.route_probability.desc(), ByteBaselineRoute.id.asc())
    )
    return list(result.scalars())


async def _mint_baseline_routes(session: AsyncSession, org_id: int, version: int, work_class_hash: str, mixture: dict[str, Any]) -> list[ByteBaselineRoute]:
    """Persist the frozen route set for one (version, work_class_hash). Append-only, forward-only."""
    routes: list[ByteBaselineRoute] = []
    for route in mixture.get("routes", []):
        row = ByteBaselineRoute(
            org_id=int(org_id),
            policy_version=int(version),
            work_class_hash=str(work_class_hash),
            alias=str(route["alias"]),
            route_probability=float(route["route_probability"]),
            price_snapshot_id=str(route.get("price_snapshot_id") or ""),
            evidence_n=int(route.get("evidence_n") or 0),
        )
        session.add(row)
        routes.append(row)
    with contextlib.suppress(Exception):
        await session.commit()
    return routes


async def _resolve_baseline_policy(
    session: AsyncSession, org_id: int, work_class_hash: str
) -> dict[str, Any]:
    """Derive/refresh the versioned, org-constrained baseline for ONE request's work class.

    The HEART of the leak-proof baseline. Returns the frozen route mixture + policy version + the
    confidence/no_baseline/staleness signals the caller turns into a Direct Counterfactual and a
    savings_status. Pure math is delegated to ``byte_baseline.engine``; this function only does the DB I/O.

    Mechanics (Invariants #1, #2):
      * Builds the candidate set from ``enabled_model_candidates`` (org-constrained) + the priciest.
      * No candidates at all -> ``no_baseline`` (savings forced 0 by the caller).
      * Ensures an ACTIVE policy version exists (mints v1 lazily the first time an org needs a baseline).
      * For this work class, reuses the frozen routes if present AND not stale; otherwise computes the
        empirical mixture P(r) over the incumbent lane and mints it forward-only. A stale pinned snapshot
        (reprice/disable/removal) mints a NEW version (never rewrites history); the orphaned request is
        flagged ``stale_baseline``.
    """
    settings = get_settings()
    candidates, alias_map, priciest = await _candidate_snapshot_set(session, org_id)
    if not candidates or priciest is None:
        return {"routes": [], "alias_map": {}, "policy_version": 0, "confidence_state": baseline_engine.CONFIDENCE_COLD, "no_baseline": True, "stale_baseline": False, "priciest_alias": "", "candidate_count": 0}

    # <2 verified models -> no routing counterfactual is possible (Invariant #1 / cold-start rule).
    no_baseline = len(candidates) < 2
    live_snapshot_by_alias = {item["alias"]: item["price_snapshot_id"] for item in candidates}

    policy = await _active_baseline_policy(session, org_id)
    incumbent_counts = await _incumbent_route_counts(session, org_id, work_class_hash)
    mixture = baseline_engine.route_mixture_from_counts(
        candidate_aliases=candidates,
        incumbent_counts=incumbent_counts,
        min_evidence_n=int(settings.baseline_min_evidence_n),
        priciest_alias=str(priciest["alias"]),
        priciest_snapshot_id=str(priciest["price_snapshot_id"]),
    )

    if policy is None:
        policy = ByteBaselinePolicy(
            org_id=int(org_id),
            version=1,
            status="active",
            confidence_state=str(mixture["confidence_state"]),
            baseline_snapshot_ids_json=json.dumps(sorted({item["price_snapshot_id"] for item in candidates if item["price_snapshot_id"]})),
        )
        session.add(policy)
        with contextlib.suppress(Exception):
            await session.commit()
            await session.refresh(policy)

    stale_baseline = False
    existing_routes = await _baseline_routes_for(session, org_id, int(policy.version), work_class_hash)
    if existing_routes:
        # Staleness: the live snapshot for any frozen route diverged (reprice/disable/removal) -> mint a
        # NEW version forward-only and flag this orphaned request; never rewrite the historical rows.
        frozen_snaps = [str(route.price_snapshot_id or "") for route in existing_routes]
        live_snaps = [live_snapshot_by_alias.get(str(route.alias), "") for route in existing_routes]
        if baseline_engine.baseline_staleness(frozen_snaps, live_snaps):
            stale_baseline = True
            new_version = int(policy.version) + 1
            policy.status = "superseded"
            new_policy = ByteBaselinePolicy(
                org_id=int(org_id),
                version=new_version,
                status="active",
                confidence_state=str(mixture["confidence_state"]),
                baseline_snapshot_ids_json=json.dumps(sorted({item["price_snapshot_id"] for item in candidates if item["price_snapshot_id"]})),
            )
            session.add(new_policy)
            with contextlib.suppress(Exception):
                await session.commit()
                await session.refresh(new_policy)
            policy = new_policy
            existing_routes = await _mint_baseline_routes(session, org_id, int(policy.version), work_class_hash, mixture)
    else:
        existing_routes = await _mint_baseline_routes(session, org_id, int(policy.version), work_class_hash, mixture)

    routes = [{"alias": str(r.alias), "route_probability": float(r.route_probability), "price_snapshot_id": str(r.price_snapshot_id or "")} for r in existing_routes] or list(mixture["routes"])
    return {
        "routes": routes,
        "alias_map": alias_map,
        "policy_version": int(policy.version),
        "confidence_state": str(mixture["confidence_state"]),
        "no_baseline": bool(no_baseline or mixture.get("no_baseline")),
        "stale_baseline": bool(stale_baseline),
        "priciest_alias": str(priciest["alias"]),
        "candidate_count": len(candidates),
    }


async def _baseline_alias_for_request(session: AsyncSession, org_id: int, decision: Any | None, alias: ByteAlias, *, work_class_hash: str = "") -> ByteAlias:
    """The dominant baseline ALIAS for a request via the versioned org-constrained policy (Wave 1).

    Kept as a thin alias-returning helper for the legacy callers; the full mixture counterfactual lives
    in ``request_billing_summary``. Resolves the highest-probability route of the request's work class
    (the EXPLICIT alias-invariant ``work_class_hash`` kwarg — ByteDecision carries no evidence object,
    so the old getattr chain always resolved ""), then HARD-ASSERTS the alias belongs to the org and is
    enabled (Invariant #1) before returning it - a single-provider org can NEVER be handed a foreign
    model. Falls back to the served ``alias`` when no policy can be formed (cold/no-baseline), which
    yields a same-model baseline (routing savings 0)."""
    resolved = await _resolve_baseline_policy(session, org_id, str(work_class_hash or ""))
    routes = resolved.get("routes") or []
    alias_map = resolved.get("alias_map") or {}
    if routes:
        top_alias = str(routes[0]["alias"])
        baseline = alias_map.get(top_alias)
        if baseline is not None:
            # HARD INVARIANT (#1): the baseline is one of the org's OWN enabled aliases.
            assert baseline.org_id == org_id and baseline.enabled, "BYTE_BASELINE_ORG_CONSTRAINT_VIOLATION"
            return baseline
    return alias


async def request_billing_summary(
    session: AsyncSession,
    *,
    org_id: int,
    alias: ByteAlias,
    decision: Any | None,
    original_tokens: int,
    billed_tokens_in: int,
    tokens_out: int,
    actual_cost_usd: float,
    cache_savings_usd: float = 0.0, baseline_alias_name: str = "",
    compression_engaged: bool | None = None,
    work_class_hash: str = "",
) -> dict[str, Any]:
    """The SAVINGS/PROOF ledger for one request (Wave 1, leak-proof).

    Direct Counterfactual = sum_r P(r | work_class_hash, policy_version) * billing_quote_for_alias(r) over
    the org's OWN frozen route mixture (NO fictional model). The mixture key is the EXPLICIT
    alias-invariant ``work_class_hash`` kwarg: ByteDecision carries no evidence object, so the old
    getattr chain always resolved "" and the mixture stayed permanently degenerate. Savings stays
    SIGNED (never clamped). The channel split (routing/compression/cache/runtime/unattributed) is the
    SINGLE canonical decomposition that reconciles to ``savings_usd`` to the cent. A DUAL-VERIFIED
    gate marks ``savings_status``: signed savings counts as proof only when BOTH the baseline mixture
    and the byte side are verified with a snapshot; else it is recorded but flagged unverified. The
    baseline pricing status is persisted too (fixes the L8 provenance gap).

    Back-compat: an explicit ``baseline_alias_name`` (the legacy compare/override path) still pins a single
    same-model baseline, which the engine treats as a degenerate P(r)=1 mixture. ``decision`` stays in
    the signature for the route-aware fields callers may thread later; it is no longer a hash source.
    """
    work_class_hash = str(work_class_hash or "")

    in_full = max(0, original_tokens)
    in_compressed = max(0, billed_tokens_in)
    byte_cost = float(actual_cost_usd)
    cache_savings = float(cache_savings_usd)

    if baseline_alias_name:
        # Explicit override (compare/probe path): a single pinned same-model baseline = degenerate mixture.
        baseline_alias = (await resolve_alias(session, baseline_alias_name, org_id=org_id))[0]
        assert baseline_alias.org_id == org_id and baseline_alias.enabled, "BYTE_BASELINE_ORG_CONSTRAINT_VIOLATION"
        original_quote = await billing_quote_for_alias(session, in_full, tokens_out, baseline_alias)
        compressed_quote = await billing_quote_for_alias(session, in_compressed, tokens_out, baseline_alias)
        raw_cost = float(original_quote["cost_usd"])
        compressed_cost = float(compressed_quote["cost_usd"])
        baseline_pricing_status = str(original_quote["pricing_status"])
        baseline_verified = baseline_pricing_status == "verified" and bool(original_quote.get("price_snapshot_id"))
        baseline_alias_label = baseline_alias.alias
        policy_version = 0
        no_baseline = False
        stale_baseline = False
    else:
        resolved = await _resolve_baseline_policy(session, org_id, work_class_hash)
        routes = resolved.get("routes") or []
        alias_map = resolved.get("alias_map") or {}
        policy_version = int(resolved.get("policy_version") or 0)
        no_baseline = bool(resolved.get("no_baseline"))
        stale_baseline = bool(resolved.get("stale_baseline"))
        baseline_alias_label = alias.alias
        if routes:
            # Quote EVERY route in the mixture for both the full and the compressed input.
            quotes_full: dict[str, Any] = {}
            quotes_compressed: dict[str, Any] = {}
            for route in routes:
                route_alias = alias_map.get(str(route["alias"]))
                if route_alias is None:
                    continue
                # HARD INVARIANT (#1): only the org's own enabled aliases are ever quoted.
                assert route_alias.org_id == org_id and route_alias.enabled, "BYTE_BASELINE_ORG_CONSTRAINT_VIOLATION"
                quotes_full[str(route["alias"])] = await billing_quote_for_alias(session, in_full, tokens_out, route_alias)
                quotes_compressed[str(route["alias"])] = await billing_quote_for_alias(session, in_compressed, tokens_out, route_alias)
            full_mix = baseline_engine.mixture_counterfactual_cost(routes, quotes_full)
            compressed_mix = baseline_engine.mixture_counterfactual_cost(routes, quotes_compressed)
            raw_cost = float(full_mix["cost_usd"])
            compressed_cost = float(compressed_mix["cost_usd"])
            baseline_verified = bool(full_mix["verified"])
            baseline_pricing_status = str(full_mix["pricing_status"])
            baseline_alias_label = str(routes[0]["alias"])
        else:
            # No baseline could be formed (cold/no candidates): the served model is its own baseline, so
            # raw == byte (routing savings 0). Quote the served alias for the same-model channels.
            assert alias.org_id == org_id and alias.enabled, "BYTE_BASELINE_ORG_CONSTRAINT_VIOLATION"
            original_quote = await billing_quote_for_alias(session, in_full, tokens_out, alias)
            compressed_quote = await billing_quote_for_alias(session, in_compressed, tokens_out, alias)
            raw_cost = float(original_quote["cost_usd"])
            compressed_cost = float(compressed_quote["cost_usd"])
            baseline_pricing_status = str(original_quote["pricing_status"])
            baseline_verified = baseline_pricing_status == "verified" and bool(original_quote.get("price_snapshot_id"))

    # Byte-side verification: the served-model quote on the BYTE tokens (Invariant #3 dual side).
    byte_quote = await billing_quote_for_alias(session, in_compressed, tokens_out, alias)
    byte_verified = str(byte_quote["pricing_status"]) == "verified" and bool(byte_quote.get("price_snapshot_id"))

    # SIGNED savings + the SINGLE canonical channel decomposition (Invariants #4, #5). No clamp anywhere.
    compression_savings = raw_cost - compressed_cost
    if compression_engaged is False and compression_savings != 0.0:
        # The original-vs-billed token delta did not come from the compressor (it never engaged for
        # this request), so booking it to the compression channel would show phantom wins or losses
        # on the compression card. Re-attribute it; the unattributed residual below keeps the
        # decomposition reconciling to the cent. This is attribution, not a clamp: an engaged
        # compressor still books its true signed outcome, negative included.
        compression_savings = 0.0
    routing_savings = compressed_cost - byte_cost - cache_savings
    routing_savings = 0.0 if abs(routing_savings) < 1e-18 else routing_savings
    runtime_savings = 0.0
    total_savings = raw_cost - byte_cost
    unattributed = total_savings - compression_savings - routing_savings - cache_savings - runtime_savings

    dual_verified = bool(baseline_verified and byte_verified)
    if no_baseline:
        # <2 verified models: routing savings is meaningless; force the routing channel to 0 and rebook
        # the residual into unattributed so the decomposition still reconciles. signed savings = same-model
        # only. savings_status=no_baseline (the caller forces the reported savings to 0).
        unattributed = total_savings - compression_savings - cache_savings - runtime_savings
        routing_savings = 0.0

    return {
        "raw_cost_usd": raw_cost,
        "byte_cost_usd": byte_cost,
        "savings_usd": total_savings,
        "routing_savings_usd": routing_savings,
        "compression_savings_usd": compression_savings,
        "cache_savings_usd": cache_savings,
        "runtime_savings_usd": runtime_savings,
        "unattributed_savings_usd": unattributed,
        "baseline_alias": baseline_alias_label,
        "byte_alias": alias.alias,
        # Wave 1 provenance + proof signals (consumed by the finalizer to label the row).
        "baseline_policy_version": policy_version,
        "baseline_pricing_status": baseline_pricing_status,
        "baseline_verified": bool(baseline_verified),
        "byte_pricing_verified": bool(byte_verified),
        "dual_verified": dual_verified,
        "no_baseline": bool(no_baseline),
        "stale_baseline": bool(stale_baseline),
        "work_class_hash": work_class_hash,
    }


async def _work_class_cost_deltas(session: AsyncSession, org_id: int, work_class_hash: str, *, limit: int = 200) -> list[float]:
    """The org's realized ``actual_cost_delta_usd`` for a work class from the ByteTriadLedger (newest N).

    These are the OWN-distribution actuals the savings CONFIDENCE label is computed over (reusing the
    F-proof's powered-evidence math in ``byte_confidence``). Empty when the work class has no ledger rows
    yet (cold start). Read-only; never raises into the hot path."""
    if not work_class_hash:
        return []
    try:
        rows = await session.execute(
            select(ByteTriadLedger.actual_cost_delta_usd)
            .where(ByteTriadLedger.org_id == org_id, ByteTriadLedger.work_class_hash == work_class_hash)
            .order_by(ByteTriadLedger.id.desc())
            .limit(max(1, int(limit)))
        )
        return [float(value or 0.0) for (value,) in rows.all()]
    except Exception:
        return []


def label_request_savings(billing_summary: dict[str, Any], cost_deltas: Sequence[float]) -> dict[str, Any]:
    """Attach the proof label to a request's saving + force savings to 0 when no baseline. PURE-ish.

    Reuses ``byte_confidence.classify_savings`` over the org's own per-work-class actuals (LOG-ONLY: it
    never changes a route). Returns ``{savings_status, confidence_state, confidence_score,
    baseline_policy_version, force_zero}``. ``force_zero`` is True when ``no_baseline`` (<2 verified
    models) so the caller zeroes the reported savings while still recording the BCU/economics."""
    settings = get_settings()
    label = byte_confidence.classify_savings(
        cost_deltas=list(cost_deltas),
        dual_verified=bool(billing_summary.get("dual_verified")),
        no_baseline=bool(billing_summary.get("no_baseline")),
        stale_baseline=bool(billing_summary.get("stale_baseline")),
        min_evidence_n=int(settings.savings_confidence_min_evidence_n),
    )
    return {
        "savings_status": str(label["savings_status"]),
        "confidence_state": str(label["confidence_state"]),
        "confidence_score": float(label["confidence_score"]),
        "baseline_policy_version": int(billing_summary.get("baseline_policy_version") or 0),
        "force_zero": bool(billing_summary.get("no_baseline")),
    }


# --- Value-share rider (Wave 3) -------------------------------------------------------------------
# The value-share rider lets Byte capture a small share of the PROVEN savings it delivered, gated on
# confidence so a guessed saving never bills. It is a separate revenue line (>= 0) added to customer_bill,
# bounded by a SOFT monthly per-org cap. The signed ``savings_usd`` family is NEVER clamped by this - the
# rider reads the savings but leaves the proof ledger untouched (excluded-but-preserved).

# The confidence floor -> the set of savings_status values that QUALIFY for the rider. "sampled" (the
# default) admits {sampled, verified}; "verified" admits only {verified}; anything weaker (estimated/
# unverified/no_baseline) never qualifies.
_VALUE_SHARE_FLOOR_STATUSES = {
    "verified": {byte_confidence.SAVINGS_STATUS_VERIFIED},
    "sampled": {byte_confidence.SAVINGS_STATUS_SAMPLED, byte_confidence.SAVINGS_STATUS_VERIFIED},
}


def _value_share_qualifies(savings_status: str, savings_eligible: bool) -> bool:
    """True iff a request's saving may feed the value-share rider: it must be quality-eligible AND its proof
    status must clear the configured confidence floor (sampled-or-verified by default)."""
    if not savings_eligible:
        return False
    floor = str(get_settings().value_share_confidence_floor or "sampled").strip().lower()
    allowed = _VALUE_SHARE_FLOOR_STATUSES.get(floor, _VALUE_SHARE_FLOOR_STATUSES["sampled"])
    return str(savings_status) in allowed


def compute_value_share_micro(
    *,
    direct_counterfactual_micro_usd: int,
    customer_bill_micro_usd: int,
    savings_status: str,
    savings_eligible: bool,
    monthly_accrued_micro_usd: int,
) -> int:
    """The per-request value-share in integer micro-USD. PURE (the monthly accrual is passed in).

    ``qualified = max(0, direct_counterfactual - customer_bill)`` (the customer's net advantage so far) ONLY
    when the request clears the confidence floor and is savings-eligible; ``value_share = min(rate *
    qualified, monthly_cap_remaining)``. The cap is SOFT (minor overshoot acceptable for a discount rider):
    a 0 cap means uncapped. Everything stays on the integer money path."""
    if not _value_share_qualifies(savings_status, savings_eligible):
        return 0
    qualified = max(0, int(direct_counterfactual_micro_usd) - int(customer_bill_micro_usd))
    if qualified <= 0:
        return 0
    settings = get_settings()
    share = money.micro_usd_mul(qualified, Decimal(str(settings.value_share_rate)))
    cap_usd = float(settings.value_share_monthly_cap_usd or 0.0)
    if cap_usd > 0:
        cap_micro = money.to_micro_usd(Decimal(str(cap_usd)))
        remaining = max(0, cap_micro - max(0, int(monthly_accrued_micro_usd)))
        share = min(share, remaining)
    return max(0, int(share))


async def _month_accrued_value_share_micro(session: AsyncSession, org_id: int) -> int:
    """The value-share micro-USD already accrued for an org in the current calendar month (the soft-cap base).

    Summed from the usage ledger (the revenue source of truth). Read-only; never raises into finalize (a
    lookup failure degrades to 0 accrued, i.e. the cap is applied as if fresh - never over-bills the cap)."""
    try:
        period_start = datetime.now(UTC).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        total = (
            await session.execute(
                select(func.coalesce(func.sum(ByteUsageLedger.value_share_micro_usd), 0)).where(
                    ByteUsageLedger.org_id == org_id,
                    ByteUsageLedger.created_at >= period_start,
                )
            )
        ).scalar_one()
        return int(total or 0)
    except Exception:
        return 0


# ===========================================================================
# Wave 2: the SKU-itemized BCU meter + invoice-grade micro-USD record fields.
# A single shared helper computes the meter + the integer micro-USD revenue fields and is applied at EVERY
# ByteRequest construction site so metering is uniform across chat / compare / media / embeddings. MONEY IS
# INTEGER MICRO-UNITS: a float never reaches a stored money column - every value below comes from
# byte_bcu/money (Decimal -> int micro-units).
# ===========================================================================


# Surfaces that are internal/sandbox/dev/comparison-probe traffic and are NEVER billed (0 BCU, excluded
# from the invoice). is_comparison probes (BOTH the direct and the byte side) are measurement, not billable
# usage - the byte compare side runs through execute_chat under the ``byte_compare`` surface, so it is
# listed here too, keeping both probe sides at 0 BCU (memo invariant).
_NON_BILLABLE_SURFACES = frozenset(
    {"byte_sandbox", "byte_internal", "byte_dev", "byte_warmup", "byte_probe", "byte_eval", "byte_compare", "byte_compare_direct"}
)


async def _org_plan_slug(session: AsyncSession, org_id: int, org: Organization | None = None) -> str:
    """The org's plan slug (drives the per-BCU rate tier). Uses the already-loaded org when available, else
    a lightweight scalar lookup; defaults to ``free`` (the list tier) and never raises into finalize."""
    if org is not None:
        return str(getattr(org, "plan", "") or "free")
    try:
        plan = (await session.execute(select(Organization.plan).where(Organization.id == org_id))).scalar_one_or_none()
        return str(plan or "free")
    except Exception:
        return "free"


async def _org_provider_mode(session: AsyncSession, org_id: int, org: Organization | None = None) -> str:
    """The org's provider supply mode (Wave 3): ``byok`` (default) or ``managed``.

    BYOK never bills the provider cost (customer_bill = BCU fee only); managed bills pass_through + premium +
    BCU fee. Uses the already-loaded org when available, else a lightweight scalar lookup; defaults to
    ``byok`` (the never-bill-more default) and never raises into finalize."""
    if org is not None:
        return byte_bcu.normalize_provider_mode(getattr(org, "provider_mode", None))
    try:
        mode = (await session.execute(select(Organization.provider_mode).where(Organization.id == org_id))).scalar_one_or_none()
        return byte_bcu.normalize_provider_mode(mode)
    except Exception:
        return byte_bcu.PROVIDER_MODE_BYOK


def _request_is_billable(request: Any, surface: str) -> bool:
    """Whether a request is BILLABLE (free/dev/internal -> False -> 0 BCU, excluded from the invoice).

    A request is non-billable when its surface is an internal/sandbox/dev surface, or its metadata carries
    an explicit ``billable=False`` / ``internal``/``free`` flag. Everything else bills normally."""
    if str(surface or "") in _NON_BILLABLE_SURFACES:
        return False
    metadata = getattr(request, "metadata", None) or {}
    if isinstance(metadata, dict):
        if metadata.get("billable") is False:
            return False
        if bool(metadata.get("internal")) or bool(metadata.get("free")) or bool(metadata.get("dev")):
            return False
    return True


async def _resolve_bcu_rate_card(session: AsyncSession, org_id: int, plan: str) -> dict[str, Any]:
    """Resolve the active per-BCU rate for an org: a pinned rate-card snapshot if one exists, else the
    plan's contracted tier (list/growth/enterprise). Returns ``{rate_usd: Decimal, snapshot_id, tier}``.

    The TIER comes from the org's active ``BytePlan.bcu_tier`` when that plan row exists - the contracted
    tier a custom-slug plan was created with - and only falls back to the slug map for a cold or no-plan
    org, so a growth/enterprise contract is never billed at the list rate because of its slug spelling.

    Read-only and never raises into the finalize hot path - any lookup failure degrades to the plan default
    so metering always produces a defensible rate. The org-scoped active card wins over the global default
    card, and a request pins ``snapshot_id`` so re-carding stays forward-only (Wave 3 mints new cards)."""
    tier = byte_bcu.tier_for_plan(plan)
    try:
        plan_tier = (
            await session.execute(
                select(BytePlan.bcu_tier)
                .where(BytePlan.slug == str(plan or ""), BytePlan.status == "active")
                .order_by(BytePlan.id.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
        tier = byte_bcu.normalize_tier(plan_tier) or tier
    except Exception:
        pass
    try:
        row = (
            await session.execute(
                select(ByteBcuRateCard)
                .where(
                    ByteBcuRateCard.status == "active",
                    ByteBcuRateCard.tier == tier,
                    ((ByteBcuRateCard.org_id == org_id) | (ByteBcuRateCard.org_id.is_(None))),
                )
                .order_by(ByteBcuRateCard.org_id.is_(None), ByteBcuRateCard.effective_at.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
    except Exception:
        row = None
    if row is not None and int(row.per_bcu_micro_usd or 0) > 0:
        return {
            "rate_usd": money.from_micro_usd(int(row.per_bcu_micro_usd)),
            "snapshot_id": str(row.id),
            "tier": str(row.tier or tier),
        }
    return {"rate_usd": byte_bcu.per_bcu_rate_usd_for_tier(tier), "snapshot_id": "", "tier": tier}


def _route_class_from_decision(decision: Any | None, *, optimized: bool, multi_candidate: bool = False) -> str:
    """Derive the EXCLUSIVE BCU route class from a router decision (log-only; never changes a route).

    A multi-candidate compare/select route -> ``multi``; a confidence/workload/quality-scored route ->
    ``quality``; a single deterministic route -> ``simple``; nothing routed and already-optimal ->
    ``none`` (gateway-only). ``quality`` is inferred from the decision carrying a confidence/quality/
    workload signal (the router kinds Byte scores), which the BAWP/quality-constrained lanes set."""
    routed = decision is not None
    quality_constrained = False
    if decision is not None:
        kind = str(getattr(decision, "router_kind", "") or "").lower()
        profile = str(getattr(decision, "profile_slug", "") or "").lower()
        signal = f"{kind} {profile}"
        quality_constrained = any(
            token in signal for token in ("quality", "confidence", "workload", "precision", "constrained", "scored")
        )
    return byte_bcu.resolve_route_class(
        routed=routed,
        multi_candidate=multi_candidate,
        quality_constrained=quality_constrained,
        optimized=optimized,
    )


def _managed_margin_pct() -> Decimal:
    """The procurement spread for MANAGED mode as a Decimal (wires the long-dead ``margin_pct`` config).

    Returned as a Decimal so the per-request premium stays on the money module's integer path (a float never
    reaches a money column). Clamped non-negative; defaults to 0.20 via config."""
    try:
        return Decimal(str(get_settings().managed_margin_pct))
    except Exception:
        return Decimal("0.20")


def build_byte_request_record(
    *,
    rate_card: dict[str, Any],
    plan: str,
    route_class: str,
    optimized_input_tokens: int = 0,
    output_tokens: int = 0,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    compression_input_tokens: int = 0,
    eval_tokens: int = 0,
    reuse_tokens: int = 0,
    byte_supplier_cost_usd: float = 0.0,
    provider_mode: str = byte_bcu.PROVIDER_MODE_BYOK,
    request_type: str = "normal",
    billable: bool = True,
    has_provider_tokens: bool = True,
    invoice_currency: str = "",
) -> dict[str, Any]:
    """Meter one request and return the invoice-grade ByteRequest field dict (integer micro-units).

    The ONE place a ByteRequest's BCU/revenue columns are computed. ``byte_supplier_cost_usd`` is Byte's
    provider supply cost in USD (= ``byte_cost_usd``), converted ONCE to integer micro-USD here.

    PROVIDER-MODE SPLIT (Wave 3): ``provider_mode`` decides the invoice composition - BYOK ->
    ``pass_through == 0`` and ``premium == 0`` so ``customer_bill == bcu_fee`` (the provider cost is
    informational, recorded as ``byte_supplier_cost`` but NOT billed); MANAGED -> ``pass_through ==
    byte_supplier_cost`` plus a procurement ``premium == round(supplier * margin_pct)`` so ``customer_bill ==
    pass_through + premium + bcu_fee``. The returned dict carries the persisted columns plus a private
    ``_meter`` (the BcuMeterResult) the caller uses to write the usage-ledger row."""
    supplier_micro = money.to_micro_usd(max(0.0, float(byte_supplier_cost_usd)))
    mode = byte_bcu.normalize_provider_mode(provider_mode)
    meter = byte_bcu.meter_request(
        plan=plan,
        per_bcu_rate_usd=rate_card.get("rate_usd"),
        route_class=route_class,
        optimized_input_tokens=max(0, int(optimized_input_tokens)),
        output_tokens=max(0, int(output_tokens)),
        cache_read_tokens=max(0, int(cache_read_tokens)),
        cache_write_tokens=max(0, int(cache_write_tokens)),
        compression_input_tokens=max(0, int(compression_input_tokens)),
        eval_tokens=max(0, int(eval_tokens)),
        reuse_tokens=max(0, int(reuse_tokens)),
        provider_supplier_cost_micro_usd=supplier_micro,
        provider_mode=mode,
        margin_pct=_managed_margin_pct() if mode == byte_bcu.PROVIDER_MODE_MANAGED else 0,
        request_type=request_type,
        billable=billable,
        has_provider_tokens=has_provider_tokens,
    )
    fields = meter.as_record_fields()
    # byte_supplier_cost is recorded even when not billable (a probe still cost Byte provider tokens to
    # measure), so it is set from the raw supplier figure, not the meter's pass_through.
    fields["byte_supplier_cost_micro_usd"] = supplier_micro
    fields["bcu_rate_snapshot_id"] = str(rate_card.get("snapshot_id") or "")
    fields["invoice_currency"] = (invoice_currency or get_settings().billing_currency_default).upper()
    fields["_meter"] = meter
    return fields


async def record_usage_ledger(
    session: AsyncSession,
    *,
    org_id: int,
    request_id: int,
    surface: str,
    record_fields: dict[str, Any],
) -> None:
    """Append the per-request itemized usage-ledger row for a BILLABLE request (the revenue source of truth).

    Non-billable rows (free/dev/internal/compare-probe) are NOT written, so the ledger is exactly the
    billable population the monthly invoice reconciles to. Never raises into the finalize path."""
    meter = record_fields.get("_meter")
    if meter is None or not bool(getattr(meter, "billable", False)):
        return
    with contextlib.suppress(Exception):
        session.add(
            ByteUsageLedger(
                org_id=org_id,
                request_id=int(request_id or 0),
                surface=surface,
                request_type=str(getattr(meter, "request_type", "normal")),
                route_class=str(getattr(meter, "route_class", "simple")),
                bcu_total_micro=int(record_fields.get("bcu_total_micro") or 0),
                bcu_breakdown_json=str(record_fields.get("bcu_breakdown_json") or "{}"),
                bcu_fee_micro_usd=int(record_fields.get("bcu_fee_micro_usd") or 0),
                pass_through_micro_usd=int(record_fields.get("pass_through_micro_usd") or 0),
                premium_micro_usd=int(record_fields.get("premium_micro_usd") or 0),
                value_share_micro_usd=int(record_fields.get("value_share_micro_usd") or 0),
                customer_bill_micro_usd=int(record_fields.get("customer_bill_micro_usd") or 0),
                byte_supplier_cost_micro_usd=int(record_fields.get("byte_supplier_cost_micro_usd") or 0),
                bcu_rate_snapshot_id=str(record_fields.get("bcu_rate_snapshot_id") or ""),
                invoice_currency=str(record_fields.get("invoice_currency") or "INR"),
            )
        )
    # Wave 3: accrue the integer-cumulative per-period meter for included-BCU drawdown + overage. Best-effort
    # (never raises into finalize); the immutable ledger above stays the source of truth.
    with contextlib.suppress(Exception):
        await accrue_usage_meter(
            session,
            org_id=int(org_id),
            bcu_micro=int(record_fields.get("bcu_total_micro") or 0),
            customer_bill_micro=int(record_fields.get("customer_bill_micro_usd") or 0),
        )


def _record_fields_for_columns(record_fields: dict[str, Any]) -> dict[str, Any]:
    """Strip the private ``_meter`` so the dict can be splatted into the ByteRequest constructor."""
    return {key: value for key, value in record_fields.items() if not key.startswith("_")}


async def assert_compare_priced(session: AsyncSession, alias: ByteAlias) -> None:
    provider_model = await _provider_model_for_alias(session, alias)
    if provider_model and provider_model.pricing_status != "verified":
        raise ValueError("BYTE_MODEL_PRICE_PENDING")
    if provider_model and not provider_model.compare_enabled:
        raise ValueError("BYTE_MODEL_COMPARE_DISABLED")
    quote = await billing_quote_for_alias(session, 1, 1, alias)
    if quote["pricing_status"] != "verified":
        raise ValueError("BYTE_MODEL_PRICE_PENDING")

async def fetch_connection_models(session: AsyncSession, org_id: int, connection_id: int) -> dict[str, Any]:
    connection = await get_model_connection(session, org_id, connection_id)
    base_url = decrypt_text(connection.base_url_cipher).rstrip("/")
    settings = get_settings()
    raw_secret_key = decrypt_text(connection.secret_cipher)
    secret_key = normalize_provider_secret(raw_secret_key)
    if secret_key != raw_secret_key:
        connection.secret_cipher = encrypt_text(secret_key)
        connection.secret_last4 = secret_key[-4:] if len(secret_key) >= 4 else "****"
        if connection.endpoint_id:
            endpoint = await session.get(ByteEndpoint, int(connection.endpoint_id))
            if endpoint is not None:
                endpoint.secret_cipher = encrypt_text(secret_key)
                endpoint.secret_last4 = connection.secret_last4
    candidates = _model_fetch_candidates(connection, base_url, settings, secret_key)
    now = datetime.now(UTC)
    models_url = ""
    discovered: list[dict[str, Any]] = []
    selected_adapter = _normalize_native_adapter(connection.adapter_profile)
    last_error = "BYTE_MODEL_GATEWAY_UNREACHABLE"
    try:
        for candidate in candidates:
            try:
                models_url, discovered, base_url, selected_adapter = await _fetch_model_payload(candidate, secret_key, settings.request_timeout_seconds)
                break
            except ValueError as exc:
                last_error = str(exc)
                continue
            except httpx.RequestError:
                last_error = "BYTE_MODEL_GATEWAY_UNREACHABLE"
                continue
        if not discovered:
            connection.status = "error"
            connection.last_error = last_error
            connection.last_fetch_at = now
            await session.commit()
            raise ValueError(last_error)
    except ValueError:
        raise
    except Exception:
        connection.status = "error"
        connection.last_error = "BYTE_MODEL_DISCOVERY_FAILED"
        connection.last_fetch_at = now
        await session.commit()
        raise ValueError("BYTE_MODEL_DISCOVERY_FAILED")
    connection.base_url_cipher = encrypt_text(base_url)
    connection.adapter_profile = selected_adapter
    if connection.endpoint_id:
        endpoint = await session.get(ByteEndpoint, int(connection.endpoint_id))
        if endpoint is not None:
            endpoint.endpoint_cipher = encrypt_text(base_url)
            endpoint.adapter_profile = selected_adapter

    imported = 0
    updated = 0
    verified = 0
    pending = 0
    pricing_cache: dict[str, Any] = {}
    used_aliases: set[str] = set()
    for item in discovered:
        model_id = item["model_id"]
        alias_slug = _provider_alias_slug(model_id, item["display_label"])
        if connection.default_model_prefix:
            alias_slug = _alias_slug(f"{connection.default_model_prefix}-{alias_slug}")
        byte_alias = f"byte-{org_id}-{alias_slug}"
        if len(byte_alias) > 120:
            byte_alias = f"byte-{org_id}-{alias_slug[:48]}-{_sha256_text(model_id)[:10]}"
        model_result = await session.execute(
            select(ByteProviderModel).where(
                ByteProviderModel.org_id == org_id,
                ByteProviderModel.connection_id == connection.id,
                ByteProviderModel.model_id == model_id,
            )
        )
        provider_model = model_result.scalar_one_or_none()
        # byte_alias is unique per (org_id, byte_alias). Reuse this connection-model's
        # stable alias; for a new model, suffix until free so a second connection or a
        # slug clash can never abort the whole import with a 500.
        if provider_model is not None and provider_model.byte_alias:
            byte_alias = provider_model.byte_alias
        else:
            base_alias = byte_alias
            attempt = 1
            while byte_alias in used_aliases or (
                await session.execute(
                    select(ByteProviderModel.id).where(
                        ByteProviderModel.org_id == org_id,
                        ByteProviderModel.byte_alias == byte_alias,
                    )
                )
            ).scalar_one_or_none() is not None:
                attempt += 1
                byte_alias = f"{base_alias[:112]}-{attempt}"
        used_aliases.add(byte_alias)
        alias_result = await session.execute(select(ByteAlias).where(ByteAlias.alias == byte_alias, ByteAlias.org_id == org_id))
        alias = alias_result.scalar_one_or_none()
        input_price = item["input_price_per_million"]
        output_price = item["output_price_per_million"]
        price_verified = input_price is not None and output_price is not None
        snapshot_id = provider_model.price_snapshot_id if provider_model else ""
        pricing_source: dict[str, Any] | None = None
        if price_verified:
            pricing_source = {
                "source_url": models_url,
                "source_type": "model_endpoint",
                "source_label": "Byte Model Endpoint",
                "confidence": 0.95,
                "expires_days": 30,
                "raw": item["raw"],
            }
        else:
            resolved_pricing = await resolve_public_model_pricing(model_id, item["display_label"], pricing_cache)
            if resolved_pricing is not None:
                input_price = resolved_pricing["input_price_per_million"]
                output_price = resolved_pricing["output_price_per_million"]
                item["currency"] = resolved_pricing["currency"]
                if not item["context_window"] and resolved_pricing.get("context_window"):
                    item["context_window"] = int(resolved_pricing["context_window"])
                pricing_source = resolved_pricing
                price_verified = True
        if price_verified and pricing_source is not None:
            raw_for_hash = pricing_source.get("raw") or item["raw"]
            raw_hash = _sha256_text(json.dumps(raw_for_hash, sort_keys=True, default=str))
            snapshot = BytePricingSnapshot(
                id=str(uuid4()),
                org_id=org_id,
                connection_id=connection.id,
                model_id=model_id,
                input_price_per_million=float(input_price),
                output_price_per_million=float(output_price),
                currency=item["currency"],
                source_type=str(pricing_source.get("source_type") or "model_endpoint")[:40],
                source_label=str(pricing_source.get("source_label") or "Byte Model Endpoint")[:160],
                source_url_hash=_sha256_text(str(pricing_source.get("source_url") or models_url)),
                raw_hash=raw_hash,
                status="verified",
                confidence=float(pricing_source.get("confidence") or 0.9),
                fetched_at=now,
                expires_at=now + timedelta(days=int(pricing_source.get("expires_days") or 30)),
            )
            session.add(snapshot)
            snapshot_id = snapshot.id
            verified += 1
        else:
            pending += 1
        alias_prices = {
            "input_price_per_million": float(input_price) if price_verified else 0.0,
            "output_price_per_million": float(output_price) if price_verified else 0.0,
        }
        if alias:
            alias.endpoint_id = int(connection.endpoint_id or alias.endpoint_id)
            alias.alias = byte_alias
            alias.model_cipher = encrypt_text(model_id)
            alias.input_price_per_million = alias_prices["input_price_per_million"]
            alias.output_price_per_million = alias_prices["output_price_per_million"]
            if provider_model:
                alias.enabled = provider_model.enabled
        else:
            alias = ByteAlias(
                org_id=org_id,
                endpoint_id=int(connection.endpoint_id or 0),
                alias=byte_alias,
                model_cipher=encrypt_text(model_id),
                enabled=bool(provider_model.enabled) if provider_model else False,
                **alias_prices,
            )
            session.add(alias)
            await session.flush()
        if provider_model:
            updated += 1
            provider_model.alias_id = alias.id
            provider_model.byte_alias = byte_alias
            provider_model.display_label = item["display_label"]
            provider_model.pricing_status = "verified" if price_verified else "pending"
            provider_model.price_snapshot_id = snapshot_id if price_verified else ""
            provider_model.input_price_per_million = alias_prices["input_price_per_million"]
            provider_model.output_price_per_million = alias_prices["output_price_per_million"]
            provider_model.currency = item["currency"]
            provider_model.context_window = item["context_window"]
            provider_model.capabilities_json = json.dumps(item["capabilities"], sort_keys=True)
            provider_model.fetched_at = now
            provider_model.last_verified_at = now if price_verified else provider_model.last_verified_at
            provider_model.compare_enabled = provider_model.compare_enabled and price_verified
            provider_model.updated_at = now
        else:
            imported += 1
            provider_model = ByteProviderModel(
                org_id=org_id,
                connection_id=connection.id,
                alias_id=alias.id,
                model_id=model_id,
                byte_alias=byte_alias,
                display_label=item["display_label"],
                enabled=False,
                compare_enabled=False,
                pricing_status="verified" if price_verified else "pending",
                price_snapshot_id=snapshot_id if price_verified else "",
                input_price_per_million=alias_prices["input_price_per_million"],
                output_price_per_million=alias_prices["output_price_per_million"],
                currency=item["currency"],
                context_window=item["context_window"],
                capabilities_json=json.dumps(item["capabilities"], sort_keys=True),
                fetched_at=now,
                last_verified_at=now if price_verified else None,
                updated_at=now,
            )
            session.add(provider_model)
    connection.status = "ready"
    connection.last_error = ""
    connection.last_fetch_at = now
    await session.commit()
    return {"imported": imported, "updated": updated, "verified": verified, "pending": pending}

async def list_provider_models(session: AsyncSession, org_id: int, enabled: bool | None = None, include_internal: bool = False) -> list[ByteProviderModel]:
    query = select(ByteProviderModel).where(ByteProviderModel.org_id == org_id)
    if enabled is not None:
        query = query.where(ByteProviderModel.enabled.is_(enabled))
    result = await session.execute(query.order_by(ByteProviderModel.id.desc()))
    rows = list(result.scalars())
    if include_internal:
        return rows
    return [item for item in rows if not _is_internal_dev_model(item)]

async def update_provider_model(
    session: AsyncSession,
    org_id: int,
    model_id: int,
    *,
    enabled: bool | None = None,
    display_label: str | None = None,
    compare_enabled: bool | None = None,
    input_price_per_million: float | None = None,
    output_price_per_million: float | None = None,
) -> ByteProviderModel:
    item = await session.get(ByteProviderModel, model_id)
    if item is None or item.org_id != org_id:
        raise LookupError("BYTE_MODEL_NOT_FOUND")
    if enabled is not None:
        item.enabled = enabled
        if item.alias_id:
            alias = await session.get(ByteAlias, item.alias_id)
            if alias:
                alias.enabled = enabled
    if display_label is not None:
        item.display_label = display_label
    # Manual price override: BOTH sides must be present and positive. Writes a verified manual pricing
    # snapshot (no expiry), pins the model's price columns + status, and mirrors the prices onto the
    # linked alias so routing/arbitrage and compare all see the same numbers. A zero/one-sided price is
    # ignored (the public-registry/refresh path still applies).
    manual_priced = input_price_per_million is not None and output_price_per_million is not None and input_price_per_million > 0 and output_price_per_million > 0
    if manual_priced:
        now = datetime.now(UTC)
        snapshot = BytePricingSnapshot(
            id=str(uuid4()),
            org_id=org_id,
            connection_id=item.connection_id,
            model_id=item.model_id,
            input_price_per_million=float(input_price_per_million),
            output_price_per_million=float(output_price_per_million),
            currency=item.currency or "USD",
            source_type="manual",
            source_label="Byte Manual Pricing",
            status="verified",
            confidence=1.0,
            fetched_at=now,
            expires_at=None,
        )
        session.add(snapshot)
        await session.flush()
        item.input_price_per_million = float(input_price_per_million)
        item.output_price_per_million = float(output_price_per_million)
        item.pricing_status = "verified"
        item.price_snapshot_id = snapshot.id
        item.last_verified_at = now
        if item.alias_id:
            alias = await session.get(ByteAlias, int(item.alias_id))
            if alias is not None:
                alias.input_price_per_million = item.input_price_per_million
                alias.output_price_per_million = item.output_price_per_million
    if compare_enabled is not None:
        # Prices set in THIS request count toward the verified check (the snapshot above already flipped
        # pricing_status), so a single PATCH can both set manual prices and turn compare on.
        if compare_enabled and item.pricing_status != "verified":
            raise ValueError("BYTE_MODEL_PRICE_PENDING")
        item.compare_enabled = compare_enabled
    item.updated_at = datetime.now(UTC)
    await session.commit()
    await session.refresh(item)
    return item

async def refresh_pricing_status(session: AsyncSession, org_id: int) -> dict[str, Any]:
    now = datetime.now(UTC)
    result = await session.execute(select(ByteProviderModel).where(ByteProviderModel.org_id == org_id))
    rows = list(result.scalars())
    stale = 0
    verified = 0
    pending = 0
    refreshed = 0
    pricing_cache: dict[str, Any] = {}
    connection_pricing_cache: dict[str, Any] = {}
    for item in rows:
        needs_resolution = item.pricing_status in {"pending", "stale"} or not item.price_snapshot_id
        if item.pricing_status == "verified" and item.price_snapshot_id:
            snapshot = await session.get(BytePricingSnapshot, item.price_snapshot_id)
            expires_at = snapshot.expires_at if snapshot else None
            if expires_at and expires_at.tzinfo is None:
                expires_at = expires_at.replace(tzinfo=UTC)
            if expires_at and expires_at < now:
                item.pricing_status = "stale"
                item.compare_enabled = False
                needs_resolution = True
            else:
                verified += 1
                continue
        if needs_resolution:
            resolved_pricing = await resolve_connection_model_pricing(session, item, connection_pricing_cache)
            if resolved_pricing is None:
                resolved_pricing = await resolve_public_model_pricing(item.model_id, item.display_label, pricing_cache)
            if resolved_pricing is not None:
                snapshot = BytePricingSnapshot(
                    id=str(uuid4()),
                    org_id=org_id,
                    connection_id=item.connection_id,
                    model_id=item.model_id,
                    input_price_per_million=float(resolved_pricing["input_price_per_million"]),
                    output_price_per_million=float(resolved_pricing["output_price_per_million"]),
                    currency=str(resolved_pricing["currency"]),
                    source_type=str(resolved_pricing.get("source_type") or "public_registry")[:40],
                    source_label=str(resolved_pricing.get("source_label") or "Byte Model Registry")[:160],
                    source_url_hash=_sha256_text(str(resolved_pricing.get("source_url") or "")),
                    raw_hash=_sha256_text(json.dumps(resolved_pricing.get("raw") or {}, sort_keys=True, default=str)),
                    status="verified",
                    confidence=float(resolved_pricing.get("confidence") or 0.82),
                    fetched_at=now,
                    expires_at=now + timedelta(days=int(resolved_pricing.get("expires_days") or 1)),
                )
                session.add(snapshot)
                item.pricing_status = "verified"
                item.price_snapshot_id = snapshot.id
                item.input_price_per_million = float(resolved_pricing["input_price_per_million"])
                item.output_price_per_million = float(resolved_pricing["output_price_per_million"])
                item.currency = str(resolved_pricing["currency"])
                if not item.context_window and resolved_pricing.get("context_window"):
                    item.context_window = int(resolved_pricing["context_window"])
                item.last_verified_at = now
                item.updated_at = now
                if item.alias_id:
                    alias = await session.get(ByteAlias, int(item.alias_id))
                    if alias is not None:
                        alias.input_price_per_million = item.input_price_per_million
                        alias.output_price_per_million = item.output_price_per_million
                verified += 1
                refreshed += 1
                continue
            if item.pricing_status == "stale":
                stale += 1
            else:
                pending += 1
        elif item.pricing_status == "stale":
            stale += 1
        else:
            pending += 1
    await session.commit()
    return {"verified": verified, "stale": stale, "pending": pending, "refreshed": refreshed}

async def create_endpoint(session: AsyncSession, label: str, endpoint_url: str, secret_key: str, adapter_profile: str, org_id: int | None = None) -> ByteEndpoint:
    org = await ensure_org(session) if org_id is None else None
    selected_org_id = org.id if org is not None else int(org_id)
    existing = await session.execute(select(ByteEndpoint).where(ByteEndpoint.org_id == selected_org_id, ByteEndpoint.label == label))
    if existing.scalar_one_or_none() is not None:
        raise ValueError("BYTE_ENDPOINT_LABEL_EXISTS")
    endpoint = ByteEndpoint(
        org_id=selected_org_id,
        label=label,
        endpoint_cipher=encrypt_text(endpoint_url),
        secret_cipher=encrypt_text(secret_key),
        adapter_profile=adapter_profile,
        secret_last4=secret_key[-4:] if len(secret_key) >= 4 else "****",
    )
    session.add(endpoint)
    await session.commit()
    await session.refresh(endpoint)
    await audit(session, "byte.endpoint.created", label)
    return endpoint

async def create_alias(session: AsyncSession, endpoint_id: int, alias: str, model_ref: str, input_price: float, output_price: float, org_id: int | None = None) -> ByteAlias:
    org = await ensure_org(session) if org_id is None else None
    selected_org_id = org.id if org is not None else int(org_id)
    endpoint_query = select(ByteEndpoint).where(ByteEndpoint.id == endpoint_id)
    if org_id is not None:
        endpoint_query = endpoint_query.where(ByteEndpoint.org_id == selected_org_id)
    endpoint = (await session.execute(endpoint_query)).scalar_one_or_none()
    if endpoint is None:
        raise ValueError("BYTE_ENDPOINT_NOT_FOUND")
    existing_alias = await session.execute(
        select(ByteAlias).where(ByteAlias.org_id == selected_org_id, ByteAlias.alias == alias)
    )
    if existing_alias.scalar_one_or_none() is not None:
        raise ValueError("BYTE_ALIAS_EXISTS")
    item = ByteAlias(
        org_id=selected_org_id,
        endpoint_id=endpoint_id,
        alias=alias,
        model_cipher=encrypt_text(model_ref),
        input_price_per_million=input_price,
        output_price_per_million=output_price,
    )
    session.add(item)
    await session.commit()
    await session.refresh(item)
    await audit(session, "byte.alias.created", alias)
    return item

async def create_client_key(
    session: AsyncSession,
    name: str,
    created_by: str = "",
    org_id: int | None = None,
    preset: str | None = None,
    optimization_overrides_json: str = "",
) -> tuple[str, ByteClientKey]:
    org = await ensure_org(session) if org_id is None else None
    selected_org_id = org.id if org is not None else org_id
    raw = new_client_key()
    record = ByteClientKey(
        org_id=selected_org_id,
        created_by=created_by,
        name=name,
        key_hash=hash_client_key(raw),
        key_prefix=raw[:24],
        preset=preset,
        optimization_overrides_json=optimization_overrides_json or "",
    )
    session.add(record)
    await session.commit()
    await session.refresh(record)
    await audit(session, "byte.key.created", name)
    return raw, record

async def rotate_client_key(session: AsyncSession, key_id: int, org_id: int, preset: str | None = None) -> tuple[str, ByteClientKey]:
    record = await session.get(ByteClientKey, key_id)
    if record is None or record.org_id != org_id:
        raise LookupError("BYTE_KEY_NOT_FOUND")
    raw = new_client_key()
    record.key_hash = hash_client_key(raw)
    record.key_prefix = raw[:24]
    record.active = True
    record.last_used_at = None
    # A supplied preset is carried onto the rotated key; omitting it preserves the existing preset.
    if preset is not None:
        record.preset = preset
    await session.commit()
    await session.refresh(record)
    await audit(session, "byte.key.rotated", record.name)
    return raw, record

async def rotate_model_connection_secret(session: AsyncSession, org_id: int, connection_id: int, api_key: str) -> ByteModelConnection:
    connection = await get_model_connection(session, org_id, connection_id)
    cleaned = normalize_provider_secret(api_key)
    last4 = cleaned[-4:] if len(cleaned) >= 4 else "****"
    connection.secret_cipher = encrypt_text(cleaned)
    connection.secret_last4 = last4
    connection.status = "configured"
    connection.last_error = ""
    if connection.endpoint_id:
        endpoint = await session.get(ByteEndpoint, connection.endpoint_id)
        if endpoint is not None and endpoint.org_id == org_id:
            endpoint.secret_cipher = encrypt_text(cleaned)
            endpoint.secret_last4 = last4
            endpoint.status = "ready"
    await session.commit()
    await session.refresh(connection)
    await audit(session, "byte.connection.rotated", connection.label)
    return connection

async def resolve_client_key(session: AsyncSession, raw: str | None) -> ByteClientKey | None:
    if not raw:
        return None
    digest = hash_client_key(raw.removeprefix("Bearer ").strip())
    result = await session.execute(
        select(ByteClientKey).where(
            ByteClientKey.key_hash == digest,
            ByteClientKey.active.is_(True),
        )
    )
    item = result.scalar_one_or_none()
    if item is None:
        return None
    now = datetime.now(UTC)
    expires_at = (
        item.expires_at.replace(tzinfo=UTC)
        if item.expires_at and item.expires_at.tzinfo is None
        else item.expires_at
    )
    if expires_at and expires_at < now:
        return None
    item.last_used_at = now
    await session.commit()
    return item

async def resolve_alias(session: AsyncSession, alias_name: str, org_id: int) -> tuple[ByteAlias, ByteEndpoint]:
    query = (
        select(ByteAlias, ByteEndpoint)
        .join(ByteEndpoint, ByteAlias.endpoint_id == ByteEndpoint.id)
        .where(
            ByteAlias.org_id == org_id,
            ByteAlias.alias == alias_name,
            ByteAlias.enabled.is_(True),
        )
    )
    result = await session.execute(query)
    row = result.first()
    if not row:
        raise LookupError("BYTE_ALIAS_NOT_FOUND")
    return row[0], row[1]


async def alias_exists_any_state(session: AsyncSession, alias_name: str, org_id: int) -> bool:
    """True when ``alias_name`` is a real alias on this org regardless of its enabled flag.

    Lets the gateway tell an OPERATOR-DISABLED route (the alias row exists but
    enabled=False -> model_disabled) apart from a genuinely unknown model name
    (no row -> model_not_found), so a pinned model is never silently rerouted to
    a different, billable model. ``resolve_alias`` only matches enabled rows, so
    this is the explicit "does it exist at all" check the gating needs."""
    result = await session.execute(
        select(ByteAlias.id).where(ByteAlias.org_id == org_id, ByteAlias.alias == alias_name).limit(1)
    )
    return result.first() is not None

def request_prompt(request: ChatRequest) -> str:
    for message in reversed(request.messages):
        if message.role == "user":
            return message.content
    return request.messages[-1].content if request.messages else ""

async def get_router_profile(session: AsyncSession, slug: str, org_id: int | None = None) -> ByteRouterProfile:
    query = select(ByteRouterProfile).where(ByteRouterProfile.slug == slug).order_by(ByteRouterProfile.id.asc())
    if org_id is not None:
        # Org-scoped lookup for the management routes: a caller can only read or act on its
        # own org's profiles. Internal callers that pre-resolved the profile pass no org.
        query = query.where(ByteRouterProfile.org_id == org_id)
    result = await session.execute(query)
    profile = result.scalars().first()
    if not profile:
        raise LookupError("BYTE_ROUTER_PROFILE_NOT_FOUND")
    return profile

async def list_router_profiles(session: AsyncSession, org_id: int | None = None) -> list[ByteRouterProfile]:
    query = select(ByteRouterProfile).order_by(ByteRouterProfile.id.desc())
    if org_id is not None:
        query = query.where(ByteRouterProfile.org_id == org_id)
    result = await session.execute(query)
    return list(result.scalars())

async def create_router_profile(
    session: AsyncSession,
    *,
    slug: str,
    label: str,
    router_kind: str,
    efficient_alias: str,
    strong_alias: str,
    threshold: float,
    artifact_ref: str,
    artifact_config: dict[str, Any],
    org_id: int | None = None,
) -> ByteRouterProfile:
    if router_kind not in ROUTER_KIND_LABELS:
        raise ValueError("BYTE_ROUTER_KIND_INVALID")
    # Resolve aliases against the AUTHENTICATED caller's org. The first-org fallback is only
    # for the dev/no-auth mode; using it for a signed-in org made every profile creation 404
    # on orgs other than the first one.
    resolved_org_id = int(org_id or 0) or (await ensure_org(session)).id
    await resolve_alias(session, efficient_alias, org_id=resolved_org_id)
    await resolve_alias(session, strong_alias, org_id=resolved_org_id)
    item = ByteRouterProfile(
        org_id=resolved_org_id,
        slug=slug,
        label=label,
        router_kind=router_kind,
        efficient_alias=efficient_alias,
        strong_alias=strong_alias,
        threshold=threshold,
        artifact_ref=artifact_ref,
        artifact_config_json=json.dumps(artifact_config, sort_keys=True),
    )
    session.add(item)
    await session.commit()
    await session.refresh(item)
    await audit(session, "byte.router.profile.created", slug)
    return item

def _default_force_tokens() -> list[str]:
    return ["\n", "?"]

def _force_tokens(value: str) -> list[str]:
    try:
        loaded = json.loads(value or "[]")
    except json.JSONDecodeError:
        loaded = []
    if not isinstance(loaded, list):
        return _default_force_tokens()
    tokens = [str(item) for item in loaded if str(item)]
    return tokens or _default_force_tokens()

async def ensure_default_compressor_profile(session: AsyncSession) -> ByteCompressorProfile:
    org = await ensure_org(session)
    result = await session.execute(select(ByteCompressorProfile).where(ByteCompressorProfile.slug == "default"))
    item = result.scalar_one_or_none()
    if item:
        return item
    item = ByteCompressorProfile(
        org_id=org.id,
        slug="default",
        label="Byte Default",
        enabled=True,
        target_rate=0.5,
        force_tokens_json=json.dumps(_default_force_tokens()),
    )
    session.add(item)
    await session.commit()
    await session.refresh(item)
    await audit(session, "byte.compressor.profile.created", item.slug)
    return item

async def get_compressor_profile(session: AsyncSession, slug: str = "default") -> ByteCompressorProfile:
    if slug == "default":
        return await ensure_default_compressor_profile(session)
    result = await session.execute(select(ByteCompressorProfile).where(ByteCompressorProfile.slug == slug))
    item = result.scalar_one_or_none()
    if not item:
        raise LookupError("BYTE_COMPRESSOR_PROFILE_NOT_FOUND")
    return item

async def create_compressor_profile(
    session: AsyncSession,
    *,
    slug: str,
    label: str,
    enabled: bool,
    target_rate: float,
    force_tokens: list[str],
) -> ByteCompressorProfile:
    org = await ensure_org(session)
    result = await session.execute(select(ByteCompressorProfile).where(ByteCompressorProfile.slug == slug))
    item = result.scalar_one_or_none()
    if item:
        item.label = label
        item.enabled = enabled
        item.target_rate = target_rate
        item.force_tokens_json = json.dumps([str(token) for token in force_tokens if str(token)], sort_keys=True)
    else:
        item = ByteCompressorProfile(
            org_id=org.id,
            slug=slug,
            label=label,
            enabled=enabled,
            target_rate=target_rate,
            force_tokens_json=json.dumps([str(token) for token in force_tokens if str(token)], sort_keys=True),
        )
        session.add(item)
    await session.commit()
    await session.refresh(item)
    await audit(session, "byte.compressor.profile.saved", slug)
    return item

async def list_compressor_profiles(session: AsyncSession) -> list[ByteCompressorProfile]:
    await ensure_default_compressor_profile(session)
    result = await session.execute(select(ByteCompressorProfile).order_by(ByteCompressorProfile.id.desc()))
    return list(result.scalars())

def compressor_config(profile: ByteCompressorProfile, *, model_ref: str = "") -> ByteCompressionConfig:
    settings = get_settings()
    return ByteCompressionConfig(
        profile_slug=profile.slug,
        enabled=settings.compressor_enabled and profile.enabled,
        target_rate=profile.target_rate,
        force_tokens=tuple(_force_tokens(profile.force_tokens_json)),
        backend_mode=settings.compressor_backend,
        # The request's model_ref drives the real tokenizer (count_text_tokens) for accurate
        # token budgeting; falls back to the configured default when the caller supplies none.
        model_ref=model_ref or settings.compressor_model_ref,
    )

async def record_compression_run(session: AsyncSession, metrics: dict[str, Any], surface: str, org_id: int | None = None) -> ByteCompressionRun:
    # Attribute the run to the CALLER's org. The ensure_org() fallback (first org) remains only
    # for the legacy no-org preview path; booking every execute-path run under org #1 both
    # polluted org #1's compression telemetry and zeroed every other org's summary.
    selected_org_id = int(org_id) if org_id is not None else (await ensure_org(session)).id
    item = ByteCompressionRun(
        org_id=selected_org_id,
        profile_slug=str(metrics.get("profile_slug") or "default"),
        surface=surface,
        status=str(metrics.get("status") or ""),
        original_tokens=int(metrics.get("original_tokens") or 0),
        compressed_tokens=int(metrics.get("compressed_tokens") or 0),
        compression_ratio=float(metrics.get("compression_ratio") or 1.0),
        saved_tokens=int(metrics.get("saved_tokens") or 0),
        latency_ms=int(metrics.get("latency_ms") or 0),
        prompt_hash=str(metrics.get("prompt_hash") or ""),
    )
    session.add(item)
    await session.commit()
    await session.refresh(item)
    return item

async def compress_messages(
    session: AsyncSession,
    messages: list[dict[str, str]],
    surface: str,
    profile_slug: str = "default",
    *,
    query_terms: tuple[str, ...] = (),
    model_ref: str = "",
    model: Any | None = None,
    decisions: list[dict[str, Any]] | None = None,
    use_pruner: bool = True,
    org_id: int | None = None,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    profile = await get_compressor_profile(session, profile_slug)
    compressed, metrics = compress_message_list(
        messages, compressor_config(profile, model_ref=model_ref), query_terms=query_terms, model=model, decisions=decisions, use_pruner=use_pruner
    )
    await record_compression_run(session, metrics, surface, org_id=org_id)
    return compressed, metrics

async def compressor_health(session: AsyncSession) -> dict[str, Any]:
    settings = get_settings()
    profiles = (await session.execute(select(func.count(ByteCompressorProfile.id)))).scalar_one()
    return {
        "status": "ready" if settings.compressor_enabled else "disabled",
        "profiles": profiles,
        "backend": settings.compressor_backend if settings.compressor_backend in {"auto", "byte_model", "byte_fallback"} else "auto",
        "asset_state": "configured" if settings.compressor_model_ref else "byte_fallback_ready",
    }

def kv_cache_config(policy: ByteKVCachePolicy) -> ByteKVCacheConfig:
    settings = get_settings()
    return ByteKVCacheConfig(
        policy_slug=policy.slug,
        enabled=settings.kv_cache_enabled and policy.enabled,
        cache_mode=str(getattr(policy, "cache_mode", "hybrid") or "hybrid"),
        chunk_tokens=policy.chunk_tokens,
        hot_context_tokens=policy.hot_context_tokens,
        warm_context_tokens=policy.warm_context_tokens,
        archive_context_tokens=policy.archive_context_tokens,
        provider_cache_tokens=policy.provider_cache_tokens,
        admission_min_tokens=policy.admission_min_tokens,
        ttl_seconds=policy.ttl_seconds,
        semantic_threshold=float(getattr(policy, "semantic_threshold", 0.62) or 0.62),
        semantic_max_candidates=int(getattr(policy, "semantic_max_candidates", 12) or 12),
    )

async def ensure_default_kv_cache_policy(session: AsyncSession, org_id: int | None = None) -> ByteKVCachePolicy:
    org = await ensure_org(session) if org_id is None else None
    selected_org_id = org.id if org is not None else int(org_id)
    settings = get_settings()
    slug = settings.kv_cache_default_policy or "default"
    result = await session.execute(select(ByteKVCachePolicy).where(ByteKVCachePolicy.org_id == selected_org_id, ByteKVCachePolicy.slug == slug))
    item = result.scalar_one_or_none()
    if item:
        return item
    item = ByteKVCachePolicy(
        org_id=selected_org_id,
        slug=slug,
        label="Byte KV Default",
        enabled=True,
        cache_mode="hybrid",
        chunk_tokens=256,
        hot_context_tokens=4096,
        warm_context_tokens=32768,
        archive_context_tokens=262144,
        provider_cache_tokens=0,
        admission_min_tokens=16,
        ttl_seconds=3600,
        semantic_threshold=0.62,
        semantic_max_candidates=12,
    )
    session.add(item)
    try:
        await session.commit()
    except IntegrityError:
        await session.rollback()
        result = await session.execute(select(ByteKVCachePolicy).where(ByteKVCachePolicy.org_id == selected_org_id, ByteKVCachePolicy.slug == slug))
        existing = result.scalar_one_or_none()
        if existing:
            return existing
        raise
    await session.refresh(item)
    await audit(session, "byte.kv.policy.created", item.slug)
    return item

async def get_kv_cache_policy(session: AsyncSession, slug: str = "default", org_id: int | None = None) -> ByteKVCachePolicy:
    org = await ensure_org(session) if org_id is None else None
    selected_org_id = org.id if org is not None else int(org_id)
    if slug in {"", "default"}:
        return await ensure_default_kv_cache_policy(session, selected_org_id)
    result = await session.execute(select(ByteKVCachePolicy).where(ByteKVCachePolicy.org_id == selected_org_id, ByteKVCachePolicy.slug == slug))
    item = result.scalar_one_or_none()
    if not item:
        raise LookupError("BYTE_KV_CACHE_POLICY_NOT_FOUND")
    return item

async def create_kv_cache_policy(
    session: AsyncSession,
    *,
    slug: str,
    label: str,
    enabled: bool,
    chunk_tokens: int,
    hot_context_tokens: int,
    warm_context_tokens: int,
    archive_context_tokens: int,
    provider_cache_tokens: int,
    admission_min_tokens: int,
    ttl_seconds: int,
    cache_mode: str = "hybrid",
    semantic_threshold: float = 0.62,
    semantic_max_candidates: int = 12,
    org_id: int | None = None,
) -> ByteKVCachePolicy:
    org = await ensure_org(session) if org_id is None else None
    selected_org_id = org.id if org is not None else int(org_id)
    result = await session.execute(select(ByteKVCachePolicy).where(ByteKVCachePolicy.org_id == selected_org_id, ByteKVCachePolicy.slug == slug))
    item = result.scalar_one_or_none()
    values = {
        "label": label,
        "enabled": enabled,
        "cache_mode": cache_mode if cache_mode in CACHE_MODES else "hybrid",
        "chunk_tokens": chunk_tokens,
        "hot_context_tokens": hot_context_tokens,
        "warm_context_tokens": warm_context_tokens,
        "archive_context_tokens": archive_context_tokens,
        "provider_cache_tokens": provider_cache_tokens,
        "admission_min_tokens": admission_min_tokens,
        "ttl_seconds": ttl_seconds,
        "semantic_threshold": max(0.25, min(0.95, float(semantic_threshold or 0.62))),
        "semantic_max_candidates": max(1, min(64, int(semantic_max_candidates or 12))),
        "status": "ready" if enabled else "paused",
    }
    if item:
        for key, value in values.items():
            setattr(item, key, value)
    else:
        item = ByteKVCachePolicy(org_id=selected_org_id, slug=slug, **values)
        session.add(item)
    await session.commit()
    await session.refresh(item)
    await audit(session, "byte.kv.policy.saved", slug)
    return item

async def list_kv_cache_policies(session: AsyncSession, org_id: int | None = None) -> list[ByteKVCachePolicy]:
    org = await ensure_org(session) if org_id is None else None
    selected_org_id = org.id if org is not None else int(org_id)
    await ensure_default_kv_cache_policy(session, selected_org_id)
    result = await session.execute(select(ByteKVCachePolicy).where(ByteKVCachePolicy.org_id == selected_org_id).order_by(ByteKVCachePolicy.id.desc()))
    return list(result.scalars())

def _promoted_tier(current_tier: str, reuse_count: int, tokens: int, policy: ByteKVCachePolicy) -> str:
    current_tier = native_kv_tier(current_tier)
    if reuse_count >= 5 and policy.hot_context_tokens and tokens <= policy.chunk_tokens:
        return "hot_context"
    if reuse_count >= 3 and policy.warm_context_tokens and current_tier in {"archive_context", "provider_cache"}:
        return "warm_context"
    return current_tier

async def execute_kv_cache_plan(
    session: AsyncSession,
    *,
    alias: str,
    messages: list[dict[str, str]],
    surface: str,
    policy_slug: str = "default",
    cache_mode: str | None = None,
    org_id: int | None = None,
    capability: dict[str, Any] | None = None,
    model_ref: str = "",
    prices: dict[str, Any] | None = None,
    provider_cache_signals: bool = True,
    route_key: str = "",
) -> dict[str, Any]:
    org = await ensure_org(session) if org_id is None else None
    selected_org_id = org.id if org is not None else int(org_id)
    policy = await get_kv_cache_policy(session, policy_slug, selected_org_id)
    config = kv_cache_config(policy)
    selected_cache_mode = str(cache_mode or getattr(policy, "cache_mode", "hybrid") or "hybrid")
    if selected_cache_mode not in CACHE_MODES:
        selected_cache_mode = "hybrid"
    config = replace(config, cache_mode=selected_cache_mode)
    scoped_alias = f"{selected_org_id}:{alias}"
    # chunk_keys are purely content-hash deterministic (SHA-256 of alias + normalised
    # text), so the key set from a dry run with empty existing_tiers is identical to
    # the key set from the real plan.  Build a cheap provisional key list using the
    # same hash function instead of a full plan invocation, then use those keys for
    # the DB pre-fetch before building the single authoritative plan below.
    from byte_kv_cache.engine import (  # noqa: I001
        _chunk_key as _kv_chunk_key,
        _chunks as _kv_chunks,
        _message_text as _kv_message_text,
    )
    _probe_text = _kv_message_text(messages)
    _probe_chunks = _kv_chunks(_probe_text, int(config.chunk_tokens))
    keys = [_kv_chunk_key(scoped_alias, chunk) for chunk in _probe_chunks]
    rows_by_key: dict[str, ByteKVCacheChunk] = {}
    if keys:
        result = await session.execute(select(ByteKVCacheChunk).where(ByteKVCacheChunk.org_id == selected_org_id, ByteKVCacheChunk.chunk_key.in_(keys)))
        rows_by_key = {row.chunk_key: row for row in result.scalars()}
    semantic_candidates: list[dict[str, Any]] = []
    if selected_cache_mode in {"semantic", "hybrid"}:
        candidate_result = await session.execute(
            select(ByteKVCacheChunk)
            .where(ByteKVCacheChunk.org_id == selected_org_id)
            .where(ByteKVCacheChunk.alias == alias)
            .where(ByteKVCacheChunk.policy_slug == policy.slug)
            .order_by(ByteKVCacheChunk.id.desc())
            .limit(240)
        )
        for row in candidate_result.scalars():
            try:
                terms = json.loads(row.semantic_terms_json or "[]")
            except json.JSONDecodeError:
                terms = []
            if terms:
                semantic_candidates.append(
                    {
                        "chunk_key": row.chunk_key,
                        "tier": native_kv_tier(row.tier),
                        "terms": terms,
                        "token_count": int(row.token_count or 0),
                    }
                )
    plan = build_cache_plan(
        alias=scoped_alias,
        messages=messages,
        config=config,
        existing_tiers={key: native_kv_tier(row.tier) for key, row in rows_by_key.items()},
        semantic_candidates=semantic_candidates,
    )
    now = datetime.now(UTC)
    for placement in plan.placement:
        key = str(placement["chunk_key"])
        row = rows_by_key.get(key)
        if row:
            row.reuse_count += 1
            row.last_hit_at = now
            row.tier = _promoted_tier(row.tier, row.reuse_count, int(row.token_count), policy)
            placement["tier"] = row.tier
            placement["reuse_count"] = row.reuse_count
        elif str(placement.get("match_kind") or "") == "semantic":
            matched_key = str(placement.get("matched_chunk_key") or "")
            matched_result = await session.execute(
                select(ByteKVCacheChunk).where(ByteKVCacheChunk.org_id == selected_org_id, ByteKVCacheChunk.chunk_key == matched_key)
            )
            matched_row = matched_result.scalar_one_or_none()
            if matched_row:
                matched_row.reuse_count += 1
                matched_row.last_hit_at = now
                matched_row.tier = _promoted_tier(matched_row.tier, matched_row.reuse_count, int(matched_row.token_count), policy)
                placement["tier"] = matched_row.tier
                placement["reuse_count"] = matched_row.reuse_count
            if bool(placement.get("admitted", True)):
                signature = {
                    "fingerprint": str(placement.get("semantic_fingerprint") or ""),
                    "terms": placement.get("semantic_terms") or [],
                }
                row = ByteKVCacheChunk(
                    org_id=selected_org_id,
                    policy_slug=policy.slug,
                    alias=alias,
                    chunk_key=key,
                    semantic_fingerprint=str(signature["fingerprint"]),
                    semantic_terms_json=json.dumps(signature["terms"], sort_keys=True),
                    tier=str(placement["tier"]),
                    token_count=int(placement["tokens"]),
                    byte_count=int(placement["byte_count"]),
                    reuse_count=0,
                )
                if await _add_cache_row(session, row):
                    rows_by_key[key] = row
                else:
                    existing_chunk = (
                        await session.execute(
                            select(ByteKVCacheChunk)
                            .where(ByteKVCacheChunk.org_id == selected_org_id)
                            .where(ByteKVCacheChunk.chunk_key == key)
                        )
                    ).scalar_one_or_none()
                    if existing_chunk is not None:
                        rows_by_key[key] = existing_chunk
        elif not bool(placement.get("admitted", True)):
            placement["reuse_count"] = 0
        else:
            signature = {
                "fingerprint": str(placement.get("semantic_fingerprint") or ""),
                "terms": placement.get("semantic_terms") or [],
            }
            row = ByteKVCacheChunk(
                org_id=selected_org_id,
                policy_slug=policy.slug,
                alias=alias,
                chunk_key=key,
                semantic_fingerprint=str(signature["fingerprint"]),
                semantic_terms_json=json.dumps(signature["terms"], sort_keys=True),
                tier=str(placement["tier"]),
                token_count=int(placement["tokens"]),
                byte_count=int(placement["byte_count"]),
                reuse_count=0,
            )
            if await _add_cache_row(session, row):
                rows_by_key[key] = row
            else:
                existing_chunk = (
                    await session.execute(
                        select(ByteKVCacheChunk)
                        .where(ByteKVCacheChunk.org_id == selected_org_id)
                        .where(ByteKVCacheChunk.chunk_key == key)
                    )
                ).scalar_one_or_none()
                if existing_chunk is not None:
                    rows_by_key[key] = existing_chunk
            placement["reuse_count"] = 0
    # Cross-call provider-cache planning (plan B / C1-C4). Build the warm-prefix ledger snapshot from
    # the most recent event for this (org, alias, policy), then ask the amortization-gated provider
    # planner WHERE to place breakpoints + WHICH TTL class + WHETHER emitting is even worth the 1.25x
    # write. The decision replaces the hardcoded inert provider fields. Entirely gated on the
    # provider_cache_signals opt-out: OFF -> we keep today's "not_reported" / cached=0 emission exactly.
    provider_plan_dump: dict[str, Any] = {}
    provider_cache_state = "not_reported"
    forwarded_ledger = empty_ledger_snapshot()
    plan_route_key = route_key or f"{selected_org_id}:{alias}:{surface}"
    if provider_cache_signals and (capability or model_ref):
        # The prior ledger is the LATEST event across both writers: the live plan's policy AND the
        # off-peak warmer ("byte_cache_warmer"). The warmer's events fold the warm write into the same
        # ledger shape, so the first live request after a warm pass plans against a warm, age-reset
        # snapshot instead of a cold one (the warm rows used to be write-only: never read here).
        prior_event = (await session.execute(
            select(ByteKVCacheEvent)
            .where(ByteKVCacheEvent.org_id == selected_org_id)
            .where(ByteKVCacheEvent.alias == alias)
            .where(ByteKVCacheEvent.policy_slug.in_((plan.policy_slug, "byte_cache_warmer")))
            .order_by(ByteKVCacheEvent.id.desc())
            .limit(1)
        )).scalar_one_or_none()
        ledger_snapshot = _decode_ledger_snapshot(getattr(prior_event, "provider_ledger_json", "") if prior_event else "")
        try:
            provider_plan = plan_provider_cache(
                capability=capability or {},
                messages=messages,
                route_key=plan_route_key,
                ledger_snapshot=ledger_snapshot,
                model_ref=model_ref,
                prices=prices,
                extra={"org": str(selected_org_id)},
            )
            provider_plan_dump = provider_plan.model_dump()
            # State reflects the PLAN's decision (not a hardcoded constant): an emitted breakpoint is a
            # planned cache signal; a warm prior ledger that didn't clear the gate is observed-only.
            if provider_plan.emit:
                provider_cache_state = "planned_breakpoint"
            elif ledger_snapshot.get("is_warm"):
                provider_cache_state = "warm_observed"
            else:
                provider_cache_state = provider_plan.reason or "not_reported"
            # Carry the prior ledger forward unchanged here; the OBSERVED read/creation tokens are
            # folded in post-call by _record_provider_cache_observation once usage is known.
            forwarded_ledger = ledger_snapshot
        except Exception:
            provider_plan_dump = {}
            provider_cache_state = "not_reported"
    event = ByteKVCacheEvent(
        org_id=selected_org_id,
        policy_slug=plan.policy_slug,
        alias=alias,
        surface=surface,
        cache_mode=plan.cache_mode,
        prompt_hash=plan.prompt_hash,
        chunk_count=plan.chunk_count,
        hit_chunks=plan.hit_chunks,
        miss_chunks=plan.miss_chunks,
        total_tokens=plan.total_tokens,
        hit_tokens=plan.hit_tokens,
        exact_hit_tokens=plan.exact_hit_tokens,
        semantic_hit_tokens=plan.semantic_hit_tokens,
        semantic_similarity=plan.semantic_similarity,
        miss_tokens=plan.miss_tokens,
        hit_rate=plan.hit_rate,
        ttft_saved_ms=plan.ttft_saved_ms,
        transfer_ms=plan.transfer_ms,
        kv_footprint_mb=plan.kv_footprint_mb,
        placement_json=json.dumps(plan.placement, sort_keys=True),
        provider_cache_state=provider_cache_state,
        provider_ttl_class=str(provider_plan_dump.get("ttl_class") or ""),
        provider_ledger_json=json.dumps(forwarded_ledger, sort_keys=True),
    )
    session.add(event)
    await session.commit()
    payload = plan.model_dump()
    payload["alias"] = alias
    payload["cache_mode"] = plan.cache_mode
    payload["context_reuse_state"] = "warm" if payload["hit_tokens"] else "cold"
    # Provider-cache fields now reflect the planner instead of the hardcoded inert values (plan B / C3).
    payload["provider_cache_state"] = provider_cache_state
    payload["cached_input_tokens"] = 0  # the OBSERVED read count is set post-call from real usage
    payload["provider_cache_plan"] = provider_plan_dump
    payload["provider_cache_event_id"] = int(event.id)
    payload["provider_cache_route_key"] = plan_route_key
    payload["cache_savings_source"] = "latency_only"
    return payload

def _decode_ledger_snapshot(ledger_json: str | None) -> dict[str, Any]:
    """Decode a persisted provider-cache ledger snapshot, or a cold snapshot on absent/garbage input.
    Never raises (a malformed blob degrades to cold == today's never-warm behaviour)."""
    if not ledger_json:
        return empty_ledger_snapshot()
    try:
        data = json.loads(ledger_json)
    except (TypeError, json.JSONDecodeError):
        return empty_ledger_snapshot()
    if not isinstance(data, dict):
        return empty_ledger_snapshot()
    base = empty_ledger_snapshot()
    base.update({k: data[k] for k in base if k in data})
    return base


async def _record_provider_cache_observation(
    session: AsyncSession,
    *,
    event_id: int,
    read_tokens: int,
    write_tokens: int,
    ttl_class: str = "",
) -> None:
    """Post-call write-back of the OBSERVED provider read/creation tokens into the KV event's cross-call
    ledger (plan B / C2). Folds this request's outcome into the warm-prefix snapshot via the planner's
    pure update_ledger_snapshot so the NEXT call's plan_provider_cache sees real reuse cadence. Stores
    the observed tokens in the dedicated columns too. Best-effort: a missing event or error is swallowed
    so cache telemetry can never fail a finished request. No-op when there is nothing observed."""
    if event_id <= 0 or (read_tokens <= 0 and write_tokens <= 0):
        return
    try:
        event = await session.get(ByteKVCacheEvent, int(event_id))
        if event is None:
            return
        next_ledger = update_ledger_snapshot(
            _decode_ledger_snapshot(event.provider_ledger_json),
            read_tokens=max(0, int(read_tokens)),
            write_tokens=max(0, int(write_tokens)),
            ttl_class=str(ttl_class or event.provider_ttl_class or ""),
        )
        event.provider_read_tokens = int(event.provider_read_tokens or 0) + max(0, int(read_tokens))
        event.provider_write_tokens = int(event.provider_write_tokens or 0) + max(0, int(write_tokens))
        event.provider_ledger_json = json.dumps(next_ledger, sort_keys=True)
        if int(read_tokens) > 0 and event.provider_cache_state in {"not_reported", "planned_breakpoint", "warm_observed"}:
            event.provider_cache_state = "read_observed"
    except Exception:
        return


async def list_kv_cache_events(session: AsyncSession, org_id: int | None = None) -> list[ByteKVCacheEvent]:
    org = await ensure_org(session) if org_id is None else None
    selected_org_id = org.id if org is not None else int(org_id)
    result = await session.execute(select(ByteKVCacheEvent).where(ByteKVCacheEvent.org_id == selected_org_id).order_by(ByteKVCacheEvent.id.desc()).limit(100))
    return list(result.scalars())

async def kv_cache_health(session: AsyncSession, org_id: int | None = None) -> dict[str, Any]:
    settings = get_settings()
    org = await ensure_org(session) if org_id is None else None
    selected_org_id = org.id if org is not None else int(org_id)
    await ensure_default_kv_cache_policy(session, selected_org_id)
    policies = (await session.execute(select(func.count(ByteKVCachePolicy.id)).where(ByteKVCachePolicy.org_id == selected_org_id))).scalar_one()
    chunks = (await session.execute(select(func.count(ByteKVCacheChunk.id)).where(ByteKVCacheChunk.org_id == selected_org_id))).scalar_one()
    events = (await session.execute(select(func.count(ByteKVCacheEvent.id)).where(ByteKVCacheEvent.org_id == selected_org_id))).scalar_one()
    total_tokens = (await session.execute(select(func.coalesce(func.sum(ByteKVCacheChunk.token_count), 0)).where(ByteKVCacheChunk.org_id == selected_org_id))).scalar_one()
    reused = (await session.execute(select(func.coalesce(func.sum(ByteKVCacheChunk.reuse_count), 0)).where(ByteKVCacheChunk.org_id == selected_org_id))).scalar_one()
    tier_rows = await session.execute(select(ByteKVCacheChunk.tier, func.count(ByteKVCacheChunk.id)).where(ByteKVCacheChunk.org_id == selected_org_id).group_by(ByteKVCacheChunk.tier))
    tier_counts: dict[str, int] = {}
    for tier, count in tier_rows.all():
        native_tier = native_kv_tier(str(tier))
        tier_counts[native_tier] = tier_counts.get(native_tier, 0) + int(count)
    warmed_events = (
        await session.execute(
            select(func.count(ByteKVCacheEvent.id))
            .where(ByteKVCacheEvent.org_id == selected_org_id)
            .where(ByteKVCacheEvent.surface == "byte_warmup")
        )
    ).scalar_one()
    # Warm-probe rows (surface byte_warmup) are pure cache WRITES with a structurally-zero hit rate;
    # folding them into the live average would drag it toward 0 exactly when the warmer is doing its
    # job. They are counted separately (warmed_events) and excluded from the rolling hit-rate window.
    latest_rows = await session.execute(
        select(ByteKVCacheEvent)
        .where(ByteKVCacheEvent.org_id == selected_org_id)
        .where(ByteKVCacheEvent.surface != "byte_warmup")
        .order_by(ByteKVCacheEvent.id.desc())
        .limit(20)
    )
    latest = list(latest_rows.scalars())
    avg_hit_rate = sum(row.hit_rate for row in latest) / len(latest) if latest else 0.0
    return {
        "status": "ready" if settings.kv_cache_enabled else "disabled",
        "policies": policies,
        "chunks": chunks,
        "events": events,
        "warmed_events": int(warmed_events or 0),
        "cached_tokens": int(total_tokens or 0),
        "reuse_count": int(reused or 0),
        "avg_hit_rate": round(avg_hit_rate, 5),
        "tiers": tier_counts,
        "context_reuse_state": "warm" if reused else "cold",
        "provider_cache_state": "reported" if any(row.hit_tokens for row in latest) else "not_reported",
    }

async def record_router_decision(session: AsyncSession, decision: Any, surface: str, org_id: int | None = None, *, work_class_hash: str = "") -> ByteRouterDecision:
    # Attribute the decision to the CALLER's org. The ensure_org() fallback (first org) is only
    # for the legacy no-org path; using it for every decision wrote all orgs' rows under org 1,
    # which both polluted org 1's bandit corpus and starved every other org's learned calibration.
    resolved_org_id = int(org_id or 0) or (await ensure_org(session)).id
    item = ByteRouterDecision(
        org_id=resolved_org_id,
        profile_slug=decision.profile_slug,
        router_kind=decision.router_kind,
        selected_alias=decision.selected_alias,
        selected_lane=decision.selected_lane,
        decision_score=decision.decision_score,
        threshold=decision.threshold,
        prompt_tokens=decision.prompt_tokens,
        prompt_hash=decision.prompt_hash,
        surface=surface,
        # The deterministic ROUTE class (alias-invariant) lets the versioned baseline engine
        # estimate the empirical route mixture P(r | work_class_hash) over the org's OWN
        # incumbent-lane history. It is an EXPLICIT kwarg: ByteDecision carries no evidence
        # object (the old getattr chain silently stored "" on every row, so the mixture never
        # accrued and the baseline stayed degenerate-priciest forever). Decision-time callers
        # that have not computed the class yet pass "" and the metrics finalizer backfills the
        # row by decision_id once build_work_identity has run.
        work_class_hash=str(work_class_hash or ""),
    )
    session.add(item)
    await session.commit()
    await session.refresh(item)
    return item

# Phase 1 learned router: short-TTL per-(org,kind) cache of the serialized model JSON, so the
# hot path injects it into make_decision without a DB hit each request.
_LEARNED_ROUTER_CACHE: dict[tuple[int, str], tuple[float, str]] = {}
_LEARNED_ROUTER_TTL = 60.0
# C3/R3 learned-model caches (same TTL/contract as the router's): short-lived per-(org,kind) JSON
# so the load stays off the hot path. Pop on retrain/promote.
_COMPRESSOR_MODEL_CACHE: dict[tuple[int, str], tuple[float, str]] = {}
_RERANKER_MODEL_CACHE: dict[tuple[int, str], tuple[float, str]] = {}
# Learned-phase loaders mirror the compressor/reranker contract: a short-TTL serialized-model cache
# keyed by (org_id, kind) keeps the SHADOW consumers off the DB hot path. Reasoning (effort), verifier
# confidence (P(correct)), and reuse-validity (P(reuse valid)) each get their own cache, cleared by
# train_global_models like _COMPRESSOR_MODEL_CACHE.
_REASONING_MODEL_CACHE: dict[tuple[int, str], tuple[float, str]] = {}
_VERIFIER_CONF_MODEL_CACHE: dict[tuple[int, str], tuple[float, str]] = {}
_REUSE_VALIDITY_MODEL_CACHE: dict[tuple[int, str], tuple[float, str]] = {}
# Four-component-wiring loaders mirror the same contract: short-TTL serialized-model caches keyed by
# (org_id, kind) so the SHADOW consumers stay off the DB hot path. Triad value, adaptive temperature,
# self-consistency fan-out, and the reuse calibrator (keyed (org_id, intent_class, risk_state)). All
# cleared by train_global_models like _COMPRESSOR_MODEL_CACHE.
_TRIAD_VALUE_MODEL_CACHE: dict[tuple[int, str], tuple[float, str]] = {}
_ADAPTIVE_TEMP_MODEL_CACHE: dict[tuple[int, str], tuple[float, str]] = {}
_SELF_CONSISTENCY_MODEL_CACHE: dict[tuple[int, str], tuple[float, str]] = {}
_REUSE_CALIBRATOR_CACHE: dict[tuple[int, str, str], tuple[float, str]] = {}
# Four-component innovation learned-model caches (token-economics acceptance + output-compiler
# savings). Same short-TTL per-(org,kind) contract; the consumers default SHADOW so the load stays
# off the hot path. Cleared by train_global_models like _COMPRESSOR_MODEL_CACHE.
_TOKEN_ECONOMICS_MODEL_CACHE: dict[tuple[int, str], tuple[float, str]] = {}
_OUTPUT_COMPILER_MODEL_CACHE: dict[tuple[int, str], tuple[float, str]] = {}
_LEARNED_AUX_TTL = 60.0

# The dedicated org that holds the GLOBAL DEFAULT learned models. The realistic benchmark runs under
# it and every other org's loader falls back to its promoted models, so a proven model ships to all
# customers at once — a customer's own per-org model still takes priority once they train one.
_GLOBAL_MODELS_SLUG = "byte-global-defaults"
_GLOBAL_MODELS_ORG_CACHE: dict[str, tuple[float, int | None]] = {}


async def ensure_global_models_org(session: AsyncSession) -> Organization:
    """Create-or-fetch the global-defaults org. Explicit creation only (training/benchmark) — the
    loaders never create it, they just fall through to cold-start when it is absent."""
    org = (await session.execute(select(Organization).where(Organization.slug == _GLOBAL_MODELS_SLUG))).scalar_one_or_none()
    if org is None:
        org = Organization(name="Byte Global Defaults", slug=_GLOBAL_MODELS_SLUG)
        session.add(org)
        await session.commit()
        await session.refresh(org)
    _GLOBAL_MODELS_ORG_CACHE[_GLOBAL_MODELS_SLUG] = (time.monotonic() + 300.0, int(org.id))
    return org


async def _global_models_org_id(session: AsyncSession) -> int | None:
    """Cached id of the global-defaults org, or None if it does not exist yet."""
    now = time.monotonic()
    cached = _GLOBAL_MODELS_ORG_CACHE.get(_GLOBAL_MODELS_SLUG)
    if cached and cached[0] > now:
        return cached[1]
    gid = (await session.execute(select(Organization.id).where(Organization.slug == _GLOBAL_MODELS_SLUG))).scalar_one_or_none()
    gid = int(gid) if gid is not None else None
    _GLOBAL_MODELS_ORG_CACHE[_GLOBAL_MODELS_SLUG] = (now + 300.0, gid)
    return gid


async def _load_global_model_json(session: AsyncSession, model_cls: Any, kind: str) -> str:
    """Serialized JSON of the global-defaults org's ACTIVE (promotion-gated, trained) model for
    ``kind``, or '' when there is no global org / no active global model. The per-org loaders use
    this as their fallback before cold-start, so a new org inherits the proven default."""
    gid = await _global_models_org_id(session)
    if gid is None:
        return ""
    row = (await session.execute(
        select(model_cls).where(model_cls.org_id == gid, model_cls.kind == kind, model_cls.status == "active").order_by(model_cls.version.desc()).limit(1)
    )).scalar_one_or_none()
    return str(row.model_json or "") if row is not None else ""


def _artifact_with_learned(base: Any, model_json: str, capability_json: str = "") -> dict[str, Any]:
    if isinstance(base, dict):
        cfg = dict(base)
    else:
        try:
            loaded = json.loads(base or "")
            cfg = dict(loaded) if isinstance(loaded, dict) else {}
        except (TypeError, json.JSONDecodeError):
            cfg = {}
    if model_json:
        cfg["byte_learned_model"] = model_json
    if capability_json:
        cfg["byte_capability_features"] = capability_json
    return cfg


# Phase 5 measured-capability features: short-TTL per-(org, efficiency_alias, strong_alias) cache
# of the serialized capability-feature JSON, mirroring _LEARNED_ROUTER_CACHE. The two observation
# rows are EWMA-updated each request anyway, so a ~60s TTL bounds staleness after a provider
# regresses while keeping the hot path off the DB.
_CAPABILITY_FEATURE_CACHE: dict[tuple[int, str, str], tuple[float, str]] = {}
_CAPABILITY_FEATURE_TTL = 60.0


def _obs_to_dict(row: Any) -> dict[str, float] | None:
    if row is None:
        return None
    return {
        "avg_latency_ms": float(getattr(row, "avg_latency_ms", 0.0) or 0.0),
        "avg_ttft_ms": float(getattr(row, "avg_ttft_ms", 0.0) or 0.0),
        "verifier_pass_rate": float(getattr(row, "verifier_pass_rate", 0.0) or 0.0),
        "error_rate": float(getattr(row, "error_rate", 0.0) or 0.0),
        "avg_cost_usd": float(getattr(row, "avg_cost_usd", 0.0) or 0.0),
        "request_count": int(getattr(row, "request_count", 0) or 0),
    }


async def _load_capability_features(
    session: AsyncSession, org_id: int, efficiency_alias: str, strong_alias: str
) -> str:
    """Serialized measured-capability feature JSON for the (efficiency, strong) alias pair, or ''
    to keep the cost-proxy / Phase-1 behaviour. Reads the two ByteModelCapabilityObservation rows
    and runs engine.capability_features() with the per-alias request_count floor. Returns '' when
    the flag is off, when either alias is missing/under-observed (cost-proxy fallback), or on any
    error — so a missing/empty payload always falls back to today's path."""
    settings = get_settings()
    if not settings.router_capability_features:
        return ""
    key = (int(org_id), str(efficiency_alias), str(strong_alias))
    now = time.monotonic()
    cached = _CAPABILITY_FEATURE_CACHE.get(key)
    if cached and cached[0] > now:
        return cached[1]
    payload = ""
    try:
        from byte_router import engine

        rows = (await session.execute(
            select(ByteModelCapabilityObservation).where(
                ByteModelCapabilityObservation.org_id == org_id,
                ByteModelCapabilityObservation.alias.in_([str(efficiency_alias), str(strong_alias)]),
            )
        )).scalars().all()
        obs_by_alias = {str(row.alias): row for row in rows}
        cap = engine.capability_features(
            _obs_to_dict(obs_by_alias.get(str(efficiency_alias))),
            _obs_to_dict(obs_by_alias.get(str(strong_alias))),
            request_count_floor=settings.router_capability_min_requests,
        )
        payload = json.dumps(cap, sort_keys=True) if cap else ""
    except Exception:
        payload = ""
    _CAPABILITY_FEATURE_CACHE[key] = (now + _CAPABILITY_FEATURE_TTL, payload)
    return payload


async def _load_learned_router_model(session: AsyncSession, org_id: int, kind: str) -> str:
    """Serialized learned-router model JSON for (org, kind), or '' to keep the heuristic.
    active: the promoted model (cold-start if none yet, so a new org is never worse than the
    heuristic). shadow: the latest model so its score is logged for comparison; '' if none."""
    mode = get_settings().router_learned_mode
    if mode == "off":
        return ""
    key = (int(org_id), kind)
    now = time.monotonic()
    cached = _LEARNED_ROUTER_CACHE.get(key)
    if cached and cached[0] > now:
        return cached[1]
    # Per-org opt-out (default on): if the customer disabled the learned router in settings,
    # fall back to the heuristic. Cached with the same TTL so it stays off the hot path.
    if not bool(getattr(await ensure_optimization_settings(session, org_id), "router_learned_enabled", True)):
        _LEARNED_ROUTER_CACHE[key] = (now + _LEARNED_ROUTER_TTL, "")
        return ""
    statuses = ("active",) if mode == "active" else ("active", "shadow")
    row = (await session.execute(
        select(ByteRouterModel)
        .where(ByteRouterModel.org_id == org_id, ByteRouterModel.kind == kind, ByteRouterModel.status.in_(statuses))
        .order_by(ByteRouterModel.version.desc())
        .limit(1)
    )).scalar_one_or_none()
    if row is not None:
        payload = str(row.model_json or "")
    elif mode == "active":
        from byte_router.learned import cold_start_model, serialize
        payload = serialize(cold_start_model(org_id=int(org_id), kind=kind))
    else:
        payload = ""
    _LEARNED_ROUTER_CACHE[key] = (now + _LEARNED_ROUTER_TTL, payload)
    return payload


async def _load_compressor_model(session: AsyncSession, org_id: int, kind: str = "byte_compress") -> str:
    """Serialized learned-compressor model JSON for (org, kind), or '' to keep the C1 heuristic.
    active: the promoted model (cold-start if none yet, so a new org is never worse than the
    heuristic); shadow: the latest model for logging; '' if none."""
    mode = get_settings().compressor_learned_mode
    if mode == "off":
        return ""
    key = (int(org_id), kind)
    now = time.monotonic()
    cached = _COMPRESSOR_MODEL_CACHE.get(key)
    if cached and cached[0] > now:
        return cached[1]
    statuses = ("active",) if mode == "active" else ("active", "shadow")
    row = (await session.execute(
        select(ByteCompressorModel)
        .where(ByteCompressorModel.org_id == org_id, ByteCompressorModel.kind == kind, ByteCompressorModel.status.in_(statuses))
        .order_by(ByteCompressorModel.version.desc())
        .limit(1)
    )).scalar_one_or_none()
    if row is not None:
        payload = str(row.model_json or "")
    elif mode == "active":
        # Fall back to the global-default model (trained on the realistic benchmark / all-traffic)
        # so a new org inherits a proven model; only then the heuristic cold-start.
        payload = await _load_global_model_json(session, ByteCompressorModel, kind)
        if not payload:
            from byte_compressor.learned import cold_start_model, serialize
            payload = serialize(cold_start_model(org_id=int(org_id)))
    else:
        payload = ""
    _COMPRESSOR_MODEL_CACHE[key] = (now + _LEARNED_AUX_TTL, payload)
    return payload


async def _load_reranker_model(session: AsyncSession, org_id: int, kind: str = "byte_rag_rerank") -> str:
    """Serialized learned-reranker model JSON for (org, kind), or '' to keep lexical fusion.
    active: the promoted model (cold-start if none yet); shadow: the latest model for logging."""
    mode = get_settings().rag_reranker_learned_mode
    if mode == "off":
        return ""
    key = (int(org_id), kind)
    now = time.monotonic()
    cached = _RERANKER_MODEL_CACHE.get(key)
    if cached and cached[0] > now:
        return cached[1]
    statuses = ("active",) if mode == "active" else ("active", "shadow")
    row = (await session.execute(
        select(ByteRerankerModel)
        .where(ByteRerankerModel.org_id == org_id, ByteRerankerModel.kind == kind, ByteRerankerModel.status.in_(statuses))
        .order_by(ByteRerankerModel.version.desc())
        .limit(1)
    )).scalar_one_or_none()
    if row is not None:
        payload = str(row.model_json or "")
    elif mode == "active":
        payload = await _load_global_model_json(session, ByteRerankerModel, kind)
        if not payload:
            from byte_rag.learned import cold_start_model, serialize
            payload = serialize(cold_start_model(org_id=int(org_id)))
    else:
        payload = ""
    _RERANKER_MODEL_CACHE[key] = (now + _LEARNED_AUX_TTL, payload)
    return payload


async def _load_reasoning_model(session: AsyncSession, org_id: int, kind: str = "byte_reasoning") -> str:
    """Serialized learned reasoning-effort model JSON for (org, kind), or '' to keep the heuristic
    tier map. active: the promoted model (cold-start if none yet, so a new org reproduces today's
    compute_reasoning_budget exactly — never worse); shadow: the latest model for logging; '' if none."""
    mode = get_settings().reasoning_learned_mode
    if mode == "off":
        return ""
    key = (int(org_id), kind)
    now = time.monotonic()
    cached = _REASONING_MODEL_CACHE.get(key)
    if cached and cached[0] > now:
        return cached[1]
    # Per-org opt-out (default on): a customer who disabled the learned reasoning policy in settings
    # falls back to the heuristic; cached with the same TTL so it stays off the hot path.
    if not bool(getattr(await ensure_optimization_settings(session, org_id), "reasoning_learned_enabled", True)):
        _REASONING_MODEL_CACHE[key] = (now + _LEARNED_AUX_TTL, "")
        return ""
    statuses = ("active",) if mode == "active" else ("active", "shadow")
    row = (await session.execute(
        select(ByteReasoningModel)
        .where(ByteReasoningModel.org_id == org_id, ByteReasoningModel.kind == kind, ByteReasoningModel.status.in_(statuses))
        .order_by(ByteReasoningModel.version.desc())
        .limit(1)
    )).scalar_one_or_none()
    if row is not None:
        payload = str(row.model_json or "")
    elif mode == "active":
        payload = await _load_global_model_json(session, ByteReasoningModel, kind)
        if not payload:
            from byte_reasoning.learned import cold_start_effort_model, serialize
            payload = serialize(cold_start_effort_model(org_id=int(org_id), kind=kind))
    else:
        payload = ""
    _REASONING_MODEL_CACHE[key] = (now + _LEARNED_AUX_TTL, payload)
    return payload


async def _load_verifier_confidence_model(session: AsyncSession, org_id: int, kind: str = "byte_verifier_conf") -> str:
    """Serialized learned verifier-confidence model JSON for (org, kind), or '' to keep the gate's
    fixed confidence bands. active: the promoted model (cold-start if none yet, so a new org scores
    exactly like today's bands — never worse); shadow: the latest model for logging; '' if none."""
    mode = get_settings().verifier_confidence_learned_mode
    if mode == "off":
        return ""
    key = (int(org_id), kind)
    now = time.monotonic()
    cached = _VERIFIER_CONF_MODEL_CACHE.get(key)
    if cached and cached[0] > now:
        return cached[1]
    if not bool(getattr(await ensure_optimization_settings(session, org_id), "verifier_confidence_learned_enabled", True)):
        _VERIFIER_CONF_MODEL_CACHE[key] = (now + _LEARNED_AUX_TTL, "")
        return ""
    statuses = ("active",) if mode == "active" else ("active", "shadow")
    row = (await session.execute(
        select(ByteVerifierConfidenceModel)
        .where(ByteVerifierConfidenceModel.org_id == org_id, ByteVerifierConfidenceModel.kind == kind, ByteVerifierConfidenceModel.status.in_(statuses))
        .order_by(ByteVerifierConfidenceModel.version.desc())
        .limit(1)
    )).scalar_one_or_none()
    if row is not None:
        payload = str(row.model_json or "")
    elif mode == "active":
        payload = await _load_global_model_json(session, ByteVerifierConfidenceModel, kind)
        if not payload:
            from byte_verifier.confidence import cold_start_confidence_model, serialize
            payload = serialize(cold_start_confidence_model(org_id=int(org_id)))
    else:
        payload = ""
    _VERIFIER_CONF_MODEL_CACHE[key] = (now + _LEARNED_AUX_TTL, payload)
    return payload


async def _load_reuse_validity_model(session: AsyncSession, org_id: int, kind: str = "byte_answer_change") -> str:
    """Serialized learned reuse-validity model JSON for (org, kind), or '' to keep the heuristic veto
    + threshold. active: the promoted model (cold-start if none yet, which honors the hard veto so a
    new org is never worse); shadow: the latest model for logging; '' if none."""
    mode = get_settings().answer_change_learned_mode
    if mode == "off":
        return ""
    key = (int(org_id), kind)
    now = time.monotonic()
    cached = _REUSE_VALIDITY_MODEL_CACHE.get(key)
    if cached and cached[0] > now:
        return cached[1]
    if not bool(getattr(await ensure_optimization_settings(session, org_id), "answer_change_learned_enabled", True)):
        _REUSE_VALIDITY_MODEL_CACHE[key] = (now + _LEARNED_AUX_TTL, "")
        return ""
    statuses = ("active",) if mode == "active" else ("active", "shadow")
    row = (await session.execute(
        select(ByteReuseValidityModel)
        .where(ByteReuseValidityModel.org_id == org_id, ByteReuseValidityModel.kind == kind, ByteReuseValidityModel.status.in_(statuses))
        .order_by(ByteReuseValidityModel.version.desc())
        .limit(1)
    )).scalar_one_or_none()
    if row is not None:
        payload = str(row.model_json or "")
    elif mode == "active":
        payload = await _load_global_model_json(session, ByteReuseValidityModel, kind)
        if not payload:
            from byte_answer_change.learned import cold_start_reuse_model, serialize
            payload = serialize(cold_start_reuse_model(org_id=int(org_id), kind=kind))
    else:
        payload = ""
    _REUSE_VALIDITY_MODEL_CACHE[key] = (now + _LEARNED_AUX_TTL, payload)
    return payload


async def _load_triad_value_model(session: AsyncSession, org_id: int, kind: str = "byte_triad") -> str:
    """Serialized learned triad value-model JSON for (org, kind), or '' to keep the coefficient
    blocks. active: the promoted model (cold-start if none yet, whose predict_savings reproduces the
    coefficients exactly so a new org is never worse); shadow: the latest model for logging; '' if
    none. Mirrors _load_reuse_validity_model."""
    mode = get_settings().triad_learned_mode
    if mode == "off":
        return ""
    key = (int(org_id), kind)
    now = time.monotonic()
    cached = _TRIAD_VALUE_MODEL_CACHE.get(key)
    if cached and cached[0] > now:
        return cached[1]
    if not bool(getattr(await ensure_optimization_settings(session, org_id), "triad_learned_enabled", True)):
        _TRIAD_VALUE_MODEL_CACHE[key] = (now + _LEARNED_AUX_TTL, "")
        return ""
    statuses = ("active",) if mode == "active" else ("active", "shadow")
    row = (await session.execute(
        select(ByteTriadValueModel)
        .where(ByteTriadValueModel.org_id == org_id, ByteTriadValueModel.kind == kind, ByteTriadValueModel.status.in_(statuses))
        .order_by(ByteTriadValueModel.version.desc())
        .limit(1)
    )).scalar_one_or_none()
    if row is not None:
        payload = str(row.model_json or "")
    elif mode == "active":
        payload = await _load_global_model_json(session, ByteTriadValueModel, kind)
        if not payload:
            from byte_triad.learned import cold_start_value_model, serialize
            payload = serialize(cold_start_value_model(org_id=int(org_id), kind=kind))
    else:
        payload = ""
    _TRIAD_VALUE_MODEL_CACHE[key] = (now + _LEARNED_AUX_TTL, payload)
    return payload


async def _load_adaptive_temperature_model(session: AsyncSession, org_id: int, kind: str = "byte_adaptive_temp") -> str:
    """Serialized learned adaptive-temperature model JSON for (org, kind), or '' to keep the band
    policy. active: the promoted model (cold-start if none yet, whose predict reproduces the band
    policy exactly so a new org is never worse and the P0 clamp is inherited); shadow: the latest
    model for logging; '' if none. Mirrors _load_reuse_validity_model."""
    mode = get_settings().adaptive_temperature_mode
    if mode == "off":
        return ""
    key = (int(org_id), kind)
    now = time.monotonic()
    cached = _ADAPTIVE_TEMP_MODEL_CACHE.get(key)
    if cached and cached[0] > now:
        return cached[1]
    if not bool(getattr(await ensure_optimization_settings(session, org_id), "adaptive_temperature_enabled", True)):
        _ADAPTIVE_TEMP_MODEL_CACHE[key] = (now + _LEARNED_AUX_TTL, "")
        return ""
    statuses = ("active",) if mode == "active" else ("active", "shadow")
    row = (await session.execute(
        select(ByteAdaptiveTempModel)
        .where(ByteAdaptiveTempModel.org_id == org_id, ByteAdaptiveTempModel.kind == kind, ByteAdaptiveTempModel.status.in_(statuses))
        .order_by(ByteAdaptiveTempModel.version.desc())
        .limit(1)
    )).scalar_one_or_none()
    if row is not None:
        payload = str(row.model_json or "")
    elif mode == "active":
        payload = await _load_global_model_json(session, ByteAdaptiveTempModel, kind)
        if not payload:
            from byte_adaptive_temperature.learned import cold_start_temperature_model, serialize
            payload = serialize(cold_start_temperature_model(org_id=int(org_id), kind=kind))
    else:
        payload = ""
    _ADAPTIVE_TEMP_MODEL_CACHE[key] = (now + _LEARNED_AUX_TTL, payload)
    return payload


async def _load_self_consistency_model(session: AsyncSession, org_id: int, kind: str = "byte_self_consistency") -> str:
    """Serialized learned self-consistency fan-out model JSON for (org, kind), or '' to keep today's
    fire decision. active: the promoted model (cold-start if none yet, whose fanout_value reproduces
    today's always-fire decision so a new org is never worse); shadow: the latest model for logging;
    '' if none. Mirrors _load_reuse_validity_model."""
    mode = get_settings().self_consistency_learned_mode
    if mode == "off":
        return ""
    key = (int(org_id), kind)
    now = time.monotonic()
    cached = _SELF_CONSISTENCY_MODEL_CACHE.get(key)
    if cached and cached[0] > now:
        return cached[1]
    if not bool(getattr(await ensure_optimization_settings(session, org_id), "self_consistency_enabled", True)):
        _SELF_CONSISTENCY_MODEL_CACHE[key] = (now + _LEARNED_AUX_TTL, "")
        return ""
    statuses = ("active",) if mode == "active" else ("active", "shadow")
    row = (await session.execute(
        select(ByteSelfConsistencyModel)
        .where(ByteSelfConsistencyModel.org_id == org_id, ByteSelfConsistencyModel.kind == kind, ByteSelfConsistencyModel.status.in_(statuses))
        .order_by(ByteSelfConsistencyModel.version.desc())
        .limit(1)
    )).scalar_one_or_none()
    if row is not None:
        payload = str(row.model_json or "")
    elif mode == "active":
        payload = await _load_global_model_json(session, ByteSelfConsistencyModel, kind)
        if not payload:
            from byte_consistency.learned import cold_start_model, serialize
            payload = serialize(cold_start_model(org_id=int(org_id), kind=kind))
    else:
        payload = ""
    _SELF_CONSISTENCY_MODEL_CACHE[key] = (now + _LEARNED_AUX_TTL, payload)
    return payload


def _reasoning_active_override_level(mode: str, model: Any, features: dict[str, Any]) -> int | None:
    """Effort level in [1, 10] that a TRAINED learned reasoning policy would emit for these difficulty
    features, or None to leave the governor's heuristic tier untouched. Returns None unless the phase is
    "active" AND ``model`` is a trained (promotion-gated) model: a cold-start or absent model is a no-op,
    so an untrained org is byte-identical to today (never-worse). When it does fire, the override is the
    learned multiplier mapped onto the governor's tier scale, bounded by the held-out promotion gate that
    admitted the model to active status."""
    if mode != "active" or model is None or getattr(model, "source", "") == "cold_start":
        return None
    from byte_reasoning.learned import effort_to_level
    return effort_to_level(float(model.predict(features)))


def _learned_confidence_should_hold(
    mode: str, model: Any, p_correct: float, quality_guard_state: str, *, threshold: float
) -> bool:
    """Whether the learned verifier-confidence model should DOWNGRADE a would-pass verification to a
    review hold. True only when the phase is "active", ``model`` is trained, the gate state would
    otherwise PASS, and the calibrated P(correct) is below ``threshold``. It only ever makes the gate
    stricter (never lets a worse answer through), and a cold-start / shadow / absent model never holds,
    so an untrained org is never-worse."""
    if mode != "active" or model is None or getattr(model, "source", "") == "cold_start":
        return False
    if quality_guard_state not in QUALITY_GATE_PASS_STATES:
        return False
    return float(p_correct) < float(threshold)


async def _load_reuse_calibrator(session: AsyncSession, org_id: int, intent_class: str = "default", risk_state: str = "eligible") -> Any:
    """Return a deserialized vCache-class ReuseCalibrator for (org, intent_class, risk_state) from
    ByteReuseCalibratorState, or cold_start_calibrator(0.88) when absent/garbage. The cold-start
    boundary equals today's incumbent reuse threshold, so a new org (or a request the calibrator has
    never seen) reuses exactly as today — never worse. TTL-cached on the serialized JSON like the
    learned-model loaders; the deserialize is cheap so we cache the string and rehydrate per call."""
    from byte_answer_change.calibration import cold_start_calibrator
    from byte_answer_change.calibration import deserialize as _deserialize_calibrator
    key = (int(org_id), str(intent_class or "default"), str(risk_state or "eligible"))
    now = time.monotonic()
    cached = _REUSE_CALIBRATOR_CACHE.get(key)
    payload = cached[1] if (cached and cached[0] > now) else None
    if payload is None:
        row = (await session.execute(
            select(ByteReuseCalibratorState)
            .where(
                ByteReuseCalibratorState.org_id == org_id,
                ByteReuseCalibratorState.intent_class == str(intent_class or "default"),
                ByteReuseCalibratorState.risk_state == str(risk_state or "eligible"),
            )
            .limit(1)
        )).scalar_one_or_none()
        payload = str(row.calibrator_json or "") if row is not None else ""
        _REUSE_CALIBRATOR_CACHE[key] = (now + _LEARNED_AUX_TTL, payload)
    calibrator = _deserialize_calibrator(payload) if payload else None
    if calibrator is not None:
        return calibrator
    return cold_start_calibrator(org_id=int(org_id), intent_class=str(intent_class or "default"), risk_state=str(risk_state or "eligible"), cold_threshold=0.88)


async def _persist_reuse_calibrator(session: AsyncSession, org_id: int, intent_class: str, risk_state: str, calibrator: Any) -> None:
    """Upsert the serialized ReuseCalibrator into ByteReuseCalibratorState for (org, intent, risk) and
    pop the TTL cache so the next lookup rehydrates the trained boundary. Best-effort: a write conflict
    or serialize error is swallowed so a cache hit can never turn into a 500. Mirrors _update_cache_threshold."""
    from byte_answer_change.calibration import serialize as _serialize_calibrator
    try:
        payload = _serialize_calibrator(calibrator)
    except Exception:
        return
    intent = str(intent_class or "default")
    risk = str(risk_state or "eligible")
    row = (await session.execute(
        select(ByteReuseCalibratorState).where(
            ByteReuseCalibratorState.org_id == org_id,
            ByteReuseCalibratorState.intent_class == intent,
            ByteReuseCalibratorState.risk_state == risk,
        )
    )).scalar_one_or_none()
    if row is None:
        row = ByteReuseCalibratorState(org_id=org_id, intent_class=intent, risk_state=risk)
        session.add(row)
    row.calibrator_json = payload
    row.observe_count = int(getattr(calibrator, "observe_count", 0) or 0)
    row.updated_at = datetime.now(UTC)
    _REUSE_CALIBRATOR_CACHE.pop((int(org_id), intent, risk), None)


async def _load_tool_reuse_calibrator(session: AsyncSession, org_id: int, tool_name: str, risk_state: str = "eligible") -> Any:
    """A thin clone of _load_reuse_calibrator scoped to one tool: it REUSES ByteReuseCalibratorState
    with the intent slot set to ``f"tool:{tool_name}"`` (no new calibrator table). Absent/garbage ->
    cold_start_calibrator(0.88), so a tool the cache has never reused stays exactly at today's
    incumbent boundary (never worse). The per-tool intent_class isolates a flaky tool's boundary from
    a reliable one. Used to gate whether a cached tool result is fresh enough to bind."""
    intent = f"tool:{str(tool_name or 'unknown').strip().lower()}"
    return await _load_reuse_calibrator(session, org_id, intent, risk_state)


async def _load_token_economics_model(session: AsyncSession, org_id: int, kind: str = "byte_token_economics") -> str:
    """Serialized learned token-economics acceptance model JSON for (org, kind), or '' to keep the
    static 0.0625 / 0.2 ratios. active: the promoted model (cold-start if none yet, whose
    expected_acceptance reproduces the static ratios exactly so a new org is never worse); shadow: the
    latest model for logging; '' if none. Mirrors _load_compressor_model."""
    mode = get_settings().token_economics_learned_mode
    if mode == "off":
        return ""
    key = (int(org_id), kind)
    now = time.monotonic()
    cached = _TOKEN_ECONOMICS_MODEL_CACHE.get(key)
    if cached and cached[0] > now:
        return cached[1]
    if not bool(getattr(await ensure_optimization_settings(session, org_id), "token_economics_learned_enabled", True)):
        _TOKEN_ECONOMICS_MODEL_CACHE[key] = (now + _LEARNED_AUX_TTL, "")
        return ""
    statuses = ("active",) if mode == "active" else ("active", "shadow")
    row = (await session.execute(
        select(ByteTokenEconomicsModel)
        .where(ByteTokenEconomicsModel.org_id == org_id, ByteTokenEconomicsModel.kind == kind, ByteTokenEconomicsModel.status.in_(statuses))
        .order_by(ByteTokenEconomicsModel.version.desc())
        .limit(1)
    )).scalar_one_or_none()
    if row is not None:
        payload = str(row.model_json or "")
    elif mode == "active":
        payload = await _load_global_model_json(session, ByteTokenEconomicsModel, kind)
        if not payload:
            from byte_token_economics.learned import cold_start_model, serialize
            payload = serialize(cold_start_model(org_id=int(org_id), kind=kind))
    else:
        payload = ""
    _TOKEN_ECONOMICS_MODEL_CACHE[key] = (now + _LEARNED_AUX_TTL, payload)
    return payload


async def _load_output_compiler_model(session: AsyncSession, org_id: int, kind: str = "byte_output_compiler") -> str:
    """Serialized learned output-compiler savings model JSON for (org, kind), or '' to keep the static
    contract savings band. active: the promoted model (global default then '' -> heuristic band);
    shadow: the latest model for logging; '' if none. Mirrors _load_compressor_model. The compiler is a
    pure module today, so the cold-start path simply returns '' (the static band) — never worse."""
    mode = get_settings().output_compiler_learned_mode
    if mode == "off":
        return ""
    key = (int(org_id), kind)
    now = time.monotonic()
    cached = _OUTPUT_COMPILER_MODEL_CACHE.get(key)
    if cached and cached[0] > now:
        return cached[1]
    if not bool(getattr(await ensure_optimization_settings(session, org_id), "output_compiler_learned_enabled", True)):
        _OUTPUT_COMPILER_MODEL_CACHE[key] = (now + _LEARNED_AUX_TTL, "")
        return ""
    statuses = ("active",) if mode == "active" else ("active", "shadow")
    row = (await session.execute(
        select(ByteOutputCompilerModel)
        .where(ByteOutputCompilerModel.org_id == org_id, ByteOutputCompilerModel.kind == kind, ByteOutputCompilerModel.status.in_(statuses))
        .order_by(ByteOutputCompilerModel.version.desc())
        .limit(1)
    )).scalar_one_or_none()
    if row is not None:
        payload = str(row.model_json or "")
    elif mode == "active":
        payload = await _load_global_model_json(session, ByteOutputCompilerModel, kind)
    else:
        payload = ""
    _OUTPUT_COMPILER_MODEL_CACHE[key] = (now + _LEARNED_AUX_TTL, payload)
    return payload


def _output_compiler_preset_bias(preset: str) -> float:
    """Encode the engine's preset savings multiplier as the small linear bias the compiler feature
    vector expects: max_savings / lowest_latency WIDEN the static band (>0), balanced is neutral (0).
    Mirrors compile_output_contract's preset branch so train/inference see the same bias term."""
    if preset == "max_savings":
        return 0.3
    if preset == "lowest_latency":
        return 0.2
    return 0.0


async def _apply_output_compiler_decision(
    session: AsyncSession,
    *,
    org_id: int,
    capability: dict[str, Any],
    intent_class: str,
    prompt: str,
    optimizations: dict[str, Any],
) -> None:
    """Decide whether the post-gen compiler may compact this response, via the learned output-compiler
    model. Stores ``output_compiler_allow_compaction`` (a bool the two expand_compiled_output call sites
    read) plus the decision telemetry on ``optimizations``.

    Never-worse by construction:
      * mode ``off``, no compiled contract, or no model -> allow_compaction stays True == today.
      * ``shadow`` -> the decision is LOGGED but allow_compaction is forced True (no behaviour change).
      * ``active`` -> a trained model can ONLY flip allow_compaction to False (back off compaction on a
        low-compliance (intent, family) pair). A cold-start model returns allow_compaction True, so an
        untrained org is byte-for-byte today. Best-effort: any failure leaves allow_compaction True."""
    optimizations["output_compiler_allow_compaction"] = True
    contract = optimizations.get("output_compiler_contract")
    if contract is None or get_settings().output_compiler_learned_mode == "off":
        return
    if str(getattr(contract, "status", "")) not in {"compiled", "skipped"}:
        # disabled_preset / preserved_artifact never compact anyway; nothing to decide.
        return
    try:
        from byte_output_compiler.learned import (
            compiler_decision,
            compiler_feature_vector,
        )
        from byte_output_compiler.learned import (
            deserialize as _deserialize_compiler,
        )
        model = _deserialize_compiler(await _load_output_compiler_model(session, org_id))
        if model is None:
            return
        has_response_format = bool(getattr(contract, "has_response_format", False))
        # The engine keys the static savings band by the TEXT intent (structured_output when a
        # response_format is present); pass the same key so the model's intent one-hot and the
        # base_savings_pct fallback stay aligned (matches compiler_feature_vector's contract).
        feature_intent = "structured_output" if has_response_format else str(intent_class or "")
        features = compiler_feature_vector(
            intent_class=feature_intent,
            family=str(capability.get("family") or ""),
            has_schema=getattr(contract, "schema", None) is not None,
            has_response_format=has_response_format,
            json_compact=bool(getattr(contract, "json_compact", False)),
            preset_savings_bias=_output_compiler_preset_bias(str(optimizations.get("preset") or "balanced")),
            prompt_chars=len(prompt or ""),
        )
        decision = compiler_decision(
            model, features, base_savings_pct=float(getattr(contract, "estimated_savings_pct", 0.0) or 0.0)
        )
        mode = get_settings().output_compiler_learned_mode
        # shadow logs the would-be decision but never changes behaviour; active honours it.
        allow = bool(decision.get("allow_compaction", True)) if mode == "active" else True
        optimizations["output_compiler_allow_compaction"] = allow
        optimizations["output_compiler_learned"] = {
            "mode": mode,
            "source": getattr(model, "source", ""),
            "allow_compaction": bool(decision.get("allow_compaction", True)),
            "honored": allow,
            "savings_pct": round(float(decision.get("savings_pct", 0.0) or 0.0), 6),
            "compliance": round(float(decision.get("compliance", 1.0) or 0.0), 6),
        }
    except Exception:
        optimizations["output_compiler_allow_compaction"] = True


# Plan A semantic-reuse tuning. The lexical Jaccard is kept as a conservative PRE-FILTER even on the
# dense rerank path: a candidate must clear this modest term-overlap floor before its cosine is trusted,
# so a high-cosine / low-overlap polarity flip ("benefits of X" vs "risks of X") can never auto-serve on
# the dense path. Below this the candidate is skipped and falls through to the veto-gated lexical path.
_SEMANTIC_DENSE_LEXICAL_PREFILTER = 0.2
# The in-memory tier keeps the historical lexical-overlap gate (the 0.6 the shipped code used) as a hard
# floor UNDER the calibrated boundary, so the in-mem path is never looser than today even cold-start.
_SEMANTIC_INMEM_LEXICAL_FLOOR = 0.6


def _calibrator_delta(risk_state: str, learned_threshold: float) -> float:
    """False-reuse budget delta for the calibrator's should_reuse, derived from the risk state so a
    higher-risk intent demands a tighter (more precise) reuse boundary. Defaults to the calibration
    module's 0.05; strict-match risk drops to a very small delta (near-exact only). Kept conservative so
    the cold-start boundary still reproduces the incumbent threshold at the default delta (never-worse)."""
    if risk_state == "strict_match_only":
        return 0.005
    if learned_threshold >= 0.92:
        return 0.02
    return 0.05


def _embed_prompt_vector(text: str) -> list[float] | None:
    """Dense embedding of ``text`` via the shipped local encoder (byte_rag.embedder), or None when no
    encoder is available / it errors / returns an empty vector. None makes every caller silently degrade
    to the lexical path, so a model-less box behaves exactly as before (plan A / R2 never-worse)."""
    try:
        from byte_rag import embedder as _embedder
        vectors = _embedder.embed_texts([text])
        if vectors:
            vec = vectors[0]
            if vec and any(float(v) != 0.0 for v in vec):
                return [float(v) for v in vec]
    except Exception:
        return None
    return None


def _embedder_cosine(a: list[float], b: list[float]) -> float:
    """Cosine between two dense vectors via the shipped embedder helper, 0.0 on any mismatch/error."""
    try:
        from byte_rag import embedder as _embedder
        return float(_embedder.cosine(a, b))
    except Exception:
        return 0.0


def _decode_cache_vector(vector_json: str | None) -> list[float] | None:
    """Decode a ByteCacheEntry.vector_json (JSON list[float]) into a dense vector, or None when absent
    or malformed. None routes the candidate to the lexical comparison (never-worse)."""
    if not vector_json:
        return None
    try:
        data = json.loads(vector_json)
    except (TypeError, json.JSONDecodeError):
        return None
    if isinstance(data, list) and data:
        try:
            return [float(v) for v in data]
        except (TypeError, ValueError):
            return None
    return None


def _examples_from_trace(payload_json: str) -> list[dict[str, Any]]:
    """Flatten a recorded telemetry blob (list of, or {'examples': [...]}) into training examples
    {features, label, weight}. Tolerant of malformed rows so one bad blob can't poison training."""
    try:
        payload = json.loads(payload_json or "[]")
    except (TypeError, json.JSONDecodeError):
        return []
    items = payload if isinstance(payload, list) else (payload.get("examples") if isinstance(payload, dict) else None)
    out: list[dict[str, Any]] = []
    if isinstance(items, list):
        for ex in items:
            if isinstance(ex, dict) and isinstance(ex.get("features"), dict) and "label" in ex:
                out.append({"features": ex["features"], "label": 1 if int(ex.get("label", 0)) == 1 else 0, "weight": max(0.1, float(ex.get("weight", 1.0) or 1.0))})
    return out


_TELEMETRY_MAX_SPANS = 200  # per-request cap so a very large prompt can't bloat a telemetry column


def _reranker_trace_telemetry(optimizations: dict[str, Any], answer_passed: bool, quality_score: float) -> str:
    """Build the R3 training trace for this request from the reranker's per-chunk features: label 1
    == the chunk was retained into the evidence sketch of an answer that PASSED the quality gate
    (retained-and-verified == relevant), 0 == reranked but dropped. Only verified answers are
    labelled (clean contrast); otherwise '[]' so train_reranker_model skips the request."""
    trace = optimizations.get("rag_reranker_trace")
    if not isinstance(trace, list) or not trace or not answer_passed:
        return "[]"
    weight = round(max(0.1, min(1.0, float(quality_score or 0.5))), 4)
    examples = [
        {"features": item["features"], "label": 1 if item.get("retained") else 0, "weight": weight}
        for item in trace
        if isinstance(item, dict) and isinstance(item.get("features"), dict) and item["features"]
    ]
    return json.dumps(examples[:_TELEMETRY_MAX_SPANS], separators=(",", ":")) if examples else "[]"


def _compressor_decision_telemetry(optimizations: dict[str, Any], answer_passed: bool, quality_score: float) -> str:
    """Build the C3 training trace from the compressor's per-sentence decisions: label 1 == the span
    was dropped from an answer that PASSED the quality gate (dropping it did not break the answer ->
    safe to drop), 0 == kept. Only verified answers are labelled; otherwise '[]'."""
    trace = optimizations.get("compressor_decision_trace")
    if not isinstance(trace, list) or not trace or not answer_passed:
        return "[]"
    weight = round(max(0.1, min(1.0, float(quality_score or 0.5))), 4)
    examples = [
        {"features": item["features"], "label": 1 if item.get("dropped") else 0, "weight": weight}
        for item in trace
        if isinstance(item, dict) and isinstance(item.get("features"), dict) and item["features"]
    ]
    return json.dumps(examples[:_TELEMETRY_MAX_SPANS], separators=(",", ":")) if examples else "[]"


async def train_compressor_model(session: AsyncSession, org_id: int, kind: str = "byte_compress", *, min_train: int | None = None) -> ByteCompressorModel:
    """Train a per-org learned compression keep/drop model from recorded span outcomes
    (compressor_decision_json) and promote shadow->active when it beats the cold-start heuristic on
    a held-out split. Raises BYTE_COMPRESSOR_INSUFFICIENT_TRAINING_DATA until enough telemetry."""
    from byte_compressor.learned import _auc, cold_start_model, drop_probability, serialize, train_drop_model
    rows = (await session.execute(
        select(ByteRequest).where(ByteRequest.org_id == org_id).where(ByteRequest.compressor_decision_json.notin_(("{}", "[]", ""))).order_by(ByteRequest.id.desc()).limit(5000)
    )).scalars().all()
    examples: list[dict[str, Any]] = []
    for row in rows:
        examples.extend(_examples_from_trace(row.compressor_decision_json))
    floor = get_settings().compressor_learned_min_train if min_train is None else int(min_train)
    if len(examples) < floor:
        raise ValueError("BYTE_COMPRESSOR_INSUFFICIENT_TRAINING_DATA")
    last = (await session.execute(select(ByteCompressorModel).where(ByteCompressorModel.org_id == org_id, ByteCompressorModel.kind == kind).order_by(ByteCompressorModel.version.desc()).limit(1))).scalar_one_or_none()
    version = int(getattr(last, "version", 0) or 0) + 1
    n_test = max(1, len(examples) // 5)
    holdout, train_ex = (examples[:n_test], examples[n_test:]) if len(examples) - n_test >= 2 else (examples, examples)
    model = train_drop_model(train_ex, org_id=int(org_id), version=version)
    h_labels = [int(ex["label"]) for ex in holdout]
    model_auc = round(_auc(h_labels, [drop_probability(model, ex["features"]) for ex in holdout]), 5)
    base_auc = round(_auc(h_labels, [drop_probability(cold_start_model(org_id=int(org_id)), ex["features"]) for ex in holdout]), 5)
    promote = model_auc >= get_settings().compressor_learned_min_auc and model_auc > base_auc
    if promote:
        for prior in (await session.execute(select(ByteCompressorModel).where(ByteCompressorModel.org_id == org_id, ByteCompressorModel.kind == kind, ByteCompressorModel.status == "active"))).scalars().all():
            prior.status = "retired"
    item = ByteCompressorModel(org_id=org_id, kind=kind, version=version, status=("active" if promote else "shadow"), model_json=serialize(model), n_train=model.n_train, auc=model_auc, holdout_pgr=round(model_auc - base_auc, 5))
    session.add(item)
    await session.commit()
    _COMPRESSOR_MODEL_CACHE.pop((int(org_id), kind), None)
    return item


async def train_reranker_model(session: AsyncSession, org_id: int, kind: str = "byte_rag_rerank", *, min_train: int | None = None) -> ByteRerankerModel:
    """Train a per-org learned reranker relevance model from recorded rerank-trace outcomes
    (reranker_trace_json) and promote shadow->active when it beats the cold-start lexical-fusion
    priors on a held-out split. Raises BYTE_RERANKER_INSUFFICIENT_TRAINING_DATA until enough data."""
    from byte_rag.learned import _auc, cold_start_model, relevance_probability, serialize, train_relevance_model
    rows = (await session.execute(
        select(ByteRequest).where(ByteRequest.org_id == org_id).where(ByteRequest.reranker_trace_json.notin_(("{}", "[]", ""))).order_by(ByteRequest.id.desc()).limit(5000)
    )).scalars().all()
    examples: list[dict[str, Any]] = []
    for row in rows:
        examples.extend(_examples_from_trace(row.reranker_trace_json))
    floor = get_settings().rag_reranker_learned_min_train if min_train is None else int(min_train)
    if len(examples) < floor:
        raise ValueError("BYTE_RERANKER_INSUFFICIENT_TRAINING_DATA")
    last = (await session.execute(select(ByteRerankerModel).where(ByteRerankerModel.org_id == org_id, ByteRerankerModel.kind == kind).order_by(ByteRerankerModel.version.desc()).limit(1))).scalar_one_or_none()
    version = int(getattr(last, "version", 0) or 0) + 1
    n_test = max(1, len(examples) // 5)
    holdout, train_ex = (examples[:n_test], examples[n_test:]) if len(examples) - n_test >= 2 else (examples, examples)
    model = train_relevance_model(train_ex, org_id=int(org_id), version=version)
    h_labels = [int(ex["label"]) for ex in holdout]
    model_auc = round(_auc(h_labels, [relevance_probability(model, ex["features"]) for ex in holdout]), 5)
    base_auc = round(_auc(h_labels, [relevance_probability(cold_start_model(org_id=int(org_id)), ex["features"]) for ex in holdout]), 5)
    promote = model_auc >= get_settings().rag_reranker_learned_min_auc and model_auc > base_auc
    if promote:
        for prior in (await session.execute(select(ByteRerankerModel).where(ByteRerankerModel.org_id == org_id, ByteRerankerModel.kind == kind, ByteRerankerModel.status == "active"))).scalars().all():
            prior.status = "retired"
    item = ByteRerankerModel(org_id=org_id, kind=kind, version=version, status=("active" if promote else "shadow"), model_json=serialize(model), n_train=model.n_train, auc=model_auc, holdout_pgr=round(model_auc - base_auc, 5))
    session.add(item)
    await session.commit()
    _RERANKER_MODEL_CACHE.pop((int(org_id), kind), None)
    return item


async def _train_global_one(
    session: AsyncSession,
    org_id: int,
    kind: str,
    examples: list[dict[str, Any]],
    *,
    model_cls: Any,
    train_fn: Any,
    prob_fn: Any,
    cold_fn: Any,
    serialize_fn: Any,
    auc_fn: Any,
    min_auc: float,
) -> dict[str, Any]:
    """Train one global model from explicit (offline-synthesized) examples and promote shadow->active
    only when it clears min_auc AND beats the cold-start heuristic on a held-out split — the same
    never-worse gate as the per-org path, just fed a curated ground-truth dataset instead of DB
    telemetry. Stores the row under the global-defaults org."""
    if len(examples) < 20:
        return {"status": "insufficient_data", "n": len(examples)}
    n_test = max(1, len(examples) // 5)
    holdout, train_ex = (examples[:n_test], examples[n_test:]) if len(examples) - n_test >= 2 else (examples, examples)
    last = (await session.execute(
        select(model_cls).where(model_cls.org_id == org_id, model_cls.kind == kind).order_by(model_cls.version.desc()).limit(1)
    )).scalar_one_or_none()
    version = int(getattr(last, "version", 0) or 0) + 1
    model = train_fn(train_ex, org_id=int(org_id), version=version)
    h_labels = [int(e["label"]) for e in holdout]
    model_auc = round(auc_fn(h_labels, [prob_fn(model, e["features"]) for e in holdout]), 5)
    base_auc = round(auc_fn(h_labels, [prob_fn(cold_fn(org_id=int(org_id)), e["features"]) for e in holdout]), 5)
    promote = model_auc >= min_auc and model_auc > base_auc
    if promote:
        for prior in (await session.execute(select(model_cls).where(model_cls.org_id == org_id, model_cls.kind == kind, model_cls.status == "active"))).scalars().all():
            prior.status = "retired"
    item = model_cls(org_id=org_id, kind=kind, version=version, status=("active" if promote else "shadow"), model_json=serialize_fn(model), n_train=model.n_train, auc=model_auc, holdout_pgr=round(model_auc - base_auc, 5))
    session.add(item)
    await session.commit()
    return {"version": version, "status": item.status, "auc": model_auc, "holdout_pgr": round(model_auc - base_auc, 5), "n_train": model.n_train, "promoted": item.status == "active"}


async def _store_global_learned_row(
    session: AsyncSession,
    org_id: int,
    kind: str,
    *,
    model_cls: Any,
    serialized: str,
    promote: bool,
    n_train: int,
    auc: float,
    holdout_pgr: float,
    false_reuse: float | None = None,
) -> dict[str, Any]:
    """Persist a globally-trained learned-model row whose promotion decision was already made by the
    module's own trainer (reasoning/verifier-confidence/reuse-validity each gate differently — MAE,
    AUC, AUC+false-reuse — so we cannot reuse _train_global_one's AUC-only gate). Retires the prior
    active row when promoting to active, then inserts the new shadow|active row with the right columns
    (false_reuse only exists on ByteReuseValidityModel). Best-effort: never raises; commits on success."""
    last = (await session.execute(
        select(model_cls).where(model_cls.org_id == org_id, model_cls.kind == kind).order_by(model_cls.version.desc()).limit(1)
    )).scalar_one_or_none()
    version = int(getattr(last, "version", 0) or 0) + 1
    status = "active" if promote else "shadow"
    if promote:
        for prior in (await session.execute(
            select(model_cls).where(model_cls.org_id == org_id, model_cls.kind == kind, model_cls.status == "active")
        )).scalars().all():
            prior.status = "retired"
    fields: dict[str, Any] = {
        "org_id": org_id, "kind": kind, "version": version, "status": status,
        "model_json": serialized, "n_train": int(n_train), "auc": float(auc),
        "holdout_pgr": float(holdout_pgr),
    }
    if false_reuse is not None and hasattr(model_cls, "false_reuse"):
        fields["false_reuse"] = float(false_reuse)
    item = model_cls(**fields)
    session.add(item)
    await session.commit()
    out: dict[str, Any] = {"version": version, "status": status, "auc": float(auc), "holdout_pgr": float(holdout_pgr), "n_train": int(n_train), "promoted": status == "active"}
    if false_reuse is not None:
        out["false_reuse"] = float(false_reuse)
    return out


async def _train_global_reasoning(session: AsyncSession, org_id: int) -> dict[str, Any]:
    """Global-default reasoning-effort policy from the OFFLINE synthetic trainset. REGRESSION: the
    module promotes on lower held-out MAE vs the heuristic tier map (NOT AUC), so we defer to its own
    train_reasoning_model() decision and just persist the row. Best-effort."""
    from byte_reasoning.learned import reasoning_training_examples, train_reasoning_model
    examples = reasoning_training_examples()
    if len(examples) < 20:
        return {"status": "insufficient_data", "n": len(examples)}
    serialized, metrics = train_reasoning_model(
        examples, org_id=int(org_id), kind="byte_reasoning", min_auc=get_settings().reasoning_learned_min_auc,
    )
    return await _store_global_learned_row(
        session, int(org_id), "byte_reasoning", model_cls=ByteReasoningModel, serialized=serialized,
        promote=bool(metrics.get("promoted")), n_train=int(metrics.get("n_train") or 0),
        auc=float(metrics.get("model_auc") or 0.5), holdout_pgr=float(metrics.get("holdout_pgr") or 0.0),
    )


async def _train_global_verifier_confidence(session: AsyncSession, org_id: int) -> dict[str, Any]:
    """Global-default verifier-confidence model from the OFFLINE synthetic trainset. CLASSIFICATION:
    promote when held-out AUC beats the cold-start baseline AND clears the min-auc floor (the module's
    train_confidence_model_with_holdout returns both AUCs; the gate matches the other phases)."""
    from byte_verifier.confidence import train_confidence_model_with_holdout, verifier_confidence_training_examples
    examples = verifier_confidence_training_examples()
    if len(examples) < 20:
        return {"status": "insufficient_data", "n": len(examples)}
    result = train_confidence_model_with_holdout(examples, org_id=int(org_id))
    model_auc = float(result.get("model_auc") or 0.5)
    base_auc = float(result.get("base_auc") or 0.5)
    promote = model_auc >= get_settings().verifier_confidence_learned_min_auc and model_auc > base_auc
    return await _store_global_learned_row(
        session, int(org_id), "byte_verifier_conf", model_cls=ByteVerifierConfidenceModel,
        serialized=str(result.get("model") or ""), promote=promote, n_train=int(result.get("n_train") or 0),
        auc=model_auc, holdout_pgr=float(result.get("holdout_pgr") or 0.0),
    )


async def _train_global_reuse_validity(session: AsyncSession, org_id: int) -> dict[str, Any]:
    """Global-default reuse-validity model from the OFFLINE synthetic trainset. CLASSIFICATION +
    precision-first: the module's train_reuse_model_with_holdout already gates on AUC>=cold-start AND
    held-out false-reuse <= delta; we defer to its ``promote`` flag and persist false_reuse too."""
    from byte_answer_change.learned import reuse_validity_training_examples, train_reuse_model_with_holdout
    examples = reuse_validity_training_examples()
    if len(examples) < 20:
        return {"status": "insufficient_data", "n": len(examples)}
    result = train_reuse_model_with_holdout(examples, org_id=int(org_id), version=1)
    return await _store_global_learned_row(
        session, int(org_id), "byte_answer_change", model_cls=ByteReuseValidityModel,
        serialized=str(result.get("serialized") or ""), promote=bool(result.get("promote")),
        n_train=int(result.get("n_train") or 0), auc=float(result.get("model_auc") or 0.5),
        holdout_pgr=float(round(float(result.get("model_auc") or 0.5) - float(result.get("base_auc") or 0.5), 5)),
        false_reuse=float(result.get("false_reuse") or 0.0),
    )


async def _train_global_triad(session: AsyncSession, org_id: int) -> dict[str, Any]:
    """Global-default triad value model from the OFFLINE synthetic trainset. REGRESSION + calibration:
    the module promotes on lower held-out projected-vs-actual saving MAE (NOT AUC), so we defer to its
    own train_triad_value_model_with_holdout decision and just persist the row. Best-effort."""
    from byte_triad.learned import train_triad_value_model_with_holdout, triad_value_training_examples
    examples = triad_value_training_examples()
    if len(examples) < 20:
        return {"status": "insufficient_data", "n": len(examples)}
    serialized, metrics = train_triad_value_model_with_holdout(examples, org_id=int(org_id), kind="byte_triad", version=1)
    return await _store_global_learned_row(
        session, int(org_id), "byte_triad", model_cls=ByteTriadValueModel, serialized=serialized,
        promote=bool(metrics.get("promoted")), n_train=int(metrics.get("n_train") or 0),
        auc=float(metrics.get("model_auc") or 0.5), holdout_pgr=float(metrics.get("holdout_pgr") or 0.0),
    )


async def _train_global_adaptive_temperature(session: AsyncSession, org_id: int) -> dict[str, Any]:
    """Global-default adaptive-temperature model from the OFFLINE synthetic trainset. CLASSIFICATION +
    regression: the module's train_adaptive_temperature_model gates on AUC>=floor AND lower held-out
    temperature MAE than the band; we defer to its ``promoted`` flag and persist the row. Best-effort."""
    from byte_adaptive_temperature.learned import train_adaptive_temperature_model
    serialized, metrics = train_adaptive_temperature_model(
        org_id=int(org_id), kind="byte_adaptive_temp", version=1,
        min_auc=get_settings().adaptive_temperature_min_auc,
    )
    if int(metrics.get("n_train") or 0) <= 0 and not serialized:
        return {"status": "insufficient_data", "n": int(metrics.get("n_train") or 0)}
    return await _store_global_learned_row(
        session, int(org_id), "byte_adaptive_temp", model_cls=ByteAdaptiveTempModel, serialized=serialized,
        promote=bool(metrics.get("promoted")), n_train=int(metrics.get("n_train") or 0),
        auc=float(metrics.get("model_auc") or 0.5), holdout_pgr=float(metrics.get("holdout_pgr") or 0.0),
    )


async def _train_global_self_consistency(session: AsyncSession, org_id: int) -> dict[str, Any]:
    """Global-default self-consistency fan-out gate from the OFFLINE synthetic trainset. CLASSIFICATION:
    the module's train_fanout_model_with_holdout gates on held-out AUC>=floor AND > the always-fire
    baseline; we defer to its ``promote`` flag and persist the row. Best-effort."""
    from byte_consistency.learned import fanout_training_examples, train_fanout_model_with_holdout
    examples = fanout_training_examples()
    if len(examples) < 20:
        return {"status": "insufficient_data", "n": len(examples)}
    result = train_fanout_model_with_holdout(
        examples, org_id=int(org_id), kind="byte_self_consistency", version=1,
        min_auc=get_settings().self_consistency_learned_min_auc,
    )
    return await _store_global_learned_row(
        session, int(org_id), "byte_self_consistency", model_cls=ByteSelfConsistencyModel,
        serialized=str(result.get("serialized") or ""), promote=bool(result.get("promote")),
        n_train=int(result.get("n_train") or 0), auc=float(result.get("model_auc") or 0.5),
        holdout_pgr=float(result.get("holdout_pgr") or 0.0),
    )


async def _train_global_token_economics(session: AsyncSession, org_id: int) -> dict[str, Any]:
    """Global-default token-economics acceptance model from the OFFLINE synthetic trainset. REGRESSION
    on realized acceptance: train_acceptance_model holds out the last 25% for an R2 fit and falls back
    to the cold-start (static-ratio) model on sparse/degenerate data, so a global default is never
    worse than the static 0.0625 / 0.2 ratios. Promote to active only when the held-out R2 clears the
    floor AND a real (trained, not cold-start) model fit. The row carries r2 (not auc); we persist it
    directly rather than via _store_global_learned_row (which writes auc/holdout_pgr columns). Best-effort."""
    from byte_token_economics.learned import serialize as te_serialize
    from byte_token_economics.learned import train_acceptance_model

    from byte_api.optimizer_trainset import token_economics_training_examples

    examples = token_economics_training_examples()
    if len(examples) < 20:
        return {"status": "insufficient_data", "n": len(examples)}
    settings = get_settings()
    model = train_acceptance_model(
        examples, org_id=int(org_id), kind="byte_token_economics", version=1,
    )
    serialized = te_serialize(model)
    # Promote only a genuinely-trained model that cleared the held-out R2 floor + the min-train floor;
    # a cold-start fallback stays shadow (it IS the static ratios, so promoting it changes nothing, but
    # keeping it shadow is the honest never-worse signal).
    promote = (
        model.source == "trained"
        and int(model.n_train) >= int(settings.token_economics_learned_min_train)
        and float(model.r2) >= float(settings.token_economics_learned_min_auc)
    )
    last = (await session.execute(
        select(ByteTokenEconomicsModel)
        .where(ByteTokenEconomicsModel.org_id == org_id, ByteTokenEconomicsModel.kind == "byte_token_economics")
        .order_by(ByteTokenEconomicsModel.version.desc()).limit(1)
    )).scalar_one_or_none()
    version = int(getattr(last, "version", 0) or 0) + 1
    status = "active" if promote else "shadow"
    if promote:
        for prior in (await session.execute(
            select(ByteTokenEconomicsModel).where(
                ByteTokenEconomicsModel.org_id == org_id,
                ByteTokenEconomicsModel.kind == "byte_token_economics",
                ByteTokenEconomicsModel.status == "active",
            )
        )).scalars().all():
            prior.status = "retired"
    session.add(ByteTokenEconomicsModel(
        org_id=int(org_id), kind="byte_token_economics", version=version, status=status,
        model_json=serialized, n_train=int(model.n_train), r2=float(model.r2),
    ))
    await session.commit()
    return {"status": status, "version": version, "r2": float(model.r2), "n_train": int(model.n_train), "promoted": promote, "source": model.source}


async def _train_global_output_compiler(session: AsyncSession, org_id: int) -> dict[str, Any]:
    """Global-default output-compiler model from the OFFLINE synthetic trainset. Two heads (savings
    regression + compliance logistic) on a shared standardization; train_compliance_model holds out the
    last 25% for the reported savings R2 + compliance AUC and falls back to the cold-start model (static
    band + compliance 1.0) on sparse/degenerate data, so a global default is never worse than the static
    contract savings band. Promote to active ONLY when a genuinely-trained model cleared the min-train
    floor AND the held-out metric (savings R2) floor; a cold-start fallback stays shadow (it IS the
    static band, so promoting it changes nothing). The row carries ``savings`` (the promotion metric).
    Mirrors _train_global_token_economics. Best-effort."""
    from byte_output_compiler.learned import serialize as oc_serialize
    from byte_output_compiler.learned import train_compliance_model

    from byte_api.optimizer_trainset import output_compiler_training_examples

    examples = output_compiler_training_examples()
    if len(examples) < 20:
        return {"status": "insufficient_data", "n": len(examples)}
    settings = get_settings()
    model = train_compliance_model(
        examples, org_id=int(org_id), kind="byte_output_compiler", version=1,
    )
    serialized = oc_serialize(model)
    promote = (
        model.source == "trained"
        and int(model.n_train) >= int(settings.output_compiler_learned_min_train)
        and float(model.metric) >= float(settings.output_compiler_learned_min_auc)
    )
    last = (await session.execute(
        select(ByteOutputCompilerModel)
        .where(ByteOutputCompilerModel.org_id == org_id, ByteOutputCompilerModel.kind == "byte_output_compiler")
        .order_by(ByteOutputCompilerModel.version.desc()).limit(1)
    )).scalar_one_or_none()
    version = int(getattr(last, "version", 0) or 0) + 1
    status = "active" if promote else "shadow"
    if promote:
        for prior in (await session.execute(
            select(ByteOutputCompilerModel).where(
                ByteOutputCompilerModel.org_id == org_id,
                ByteOutputCompilerModel.kind == "byte_output_compiler",
                ByteOutputCompilerModel.status == "active",
            )
        )).scalars().all():
            prior.status = "retired"
    session.add(ByteOutputCompilerModel(
        org_id=int(org_id), kind="byte_output_compiler", version=version, status=status,
        model_json=serialized, n_train=int(model.n_train), savings=float(model.metric),
    ))
    await session.commit()
    return {"status": status, "version": version, "savings": float(model.metric), "compliance_auc": float(model.compliance_auc), "n_train": int(model.n_train), "promoted": promote, "source": model.source}


async def train_global_models(session: AsyncSession) -> dict[str, Any]:
    """Train the GLOBAL-default compressor + reranker + the 3 learned phases (reasoning effort,
    verifier confidence, reuse validity) from OFFLINE synthetic, ground-truth-labelled datasets — no
    provider API calls — and promote each when it beats its cold-start baseline on the module's own
    held-out gate (compressor/reranker/verifier on AUC, reasoning on MAE, reuse on AUC+false-reuse).
    Ensures the global org exists and clears the loader caches so a promoted default takes effect
    immediately for every org with no model of its own. Each model's training is best-effort: one
    failure cannot break the others."""
    from byte_compressor.learned import _auc as c_auc
    from byte_compressor.learned import cold_start_model as c_cold
    from byte_compressor.learned import drop_probability as c_prob
    from byte_compressor.learned import serialize as c_ser
    from byte_compressor.learned import train_drop_model
    from byte_rag.learned import _auc as r_auc
    from byte_rag.learned import cold_start_model as r_cold
    from byte_rag.learned import relevance_probability as r_prob
    from byte_rag.learned import serialize as r_ser
    from byte_rag.learned import train_relevance_model

    from byte_api.optimizer_trainset import compressor_training_examples, reranker_training_examples

    org = await ensure_global_models_org(session)
    settings = get_settings()
    out: dict[str, Any] = {"org_id": int(org.id)}
    out["compressor"] = await _train_global_one(
        session, int(org.id), "byte_compress", compressor_training_examples(),
        model_cls=ByteCompressorModel, train_fn=train_drop_model, prob_fn=c_prob, cold_fn=c_cold,
        serialize_fn=c_ser, auc_fn=c_auc, min_auc=settings.compressor_learned_min_auc,
    )
    out["reranker"] = await _train_global_one(
        session, int(org.id), "byte_rag_rerank", reranker_training_examples(),
        model_cls=ByteRerankerModel, train_fn=train_relevance_model, prob_fn=r_prob, cold_fn=r_cold,
        serialize_fn=r_ser, auc_fn=r_auc, min_auc=settings.rag_reranker_learned_min_auc,
    )
    # The 3 learned phases each gate promotion differently (MAE / AUC / AUC+false-reuse), so they use
    # their own module trainers instead of _train_global_one. Best-effort and independent: a single
    # phase's training failure (or a rolled-back session) must not break the others or the compressor
    # /reranker above. A rollback clears the failed flush so the next trainer starts clean.
    for name, trainer in (
        ("reasoning", _train_global_reasoning),
        ("verifier_confidence", _train_global_verifier_confidence),
        ("reuse_validity", _train_global_reuse_validity),
        ("triad", _train_global_triad),
        ("adaptive_temperature", _train_global_adaptive_temperature),
        ("self_consistency", _train_global_self_consistency),
        ("token_economics", _train_global_token_economics),
        ("output_compiler", _train_global_output_compiler),
    ):
        try:
            out[name] = await trainer(session, int(org.id))
        except Exception as exc:  # never let one phase abort the global retrain
            with contextlib.suppress(Exception):
                await session.rollback()  # clear the failed flush so the next trainer starts clean
            out[name] = {"status": "error", "error": type(exc).__name__}
    _GLOBAL_MODELS_ORG_CACHE.pop(_GLOBAL_MODELS_SLUG, None)
    _COMPRESSOR_MODEL_CACHE.clear()
    _RERANKER_MODEL_CACHE.clear()
    _REASONING_MODEL_CACHE.clear()
    _VERIFIER_CONF_MODEL_CACHE.clear()
    _REUSE_VALIDITY_MODEL_CACHE.clear()
    _TRIAD_VALUE_MODEL_CACHE.clear()
    _ADAPTIVE_TEMP_MODEL_CACHE.clear()
    _SELF_CONSISTENCY_MODEL_CACHE.clear()
    _REUSE_CALIBRATOR_CACHE.clear()
    _TOKEN_ECONOMICS_MODEL_CACHE.clear()
    _OUTPUT_COMPILER_MODEL_CACHE.clear()
    return out


async def retrain_learned_models(session: AsyncSession, *, max_orgs: int = 500) -> dict[str, Any]:
    """Retrain every learned phase: the global defaults (covers brand-new orgs immediately) plus the
    per-org models for any org that has accrued compressor/reranker telemetry. Idempotent and
    holdout-gated, so it is safe to call on a schedule (e.g. AWS EventBridge -> POST
    /api/v1/optimizers/retrain). Per-org models that clear the gate take priority over the global."""
    summary: dict[str, Any] = {"global": await train_global_models(session), "orgs": []}
    gid = await _global_models_org_id(session)
    comp_orgs = (await session.execute(select(ByteRequest.org_id).where(ByteRequest.compressor_decision_json.notin_(("{}", "[]", ""))).distinct().limit(max_orgs))).scalars().all()
    rer_orgs = (await session.execute(select(ByteRequest.org_id).where(ByteRequest.reranker_trace_json.notin_(("{}", "[]", ""))).distinct().limit(max_orgs))).scalars().all()
    org_ids = sorted({int(o) for o in (*comp_orgs, *rer_orgs) if o is not None and int(o) != (gid or -1)})
    for oid in org_ids:
        entry: dict[str, Any] = {"org_id": oid}
        for name, fn in (("compressor", train_compressor_model), ("reranker", train_reranker_model)):
            try:
                item = await fn(session, oid)
                entry[name] = item.status
            except ValueError:
                entry[name] = "insufficient_data"
        summary["orgs"].append(entry)
    return summary


async def autotrain_global_optimizers_if_enabled() -> None:
    """Startup hook: when BYTE_GLOBAL_OPTIMIZERS_AUTOTRAIN is on (prod sets it), train the global
    default optimizers from the offline synthetic dataset ONCE — only if none is active yet — so a
    proven model is on by default for every org. Best-effort: never blocks readiness and never
    raises; any failure simply leaves the heuristic in place. Off by default (tests/local)."""
    if not get_settings().global_optimizers_autotrain:
        return
    try:
        from byte_api.db import SessionLocal
        async with SessionLocal() as session:
            gid = await _global_models_org_id(session)
            if gid is not None:
                existing = (await session.execute(
                    select(ByteCompressorModel.id).where(ByteCompressorModel.org_id == gid, ByteCompressorModel.kind == "byte_compress", ByteCompressorModel.status == "active").limit(1)
                )).scalar_one_or_none()
                if existing is not None:
                    return  # already trained — restarts don't retrain
            await train_global_models(session)
    except Exception:
        import logging
        logging.getLogger("byte_api.services").warning("BYTE_GLOBAL_OPTIMIZERS_AUTOTRAIN_FAILED", exc_info=True)


async def train_router_model(session: AsyncSession, org_id: int, kind: str = "byte_matrix", *, min_train: int | None = None) -> ByteRouterModel:
    """Train a per-org learned win-probability router from compare-pair outcomes and store it
    as a shadow model, then promote it to active when it beats the heuristic on a held-out
    split. Label: strong was worth it (efficiency lost) when dominance regressed; efficiency
    sufficed when it held quality."""
    from byte_router.learned import _auc, serialize, train_win_model, win_probability
    rows = (await session.execute(
        select(ByteRequest)
        .where(ByteRequest.org_id == org_id)
        .where(ByteRequest.compare_side == "byte")
        .where(ByteRequest.is_comparison.is_(True))
        .order_by(ByteRequest.id.desc())
        .limit(5000)
    )).scalars().all()
    examples: list[dict[str, Any]] = []
    for row in rows:
        try:
            feat = json.loads(row.router_feature_json or "{}")
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(feat, dict) or not feat or str(row.status or "") == "error":
            continue
        dom = str(row.dominance_status or "")
        qstate = normalize_quality_gate_state(str(row.quality_gate_state or ""))
        if dom == "regressed":
            label = 1
        elif dom in {"dominant", "partial", "neutral"} and qstate in QUALITY_GATE_PASS_STATES:
            label = 0
        else:
            continue
        examples.append({"features": feat, "label": label, "weight": max(0.1, float(row.quality_guard_score or 0.5))})
    floor = get_settings().router_learned_min_train if min_train is None else int(min_train)
    if len(examples) < floor:
        raise ValueError("BYTE_ROUTER_INSUFFICIENT_TRAINING_DATA")
    last = (await session.execute(
        select(ByteRouterModel).where(ByteRouterModel.org_id == org_id, ByteRouterModel.kind == kind).order_by(ByteRouterModel.version.desc()).limit(1)
    )).scalar_one_or_none()
    version = int(getattr(last, "version", 0) or 0) + 1
    # Time-split holdout: train on the older majority, evaluate model-vs-heuristic on the newest
    # ~20%. Promote shadow->active only when the learned model clears the AUC floor AND strictly
    # beats the heuristic on the holdout, so prod only ever routes by a model proven on real
    # outcomes (otherwise it stays shadow and _load falls back to cold-start = heuristic).
    n_test = max(1, len(examples) // 5)
    holdout, train_ex = (examples[:n_test], examples[n_test:]) if len(examples) - n_test >= 2 else (examples, examples)
    model = train_win_model(train_ex, org_id=int(org_id), kind=kind, version=version)
    score_key = {"byte_matrix": "score_matrix", "byte_classifier": "score_classifier", "byte_rank": "score_rank", "byte_reason": "score_reason"}.get(kind, "score_matrix")
    h_labels = [int(ex["label"]) for ex in holdout]
    model_auc = round(_auc(h_labels, [win_probability(model, ex["features"]) for ex in holdout]), 5)
    heuristic_auc = round(_auc(h_labels, [float((ex.get("features") or {}).get(score_key, 0.0) or 0.0) for ex in holdout]), 5)
    promote = model_auc >= get_settings().router_learned_min_auc and model_auc > heuristic_auc
    if promote:
        for prior in (await session.execute(select(ByteRouterModel).where(ByteRouterModel.org_id == org_id, ByteRouterModel.kind == kind, ByteRouterModel.status == "active"))).scalars().all():
            prior.status = "retired"
    item = ByteRouterModel(org_id=org_id, kind=kind, version=version, status=("active" if promote else "shadow"), model_json=serialize(model), n_train=model.n_train, auc=model_auc, holdout_pgr=round(model_auc - heuristic_auc, 5))
    session.add(item)
    await session.commit()
    _LEARNED_ROUTER_CACHE.pop((int(org_id), kind), None)
    return item


# Phase 3 online router policy. Scope = (intent_class, risk_state, preset, kind), the same
# convention the cache-threshold / adaptive-policy nudges use, so the decision-time draw and the
# realized-outcome update key the exact same posterior row.
def _router_bandit_scope(org_id: int, intent_class: str, risk_state: str, preset: str, kind: str) -> str:
    return _scope_hash(str(org_id), intent_class or "unknown", risk_state or "eligible", preset or "balanced", kind or "byte_matrix")


# Sigmoid nudge clamp: the online nudge to the Phase 1 score moves the perturbation by at most
# this magnitude per direction so an accumulated bias cannot dominate the learned estimate.
_ROUTER_NUDGE_CAP = 0.25
_ROUTER_NUDGE_LR = 0.02


async def _apply_router_bandit(
    session: AsyncSession,
    org_id: int,
    decision: Any,
    *,
    intent_class: str,
    risk_state: str,
    preset: str,
    kind: str = "byte_matrix",
) -> tuple[Any, dict[str, Any]]:
    """Draw a Thompson sample for the (intent_class, risk_state, preset) scope and blend it with
    the Phase 1 decision_score. In active mode (with enough samples) returns a decision whose
    decision_score is the bounded perturbation; in shadow mode returns the decision unchanged but
    records the sampled / blended scores in the trace. Any failure leaves the Phase 1 decision
    untouched (the heuristic terminal fallback is never disturbed)."""
    settings = get_settings()
    mode = settings.router_bandit_mode
    trace: dict[str, Any] = {"router_bandit_mode": mode}
    if mode == "off":
        return decision, trace
    try:
        from byte_router import bandit
        point_score = float(getattr(decision, "decision_score", 0.0) or 0.0)
        scope_hash = _router_bandit_scope(org_id, intent_class, risk_state, preset, kind)
        row = (await session.execute(
            select(ByteRouterPolicy)
            .where(ByteRouterPolicy.org_id == org_id, ByteRouterPolicy.scope_hash == scope_hash, ByteRouterPolicy.action_key == "route_strong")
            .limit(1)
        )).scalar_one_or_none()
        alpha_strong = float(getattr(row, "alpha_strong", 1.0) or 1.0)
        beta_strong = float(getattr(row, "beta_strong", 1.0) or 1.0)
        alpha_eff = float(getattr(row, "alpha_eff", 1.0) or 1.0)
        beta_eff = float(getattr(row, "beta_eff", 1.0) or 1.0)
        n_samples = int(getattr(row, "n_samples", 0) or 0)
        nudge_bias = max(-_ROUTER_NUDGE_CAP, min(_ROUTER_NUDGE_CAP, float(getattr(row, "nudge_bias", 0.0) or 0.0)))
        sampled = bandit.thompson_sample_strong(alpha_strong, beta_strong, alpha_eff, beta_eff, random.Random())
        blended = bandit.posterior_blend(point_score + nudge_bias, sampled, n_samples, settings.router_bandit_explore_pct)
        trace.update({
            "router_bandit_scope": scope_hash,
            "router_bandit_sampled_strong": round(sampled, 5),
            "router_bandit_point_score": round(point_score, 5),
            "router_bandit_blended_score": round(blended, 5),
            "router_bandit_n_samples": n_samples,
            "router_bandit_nudge_bias": round(nudge_bias, 5),
        })
        # Defer to the Phase 1 point estimate until the arm has enough samples, and only perturb
        # the routed score under active mode. shadow records the sample yet routes by Phase 1.
        if mode == "active" and n_samples >= settings.router_bandit_min_samples:
            trace["router_bandit_applied"] = True
            return replace(decision, decision_score=round(blended, 5)), trace
        trace["router_bandit_applied"] = False
        return decision, trace
    except Exception:
        # Fallback chain: policy -> Phase 1 point estimate -> heuristic. Never let a malformed
        # posterior disturb the decision the learned/heuristic path already produced.
        trace["router_bandit_applied"] = False
        trace["router_bandit_error"] = True
        return decision, trace


async def _update_router_policy(
    session: AsyncSession,
    *,
    org_id: int,
    intent_class: str,
    risk_state: str,
    preset: str,
    kind: str,
    action: str,
    reward_value: float,
    observed: str = "paired",
) -> int:
    """Upsert the (intent_class, risk_state, preset) posterior from a realized reward, modeled on
    _update_cache_threshold / _update_adaptive_policy. Lane-aware (the served lane decides WHICH
    posterior the evidence may touch):

    * ``observed="paired"`` — a compare pair ran BOTH lanes, so the reward is a true preference
      label: the dueling update bumps both arms (a non-negative reward = efficiency win, negative
      = strong win), exactly the historical table.
    * ``observed="single"`` + ``action="route_strong"`` — only the strong lane ran. The outcome
      says NOTHING about the efficiency arm, so only the STRONG arm's Beta is updated
      (reward >= 0 -> alpha_strong, else beta_strong) with NO efficiency bump, NO dueling
      wins/losses and NO nudge — the old unconditional dueling update booked every clean
      precision-lane pass as an efficiency WIN + strong LOSS, dragging active Thompson routing
      toward efficiency on confounded evidence.
    * ``observed="single"`` + ``action="route_efficiency"`` — the efficiency lane ran and the
      reward measures whether it held quality vs the baseline projection: that IS the dueling
      question, so the dueling table is kept.

    The chosen arm's Beta params are bumped by 1 + |reward| and (dueling only) the online nudge is
    moved toward the reward, both clamped. Returns the new version. Does not commit (the caller's
    finalizer / compare commit covers it)."""
    from byte_router import bandit
    scope_hash = _router_bandit_scope(org_id, intent_class, risk_state, preset, kind)
    row = (await session.execute(
        select(ByteRouterPolicy)
        .where(ByteRouterPolicy.org_id == org_id, ByteRouterPolicy.scope_hash == scope_hash, ByteRouterPolicy.action_key == "route_strong")
        .limit(1)
    )).scalar_one_or_none()
    if row is None:
        row = ByteRouterPolicy(
            org_id=org_id, scope_hash=scope_hash, intent_class=(intent_class or "unknown")[:40],
            risk_state=(risk_state or "eligible")[:40], preset=(preset or "balanced")[:40],
            kind=(kind or "byte_matrix")[:80], action_key="route_strong",
        )
        session.add(row)
    reward = max(-1.0, min(1.0, float(reward_value)))
    magnitude = 1.0 + abs(reward)
    single_strong = str(observed or "paired") == "single" and str(action or "") == "route_strong"
    if single_strong:
        # Single-lane strong observation: update the strong arm alone. A good outcome (reward >= 0)
        # is a strong-arm success, a bad one a strong-arm failure; the efficiency posterior is
        # untouched because it was never observed.
        if reward >= 0.0:
            row.alpha_strong = float(row.alpha_strong or 1.0) + magnitude
        else:
            row.beta_strong = float(row.beta_strong or 1.0) + magnitude
    else:
        efficiency_won = bandit.to_action(reward) == 1
        if efficiency_won:
            # Efficiency held quality at lower cost -> the strong lane was not worth it: the strong
            # arm "lost" and the efficiency arm "won".
            row.beta_strong = float(row.beta_strong or 1.0) + magnitude
            row.alpha_eff = float(row.alpha_eff or 1.0) + magnitude
            row.wins = int(row.wins or 0) + 1
        else:
            # The strong lane was worth it (efficiency regressed) -> the strong arm won.
            row.alpha_strong = float(row.alpha_strong or 1.0) + magnitude
            row.beta_eff = float(row.beta_eff or 1.0) + magnitude
            row.losses = int(row.losses or 0) + 1
        # Nudge the Phase 1 score additively toward routing strong when the strong lane keeps winning
        # (negative reward) and away from it when efficiency keeps holding (positive reward).
        nudge = float(row.nudge_bias or 0.0) - _ROUTER_NUDGE_LR * reward
        row.nudge_bias = max(-_ROUTER_NUDGE_CAP, min(_ROUTER_NUDGE_CAP, nudge))
    row.n_samples = int(row.n_samples or 0) + 1
    row.reward_sum = float(row.reward_sum or 0.0) + reward
    row.version = int(row.version or 1) + 1
    row.updated_at = datetime.now(UTC)
    return int(row.version or 1)


_KNN_EXEMPLAR_CACHE: dict[int, tuple[float, list[dict[str, Any]]]] = {}
_KNN_EXEMPLAR_TTL = 120.0


async def _load_knn_exemplars(session: AsyncSession, org_id: int) -> list[dict[str, Any]]:
    """Recent compare-pair outcomes as kNN exemplars: {features, label}. label = strong was
    worth it (1) when efficiency regressed, else 0. Short-TTL cached off the hot path."""
    now = time.monotonic()
    cached = _KNN_EXEMPLAR_CACHE.get(int(org_id))
    if cached and cached[0] > now:
        return cached[1]
    rows = (await session.execute(
        select(ByteRequest)
        .where(ByteRequest.org_id == org_id)
        .where(ByteRequest.compare_side == "byte")
        .where(ByteRequest.is_comparison.is_(True))
        .order_by(ByteRequest.id.desc())
        .limit(500)
    )).scalars().all()
    exemplars: list[dict[str, Any]] = []
    for row in rows:
        try:
            feat = json.loads(row.router_feature_json or "{}")
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(feat, dict) or not feat:
            continue
        dom = str(row.dominance_status or "")
        if dom == "regressed":
            label = 1
        elif dom in {"dominant", "partial", "neutral"}:
            label = 0
        else:
            continue
        exemplars.append({"features": feat, "label": label})
    _KNN_EXEMPLAR_CACHE[int(org_id)] = (now + _KNN_EXEMPLAR_TTL, exemplars)
    return exemplars


async def _apply_router_knn(session: AsyncSession, org_id: int, decision: Any, prompt: str, efficient_alias: str, baseline_alias: str) -> tuple[Any, dict[str, Any]]:
    """Blend decision_score toward the kNN vote of similar past queries. shadow => log only;
    active => blend + re-pick the lane. No-op below the exemplar floor."""
    from byte_router.engine import feature_vector
    from byte_router.knn import knn_score
    settings = get_settings()
    exemplars = await _load_knn_exemplars(session, org_id)
    if len(exemplars) < settings.router_knn_min_exemplars:
        return decision, {"router_knn": "insufficient_exemplars", "router_knn_count": len(exemplars)}
    p_strong, weight = knn_score(exemplars, feature_vector(prompt), k=settings.router_knn_k)
    w_eff = settings.router_knn_blend * weight
    base = float(getattr(decision, "decision_score", 0.0) or 0.0)
    blended = round(max(0.0, min(1.0, (1.0 - w_eff) * base + w_eff * p_strong)), 5)
    trace = {"router_knn_mode": settings.router_knn_mode, "router_knn_p_strong": p_strong, "router_knn_weight": weight, "router_knn_base": base, "router_knn_blended": blended, "router_knn_count": len(exemplars)}
    if settings.router_knn_mode == "active":
        use_strong = blended >= float(getattr(decision, "threshold", 0.5) or 0.5)
        decision = replace(decision, decision_score=blended, selected_alias=(baseline_alias if use_strong else efficient_alias), selected_lane=("precision" if use_strong else "efficiency"))
    return decision, trace


async def decide_route(session: AsyncSession, profile_slug: str, prompt: str, surface: str = "byte_dry_run", *, persist: bool = True, org_id: int | None = None) -> Any:
    profile = await get_router_profile(session, profile_slug, org_id=org_id)
    # Phase 5: measured-capability features for this profile's alias pair (efficiency vs strong),
    # threaded through _artifact_with_learned alongside the learned model. '' when the flag is off,
    # so the artifact_config and the resulting decision are unchanged from the Phase-1 path.
    capability_json = await _load_capability_features(
        session, int(profile.org_id), profile.efficient_alias, profile.strong_alias
    )
    decision = make_decision(
        profile_slug=profile.slug,
        router_kind=profile.router_kind,
        efficient_alias=profile.efficient_alias,
        strong_alias=profile.strong_alias,
        threshold=profile.threshold,
        prompt=prompt,
        artifact_config=_artifact_with_learned(
            profile.artifact_config_json,
            await _load_learned_router_model(session, int(profile.org_id), profile.router_kind),
            capability_json,
        ),
    )
    # BLOCKING-1 (BAWP): a routing-only decision (the workload planner costs each node with a
    # dry-run route) must NOT write a ByteRouterDecision row, or it contaminates the bandit corpus
    # (record_router_decision is the only writer; make_decision above is pure). With persist=False
    # the function is a pure read + score and returns a decision_id of 0. The default persist=True
    # keeps every existing caller byte-for-byte unchanged.
    if not persist:
        return replace(decision, decision_id=0)
    recorded = await record_router_decision(session, decision, surface, org_id=int(profile.org_id))
    return replace(decision, decision_id=int(getattr(recorded, "id", 0) or 0))


# ---------------------------------------------------------------------------
# Byte Agent Workload Planner (BAWP) - the cost-based query optimizer for `bytevion plan`.
#
# The pure cost model + decompose + never-worse choose live in byte_planner/engine.py (no ORM). This
# section is the DB-facing orchestrator: the MED-8 resolvers (_alias_prices / _org_enabled_layers /
# _org_has_mcp_tools / _resolve_plan_profile), the per-node calibrated/cold cost reads, the plan
# build + persist, the --execute reconciliation (BLOCKING-4, join ByteTriadLedger on the request_ids
# captured from execute_chat), the byte_attest plan signature (P4), the HIGH-6 single-observation
# verify, and the HIGH-5 ordered-turn --from-session query.
#
# HONESTY: costs are Bytevion's OWN calibrated projections (never byte-exact / provider-
# countersigned); never-worse is strictly vs the rendered absolute baseline; quality is the
# verifier's STATE (held/review/unverified), never a p-value; cache-hit is a historical rate; a
# non-MCP / single-turn org still gets a valid 1-2 node plan (degrade, never fabricate).
# ---------------------------------------------------------------------------

BYTE_WORKLOAD_PLAN_SCHEMA = "byte.workload_plan.v1"


async def _alias_prices(session: AsyncSession, org_id: int, alias_name: str) -> tuple[float, float]:
    """MED-8 resolver. (input_price_per_million, output_price_per_million) for an org's alias, or
    (0.0, 0.0) when the alias is absent. Pure read, no mutation."""
    if not alias_name:
        return 0.0, 0.0
    row = (await session.execute(
        select(ByteAlias).where(ByteAlias.org_id == org_id, ByteAlias.alias == alias_name)
    )).scalar_one_or_none()
    if row is None:
        return 0.0, 0.0
    return float(row.input_price_per_million or 0.0), float(row.output_price_per_million or 0.0)


async def _org_enabled_layers(session: AsyncSession, org_id: int, request: ChatRequest | None = None) -> dict[str, Any]:
    """MED-8 resolver. The org's optimization-flags dict (the same `optimizations` map the live chat
    path builds), so each node's cold triad projection sees the org's real enabled layers."""
    opt_settings = await ensure_optimization_settings(session, org_id)
    return optimization_flags(opt_settings, request)


async def _org_has_mcp_tools(session: AsyncSession, org_id: int) -> bool:
    """MED-8 resolver. True when the org has at least one enabled MCP server wired (so its agent can
    fan out across real tools). Drives graceful degradation: a non-MCP org still gets a valid 1-2
    node plan, it just never fabricates fan-out it cannot run."""
    row = (await session.execute(
        select(func.count())
        .select_from(ByteMcpServer)
        .where(ByteMcpServer.org_id == org_id, ByteMcpServer.enabled.is_(True))
    )).scalar_one_or_none()
    return int(row or 0) > 0


async def _resolve_plan_profile(session: AsyncSession, org_id: int, model: str | None = None) -> ByteRouterProfile | None:
    """MED-8 resolver. The router profile the planner uses to dry-run-route each node. Preference:
    an explicit `byte-router/<slug>` model selector; else the org's most-recent router profile; else
    None (no profile configured -> the planner costs nodes on the org's cheapest enabled alias with
    no routing, a valid degraded plan). Org-scoped: an unscoped selector lookup resolved a same-slug
    profile from ANY org (a foreign org's aliases/threshold/learned model steering this org's plan)."""
    if model and is_router_selector(model):
        try:
            return await get_router_profile(session, parse_router_selector(model), org_id=org_id)
        except (LookupError, ValueError):
            return None
    rows = (await session.execute(
        select(ByteRouterProfile).where(ByteRouterProfile.org_id == org_id).order_by(ByteRouterProfile.id.desc()).limit(1)
    )).scalars().all()
    return rows[0] if rows else None


async def _plan_calibration_for(session: AsyncSession, org_id: int, work_class_hash: str) -> dict[str, Any] | None:
    """The calibrated cost model for a node: aggregate this org's paired projected-vs-actual
    ByteTriadLedger rows for `work_class_hash`. Returns count + the AVERAGE actual deltas + the
    historical cache-hit RATE (fraction of rows whose triad_mode == 'full_reuse').

    BLOCKING-2: the averaged actuals already embody realized cache hits, so the engine applies NO
    extra (1 - p_hit) multiplier - `cache_hit_rate` is reported, not re-discounted. Returns None when
    there are no rows (the engine then takes the cold path)."""
    if not work_class_hash:
        return None
    rows = (await session.execute(
        select(
            func.count(ByteTriadLedger.id),
            func.avg(ByteTriadLedger.actual_cost_delta_usd),
            func.avg(ByteTriadLedger.actual_latency_delta_ms),
            func.avg(ByteTriadLedger.actual_tokens_saved),
        ).where(ByteTriadLedger.org_id == org_id, ByteTriadLedger.work_class_hash == work_class_hash)
    )).first()
    count = int((rows[0] if rows else 0) or 0)
    if count <= 0:
        return None
    hit_rows = (await session.execute(
        select(func.count(ByteTriadLedger.id)).where(
            ByteTriadLedger.org_id == org_id,
            ByteTriadLedger.work_class_hash == work_class_hash,
            ByteTriadLedger.triad_mode == "full_reuse",
        )
    )).scalar_one_or_none()
    cache_hits = int(hit_rows or 0)
    return {
        "count": count,
        "avg_cost_delta_usd": float(rows[1] or 0.0),
        "avg_latency_delta_ms": float(rows[2] or 0.0),
        "avg_tokens_saved": float(rows[3] or 0.0),
        "cache_hit_rate": (cache_hits / count) if count else 0.0,
    }


async def _plan_cold_estimate(
    session: AsyncSession,
    org_id: int,
    node: Any,
    *,
    profile: ByteRouterProfile | None,
    efficiency_alias: ByteAlias,
    strong_alias: ByteAlias,
    enabled_layers: dict[str, Any],
    intent_class: str,
) -> dict[str, Any]:
    """The cold cost projection for one node: a dry-run route (persist=False, BLOCKING-1) picks the
    lane/alias, then estimate_triad_decision (the same projection shipping today) yields the projected
    deltas. Also computes the ABSOLUTE baseline cost for this node (BLOCKING-3): prompt_tokens *
    strong_in_price + expected_output_tokens * strong_out_price over 1e6 from the triad evidence token
    counts and the STRONG alias's prices. Pure projection: NO execute_chat is called."""
    messages = node.messages()
    selected_alias = efficiency_alias.alias
    selected_lane = "efficiency"
    # Dry-run route to pick the node's lane/alias when a profile exists. persist=False so this NEVER
    # writes a ByteRouterDecision row (BLOCKING-1). Org-scoped: the unscoped slug lookup inside
    # decide_route could resolve another org's same-slug profile and steer this plan with it.
    if profile is not None:
        try:
            routed = await decide_route(session, profile.slug, node.subtask_text or "", surface="byte_plan_dry_run", persist=False, org_id=org_id)
            selected_alias = str(getattr(routed, "selected_alias", selected_alias) or selected_alias)
            selected_lane = str(getattr(routed, "selected_lane", selected_lane) or selected_lane)
        except (LookupError, ValueError):
            pass
    in_price, out_price = await _alias_prices(session, org_id, selected_alias)
    if in_price == 0.0 and out_price == 0.0:
        in_price = float(efficiency_alias.input_price_per_million or 0.0)
        out_price = float(efficiency_alias.output_price_per_million or 0.0)
    triad = estimate_triad_decision(
        messages=messages,
        surface="byte_plan_dry_run",
        intent_class=intent_class,
        output_contract="",
        alias_name=selected_alias,
        model_ref=selected_alias,
        input_price_per_million=in_price,
        output_price_per_million=out_price,
        enabled_layers=enabled_layers,
        existing_verified_claims=0,
        exact_cache_candidate=False,
        learned_overhead_ms=0,
        same_model=True,
    )
    evidence = triad.evidence
    prompt_tokens = int(evidence.prompt_tokens or 0)
    expected_output_tokens = int(evidence.expected_output_tokens or 0)
    # BLOCKING-3 absolute baseline (strong alias, layers off, this node's tokens).
    strong_in = float(strong_alias.input_price_per_million or 0.0)
    strong_out = float(strong_alias.output_price_per_million or 0.0)
    baseline_cost = (prompt_tokens * strong_in + expected_output_tokens * strong_out) / 1_000_000.0
    # The SELECTED alias's absolute direct cost on the same token counts: the base the engine's
    # projected delta applies to (the triad deltas were computed at the selected alias's prices).
    # Projecting off the strong baseline erased the routing savings whenever the dry run routed
    # the node to a cheaper alias; the baseline stays the comparator only.
    selected_cost = (prompt_tokens * in_price + expected_output_tokens * out_price) / 1_000_000.0
    # A serial single-model latency floor proportional to the tokens (the naive agent has no plan and
    # no overlap). Deterministic; only used to render the baseline latency comparator.
    baseline_latency = int(max(1, prompt_tokens * 2 + expected_output_tokens * 3))
    return {
        "selected_alias": selected_alias,
        "selected_lane": selected_lane,
        "layer_plan": dict(triad.layer_plan or {}),
        "projected_cost_delta_usd": float(evidence.projected_cost_delta_usd or 0.0),
        "projected_latency_delta_ms": int(evidence.projected_latency_delta_ms or 0),
        "projected_tokens_saved": int(evidence.projected_tokens_saved or 0),
        "cache_hit_probability": float(evidence.cache_hit_probability or 0.0),
        "work_class_hash": str(evidence.work_class_hash or ""),
        "prompt_tokens": prompt_tokens,
        "expected_output_tokens": expected_output_tokens,
        "baseline_cost_usd": float(baseline_cost),
        "baseline_latency_ms": int(baseline_latency),
        "selected_cost_usd": float(selected_cost),
    }


def _plan_ir(plan: ByteWorkloadPlan, node_irs: list[dict[str, Any]]) -> dict[str, Any]:
    """The PLAN IR JSON the CLI renders - MUST match the contract exactly (key set + order-free)."""
    signature: Any = {}
    if plan.plan_signature:
        try:
            signature = json.loads(plan.plan_signature)
        except (TypeError, json.JSONDecodeError):
            signature = {}
    return {
        "plan_id": int(plan.id or 0),
        "plan_hash": plan.plan_hash,
        "status": plan.status,
        "cost_model_source": plan.cost_model_source,
        "min_evidence_n": int(plan.min_evidence_n or 0),
        "projected_cost_usd": round(float(plan.projected_cost_usd or 0.0), 8),
        "projected_latency_ms": int(plan.projected_latency_ms or 0),
        "projected_tokens_saved": int(plan.projected_tokens_saved or 0),
        "baseline_cost_usd": round(float(plan.baseline_cost_usd or 0.0), 8),
        "baseline_latency_ms": int(plan.baseline_latency_ms or 0),
        "dominance_status": plan.dominance_status,
        "plan_signature": signature,
        "nodes": list(node_irs),
    }


def _plan_payload_for_signature(plan_hash: str, result: Any, node_irs: list[dict[str, Any]]) -> dict[str, Any]:
    """The deterministic plan payload the byte_attest envelope signs (P4). Excludes the signature
    itself + any clock so the envelope is reproducible; covers the hash + the projected/baseline
    economics + every node IR."""
    return {
        "plan_hash": plan_hash,
        "cost_model_source": result.cost_model_source,
        "min_evidence_n": int(result.min_evidence_n),
        "projected_cost_usd": round(float(result.projected_cost_usd), 8),
        "projected_latency_ms": int(result.projected_latency_ms),
        "projected_tokens_saved": int(result.projected_tokens_saved),
        "baseline_cost_usd": round(float(result.baseline_cost_usd), 8),
        "baseline_latency_ms": int(result.baseline_latency_ms),
        "dominance_status": result.dominance_status,
        "nodes": list(node_irs),
    }


async def build_workload_plan(
    session: AsyncSession,
    org_id: int,
    *,
    task: str,
    model: str | None = None,
    preset: str | None = None,
    from_session: str | None = None,
) -> dict[str, Any]:
    """Compile a task (or a recorded session via --from-session) into a NO-EXECUTION costed plan,
    sign it, persist it, and return the plan IR. Mutates no live traffic: each node is costed by a
    dry-run route (persist=False) + a triad projection, never execute_chat."""
    from .byte_planner import engine as planner_engine

    settings = get_settings()
    task_text = task or ""
    determinant_variables: list[str] = []
    if from_session:
        # HIGH-5: a real ordered-turn read over the recorded session (NOT session_replay). The user
        # turns become the task seed + the determinant source so the counterfactual plan is grounded
        # in what actually happened.
        turns = await _plan_session_turns(session, org_id, from_session)
        user_turns = [t["content"] for t in turns if t.get("role") == "user" and t.get("content")]
        if user_turns:
            task_text = "\n".join(user_turns)
    # Deterministic determinants from the task's work identity (reproducible plan_hash seed).
    identity = build_work_identity(
        messages=[{"role": "user", "content": task_text}],
        intent_class="planning",
        output_contract="",
        alias_name="byte-plan",
        model_ref="byte-plan",
    )
    determinant_variables = list(identity.get("determinant_variables") or [])

    has_mcp = await _org_has_mcp_tools(session, org_id)
    # Non-MCP orgs cannot fan out across real tools: cap parallelism at 1 so decompose degrades to a
    # valid linear plan (never fabricate fan-out nodes the agent cannot run).
    max_parallel = planner_engine.DEFAULT_MAX_PARALLEL if has_mcp else 1
    nodes = planner_engine.decompose(task_text, determinant_variables=determinant_variables, max_parallel=max_parallel)
    plan_hash = planner_engine.plan_hash_for(task_text, nodes)

    profile = await _resolve_plan_profile(session, org_id, model)
    efficiency_alias = await lowest_cost_enabled_alias(session, org_id)
    try:
        strong_alias = await strongest_enabled_alias(session, org_id)
    except LookupError:
        strong_alias = efficiency_alias
    enabled_layers = await _org_enabled_layers(session, org_id)
    if preset:
        enabled_layers = {**enabled_layers, "preset": preset}
    intent_class = "planning"

    costed: list[Any] = []
    for node in nodes:
        cold = await _plan_cold_estimate(
            session, org_id, node,
            profile=profile, efficiency_alias=efficiency_alias, strong_alias=strong_alias,
            enabled_layers=enabled_layers, intent_class=intent_class,
        )
        work_class_hash = str(cold.get("work_class_hash") or "")
        calibration = await _plan_calibration_for(session, org_id, work_class_hash)
        costed.append(planner_engine.cost_node(
            node,
            work_class_hash=work_class_hash,
            calibration=calibration,
            cold_estimate=cold,
            evidence_floor=settings.workload_planner_evidence_floor,
        ))

    result = planner_engine.choose(
        costed,
        plan_hash=plan_hash,
        dominance_fn=byte_dominance_status,
        quality_state="held",
    )
    node_irs = result.node_irs()
    signature = byte_attest_sign(
        org_id,
        _plan_payload_for_signature(plan_hash, result, node_irs),
        BYTE_WORKLOAD_PLAN_SCHEMA,
        datetime.now(UTC).isoformat(),
    )

    # Upsert by (org_id, plan_hash): a deterministic re-plan of the same task refreshes the row.
    existing = (await session.execute(
        select(ByteWorkloadPlan).where(ByteWorkloadPlan.org_id == org_id, ByteWorkloadPlan.plan_hash == plan_hash)
    )).scalar_one_or_none()
    if existing is None:
        plan = ByteWorkloadPlan(org_id=org_id, plan_hash=plan_hash)
        session.add(plan)
    else:
        plan = existing
    plan.task_text_cipher = task_text
    plan.plan_ir_json = "{}"
    plan.projected_cost_usd = float(result.projected_cost_usd)
    plan.projected_latency_ms = int(result.projected_latency_ms)
    plan.projected_tokens_saved = int(result.projected_tokens_saved)
    plan.baseline_cost_usd = float(result.baseline_cost_usd)
    plan.baseline_latency_ms = int(result.baseline_latency_ms)
    plan.dominance_status = result.dominance_status
    plan.cost_model_source = result.cost_model_source
    plan.min_evidence_n = int(result.min_evidence_n)
    plan.plan_signature = json.dumps(signature, sort_keys=True)
    plan.status = "planned"
    await session.flush()

    # Replace node rows for this plan (idempotent re-plan).
    await session.execute(delete(BytePlanNode).where(BytePlanNode.plan_id == plan.id))
    for planned in result.nodes:
        session.add(BytePlanNode(
            plan_id=plan.id,
            node_id=planned.node_id,
            depends_on_json=json.dumps(list(planned.depends_on)),
            kind=planned.kind,
            work_class_hash=planned.work_class_hash,
            selected_alias=planned.selected_alias,
            selected_lane=planned.selected_lane,
            layer_plan_json=json.dumps(planned.layer_plan, sort_keys=True),
            projected_cost_delta_usd=float(planned.projected_cost_delta_usd),
            projected_latency_delta_ms=int(planned.projected_latency_delta_ms),
            cache_hit_probability=float(planned.cache_hit_probability),
            evidence_n=int(planned.evidence_n),
            status="planned",
        ))
    plan.plan_ir_json = json.dumps(_plan_ir(plan, node_irs), sort_keys=True)
    await session.commit()
    await session.refresh(plan)
    return _plan_ir(plan, node_irs)


async def get_workload_plan(session: AsyncSession, org_id: int, plan_id: int) -> ByteWorkloadPlan | None:
    return (await session.execute(
        select(ByteWorkloadPlan).where(ByteWorkloadPlan.id == plan_id, ByteWorkloadPlan.org_id == org_id)
    )).scalar_one_or_none()


_PLAN_HASH_RE = re.compile(r"^[0-9a-f]{64}$")


async def resolve_workload_plan_ref(session: AsyncSession, org_id: int, plan_ref: str) -> ByteWorkloadPlan | None:
    """Resolve a plan by either stable identifier the IR exposes: the numeric row id or the
    64-hex ``plan_hash``. The hash is what a dry-run client holds (and what the CLI falls back
    to), so the execute route accepts both; anything else is simply not found."""
    ref = str(plan_ref or "").strip()
    if ref.isdigit():
        return await get_workload_plan(session, org_id, int(ref))
    if _PLAN_HASH_RE.fullmatch(ref.lower()):
        return (await session.execute(
            select(ByteWorkloadPlan).where(ByteWorkloadPlan.plan_hash == ref.lower(), ByteWorkloadPlan.org_id == org_id)
        )).scalar_one_or_none()
    return None


async def execute_workload_plan(session: AsyncSession, org_id: int, plan_ref: int | str) -> dict[str, Any]:
    """--execute: run the signed plan node-by-node through the normal execute_chat path, then
    reconcile projected-vs-actual by JOINING ByteTriadLedger on the request_id each node's
    execute_chat returned (BLOCKING-4 - request_id, never work_class_hash + a time window).

    ``plan_ref`` is either stable identifier from the plan IR: the numeric plan id or the
    64-hex plan_hash (what the CLI sends when the dry-run IR predates plan_id).

    Returns the plan IR with each node carrying actual_cost_delta_usd / actual_latency_delta_ms and
    reconciled_by: "request_id"."""
    plan = await resolve_workload_plan_ref(session, org_id, str(plan_ref))
    if plan is None:
        raise LookupError("BYTE_WORKLOAD_PLAN_NOT_FOUND")
    nodes = (await session.execute(
        select(BytePlanNode).where(BytePlanNode.plan_id == plan.id).order_by(BytePlanNode.id.asc())
    )).scalars().all()
    node_irs: list[dict[str, Any]] = []
    for node in nodes:
        ir = {
            "node_id": node.node_id,
            "depends_on": _load_json_list(node.depends_on_json),
            "kind": node.kind,
            "work_class_hash": node.work_class_hash,
            "selected_alias": node.selected_alias,
            "selected_lane": node.selected_lane,
            "layer_plan": _load_json_obj(node.layer_plan_json),
            "projected_cost_delta_usd": round(float(node.projected_cost_delta_usd or 0.0), 8),
            "projected_latency_delta_ms": int(node.projected_latency_delta_ms or 0),
            "cache_hit_probability": round(float(node.cache_hit_probability or 0.0), 5),
            "evidence_n": int(node.evidence_n or 0),
            "cost_model_source": "calibrated" if int(node.evidence_n or 0) >= get_settings().workload_planner_evidence_floor else "cold",
        }
        # Execute the node's step. Use the node's selected alias when it resolves for the org, else the
        # generic `auto` sentinel so the gateway routes it.
        run_model = node.selected_alias or "auto"
        chat_request = ChatRequest(model=run_model, messages=[{"role": "user", "content": _plan_node_prompt(plan, node)}])
        actual_cost_delta = 0.0
        actual_latency_delta = 0
        try:
            _content, metrics = await execute_chat(session, chat_request, "byte_plan_execute", org_id=org_id)
            request_id = int(metrics.get("request_id") or 0)
            node.status = "executed"
            if request_id:
                # BLOCKING-4: reconcile by request_id (the ledger row written for THIS execution),
                # never by work_class_hash + time window.
                ledger = (await session.execute(
                    select(ByteTriadLedger).where(
                        ByteTriadLedger.org_id == org_id, ByteTriadLedger.request_id == request_id
                    )
                )).scalar_one_or_none()
                if ledger is not None:
                    actual_cost_delta = float(ledger.actual_cost_delta_usd or 0.0)
                    actual_latency_delta = int(ledger.actual_latency_delta_ms or 0)
        except Exception:
            node.status = "error"
        node.actual_cost_delta_usd = actual_cost_delta
        node.actual_latency_delta_ms = actual_latency_delta
        ir["actual_cost_delta_usd"] = round(actual_cost_delta, 8)
        ir["actual_latency_delta_ms"] = int(actual_latency_delta)
        ir["reconciled_by"] = "request_id"
        node_irs.append(ir)
    plan.status = "executed"
    await session.commit()
    await session.refresh(plan)
    out = _plan_ir(plan, node_irs)
    out["status"] = "executed"
    return out


async def verify_workload_plan(session: AsyncSession, org_id: int, *, task: str) -> dict[str, Any]:
    """plan verify (HIGH-6): a SINGLE-observation never-worse check for THIS task. Runs one real
    dual-lane sample (direct strong alias vs the Byte-optimized lane) through the production
    dominance harness (_run_sample -> real execute_chat + real verifier) and reports the dominance
    verdict. Honestly scoped: one observation, NO DAG claim, NO statistical claim."""
    from .dominance_benchmark import _run_sample
    from .schemas import OptimizationOverrides

    try:
        direct_alias = await strongest_enabled_alias(session, org_id)
    except LookupError as exc:
        raise LookupError("BYTE_ALIAS_NOT_CONFIGURED") from exc
    metadata = {"intent_class": "planning", "output_contract": ""}
    sample = await _run_sample(
        session, org_id,
        prompt=task or "",
        direct_alias=direct_alias,
        benchmark_model="auto",
        metadata=metadata,
        direct_overrides=OptimizationOverrides(),
        optimized_overrides=OptimizationOverrides(),
    )
    dominance = "neutral" if sample.get("error") else str(sample.get("dominance") or "neutral")
    return {
        "dominance_status": dominance,
        "note": "never-worse vs direct for this task (single observation, no DAG/statistical claim)",
    }


async def _plan_session_turns(session: AsyncSession, org_id: int, session_id: str) -> list[dict[str, Any]]:
    """HIGH-5: real ordered-turn read for --from-session. Joins ByteChatMessage to its ByteChatSession
    (scoped to the org) and returns turns in true chronological order (created_at, id). NOT
    session_replay.py - this is the raw recorded transcript."""
    from .models import ByteChatMessage, ByteChatSession

    rows = (await session.execute(
        select(ByteChatMessage)
        .join(ByteChatSession, ByteChatMessage.session_id == ByteChatSession.id)
        .where(ByteChatSession.id == session_id, ByteChatSession.org_id == org_id)
        .order_by(ByteChatMessage.created_at.asc(), ByteChatMessage.id.asc())
    )).scalars().all()
    return [{"role": str(r.role or ""), "content": str(r.content or "")} for r in rows]


def _plan_node_prompt(plan: ByteWorkloadPlan, node: BytePlanNode) -> str:
    """Reconstruct a node's prompt for --execute from the stored task. The plan stores the canonical
    task text (encrypted at rest); a node executes that task scoped to its branch/step label so the
    reconciliation runs a real, representative turn."""
    base = str(plan.task_text_cipher or "")
    if node.kind == "fanout":
        return f"{base} [branch {node.node_id}]"
    if node.kind == "reduce":
        return f"{base} [reduce]"
    return base


def _load_json_list(value: str | None) -> list[Any]:
    try:
        out = json.loads(value or "[]")
        return out if isinstance(out, list) else []
    except (TypeError, json.JSONDecodeError):
        return []


def _load_json_obj(value: str | None) -> dict[str, Any]:
    try:
        out = json.loads(value or "{}")
        return out if isinstance(out, dict) else {}
    except (TypeError, json.JSONDecodeError):
        return {}


async def run_calibration(session: AsyncSession, profile_slug: str, target_strong_route_pct: float, samples: list[str], org_id: int | None = None) -> ByteCalibrationRun:
    profile = await get_router_profile(session, profile_slug, org_id=org_id)
    metrics = calibrate_threshold(samples, profile.router_kind, target_strong_route_pct, profile.artifact_config_json)
    profile.threshold = metrics["threshold"]
    item = ByteCalibrationRun(
        org_id=int(org_id or 0) or int(profile.org_id),
        profile_slug=profile.slug,
        target_strong_route_pct=target_strong_route_pct,
        threshold=metrics["threshold"],
        sample_count=metrics["sample_count"],
        metrics_json=json.dumps(metrics, sort_keys=True),
    )
    session.add(item)
    await session.commit()
    await session.refresh(item)
    await record_workflow(session, "byte_calibration", {"profile": profile.slug, "threshold": metrics["threshold"], "samples": metrics["sample_count"]})
    await audit(session, "byte.router.calibrated", profile.slug)
    return item

async def run_evaluation(session: AsyncSession, profile_slug: str, benchmark_label: str, samples: list[str], org_id: int | None = None) -> ByteEvaluationRun:
    profile = await get_router_profile(session, profile_slug, org_id=org_id)
    metrics = evaluate_samples(samples, profile.router_kind, profile.threshold, profile.artifact_config_json)
    chart = list(metrics.get("chart", []))
    metric_body = {key: value for key, value in metrics.items() if key != "chart"}
    item = ByteEvaluationRun(
        org_id=int(org_id or 0) or int(profile.org_id),
        profile_slug=profile.slug,
        benchmark_label=benchmark_label,
        sample_count=metrics["sample_count"],
        metrics_json=json.dumps(metric_body, sort_keys=True),
        chart_json=json.dumps(chart, sort_keys=True),
    )
    session.add(item)
    await session.commit()
    await session.refresh(item)
    await record_workflow(session, "byte_evaluation", {"profile": profile.slug, "quality_index": metric_body["quality_index"], "samples": metric_body["sample_count"]})
    await record_metric_snapshot(session, f"eval:{profile.slug}", metric_body)
    await audit(session, "byte.router.evaluated", profile.slug)
    return item

async def list_calibration_runs(session: AsyncSession) -> list[ByteCalibrationRun]:
    result = await session.execute(select(ByteCalibrationRun).order_by(ByteCalibrationRun.id.desc()).limit(50))
    return list(result.scalars())

async def list_evaluation_runs(session: AsyncSession) -> list[ByteEvaluationRun]:
    result = await session.execute(select(ByteEvaluationRun).order_by(ByteEvaluationRun.id.desc()).limit(50))
    return list(result.scalars())

async def list_workflow_runs(session: AsyncSession) -> list[ByteWorkflowRun]:
    result = await session.execute(select(ByteWorkflowRun).order_by(ByteWorkflowRun.id.desc()).limit(50))
    return list(result.scalars())

async def record_workflow(session: AsyncSession, workflow_key: str, summary: dict[str, Any], *, status: str = "complete", org_id: int | None = None) -> ByteWorkflowRun:
    org = await ensure_org(session) if org_id is None else None
    selected_org_id = org.id if org is not None else int(org_id)
    item = ByteWorkflowRun(
        org_id=selected_org_id,
        workflow_key=workflow_key,
        status=status,
        summary_json=json.dumps(summary, sort_keys=True),
    )
    session.add(item)
    await session.commit()
    await session.refresh(item)
    return item

async def record_metric_snapshot(session: AsyncSession, label: str, metrics: dict[str, Any], *, org_id: int | None = None) -> ByteMetricSnapshot:
    org = await ensure_org(session) if org_id is None else None
    selected_org_id = org.id if org is not None else int(org_id)
    item = ByteMetricSnapshot(
        org_id=selected_org_id,
        label=label,
        metrics_json=json.dumps(metrics, sort_keys=True),
    )
    session.add(item)
    await session.commit()
    await session.refresh(item)
    return item

def brand_scan_summary(root: str | Path = Path(__file__).resolve().parents[3]) -> dict[str, Any]:
    return scan_brand(root)

async def start_sidecar_if_needed() -> None:
    global _sidecar_process
    settings = get_settings()
    if not settings.enable_sidecar_supervision:
        return
    if _sidecar_process and _sidecar_process.poll() is None:
        return
    path = Path(settings.gateway_bin)
    if not path.exists():
        return
    _sidecar_process = subprocess.Popen(
        [str(path), "-host", settings.gateway_host, "-port", str(settings.gateway_port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    await asyncio.sleep(0.2)

async def stop_sidecar() -> None:
    global _sidecar_process
    if _sidecar_process and _sidecar_process.poll() is None:
        _sidecar_process.terminate()
        try:
            _sidecar_process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            _sidecar_process.kill()
    _sidecar_process = None

async def sidecar_health() -> str:
    settings = get_settings()
    if not Path(settings.gateway_bin).exists():
        return "not_installed"
    try:
        async with httpx.AsyncClient(timeout=2) as client:
            response = await client.get(f"{settings.gateway_url}/health")
        if response.status_code != 200:
            return "unavailable"
        try:
            payload = response.json()
        except Exception:
            return "ready"
        status = str(payload.get("status") or "ready")
        runtime = str(payload.get("runtime") or "ready")
        return "ready" if status == "ready" and runtime == "ready" else status
    except Exception:
        return "unconfigured" if not settings.enable_sidecar_supervision else "unavailable"

async def engine_runtime_status(session: AsyncSession | None = None, org_id: int | None = None) -> dict[str, Any]:
    if get_settings().engine_backend == PROVIDER_FALLBACK_BACKEND and session is not None:
        return await active_provider_fallback_status(session, org_id=org_id)
    return await engine_status()

async def start_engine_runtime(session: AsyncSession | None = None, org_id: int | None = None) -> dict[str, Any]:
    if get_settings().engine_backend == PROVIDER_FALLBACK_BACKEND and session is not None:
        status = await active_provider_fallback_status(session, org_id=org_id)
        if status.get("slug"):
            return await start_engine_profile(session, str(status["slug"]), org_id=org_id)
        return status
    return await start_engine()

async def start_engine_runtime_if_configured(session: AsyncSession | None = None, org_id: int | None = None) -> dict[str, Any]:
    if get_settings().engine_backend == PROVIDER_FALLBACK_BACKEND and session is not None:
        profiles = await list_engine_profiles(session, org_id=org_id)
        active = next((profile for profile in profiles if profile.enabled), None)
        if active:
            return await start_engine_profile(session, active.slug, org_id=org_id)
        return await active_provider_fallback_status(session, org_id=org_id)
    return await start_engine_if_configured()

async def stop_engine_runtime(session: AsyncSession | None = None, org_id: int | None = None) -> dict[str, Any]:
    if get_settings().engine_backend == PROVIDER_FALLBACK_BACKEND and session is not None:
        profiles = await list_engine_profiles(session, org_id=org_id)
        active = next((profile for profile in profiles if profile.enabled), profiles[0] if profiles else None)
        if active:
            return await stop_engine_profile(session, active.slug, org_id=org_id)
    return await stop_byte_engine()

_STRUCTURED_INTENTS = {"structured_output", "json_object", "classification"}
_MAX_STOP_SEQUENCES = 4  # OpenAI/Anthropic cap; Gemini allows 5.


def _apply_adaptive_temperature(payload: dict[str, Any], optimizations: dict[str, Any], intent_class: str, capability: dict[str, Any] | None = None) -> None:
    """Clamp the temperature to the safe band for this intent class. Caller's
    value wins inside the band; out-of-band values are nudged. See
    byte_adaptive_temperature for the policy.

    P0 (never-worse): the band ceiling/default and final emitted value are also clamped DOWN to the
    target provider's accepted maximum (Anthropic Messages = 1.0, OpenAI-compatible = 2.0) so an
    in-repo band can never emit a temperature the provider rejects (the creative/brainstorm 1.4
    ceiling would otherwise 4xx Anthropic). Clamping is one-directional, so this only removes a
    failure mode. ``provider_max``/``provider_clamped`` are surfaced in the metrics for observability."""
    from byte_adaptive_temperature import adaptive_temperature

    caller = payload.get("temperature")
    if caller is not None and not isinstance(caller, int | float):
        return
    provider_max = provider_temperature_max(capability or {})
    new_temp, metrics = adaptive_temperature(
        intent_class=intent_class,
        caller_temperature=float(caller) if isinstance(caller, int | float) else None,
        provider_max=provider_max,
    )
    payload["temperature"] = new_temp
    metrics["provider_max"] = float(provider_max)
    metrics["provider_clamped"] = bool(metrics.get("provider_clamped"))
    optimizations["adaptive_temperature_metrics"] = metrics
_WINDOW_HEADROOM_TOKENS = 256  # Leave room beyond max_tokens so providers don't 400.


def _enforce_window_budget(
    payload: dict[str, Any],
    messages: list[dict[str, Any]],
    optimizations: dict[str, Any],
) -> list[dict[str, Any]]:
    """Drop oldest non-system turns when the message stack would overflow the
    model's input window. Telemetry-only when within budget; records what was
    trimmed on overflow so we can see it in `optimizations`."""
    from .byte_tokenizer import count_tokens, effective_window

    model_ref = str(payload.get("model_ref") or "")
    adapter_profile = str(payload.get("adapter_profile") or "")
    max_tokens = int(payload.get("max_tokens") or 0)
    reservation = max(max_tokens, 1024) + _WINDOW_HEADROOM_TOKENS
    budget = effective_window(model_ref, max_tokens_reserved=reservation)
    counted = count_tokens(messages, model_ref=model_ref, adapter_profile=adapter_profile)
    metrics: dict[str, Any] = {
        "status": "within_budget",
        "tokens": counted,
        "budget": budget,
        "trimmed_messages": 0,
    }
    optimizations["window_budget_metrics"] = metrics
    if counted <= budget:
        return messages
    # Trim oldest non-system, non-final-user turns until we fit (or only the
    # system + last user turn remain). Preserve order.
    keep: list[dict[str, Any]] = []
    drop_candidates: list[int] = []
    last_user_idx = -1
    for idx, msg in enumerate(messages):
        role = str(msg.get("role") or "")
        if role == "user":
            last_user_idx = idx
    for idx, msg in enumerate(messages):
        role = str(msg.get("role") or "")
        if role == "system" or idx == last_user_idx:
            keep.append(msg)
        else:
            drop_candidates.append(idx)
    # Atomic tool-call units (D6): an assistant turn that declares tool_calls and its contiguous
    # tool-result turns are ONE re-add unit (the same walk safe_tail_window does). Re-adding a
    # tool turn without its declaring assistant turn (or vice versa) produces an orphan the
    # adapter-side pairing backstop then silently drops -- content loss plus a token count that
    # no longer matches what is actually sent. The unit is kept or dropped together.
    unit_of: dict[int, tuple[int, ...]] = {}
    scan = 0
    total = len(messages)
    while scan < total:
        msg = messages[scan]
        if isinstance(msg, dict) and str(msg.get("role") or "") == "assistant" and msg.get("tool_calls"):
            end = scan + 1
            while end < total and isinstance(messages[end], dict) and str(messages[end].get("role") or "") == "tool":
                end += 1
            unit = tuple(range(scan, end))
            for member in unit:
                unit_of[member] = unit
            scan = end
            continue
        unit_of[scan] = (scan,)
        scan += 1
    # Re-add dropped messages from the most recent backwards (whole units at a time) until the
    # budget is reached.
    keep_indices = {id(messages[i]) for i in range(len(messages)) if i == last_user_idx or str(messages[i].get("role") or "") == "system"}
    budget_exhausted = False
    for idx in reversed(drop_candidates):
        if budget_exhausted:
            break
        if id(messages[idx]) in keep_indices:
            continue  # already re-added as part of an earlier unit
        unit = unit_of.get(idx, (idx,))
        trial_ids = keep_indices | {id(messages[member]) for member in unit}
        trial_msgs = [m for m in messages if id(m) in trial_ids]
        if count_tokens(trial_msgs, model_ref=model_ref, adapter_profile=adapter_profile) > budget:
            budget_exhausted = True
            break
        keep_indices = trial_ids
    trimmed = [m for m in messages if id(m) in keep_indices]
    final_count = count_tokens(trimmed, model_ref=model_ref, adapter_profile=adapter_profile)
    metrics["status"] = "trimmed"
    metrics["trimmed_messages"] = len(messages) - len(trimmed)
    metrics["tokens"] = final_count
    payload["messages"] = trimmed
    return trimmed


def _clamp_max_tokens_to_model_cap(payload: dict[str, Any], optimizations: dict[str, Any] | None = None) -> dict[str, Any]:
    """Clamp an outbound ``max_tokens`` down to the model's published MAXIMUM output cap.

    Providers reject (or silently truncate) a ``max_tokens`` above the model's per-response output
    ceiling (BYTE-3): e.g. a request asking for 32000 output tokens against a gpt-4o (16,384-cap)
    model is invalid. This is the LAST safety clamp on the answer-length field -- it runs after the
    window budget and the savings-cap shaping. It is strictly a CEILING: it never raises ``max_tokens``
    (a high-output model like gpt-5 / claude-4 is never throttled), only lowers a value that exceeds
    the cap. A model with no known output cap, an absent/unparseable ``max_tokens``, or a value already
    within the cap is left untouched (never-worse). Records ``max_tokens_clamp_metrics`` telemetry."""
    from .byte_tokenizer import model_output_cap

    model_ref = str(payload.get("model_ref") or "")
    cap = model_output_cap(model_ref)
    current = payload.get("max_tokens")
    metrics: dict[str, Any]
    if cap is None:
        metrics = {"status": "no_cap", "cap": None, "clamped_from": None, "clamped_to": None, "reason": "model_has_no_output_cap"}
    elif current is None:
        metrics = {"status": "skipped", "cap": int(cap), "clamped_from": None, "clamped_to": None, "reason": "no_max_tokens"}
    else:
        try:
            numeric = int(current)
        except (TypeError, ValueError):
            metrics = {"status": "skipped", "cap": int(cap), "clamped_from": None, "clamped_to": None, "reason": "non_numeric_max_tokens"}
        else:
            if numeric <= int(cap):
                metrics = {"status": "within_cap", "cap": int(cap), "clamped_from": numeric, "clamped_to": numeric, "reason": "within_model_output_cap"}
            else:
                payload["max_tokens"] = int(cap)
                metrics = {"status": "clamped", "cap": int(cap), "clamped_from": numeric, "clamped_to": int(cap), "reason": "max_tokens_exceeds_model_output_cap"}
    if optimizations is not None:
        optimizations["max_tokens_clamp_metrics"] = metrics
    return metrics


def _structured_output_answer(content: str, contract: Any, telemetry: dict[str, Any] | None, optimizations: dict[str, Any]) -> str:
    """Post-generation structured-output finalize: (1) when enforcement was a forced tool / strict
    schema and the provider returned the answer as a ``byte_emit`` tool-call's arguments, prefer those
    arguments as the answer; (2) verify the content against the contract grammar; (3) when
    non-compliant and repair is enabled, run the value-preserving deterministic repair and keep it ONLY
    if it then parses + validates (otherwise the original is returned unchanged). Records the verdict +
    repair telemetry. Strictly never-worse: a compliant answer is never touched, and a failed repair is
    discarded -- the original content is always the floor."""
    schema = getattr(contract, "schema", None)
    enforcement = str(getattr(contract, "enforcement", "prompt") or "prompt")
    verify_meta: dict[str, Any] = {"enforcement": enforcement}
    # (1) Prefer the forced-tool-call arguments as the answer for the tool / strict channels.
    if enforcement in {"anthropic_tool", "openai_strict"} and isinstance(telemetry, dict):
        for call in (telemetry.get("tool_calls") or []):
            fn = call.get("function") if isinstance(call, dict) and isinstance(call.get("function"), dict) else None
            if fn and str(fn.get("name") or "") == "byte_emit":
                args = fn.get("arguments")
                if isinstance(args, str) and args.strip():
                    content = args
                    verify_meta["answer_from_tool_call"] = True
                elif isinstance(args, dict):
                    content = json.dumps(args, ensure_ascii=False)
                    verify_meta["answer_from_tool_call"] = True
                break
    if not isinstance(schema, dict) or not schema:
        return content
    # (2) verify
    try:
        verdict = verify_contract_compliance(content, contract)
    except Exception:
        return content
    verify_meta["valid_json"] = bool(verdict.get("valid_json"))
    verify_meta["contract_compliant"] = bool(verdict.get("contract_compliant"))
    # (3) repair when non-compliant + enabled (kept only when the repair becomes compliant).
    if not verdict.get("contract_compliant") and get_settings().output_compiler_repair_enabled:
        try:
            repaired_text, info = repair_output_contract(content, contract)
            verify_meta["repair_status"] = str(info.get("status") or "")
            if info.get("repaired"):
                content = repaired_text
                verify_meta["repaired"] = True
        except Exception:
            pass
    optimizations["output_contract_compliance"] = verify_meta
    return content


def _apply_structured_decoding(
    payload: dict[str, Any],
    capability: dict[str, Any],
    optimizations: dict[str, Any],
    intent_class: str,
) -> None:
    """Generalized structured-output enforcement (was _apply_constrained_decoding). For a
    schema-constrained request, compile the ONE canonical JSON-Schema-2020-12 grammar from the
    contract / caller response_format / a single forced tool, pick the best provider-family
    enforcement channel, and emit it per family:

      * openai_strict -> response_format json_schema (strict)
      * json_object   -> response_format json_object (today's path)
      * anthropic_tool-> one forced ``byte_emit`` tool whose input_schema is the grammar + tool_choice
      * gemini_schema -> stage response_schema / response_mime_type for generationConfig
      * prompt        -> instruction-only (today's behaviour; the safe default)

    Gated on BYTE_OUTPUT_STRUCTURED_DECODING_MODE: ``shadow`` (default) LOGS the would-be enforcement
    in metrics but does NOT mutate the payload (byte-for-byte today); ``active`` emits. A caller that
    already set a hard response_format is always honoured as-is (passthrough). The selected enforcement
    + schema are stored back on the contract so the post-gen verifier knows what to check."""
    import dataclasses as _dc

    metrics: dict[str, Any] = {"status": "skipped", "reason": "", "enforcement": "prompt"}
    optimizations["constrained_decoding_metrics"] = metrics
    mode = get_settings().output_structured_decoding_mode
    if mode == "off":
        metrics["reason"] = "mode_off"
        return
    if intent_class not in _STRUCTURED_INTENTS and not (isinstance(payload.get("response_format"), dict)):
        metrics["reason"] = "intent_not_structured"
        return
    # BYTE-4 agentic carve-out: when the caller EXPLICITLY hands the model a tools list and asks it to
    # choose (tool_choice "auto"/"required"), `active` mode could force `tool_choice` + inject a
    # `byte_emit` tool off a structured-intent classification, clobbering the model's real tool selection
    # and the tool-call JSON the agent needs. Skip structured-decoding enforcement for that turn --
    # correctness beats structured shaping here, mirroring the other agentic carve-outs.
    #
    # PREDICATE NOTE: this uses the EXPLICIT agentic signal ({auto, required}) rather than the broad
    # runtime predicate ({None, auto, required}). A structured request with tools but NO tool_choice
    # (bare None) is the schema-SOURCE case -- Byte compiles the grammar from the tool's parameters and
    # forces the structured emit -- which the explicit branches below must still serve; and a genuinely
    # agentic turn with tool_choice None is classified non-structured (code/conversation) and so already
    # returns at the intent gate above. The actual streaming fix is the runtime gate (which DOES use the
    # full {None, auto, required} set), so narrowing here cannot reopen the truncation. A caller-pinned
    # response_format is still honoured below (passthrough). Default mode is `shadow` (no mutation), so
    # this only changes behaviour under `active`.
    if bool(get_settings().agentic_tool_carveout_enabled) and isinstance(payload.get("tools"), list) and payload.get("tools") and payload.get("tool_choice") in ("auto", "required"):
        metrics["status"] = "agentic_carve_out"
        metrics["reason"] = "agentic_tool_turn"
        return
    existing = payload.get("response_format")
    caller_set = isinstance(existing, dict) and existing.get("type") in {"json_object", "json_schema"}

    contract = optimizations.get("output_compiler_contract")
    # Compile the canonical grammar from the contract + the caller response_format + a single forced
    # tool. With no contract we synthesize a minimal object contract so enforcement can still be chosen.
    if contract is None:
        from byte_output_compiler.engine import ByteOutputContract
        contract = ByteOutputContract(intent_class=intent_class, contract_text="", estimated_savings_pct=0.0, status="compiled")
    schema = compile_output_grammar(contract, caller_response_format=existing if isinstance(existing, dict) else None, tools=payload.get("tools") if isinstance(payload.get("tools"), list) else None)
    enforcement = select_enforcement(capability, schema)
    metrics["enforcement"] = enforcement
    metrics["mode"] = mode
    # Persist enforcement + schema on the contract for the post-gen verifier (frozen dataclass -> replace).
    with contextlib.suppress(Exception):
        optimizations["output_compiler_contract"] = _dc.replace(contract, schema=schema, enforcement=enforcement)

    if caller_set:
        # The caller pinned a hard response_format; never override it. Record and (in active mode) still
        # stage the gemini schema if the family needs it and the caller used json_schema.
        metrics["status"] = "passthrough_caller"
        metrics["caller_mode"] = str(existing.get("type"))
        if mode == "active" and enforcement == "gemini_schema" and isinstance(schema, dict):
            payload["response_schema"] = schema
            payload["response_mime_type"] = "application/json"
        return

    if mode == "shadow":
        # Shadow: log the would-be enforcement without mutating the payload.
        metrics["status"] = "shadow"
        return

    # active mode: emit per family. Never-worse guard on the schema SHAPE: a hard channel must only
    # fire on a schema that actually constrains content. A shapeless default object ({"type":"object"}
    # with no properties) would (a) 400 on OpenAI strict, (b) be an invalid/empty Gemini responseSchema,
    # (c) force an empty Anthropic tool call. So strict requires a strict-shaped schema (else json_object,
    # which still guarantees valid JSON with no 400); gemini/anthropic-tool require a real shape (else the
    # instruction-only prompt path, i.e. today's behaviour). json_object is always safe.
    _props = schema.get("properties") if isinstance(schema, dict) else None
    _has_shape = isinstance(_props, dict) and len(_props) > 0
    _strict_ok = bool(
        _has_shape
        and schema.get("additionalProperties") is False
        and isinstance(schema.get("required"), list)
        and set(schema.get("required") or []) >= set(_props.keys())
    )
    if enforcement == "openai_strict" and _strict_ok:
        payload["response_format"] = {"type": "json_schema", "json_schema": {"name": "byte_output", "schema": schema, "strict": True}}
        metrics["status"] = "applied"
    elif enforcement in {"openai_strict", "json_object"}:
        # Strict not satisfiable on this schema -> the json_object floor (valid JSON object, no 400).
        payload["response_format"] = {"type": "json_object"}
        metrics["status"] = "applied"
        metrics["enforcement"] = "json_object"
    elif enforcement == "anthropic_tool" and _has_shape:
        # Inject one forced tool whose input_schema is the contract grammar; force the model to call it.
        existing_tools = payload.get("tools") if isinstance(payload.get("tools"), list) else []
        forced_tool = {"type": "function", "function": {"name": "byte_emit", "description": "Emit the structured answer.", "parameters": schema}}
        payload["tools"] = [*existing_tools, forced_tool]
        payload["tool_choice"] = {"type": "function", "function": {"name": "byte_emit"}}
        metrics["status"] = "applied"
    elif enforcement == "gemini_schema" and _has_shape:
        payload["response_schema"] = schema
        payload["response_mime_type"] = "application/json"
        metrics["status"] = "applied"
    else:
        # prompt: instruction-only, exactly today's behaviour when there is no hard channel (or the
        # schema is too shapeless to enforce on this provider without risking a worse result).
        metrics["status"] = "prompt_only"
        metrics["enforcement"] = "prompt"
    metrics["capability_supports_strict"] = bool(capability.get("supports_json_schema_strict"))


def _apply_output_stop_sequences(payload: dict[str, Any], optimizations: dict[str, Any]) -> None:
    """Append safe stop sequences derived from the compiled output contract so the
    provider truncates server-side instead of generating tokens we'd strip post-hoc.
    Honors any caller-provided `stop` (does not override; merges)."""
    # BYTE-4 defense-in-depth: never inject a structural stop sequence on a tools-bearing turn. A
    # tool-call streams its arguments as JSON, and a `}`/`]` (or any contract-derived) stop could halt
    # the provider mid-arguments and break the tool contract. The intent stop-tables carry no `}`/`]`
    # today (so this is inert for the current contracts), but this guard makes a tool turn structurally
    # incapable of getting a server-side stop -- belt-and-suspenders for a future `}` candidate. Keyed on
    # the presence of any tools list (broader than the agentic predicate: even a forced single tool must
    # not be stopped mid-arguments).
    tools = payload.get("tools")
    if isinstance(tools, list) and tools:
        optimizations["output_stop_metrics"] = {"status": "tool_turn_skip", "applied": []}
        return
    contract = optimizations.get("output_compiler_contract")
    if contract is None:
        return
    derived = derive_stop_sequences(contract)
    if not derived:
        optimizations["output_stop_metrics"] = {"status": "no_candidates", "applied": []}
        return
    existing = payload.get("stop")
    if isinstance(existing, str):
        current = [existing]
    elif isinstance(existing, list):
        current = [str(item) for item in existing if isinstance(item, str | int | float)]
    else:
        current = []
    seen = set(current)
    additions: list[str] = []
    for candidate in derived:
        if candidate in seen:
            continue
        if len(current) + len(additions) >= _MAX_STOP_SEQUENCES:
            break
        additions.append(candidate)
    if not additions:
        optimizations["output_stop_metrics"] = {"status": "noop_caller_set", "applied": []}
        return
    payload["stop"] = current + additions
    optimizations["output_stop_metrics"] = {"status": "applied", "applied": additions}


def _apply_interceptor_stop_sequences(payload: dict[str, Any], optimizations: dict[str, Any]) -> None:
    """Merge the stream interceptor's structural terminators into ``payload['stop']`` so the provider
    halts a finished structured value server-side instead of streaming tokens the interceptor would cut.

    The interceptor state does not exist yet at payload-prep time, so we derive a transient state from the
    contract/intent the same way :func:`_create_stream_interceptor` seeds the live one (JSON format ->
    ``json_detected``). ``interceptor_stop_sequences`` only emits a terminator once a format is actually in
    flight, so a plain-prose request yields ``[]`` and this is a strict no-op. Honors any caller ``stop[]``
    (merge, never override) and respects the provider cap, reusing the ``_apply_output_stop_sequences``
    merge pattern. Never-worse: gated on ``stream_interceptor_stop_inject`` and skipped when empty."""
    if not get_settings().stream_interceptor_stop_inject:
        return
    # BYTE-4 defense-in-depth: a tools-bearing turn must never receive an interceptor structural stop
    # (`}`/`]`). Today json_detected is seeded only from has_response_format (not from tools), so a pure
    # tools request already derives nothing here; this guard also covers a future tools+response_format
    # request, where the `}` the interceptor would emit could otherwise halt a streamed tool-call's
    # arguments mid-JSON. Keyed on any tools list, matching _apply_output_stop_sequences.
    tools = payload.get("tools")
    if isinstance(tools, list) and tools:
        optimizations["interceptor_stop_metrics"] = {"status": "tool_turn_skip", "applied": []}
        return
    transient = _create_stream_interceptor(optimizations)
    derived = interceptor_stop_sequences(transient)
    if not derived:
        return
    existing = payload.get("stop")
    if isinstance(existing, str):
        current = [existing]
    elif isinstance(existing, list):
        current = [str(item) for item in existing if isinstance(item, str | int | float)]
    else:
        current = []
    seen = set(current)
    additions: list[str] = []
    for candidate in derived:
        if candidate in seen:
            continue
        if len(current) + len(additions) >= _MAX_STOP_SEQUENCES:
            break
        seen.add(candidate)
        additions.append(candidate)
    if not additions:
        return
    payload["stop"] = current + additions
    prior = optimizations.get("output_stop_metrics")
    optimizations["interceptor_stop_metrics"] = {"status": "applied", "applied": additions}
    if isinstance(prior, dict):
        merged_applied = list(prior.get("applied") or []) + additions
        optimizations["output_stop_metrics"] = {**prior, "applied": merged_applied}


def _append_generation_fields(payload: dict[str, Any], request: ChatRequest) -> None:
    fields = {
        "temperature": request.temperature,
        "max_tokens": request.max_tokens,
        "stream": request.stream,
        "top_p": request.top_p,
        "stop": request.stop,
        "response_format": request.response_format,
        "tools": request.tools,
        "tool_choice": request.tool_choice,
        "metadata": request.metadata,
        "store": getattr(request, "store", None),
    }
    for key, value in fields.items():
        if value is not None and value != {} and value != []:
            payload[key] = value


def _reserve_reasoning_output_budget(payload: dict[str, Any], capability_profile: dict[str, Any], optimizations: dict[str, Any]) -> None:
    """Floor a too-small max_tokens on a REASONING model so it can emit a visible answer.

    A reasoning model burns output tokens on a hidden reasoning pass first; a tiny client
    budget (the BV-037 max_tokens:5 repro) is consumed entirely by reasoning and returns
    empty content -> what used to be a probabilistic 502. Raising the budget to the
    reasoning floor reserves room for both. This NEVER lowers a budget (the hard model-cap
    clamp still applies later) and only engages for reasoning-capable models, so a normal
    model with a deliberately tiny budget is byte-for-byte unchanged."""
    floor = get_settings().reasoning_output_floor_tokens
    if floor <= 0:
        return
    is_reasoning = bool(capability_profile.get("supports_reasoning_effort")) or str(capability_profile.get("family") or "") == "reasoning"
    if not is_reasoning:
        return
    requested = payload.get("max_tokens")
    if not isinstance(requested, int) or requested <= 0 or requested >= floor:
        return
    payload["max_tokens"] = floor
    optimizations["reasoning_output_budget_metrics"] = {
        "status": "reserved",
        "requested_max_tokens": int(requested),
        "reserved_max_tokens": int(floor),
    }

def _intent_class(request: ChatRequest) -> str:
    prompt = request_prompt(request).lower()
    metadata = request.metadata or {}
    if str(metadata.get("context_kind") or "").lower() == "code":
        edit_terms = ("edit", "patch", "replace", "refactor", "fix", "update", "modify", "change")
        return "code_edit" if any(term in prompt for term in edit_terms) else "code_example"
    full_generation_terms = (
        "all details",
        "app",
        "backend",
        "build",
        "clone",
        "complete code",
        "complete html",
        "component",
        "comprehensive",
        "css",
        "dashboard",
        "detailed",
        "deep dive",
        "entire",
        "frontend",
        "full code",
        "full explanation",
        "full html",
        "full page",
        "html",
        "implement",
        "javascript",
        "landing page",
        "long form",
        "react",
        "shopify",
        "single file",
        "source code",
        "step by step",
        "typescript",
        "website",
        "write code",
    )
    if any(term in prompt for term in full_generation_terms):
        return "full_generation"
    code_terms = ("java code", "python code", "javascript code", "typescript code", "html", "css", "function", "class", "program")
    if any(term in prompt for term in code_terms):
        return "code_example"
    structured_terms = ("json", "csv", "table", "schema", "yaml", "xml")
    if any(term in prompt for term in structured_terms):
        return "structured_output"
    if _short_form_intent(request):
        return "short_answer"
    explanation_terms = ("explain", "how", "why", "walk me through", "describe")
    if any(term in prompt for term in explanation_terms):
        return "explanation"
    creative_terms = ("story", "poem", "copywrite", "ad copy", "creative")
    if any(term in prompt for term in creative_terms):
        return "creative"
    return "unknown"

def _protected_generation_intent(request: ChatRequest) -> bool:
    if _intent_class(request) in {"full_generation", "code_example", "code_edit"}:
        return True
    # Protect coding sessions even when the latest turn has no code keyword. Once the
    # conversation contains code, follow-ups ("add a feature", "now handle X") are generation
    # too and must not be reasoning-capped into a truncated answer.
    for message in request.messages:
        text = message.content if isinstance(message.content, str) else ""
        if "```" in text or "public class " in text or "import java" in text or "\ndef " in text or text.lstrip().startswith("def "):
            return True
    return False

def _short_form_intent(request: ChatRequest) -> bool:
    prompt = request_prompt(request).lower()
    short_terms = (
        "brief",
        "bullet",
        "classify",
        "concise",
        "extract",
        "headline",
        "in one paragraph",
        "key points",
        "list",
        "short",
        "summarize",
        "summary",
        "tl;dr",
        "title",
    )
    return any(term in prompt for term in short_terms)

def _allow_output_budget_shaping(request: ChatRequest) -> bool:
    if _protected_generation_intent(request):
        return False
    return _short_form_intent(request)

_DISTILL_IMPORTANT_RE = re.compile(
    r"\b("
    r"must|required|exactly|only|never|output|format|section|schema|json|csv|table|"
    r"risk|error|fail|failed|failure|latency|cost|token|invoice|customer|policy|"
    r"summary|summarize|question|answer|todo|next action|decision|constraint|metric|"
    r"p0|p1|p2|sev|sla|breach|refund|escalation|security|secret|key"
    r")\b",
    re.IGNORECASE,
)
# Bounded, possessive path segments ({1,256}+) so a long separator-less word-char run fails
# in O(256) per start instead of grabbing O(n) and catastrophically backtracking (the prior
# unbounded greedy form was an O(n^2) ReDoS that blocked the worker on large prompts). Real
# path segments are well under 256 chars, so genuine paths still match.
_DISTILL_FACT_RE = re.compile(
    r"https?://\S+|(?:[A-Za-z]:\\|/)?(?:[\w.-]{1,256}+[\\/])++[\w.-]{1,256}+|"
    r"\b\d{4}-\d{2}-\d{2}\b|\b\d+(?:\.\d+)?%?\b|[`\"'][^`\"']{2,80}[`\"']"
)

def _distill_terms(text: str) -> set[str]:
    stop = {
        "about",
        "after",
        "again",
        "also",
        "and",
        "are",
        "but",
        "can",
        "for",
        "from",
        "have",
        "into",
        "only",
        "over",
        "that",
        "the",
        "this",
        "with",
        "you",
        "your",
    }
    return {
        item
        for item in re.findall(r"[a-z][a-z0-9_-]{3,}", text.lower())
        if item not in stop and not item.isdigit()
    }

def _distill_units(text: str) -> list[str]:
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    if len(lines) >= 8:
        return lines
    parts = re.split(r"(?<=[.!?])\s+", text)
    units = [part.strip() for part in parts if part.strip()]
    if len(units) >= 8:
        return units
    paragraphs = re.split(r"\n\s*\n", text)
    return [part.strip() for part in paragraphs if part.strip()]

def _distill_signature(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value or "").lower()
    normalized = re.sub(r"\b\d+(?:\.\d+)?%?\b", "<num>", normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip()

def _distill_user_content(content: str, *, intent_class: str) -> tuple[str, dict[str, Any]]:
    original_tokens = approx_tokens(content)
    if original_tokens < 512 or intent_class in {"full_generation", "code_example", "code_edit", "creative"}:
        return content, {"status": "skipped", "reason": "not eligible", "original_tokens": original_tokens, "distilled_tokens": original_tokens, "tokens_saved": 0}
    units = _distill_units(content)
    if len(units) < 10:
        return content, {"status": "skipped", "reason": "too little separable context", "original_tokens": original_tokens, "distilled_tokens": original_tokens, "tokens_saved": 0}

    task_window = "\n".join(units[: min(8, len(units))])
    task_terms = _distill_terms(task_window)
    selected: list[tuple[int, str, int]] = []
    seen: dict[str, int] = {}
    duplicate_counts: dict[int, int] = {}
    tail_start = max(0, len(units) - 4)
    for index, unit in enumerate(units):
        signature = _distill_signature(unit)
        if signature in seen:
            duplicate_counts[seen[signature]] = duplicate_counts.get(seen[signature], 1) + 1
            continue
        unit_terms = _distill_terms(unit)
        overlap = len(task_terms & unit_terms)
        score = 0
        if index < 6:
            score += 8
        if index >= tail_start:
            score += 4
        if _DISTILL_IMPORTANT_RE.search(unit):
            score += 5
        if _DISTILL_FACT_RE.search(unit):
            score += 4
        if overlap:
            score += min(6, overlap)
        if len(unit) <= 220:
            score += 1
        if re.search(r"\b(noise|filler|low value|background repeated)\b", unit, re.IGNORECASE):
            score -= 5
        if score >= 5:
            seen[signature] = len(selected)
            selected.append((score, unit, index))

    if len(selected) < 8:
        selected_indexes = {index for _score, _unit, index in selected}
        for index, unit in enumerate(units[:8]):
            if index not in selected_indexes:
                selected.append((9, unit, index))
    max_units = 44 if original_tokens < 2500 else 72
    selected = sorted(sorted(selected, key=lambda item: (-item[0], item[2]))[:max_units], key=lambda item: item[2])
    retained: list[str] = []
    for selected_index, (_score, unit, _source_index) in enumerate(selected):
        repeats = duplicate_counts.get(selected_index, 1)
        retained.append(f"{unit} (repeated {repeats}x)" if repeats > 1 else unit)

    distilled = "\n".join(retained).strip()
    distilled_tokens = approx_tokens(distilled)
    saved = max(0, original_tokens - distilled_tokens)
    if saved < max(96, int(original_tokens * 0.18)):
        return content, {"status": "skipped", "reason": "below savings threshold", "original_tokens": original_tokens, "distilled_tokens": original_tokens, "tokens_saved": 0}
    return distilled, {
        "status": "optimized",
        "reason": "deterministic context proof",
        "original_tokens": original_tokens,
        "distilled_tokens": distilled_tokens,
        "tokens_saved": saved,
        "units_seen": len(units),
        "units_retained": len(retained),
    }

def _apply_context_distill(messages: list[dict[str, Any]], request: ChatRequest, optimizations: dict[str, Any], intent_class: str) -> list[dict[str, Any]]:
    if str(optimizations.get("triad_mode") or "") != "context_distill" or not bool(optimizations.get("context_distill")):
        optimizations["context_distill_metrics"] = {"status": "skipped", "tokens_saved": 0}
        return messages
    changed = False
    total_original = 0
    total_distilled = 0
    total_saved = 0
    units_seen = 0
    units_retained = 0
    distilled_messages: list[dict[str, Any]] = []
    for message in messages:
        item = dict(message)
        if str(item.get("role") or "") != "user":
            distilled_messages.append(item)
            continue
        content = _message_text_for_core(item)
        distilled, metrics = _distill_user_content(content, intent_class=intent_class)
        total_original += int(metrics.get("original_tokens") or approx_tokens(content))
        total_distilled += int(metrics.get("distilled_tokens") or approx_tokens(distilled))
        total_saved += int(metrics.get("tokens_saved") or 0)
        units_seen += int(metrics.get("units_seen") or 0)
        units_retained += int(metrics.get("units_retained") or 0)
        if metrics.get("status") == "optimized" and distilled != content:
            item["content"] = distilled
            changed = True
        distilled_messages.append(item)
    if not changed or total_saved <= 0:
        optimizations["context_distill_metrics"] = {"status": "skipped", "reason": "no eligible context", "tokens_saved": 0}
        if not any(bool(optimizations.get(key)) for key in ("response_cache", "semantic_reuse", "prefix_cache", "provider_cache_signals", "output_bound", "tool_result_cache", "gateway_slo_scheduler")):
            optimizations["triad_state"] = "no_opportunity"; optimizations["triad_mode"] = "passthrough"
            optimizations["triad_reason"] = "context distill had no safe token reduction"
        return messages
    optimizations["context_distill_metrics"] = {
        "status": "optimized",
        "reason": "deterministic context proof",
        "original_tokens": total_original,
        "distilled_tokens": total_distilled,
        "tokens_saved": total_saved,
        "units_seen": units_seen,
        "units_retained": units_retained,
    }
    optimizations["context_distill_status"] = "optimized"
    optimizations["context_tokens_saved"] = total_saved
    optimizations["projected_tokens_saved"] = max(int(optimizations.get("projected_tokens_saved") or 0), total_saved)
    projected_latency = int(optimizations.get("projected_latency_delta_ms") or 0)
    if projected_latency < 0:
        optimizations["latency_delta_ms"] = projected_latency
    return distilled_messages

def _metadata_rag_chunks(metadata: dict[str, Any]) -> list[dict[str, str]]:
    raw_candidates = []
    for key in ("retrieval_chunks", "rag_chunks", "context_chunks", "workspace_chunks"):
        value = metadata.get(key)
        if isinstance(value, list):
            raw_candidates.extend(value)
    for key in ("rag_context", "retrieval_context", "workspace_context"):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            raw_candidates.append(value)
    chunks: list[dict[str, str]] = []
    for index, item in enumerate(raw_candidates):
        if isinstance(item, str):
            text = item.strip()
            source = ""
            chunk_id = f"chunk-{index + 1}"
        elif isinstance(item, dict):
            text = str(item.get("text") or item.get("content") or item.get("body") or "").strip()
            source = str(item.get("source") or item.get("title") or item.get("url") or "").strip()
            chunk_id = str(item.get("id") or item.get("chunk_id") or f"chunk-{index + 1}").strip()
        else:
            continue
        if text:
            chunks.append({"id": chunk_id[:80], "source": source[:160], "text": text})
    return chunks

def _apply_rag_budget_controller(messages: list[dict[str, Any]], request: ChatRequest, optimizations: dict[str, Any], *, reranker_model: Any | None = None) -> list[dict[str, Any]]:
    metadata = request.metadata or {}
    chunks = _metadata_rag_chunks(metadata)
    before_chunks = len(chunks)
    before_tokens = sum(approx_tokens(item["text"]) for item in chunks)
    if not bool(optimizations.get("rag_budget_controller", True)):
        optimizations["rag_budget_metrics"] = {
            "status": "disabled",
            "chunks_before": before_chunks,
            "chunks_after": before_chunks,
            "tokens_before": before_tokens,
            "tokens_after": before_tokens,
            "tokens_saved": 0,
        }
        return messages
    if not chunks:
        optimizations["rag_budget_metrics"] = {
            "status": "skipped",
            "chunks_before": 0,
            "chunks_after": 0,
            "tokens_before": 0,
            "tokens_after": 0,
            "tokens_saved": 0,
        }
        return messages

    preset = str(optimizations.get("preset") or "balanced")
    default_chunks = 4 if preset in {"max_savings", "lowest_latency", "maximum"} else 8 if preset == "balanced" else 12
    default_budget = 900 if preset in {"max_savings", "maximum"} else 1000 if preset == "lowest_latency" else 1600 if preset == "balanced" else 2400
    max_chunks = max(1, min(int(metadata.get("rag_max_chunks") or default_chunks), 16))
    max_tokens = max(256, min(int(metadata.get("rag_token_budget") or default_budget), 12000))
    # Rerank chunks (RRF-fused BM25 + semantic-term ranking, MMR-diversified) before the
    # evidence-sketch step so selection sees the most relevant, least-redundant candidates first.
    # Gated by the env ceiling AND the per-org rag_reranker toggle; off => input order is kept and
    # the sketch falls back to query-term overlap. Runs from 2 chunks up (no 1-chunk no-op).
    reranker_mode = get_settings().rag_reranker_mode
    ranked = None
    if reranker_mode != "off" and bool(optimizations.get("rag_reranker", True)) and len(chunks) >= 2:
        from byte_rag import rerank_chunks
        # A promoted per-org learned model (R3) joins the fusion as the "learned" mode; otherwise the
        # configured lexical/hybrid mode runs. rerank_chunks ignores the model unless mode=="learned".
        eff_mode = "learned" if reranker_model is not None else reranker_mode
        if eff_mode == "cross_encoder" and not optimizations.get("rag_cross_encoder", True):
            eff_mode = "hybrid"  # org opted out of the R4 local cross-encoder; fall back to fused lexical+dense
        ranked, rerank_metrics = rerank_chunks(request_prompt(request), chunks, top_n=max_chunks * 2, mode=eff_mode, model=reranker_model)
        chunks = [r.chunk for r in ranked]
        optimizations["rag_reranker_metrics"] = rerank_metrics
    selected, sketch_metrics, sketch_text = build_evidence_sketch(
        chunks,
        request_prompt(request),
        max_chunks=max_chunks,
        max_tokens=max_tokens,
    )
    # R3 training telemetry: each reranked chunk's feature vector + whether it survived into the
    # evidence sketch. The finalize path turns "retained" into a label only when the answer passes
    # the quality gate (a retained-and-verified chunk == relevant). Plain JSON-safe dicts only.
    if ranked is not None:
        _selected_ids = {str(c.get("id")) for c in selected}
        optimizations["rag_reranker_trace"] = [
            {"features": r.signals.get("features") or {}, "retained": 1 if str(r.chunk.get("id")) in _selected_ids else 0}
            for r in ranked if r.signals.get("features")
        ]
    weak_coverage = float(sketch_metrics.get("coverage") or 0.0) < 0.18 and before_chunks > max_chunks
    after_tokens = int(sketch_metrics.get("tokens_after") or sum(approx_tokens(item["text"]) for item in selected))
    if len(selected) == before_chunks and after_tokens >= before_tokens:
        optimizations["rag_budget_metrics"] = {
            "status": "preserved" if weak_coverage else "skipped",
            "reason": "coverage guard" if weak_coverage else "within budget",
            "chunks_before": before_chunks,
            "chunks_after": before_chunks,
            "tokens_before": before_tokens,
            "tokens_after": before_tokens,
            "tokens_saved": 0,
            "coverage": float(sketch_metrics.get("coverage") or 0.0),
        }
        optimizations["evidence_sketch_metrics"] = {
            "status": "preserved" if weak_coverage else "skipped",
            "coverage": float(sketch_metrics.get("coverage") or 0.0),
            "tokens_saved": 0,
        }
        return messages

    budget_message = {
        "role": "system",
        "content": "Byte evidence sketch: answer only from the retained evidence below; preserve source IDs and state uncertainty when coverage is weak.\n\n"
        + sketch_text,
    }
    optimizations["rag_budget_metrics"] = {
        "status": "guarded" if weak_coverage else "optimized",
        "reason": "weak coverage preserved top evidence" if weak_coverage else "evidence sketch budget",
        "chunks_before": before_chunks,
        "chunks_after": len(selected),
        "tokens_before": before_tokens,
        "tokens_after": after_tokens,
        "tokens_saved": max(0, before_tokens - after_tokens),
        "coverage": float(sketch_metrics.get("coverage") or 0.0),
    }
    optimizations["evidence_sketch_metrics"] = {
        "status": optimizations["rag_budget_metrics"]["status"],
        "coverage": float(sketch_metrics.get("coverage") or 0.0),
        "tokens_saved": max(0, before_tokens - after_tokens),
    }
    if optimizations["rag_budget_metrics"]["tokens_saved"] > 0:
        optimizations["projected_tokens_saved"] = max(
            int(optimizations.get("projected_tokens_saved") or 0),
            int(optimizations["rag_budget_metrics"]["tokens_saved"]),
        )
    return [budget_message, *messages]

def _byte_output_contract_message(intent_class: str) -> str:
    base = "Byte output contract: answer in the requested shape, avoid filler, preserve required facts, and keep tables/code fenced cleanly."
    if intent_class == "full_generation":
        return base + " Return the complete requested artifact; do not shorten, omit sections, or stop early to save tokens."
    if intent_class in {"code_example", "code_edit"}:
        return base + " For code tasks, return the useful code or patch first, with minimal necessary notes and no duplicate variants unless requested."
    if intent_class == "short_answer":
        return base + " Keep the answer concise while preserving every required term and constraint."
    if intent_class == "structured_output":
        return base + " Preserve the requested structure and schema; avoid prose outside the structure unless requested."
    return base

def _is_agentic_tool_request(request: ChatRequest) -> bool:
    """True when this is a tool-bearing turn that lets the model decide which tool to call
    (tool_choice None/auto/none/required) and the agentic carve-out is enabled. Mirrors the
    tool-contract carve-out (services.py:9305) and the cascade-probe carve-out (services.py:12831)
    so the agentic carve-outs all key off the same condition.

    PREDICATE NOTE (BYTE-4): this request-level predicate INCLUDES ``"none"`` (a tools-present turn
    that the caller forced to text-only), because the payload-shaping carve-outs it guards
    (output-budget / cascade-probe) are safe to skip for any tools-bearing turn. The RUNTIME stream
    carve-out is deliberately STRICTER and uses ``_is_agentic_tool_payload`` ({None,auto,required},
    NO ``"none"``): with ``tool_choice:"none"`` the model emits PROSE only (no tool_calls block to
    protect), so the live interceptor must keep its full text-termination behaviour there -- never
    regressing the savings on a pure-text turn that merely happened to carry a tools list."""
    tools = request.tools if isinstance(request.tools, list) else []
    return bool(get_settings().agentic_tool_carveout_enabled) and bool(tools) and request.tool_choice in (None, "auto", "none", "required")


def _is_agentic_tool_payload(payload: dict[str, Any]) -> bool:
    """Payload-level twin of :func:`_is_agentic_tool_request` for the call sites that only have the
    prepared ``payload`` (the runtime stream interceptor + the payload-prep stop/structured carve-outs),
    not the original ``ChatRequest``.

    True when the payload hands the model a non-empty tools list AND lets the model decide which tool to
    call (``tool_choice`` is one of None / "auto" / "required"), with the agentic carve-out enabled. This
    is the contract a streamed tool-call turn must satisfy: the model MAY emit a tool_calls block that we
    must never tear down mid-arguments.

    DELIBERATELY EXCLUDES ``"none"`` (unlike the request predicate above) so a tools-present, text-only
    (``tool_choice:"none"``) turn keeps the full live interceptor behaviour -- it cannot emit a tool call,
    so suppressing the cancel there would only forfeit savings with no correctness benefit. A forced tool
    (``tool_choice`` is a dict naming one function) also keeps full behaviour: a single forced tool's JSON
    rides the separate tool_calls channel and never trips the text terminators anyway, and excluding it
    keeps the gate aligned with ``_apply_tool_contract`` (services.py:9898)."""
    if not bool(get_settings().agentic_tool_carveout_enabled):
        return False
    tools = payload.get("tools")
    if not isinstance(tools, list) or not tools:
        return False
    return payload.get("tool_choice") in (None, "auto", "required")


def _apply_output_budget_shaping(payload: dict[str, Any], request: ChatRequest, optimizations: dict[str, Any]) -> None:
    preset = str(optimizations.get("preset") or "balanced")
    # Agentic output-cap carve-out (1.pdf #1a): a tool-call turn streams structured tool-call JSON,
    # and the SAVINGS cap (160-1536 tokens) can truncate that JSON mid-argument and break the
    # contract. So skip the savings cap for an agentic request entirely -- correctness beats the token
    # saving here, mirroring the tool-contract / cascade-probe carve-outs. The BYTE-3 model HARD cap
    # still runs later (it only ever lowers an over-cap value, never below the tool JSON the model
    # needs), so this never removes the provider-rejection safety. Gated default-on.
    if _is_agentic_tool_request(request):
        optimizations["output_governor_metrics"] = {"status": "agentic_carve_out", "tokens_saved": 0}
        optimizations["output_budget_state"] = "agentic_carve_out"
        optimizations["output_contract_state"] = "agentic_carve_out"
        optimizations["output_contract_compiler_metrics"] = {"status": "agentic_carve_out", "tokens_saved": 0, "cap": 0}
        return
    governed, metrics = govern_output_payload(
        payload,
        prompt=request_prompt(request),
        intent_class=str(optimizations.get("intent_class") or _intent_class(request)),
        preset=preset,
        output_bound_enabled=bool(optimizations.get("output_bound", True)),
        compiler_enabled=bool(optimizations.get("output_contract_compiler", True)),
        has_response_format=isinstance(request.response_format, dict) and bool(request.response_format),
    )
    governed_payload = dict(governed)
    payload.clear()
    payload.update(governed_payload)
    status = str(metrics.get("status") or "skipped")
    legacy_state = "preserved" if status == "preserved_artifact" else "shaped" if status == "bounded" else status
    optimizations["output_governor_metrics"] = dict(metrics)
    optimizations["output_budget_state"] = legacy_state
    optimizations["output_contract_state"] = legacy_state
    if metrics.get("cap") is not None:
        optimizations["output_budget_cap"] = int(metrics.get("cap") or 0)
    if int(metrics.get("tokens_saved") or 0) > 0:
        optimizations["output_tokens_avoided"] = max(0, int(metrics.get("tokens_saved") or 0))
    optimizations["output_contract_compiler_metrics"] = {"status": status, "tokens_saved": int(metrics.get("tokens_saved") or 0), "cap": int(metrics.get("cap") or 0)}

def _passthrough_compression(messages: list[dict[str, str]], status: str = "disabled") -> dict[str, Any]:
    tokens = sum(approx_tokens(str(item.get("content") or "")) for item in messages)
    return {
        "profile_slug": "" if status == "disabled" else "default",
        "status": status,
        "original_tokens": tokens,
        "compressed_tokens": tokens,
        "compression_ratio": 1.0,
        "latency_ms": 0,
    }

def _passthrough_kv_cache(messages: list[dict[str, str]], status: str = "disabled") -> dict[str, Any]:
    tokens = sum(approx_tokens(str(item.get("content") or "")) for item in messages)
    return {
        "policy_slug": "",
        "status": status,
        "cache_mode": "disabled",
        "hit_tokens": 0,
        "exact_hit_tokens": 0,
        "semantic_hit_tokens": 0,
        "semantic_similarity": 0.0,
        "miss_tokens": tokens,
        "hit_rate": 0.0,
        "ttft_saved_ms": 0,
        "transfer_ms": 0,
        "chunk_count": 0,
        "context_reuse_state": status,
        "provider_cache_state": status,
        "cached_input_tokens": 0,
        "cache_savings_source": "disabled",
    }

def _message_text_for_core(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or ""))
        return "\n".join(part for part in parts if part)
    return str(content or "")

def _canonical_text(value: str) -> str:
    text_value = unicodedata.normalize("NFKC", value or "").lower()
    text_value = re.sub(r"https?://\S+", "<url>", text_value)
    text_value = re.sub(r"\b[0-9a-f]{16,}\b", "<hash>", text_value)
    text_value = re.sub(r"\s+", " ", text_value)
    return text_value.strip()

def _canonical_messages(messages: list[dict[str, Any]]) -> str:
    normalized = [
        {"role": str(item.get("role") or "user"), "content": _canonical_text(_message_text_for_core(item))}
        for item in messages
    ]
    return json.dumps(normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

def _semantic_risk_state_for_prompt(prompt: str, intent_class: str) -> str:
    canonical = _canonical_text(prompt)
    if intent_class == "full_generation":
        return "protected"
    if any(term in canonical for term in CACHE_COLLISION_TERMS):
        return "collision_rejected"
    if any(term in canonical for term in VOLATILE_CACHE_TERMS):
        return "volatile"
    if re.search(r"\b(not|never|without|except|exclude|avoid|instead of)\b", canonical):
        return "strict_match_only"
    return "eligible"

def _stamp_retired_context_stages(optimizations: dict[str, Any]) -> None:
    """Static evidence stamps for the retired context stages (dictionary compression, deep
    context, code-context optimizer). The stages are force-disabled by RETIRED_OPTIMIZATION_KEYS,
    so their only live behaviour was writing these disabled metrics; the stamps keep the request
    detail payload, the proof cards, and the audit contracts identical without paying the retired
    stages' per-request scans."""
    optimizations["dictionary_compression_metrics"] = {
        "status": "disabled",
        "tokens_saved": 0,
        "original_tokens": 0,
        "optimized_tokens": 0,
    }
    optimizations["deep_context_metrics"] = {
        "status": "disabled",
        "reason": "disabled",
        "tokens_saved": 0,
        "original_tokens": 0,
        "optimized_tokens": 0,
        "deep_context_status": "disabled",
        "deep_context_chunks_scanned": 0,
        "deep_context_chunks_selected": 0,
        "deep_context_tokens_saved": 0,
        "deep_context_manifest_tokens": 0,
        "deep_context_reason": "disabled",
    }
    optimizations["code_context_optimizer_metrics"] = {
        "status": "disabled",
        "reason": "disabled",
        "original_tokens": 0,
        "optimized_tokens": 0,
        "tokens_saved": 0,
        "latency_ms": 0,
    }

def _compression_should_run(messages: list[dict[str, Any]], request: ChatRequest, optimizations: dict[str, Any]) -> tuple[bool, str]:
    if not bool(optimizations.get("compression", True)):
        return False, "disabled"
    original_tokens = sum(approx_tokens(_message_text_for_core(item)) for item in messages)
    intent_class = str(optimizations.get("intent_class") or _intent_class(request))
    if intent_class == "full_generation" and original_tokens < 512:
        return False, "protected"
    if original_tokens < 128:
        return False, "break_even_skipped"
    repeated_terms = 0
    seen: set[str] = set()
    for item in messages:
        for term in semantic_terms(_message_text_for_core(item), limit=256):
            if term in seen:
                repeated_terms += 1
            seen.add(term)
    predicted_saving = int(original_tokens * (0.18 if repeated_terms >= 12 else 0.08))
    preprocessing_budget = max(24, int(original_tokens * 0.04))
    if predicted_saving <= preprocessing_budget and original_tokens < 384:
        return False, "break_even_skipped"
    return True, "eligible"

def _response_cache_key(alias: str, model_ref: str, adapter_profile: str, messages: list[dict[str, Any]], request: ChatRequest) -> str:
    generation = {
        "alias": alias,
        "model_ref": model_ref,
        "adapter_profile": adapter_profile,
        "messages": _canonical_messages(messages),
        "temperature": request.temperature,
        "top_p": request.top_p,
        "max_tokens": request.max_tokens,
        "stop": request.stop,
        "response_format": request.response_format,
    }
    return hashlib.sha256(json.dumps(generation, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")).hexdigest()

def _response_reuse_allowed(request: ChatRequest, optimizations: dict[str, Any], surface: str) -> tuple[bool, str]:
    if not bool(optimizations.get("verified_reuse", True)) or not bool(optimizations.get("response_cache", True)) or getattr(getattr(request, "optimization_overrides", None), "response_cache", None) is False or getattr(getattr(request, "optimization_overrides", None), "verified_reuse", None) is False:
        return False, "verified reuse disabled"
    if "direct" in surface:
        return False, "direct baseline"
    if request.tools or request.tool_choice:
        return False, "tools require a provider call"
    if _tool_result_items(request):
        return False, "tool results require the tool-result cache path"
    try:
        if request.temperature is not None and float(request.temperature) > 0.35:
            return False, "temperature too high"
    except (TypeError, ValueError):
        return False, "temperature invalid"
    prompt = _canonical_text(request_prompt(request))
    if not prompt or len(prompt) < 24:
        return False, "prompt too short"
    if any(term in prompt for term in CACHE_COLLISION_TERMS):
        return False, "cache collision risk"
    if any(term in prompt for term in VOLATILE_CACHE_TERMS):
        return False, "fresh answer required"
    if str((request.metadata or {}).get("cache") or "").lower() in {"off", "false", "0"}:
        return False, "request disabled cache"
    return True, "eligible"

async def _early_exact_reuse_probe(
    session: AsyncSession,
    *,
    org_id: int,
    alias: ByteAlias,
    model_ref: str,
    adapter_profile: str,
    request: ChatRequest,
    messages: list[dict[str, Any]],
    optimizations: dict[str, Any],
    surface: str,
    context_kind: str,
) -> bool:
    """Fast-path probe: True when an exact, reusable cache row exists for this request AND the
    skipped preflight stages are provably no-ops for it, so prepare_chat_payload can return a
    minimal payload immediately. The serve itself still happens in _lookup_response_reuse (which
    re-reads the same row and increments reuse_count), so served bytes are identical -- the fast
    path only removes preflight work that cannot influence a cache-served answer.

    Admission is deliberately conservative so the equivalence is provable, not probable:
    no retrieval chunks, non-code context, prompt below every distill floor, and no session-memory
    injection candidate -- the only preflight stages that mutate the contract-relevant messages.
    """
    if not get_settings().fast_exact_path_enabled:
        return False
    allowed, _reason = _response_reuse_allowed(request, optimizations, surface)
    if not allowed:
        return False
    if context_kind == "code" or _metadata_rag_chunks(request.metadata or {}):
        return False
    if sum(approx_tokens(_message_text_for_core(item)) for item in messages) >= 420:
        return False
    if bool(optimizations.get("session_memory", True)) and _memory_scope_candidates(request, alias.alias):
        return False
    # Work-graph orgs track claim fingerprints and section reuse on every request, including
    # cache-served ones; the fast path would skip that bookkeeping, so it defers to the full path.
    if bool(optimizations.get("work_graph")) or bool(optimizations.get("claim_level_cascade")):
        return False
    cache_key = _response_cache_key(alias.alias, model_ref, adapter_profile, messages, request)
    row = (
        await session.execute(
            select(ByteCacheEntry)
            .where(ByteCacheEntry.org_id == org_id)
            .where(ByteCacheEntry.alias == alias.alias)
            .where(ByteCacheEntry.cache_key == cache_key)
            .order_by(ByteCacheEntry.id.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
    if not response_cache_entry_reusable(row, datetime.now(UTC)) or bool(getattr(row, "speculative", False)):
        return False
    optimizations["fast_exact_path"] = "hit"
    return True

def byte_quality_gate_v2(
    *,
    request: ChatRequest,
    content: str,
    intent_class: str,
    status: str,
    finish_reason: str,
    required_terms_preserved: bool,
    enabled: bool,
    verification_results: list | None = None,
    tool_calls: list | None = None,
) -> dict[str, Any]:
    if not enabled:
        return {"state": "not_measured", "score": 0.0, "reasons": ["quality gate disabled"]}
    if status != "ok":
        return {"state": "failed_guard", "score": 0.0, "reasons": ["provider request failed"]}
    if not content.strip():
        # A tool-call turn legitimately carries no text: the model's whole answer is the
        # tool_calls block (finish_reason tool_calls). That is a pass, never an empty-output
        # failure - failing it here made the non-stream path drop the tool call entirely.
        if tool_calls:
            return {"state": "quality_held", "score": 0.94, "reasons": ["tool call response"]}
        return {"state": "failed_guard", "score": 0.0, "reasons": ["empty output"]}
    if finish_reason in {"length", "max_tokens", "max_output_tokens"}:
        return {"state": "review", "score": 0.45, "reasons": ["provider stopped on token limit"]}
    response_format = request.response_format if isinstance(request.response_format, dict) else {}
    if str(response_format.get("type") or "") == "json_object":
        try:
            json.loads(content)
        except Exception:
            return {"state": "failed_guard", "score": 0.2, "reasons": ["invalid json object"]}
    if not required_terms_preserved:
        return {"state": "failed_guard", "score": 0.35, "reasons": ["required terms or requested structure missing"]}
    score = 0.94
    reasons = ["deterministic guard passed"]
    if _protected_generation_intent(request):
        reasons.append("complete generation protected")
        score = 0.96
    if verification_results:
        failed = [r for r in verification_results if not r.passed]
        if failed:
            typed_failures = [dict(f) for r in failed for f in (getattr(r, "failures", None) or []) if isinstance(f, dict)]
            return {
                "state": "failed_verification",
                "score": max(0.1, 0.5 - 0.1 * len(failed)),
                "reasons": [f"verifier:{r.verifier_type}:claim:{r.claim_id}" for r in failed],
                "verification_failures": typed_failures,
            }
        reasons.append(f"verification passed ({len(verification_results)} claims)")
        score = min(1.0, score + 0.02)
    return {"state": "quality_held", "score": score, "reasons": reasons}


def evaluate_answer_quality(
    *,
    request: ChatRequest,
    content: str,
    intent_class: str = "",
    output_contract: str = "",
) -> dict[str, Any]:
    """Run Byte's REAL deterministic verifier + quality gate on ``content`` and return the verdict.

    The offline dominance benchmark and the online two-lane compare both call this so a lane's
    "accuracy" is the verdict of the SAME verifier that gates production — measured, not a proxy
    term/shape score. Pure + synchronous (no DB, no provider call); safe to run on either lane's
    text. A verifier crash degrades to ``review`` (never a silent perfect score), mirroring the
    production no-silent-pass rule.
    """
    intent = intent_class or _intent_class(request)
    contract = output_contract or str((request.metadata or {}).get("output_contract") or "")
    if not content.strip():
        return {"state": "failed_guard", "score": 0.0, "passed": False, "verified": False, "verifier_failed": False, "failures": []}
    try:
        claims = _work_claims_for_response(request=request, optimizations={}, output_content=content, intent_class=intent)
        results = _verify_work_claims(request=request, claims=claims, output_content=content, intent_class=intent, output_contract=contract)
    except Exception:
        return {"state": "review", "score": 0.5, "passed": False, "verified": False, "verifier_failed": True, "failures": []}
    required_terms_preserved = _required_terms_preserved(request, content, intent)
    gate = byte_quality_gate_v2(
        request=request, content=content, intent_class=intent, status="ok", finish_reason="stop",
        required_terms_preserved=required_terms_preserved, enabled=True, verification_results=results,
    )
    state = str(gate.get("state") or "")
    failed = [r for r in (results or []) if not bool(getattr(r, "passed", True))]
    return {
        "state": state,
        "score": float(gate.get("score") or 0.0),
        "passed": state == "quality_held",
        "verified": bool(results),
        "verifier_failed": bool(failed),
        "failures": list(gate.get("verification_failures") or []),
    }


async def _learned_minimal_budget(session: AsyncSession, org_id: int, doc_type: str, interaction_class: str) -> tuple[float, float]:
    row = (await session.execute(
        select(ByteAttachmentBudget).where(
            ByteAttachmentBudget.org_id == org_id,
            ByteAttachmentBudget.doc_type == doc_type,
            ByteAttachmentBudget.interaction_class == interaction_class,
        )
    )).scalar_one_or_none()
    return (float(row.budget_ratio), float(row.floor_ratio)) if row else (0.13, 0.06)


async def _update_minimal_budget(session: AsyncSession, org_id: int, doc_type: str, interaction_class: str, *, escalated: bool) -> None:
    row = (await session.execute(
        select(ByteAttachmentBudget).where(
            ByteAttachmentBudget.org_id == org_id,
            ByteAttachmentBudget.doc_type == doc_type,
            ByteAttachmentBudget.interaction_class == interaction_class,
        )
    )).scalar_one_or_none()
    if row is None:
        row = ByteAttachmentBudget(
            org_id=org_id, doc_type=doc_type, interaction_class=interaction_class,
            budget_ratio=0.13, floor_ratio=0.06,
        )
        session.add(row)
    row.sample_count = int(row.sample_count or 0) + 1
    current = float(row.budget_ratio or 0.13)
    floor = float(row.floor_ratio or 0.06)
    if escalated:
        row.budget_ratio = min(0.30, current + 0.03)
    else:
        row.budget_ratio = max(floor, current - 0.005)
    row.updated_at = datetime.now(tz=UTC)


async def _learned_cache_threshold(session: AsyncSession, org_id: int, intent_class: str, risk_state: str) -> tuple[float, float]:
    if risk_state == "strict_match_only":
        return 0.94, 0.25
    row = (await session.execute(select(ByteCacheThreshold).where(ByteCacheThreshold.org_id == org_id, ByteCacheThreshold.intent_class == intent_class, ByteCacheThreshold.risk_state == risk_state))).scalar_one_or_none()
    return (float(row.threshold), float(row.token_delta_cap)) if row else (0.88, 0.35)

async def _update_cache_threshold(session: AsyncSession, org_id: int, intent_class: str, risk_state: str, *, quality_passed: bool) -> None:
    if risk_state == "strict_match_only":
        return
    row = (await session.execute(select(ByteCacheThreshold).where(ByteCacheThreshold.org_id == org_id, ByteCacheThreshold.intent_class == intent_class, ByteCacheThreshold.risk_state == risk_state))).scalar_one_or_none()
    if row is None:
        row = ByteCacheThreshold(org_id=org_id, intent_class=intent_class, risk_state=risk_state, threshold=0.88, token_delta_cap=0.35)
        session.add(row)
    row.sample_count = int(row.sample_count or 0) + 1
    current_threshold = float(row.threshold or 0.88)
    current_delta = float(row.token_delta_cap or 0.35)
    if quality_passed:
        row.threshold = max(0.72, current_threshold - 0.005)
        row.token_delta_cap = min(0.50, current_delta + 0.005)
    else:
        row.threshold = min(0.96, current_threshold + 0.02)
        row.token_delta_cap = max(0.20, current_delta - 0.01)
    row.updated_at = datetime.now(tz=UTC)

def _salvage_policy(optimizations: dict[str, Any]) -> SalvagePolicy:
    settings = get_settings()
    return SalvagePolicy(
        mode=settings.salvage_mode if settings.salvage_mode in {"off", "shadow", "active"} else "shadow",
        org_enabled=bool(optimizations.get("answer_salvage", True)),
        similarity_floor=settings.salvage_similarity_floor,
        min_draft_tokens=settings.salvage_min_draft_tokens,
        max_draft_tokens=settings.salvage_max_draft_tokens,
        patch_budget_ratio=settings.salvage_patch_budget_ratio,
    )

async def _load_salvage_stats(session: AsyncSession, org_id: int, scope: str) -> SalvageStats:
    try:
        row = (
            await session.execute(
                select(ByteSalvageStat)
                .where(ByteSalvageStat.org_id == org_id)
                .where(ByteSalvageStat.scope == scope)
                .limit(1)
            )
        ).scalar_one_or_none()
    except Exception:
        return SalvageStats()
    return SalvageStats.deserialize(row.stats_json if row is not None else None)

async def _persist_salvage_stats(session: AsyncSession, org_id: int, scope: str, stats: SalvageStats) -> None:
    """Best-effort upsert; a stats write must never fail the request."""
    try:
        row = (
            await session.execute(
                select(ByteSalvageStat)
                .where(ByteSalvageStat.org_id == org_id)
                .where(ByteSalvageStat.scope == scope)
                .limit(1)
            )
        ).scalar_one_or_none()
        if row is None:
            row = ByteSalvageStat(org_id=org_id, scope=scope, stats_json=stats.serialize())
            async with session.begin_nested():
                session.add(row)
                await session.flush()
        else:
            row.stats_json = stats.serialize()
    except Exception:
        return

def _salvage_json_mode(request: ChatRequest, draft: str) -> bool:
    response_format = request.response_format if isinstance(request.response_format, dict) else {}
    if str(response_format.get("type") or "") in {"json_object", "json_schema"}:
        return True
    stripped = draft.lstrip()
    return stripped.startswith("{") or stripped.startswith("[")

async def _salvage_verdict_lane(session: AsyncSession, org_id: int, alias: ByteAlias) -> tuple[ByteAlias, dict[str, Any] | None]:
    """The cheapest lane trusted to run a salvage verdict. When the org's auto pair is ready,
    the EFFICIENCY alias verifies drafts — the same trust model the verified cascade already
    grants it for whole answers, with the deterministic verifier still gating the result. No
    pair (or any failure) keeps the request's own alias: never-worse."""
    try:
        pair = await auto_pair_status(session, org_id)
        eff = pair.get("efficiency_alias") if pair.get("ready") else None
        if eff is not None and eff.alias != alias.alias:
            endpoint = await session.get(ByteEndpoint, int(eff.endpoint_id))
            if endpoint is not None:
                return eff, {
                    "endpoint_url": decrypt_text(endpoint.endpoint_cipher),
                    "secret_key": decrypt_text(endpoint.secret_cipher),
                    "model_ref": decrypt_text(eff.model_cipher),
                    "adapter_profile": _normalize_native_adapter(endpoint.adapter_profile),
                }
    except Exception:
        pass
    return alias, None

async def _attempt_salvage(
    session: AsyncSession,
    *,
    org_id: int,
    alias: ByteAlias,
    payload: dict[str, Any],
    request: ChatRequest,
    optimizations: dict[str, Any],
    draft: str,
    draft_source: str,
    similarity: float | None,
    semantic_veto: bool = False,
    scope_prefix: str = "",
) -> tuple[str, dict[str, Any], ByteAlias] | None:
    """Run one verified draft-transmutation attempt. Returns (content, telemetry, billed_alias)
    on an accepted salvage (telemetry is the REAL provider usage of the salvage call, billed at
    the verdict lane that ran it), or None when the attempt
    was skipped, shadowed, or failed -- in which case the caller proceeds down today's path and
    any spent attempt tokens are left in optimizations['salvage_pending_extra'] for honest
    extra-cost accounting on the fallback call."""
    policy = _salvage_policy(optimizations)
    intent_class = str(optimizations.get("intent_class") or _intent_class(request))
    draft_tokens = approx_tokens(draft)
    prompt_tokens = sum(approx_tokens(_message_text_for_core(item)) for item in payload.get("messages", []) if isinstance(item, dict))
    scope = f"{scope_prefix}{intent_class}" if scope_prefix else intent_class
    stats = await _load_salvage_stats(session, org_id, scope)
    verdict_alias, verdict_route = (alias, None) if scope_prefix else await _salvage_verdict_lane(session, org_id, alias)
    # EV prices BOTH sides at the lane that would actually run them: the verdict call bills at the
    # verdict lane's prices, and the regen counterfactual is what THIS stack would otherwise pay —
    # the efficiency lane too when the verified cascade is ready (it would accept the regen there).
    ev = salvage_expected_value(
        draft_tokens=draft_tokens,
        prompt_tokens=prompt_tokens,
        input_price_per_million=float(verdict_alias.input_price_per_million or 0.0),
        output_price_per_million=float(verdict_alias.output_price_per_million or 0.0),
        p_accept=stats.ewma_accept,
        expected_patch_ratio=stats.ewma_patch_ratio,
    )
    has_tools = bool(request.tools or request.tool_choice or _tool_result_items(request))
    admitted, reason = should_attempt_salvage(
        policy=policy,
        draft_tokens=draft_tokens,
        similarity=similarity,
        intent_protected=_protected_generation_intent(request) or intent_class == "full_generation",
        has_tools=has_tools,
        semantic_veto=semantic_veto,
        ev_usd=float(ev["ev_usd"]),
    )
    optimizations["salvage_metrics"] = {
        "draft_source": draft_source,
        "draft_tokens": draft_tokens,
        "similarity": round(float(similarity), 4) if similarity is not None else None,
        "scope": scope,
        "admission": reason,
        "ev_usd": ev["ev_usd"],
        "p_accept": round(stats.ewma_accept, 4),
        "expected_patch_ratio": round(stats.ewma_patch_ratio, 4),
        "policy": policy.as_dict(),
    }
    if not admitted:
        optimizations["salvage_state"] = f"skipped_{reason}"
        return None
    if not policy.active:
        optimizations["salvage_state"] = "shadow_would_attempt"
        return None
    json_mode = _salvage_json_mode(request, draft)
    salvage_payload = {key: value for key, value in payload.items() if key not in {"tools", "tool_choice", "response_format", "prediction", "stream"}}
    if verdict_route is not None:
        salvage_payload.update(verdict_route)
        optimizations["salvage_metrics"]["verdict_alias"] = verdict_alias.alias
    salvage_payload["messages"] = build_salvage_messages(payload.get("messages") or [], draft, json_mode=json_mode)
    capability = dict(optimizations.get("model_capability_profile") or {})
    salvage_payload["max_tokens"] = salvage_call_max_tokens(draft_tokens, model_output_cap=int(capability.get("max_output_tokens") or 0))
    salvage_payload["temperature"] = 0
    started = time.perf_counter()
    try:
        result = await native_complete(salvage_payload, get_settings().request_timeout_seconds)
    except Exception:
        # Provider-side failure: not evidence about the draft; no stats update, no extra-cost
        # entry (nothing was billed on a transport failure we can observe).
        optimizations["salvage_state"] = "fallback_provider_error"
        return None
    usage = dict(result.usage or {})
    salvage_ms = int((time.perf_counter() - started) * 1000)
    tokens_in = int(usage_count(usage, "prompt_tokens", "input_tokens", "tokens_in") or 0)
    tokens_out = int(usage_count(usage, "completion_tokens", "output_tokens", "tokens_out") or 0)
    finish_reason = str(result.finish_reason or "")
    verdict = parse_salvage_response(result.content or "")
    final_content = ""
    state = ""
    if verdict.verdict == VERDICT_VALID:
        final_content, state = draft, "accepted_valid"
    elif verdict.verdict == VERDICT_PATCH:
        patched = apply_salvage_ops(draft, verdict.ops)
        if patched is not None:
            final_content, state = patched, "accepted_patched"
        else:
            state = "fallback_patch_apply_failed"
    elif verdict.verdict == VERDICT_REWRITE and finish_reason.lower() not in {"length", "max_tokens", "max_output_tokens"}:
        final_content, state = verdict.rewrite_content, "rewrite_inline"
    else:
        state = f"fallback_{verdict.verdict}"
    if final_content.strip():
        verified = _required_terms_preserved(request, final_content, intent_class)
        if verified:
            try:
                verified = bool(evaluate_answer_quality(request=request, content=final_content, intent_class=intent_class).get("passed"))
            except Exception:
                verified = True  # verifier crash must not veto; the downstream gates still run
        if not verified:
            state = "fallback_verifier_veto"
            final_content = ""
    accepted = state in {"accepted_valid", "accepted_patched"}
    if state != "fallback_provider_error":
        patch_ratio = (tokens_out / draft_tokens) if accepted and draft_tokens > 0 else None
        stats.observe(accepted=accepted, patch_ratio=patch_ratio)
        await _persist_salvage_stats(session, org_id, scope, stats)
    optimizations["salvage_state"] = state
    optimizations["salvage_metrics"] = {
        **dict(optimizations.get("salvage_metrics") or {}),
        "verdict": verdict.verdict,
        "verdict_reason": verdict.reason,
        "patch_ops": len(verdict.ops),
        "salvage_ms": salvage_ms,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "state": state,
    }
    if not final_content.strip():
        # The attempt is sunk cost; leave it for the fallback call's honest extra-cost accounting.
        optimizations["salvage_pending_extra"] = {"tokens_in": tokens_in, "tokens_out": tokens_out}
        return None
    if accepted:
        optimizations["output_tokens_avoided"] = max(0, draft_tokens - tokens_out) + int(optimizations.get("output_tokens_avoided") or 0)
    optimizations["decision_reason"] = f"salvage {state} ({draft_source})"
    telemetry = dict(usage)
    telemetry["finish_reason"] = finish_reason or "stop"
    return final_content, telemetry, verdict_alias

async def _merge_salvage_extra_cost(session: AsyncSession, *, alias: ByteAlias, telemetry: dict[str, Any] | None, optimizations: dict[str, Any]) -> None:
    """Fold a failed salvage attempt's spend into the fallback call's telemetry so the ledger
    books the attempt instead of hiding it (mirrors the cascade-escalation pattern)."""
    pending = optimizations.pop("salvage_pending_extra", None)
    if not pending or not isinstance(telemetry, dict):
        return
    try:
        tokens_in = int(pending.get("tokens_in") or 0)
        tokens_out = int(pending.get("tokens_out") or 0)
        quote = await billing_quote_for_alias(session, tokens_in, tokens_out, alias)
        telemetry["byte_extra_cost_usd"] = float(telemetry.get("byte_extra_cost_usd") or 0.0) + float(quote.get("cost_usd") or 0.0)
        telemetry["byte_extra_tokens_in"] = int(telemetry.get("byte_extra_tokens_in") or 0) + tokens_in
        telemetry["byte_extra_tokens_out"] = int(telemetry.get("byte_extra_tokens_out") or 0) + tokens_out
    except Exception:
        return


def _response_reuse_first_credit(skipped_cost_usd: float, reuse_count: Any) -> float:
    """The amortized full-response reuse credit (L11/D3). Pure.

    The full avoided provider cost is credited ONCE per stored answer — on the first reuse of a
    lane that carries a real per-answer counter (``reuse_count`` present and <= 1) — and 0 on every
    later reuse, so the cumulative credit telescopes to exactly one avoided cost. A lane that
    carries NO counter (``reuse_count`` is None: the session-replay lane) cannot prove "first
    reuse", so it takes NO credit: its absent counter used to coerce to 0 and book the FULL
    avoided cost on every repeat, minting unbounded phantom savings into the value-share rider."""
    if reuse_count is None:
        return 0.0
    try:
        count = int(reuse_count)
    except (TypeError, ValueError):
        return 0.0
    return float(skipped_cost_usd) if count <= 1 else 0.0


def _merge_cascade_probe_extra_cost(telemetry: dict[str, Any] | None, optimizations: dict[str, Any]) -> None:
    """Fold a REJECTED cascade probe's spend into the strong call's telemetry (E11).

    A cost-mode reject used to discard result.usage entirely: the cheap probe ran, the provider
    billed it, and the ledger never saw it — savings overstated by one cheap call per reject. The
    reject site stashes the probe tokens AND the probe-alias quote (priced at the PROBE alias's
    rates, mirroring the escalation path), so this fold is pure arithmetic. Mirrors the
    salvage_pending_extra pattern; pops the stash so it books exactly once."""
    pending = optimizations.pop("cascade_pending_extra", None)
    if not pending or not isinstance(telemetry, dict):
        return
    try:
        telemetry["byte_extra_cost_usd"] = float(telemetry.get("byte_extra_cost_usd") or 0.0) + float(pending.get("cost_usd") or 0.0)
        telemetry["byte_extra_tokens_in"] = int(telemetry.get("byte_extra_tokens_in") or 0) + int(pending.get("tokens_in") or 0)
        telemetry["byte_extra_tokens_out"] = int(telemetry.get("byte_extra_tokens_out") or 0) + int(pending.get("tokens_out") or 0)
    except Exception:
        return

_TRAJECTORY_INDEX: dict[str, TrajectoryState] = {}
_TRAJECTORY_LINKS: dict[str, str] = {}

def _sentinel_policy(optimizations: dict[str, Any]) -> SentinelPolicy:
    settings = get_settings()
    return SentinelPolicy(
        mode=settings.loop_sentinel_mode if settings.loop_sentinel_mode in {"off", "shadow", "active"} else "shadow",
        org_enabled=bool(optimizations.get("loop_sentinel", True)),
        cycle_threshold=settings.loop_sentinel_cycle_threshold,
        error_streak_threshold=settings.loop_sentinel_error_streak,
        episode_budget_tokens=settings.loop_sentinel_episode_budget_tokens,
    )

def _resolve_trajectory(request: ChatRequest, messages: list[dict[str, Any]]) -> TrajectoryState | None:
    """Reconstruct the agentic trajectory this request belongs to: an explicit session id from
    the harness (the Byte CLI sends one) or, with no client change, prefix-linking — each agent
    turn extends the prior transcript, so probing a few prefix hashes finds the parent."""
    scope = trajectory_scope(request.metadata)
    if scope:
        trajectory_id = f"scope:{scope}"
    else:
        trajectory_id = ""
        for candidate in link_candidates(messages):
            linked = _TRAJECTORY_LINKS.get(candidate)
            if linked:
                trajectory_id = linked
                break
        if not trajectory_id:
            # Only tool-bearing transcripts start a trajectory implicitly; plain chat without a
            # session id stays untracked (no value, no memory growth).
            if not any(isinstance(m, dict) and (str(m.get("role")) == "tool" or m.get("tool_call_id")) for m in messages):
                return None
            trajectory_id = f"link:{register_key(messages)}"
    state = _TRAJECTORY_INDEX.get(trajectory_id)
    if state is None:
        state = TrajectoryState(trajectory_id=trajectory_id)
        _TRAJECTORY_INDEX[trajectory_id] = state
        prune_registry(_TRAJECTORY_INDEX)
    return state

def _sentinel_observe_turn(
    state: TrajectoryState | None,
    *,
    messages: list[dict[str, Any]],
    telemetry: dict[str, Any] | None,
    optimizations: dict[str, Any],
) -> None:
    """Fold the completed turn into the trajectory and register the link key the NEXT turn's
    transcript will probe. Best-effort; never raises."""
    if state is None:
        return
    try:
        tokens = int(usage_count(telemetry, "prompt_tokens", "input_tokens", "tokens_in") or 0) + int(
            usage_count(telemetry, "completion_tokens", "output_tokens", "tokens_out") or 0
        )
        emitted = telemetry.get("tool_calls") if isinstance(telemetry, dict) else None
        update_state(state, messages=messages, emitted_tool_calls=emitted if isinstance(emitted, list) else [], tokens_spent=tokens)
        _TRAJECTORY_LINKS[register_key(messages)] = state.trajectory_id
        prune_registry(_TRAJECTORY_LINKS)
        optimizations["loop_sentinel_turns"] = state.turns
    except Exception:
        return

def _apply_loop_sentinel(
    request: ChatRequest,
    messages: list[dict[str, Any]],
    optimizations: dict[str, Any],
) -> tuple[TrajectoryState | None, list[dict[str, Any]]]:
    """Prepare-side sentinel: resolve the trajectory, detect loop-health findings, and apply the
    non-destructive ladder — L0 stamp (shadow), L1 one compact SUFFIX advisory (active; never
    touches the cache-stable prefix), L2 mark the episode stuck so the cheap-first cascade holds
    strong for the turn. Returns (state, possibly-extended messages)."""
    policy = _sentinel_policy(optimizations)
    if not policy.engaged:
        return None, messages
    state = _resolve_trajectory(request, messages)
    if state is None:
        return None, messages
    findings = detect_findings(state, policy)
    turn_class = classify_turn(messages)
    optimizations["loop_sentinel_trace"] = {
        "trajectory_id": state.trajectory_id,
        "turns": state.turns,
        "tokens_spent": state.tokens_spent,
        "turn_class": turn_class,
        "findings": [{"kind": f.kind, "detail": f.detail, "count": f.count} for f in findings],
        "policy": policy.as_dict(),
        "mode": policy.mode,
    }
    if findings:
        optimizations["loop_sentinel_stuck"] = True
        advisory = advisory_text(findings)
        if policy.active and advisory and state.advisories_sent < 2:
            state.advisories_sent += 1
            optimizations["loop_sentinel_advisory"] = advisory
            return state, [*messages, {"role": "system", "content": advisory}]
    return state, messages

_EXCHANGE_SETTINGS_VERSION: dict[int, int] = {}

def _exchange_policy(optimizations: dict[str, Any]) -> ExchangePolicy:
    settings = get_settings()
    return ExchangePolicy(
        mode=settings.exchange_mode if settings.exchange_mode in {"off", "shadow", "active"} else "shadow",
        org_enabled=bool(optimizations.get("exchange_composer", True)),
        plan_ttl_seconds=settings.exchange_plan_ttl_seconds,
        latency_budget_ms=settings.exchange_latency_budget_ms,
    )

def _exchange_settings_version(org_id: int) -> int:
    return int(_EXCHANGE_SETTINGS_VERSION.get(int(org_id), 0))

def _bump_exchange_settings_version(org_id: int) -> None:
    _EXCHANGE_SETTINGS_VERSION[int(org_id)] = _exchange_settings_version(org_id) + 1

async def _exchange_outcomes_for(session: AsyncSession, org_id: int, work_class_hash: str) -> dict[str, dict[str, Any]]:
    if not work_class_hash:
        return {}
    try:
        result = await session.execute(
            select(ByteExchangeOutcome)
            .where(ByteExchangeOutcome.org_id == org_id)
            .where(ByteExchangeOutcome.work_class_hash == work_class_hash)
        )
        return {
            str(row.action_key): {
                "samples": int(row.samples or 0),
                "ewma_tokens_saved": float(row.ewma_tokens_saved or 0.0),
                "ewma_latency_ms": float(row.ewma_latency_ms or 0.0),
                "regressions": int(row.regressions or 0),
            }
            for row in result.scalars()
        }
    except Exception:
        return {}

async def _exchange_record_outcomes(
    session: AsyncSession,
    org_id: int,
    work_class_hash: str,
    measured: dict[str, int],
    *,
    regression: bool,
) -> None:
    """Fold realized per-action token savings back into the exchange's bid calibration."""
    if not work_class_hash:
        return
    for action_key, tokens_saved in measured.items():
        try:
            row = (
                await session.execute(
                    select(ByteExchangeOutcome)
                    .where(ByteExchangeOutcome.org_id == org_id)
                    .where(ByteExchangeOutcome.work_class_hash == work_class_hash)
                    .where(ByteExchangeOutcome.action_key == action_key)
                    .limit(1)
                )
            ).scalar_one_or_none()
            current = None
            if row is not None:
                current = {
                    "samples": int(row.samples or 0),
                    "ewma_tokens_saved": float(row.ewma_tokens_saved or 0.0),
                    "ewma_latency_ms": float(row.ewma_latency_ms or 0.0),
                    "regressions": int(row.regressions or 0),
                }
            folded = fold_outcome(current, tokens_saved=int(tokens_saved), latency_ms=0, regression=regression)
            if row is None:
                async with session.begin_nested():
                    session.add(
                        ByteExchangeOutcome(
                            org_id=org_id,
                            work_class_hash=work_class_hash,
                            action_key=action_key,
                            samples=int(folded["samples"]),
                            ewma_tokens_saved=float(folded["ewma_tokens_saved"]),
                            ewma_latency_ms=float(folded["ewma_latency_ms"]),
                            regressions=int(folded["regressions"]),
                        )
                    )
                    await session.flush()
            else:
                row.samples = int(folded["samples"])
                row.ewma_tokens_saved = float(folded["ewma_tokens_saved"])
                row.ewma_latency_ms = float(folded["ewma_latency_ms"])
                row.regressions = int(folded["regressions"])
        except Exception:
            continue

async def _apply_exchange_composition(
    session: AsyncSession,
    *,
    org_id: int,
    work_class_hash: str,
    plan: dict[str, Any],
    optimizations: dict[str, Any],
) -> dict[str, Any]:
    """The Byte Exchange: reprice the action-router's heuristic bids from measured per-work-class
    outcomes, compose deterministically under the latency budget, and memoize the winning plan.
    Shadow stamps the would-be plan next to the legacy plan without acting; an untrained work
    class (no outcomes) composes identically to the heuristic, so cold start is byte-identical."""
    policy = _exchange_policy(optimizations)
    if not policy.engaged:
        return plan
    outcomes = await _exchange_outcomes_for(session, org_id, work_class_hash)
    calibrated = calibrate_bids(list(plan.get("bids") or []), outcomes)
    activated_routed, skipped_routed = select_plan(calibrated, latency_budget_ms=policy.latency_budget_ms)
    trace = {
        "mode": policy.mode,
        "work_class": work_class_hash,
        "calibrated_actions": sum(1 for bid in calibrated if bid.get("calibration") == "measured"),
        "delisted": [bid.get("key") for bid in calibrated if bid.get("delisted")],
        "selected": activated_routed,
        "budget_skipped": [item for item in skipped_routed if "budget" in str(item.get("reason") or "")],
        "policy": policy.as_dict(),
    }
    optimizations["exchange_trace"] = trace
    if not policy.active:
        return plan
    routed = set(ROUTED_ACTION_KEYS)
    legacy_activated = [key for key in plan.get("activated_actions") or []]
    composed_activated = [key for key in legacy_activated if key not in routed or key in activated_routed]
    composed_skipped = [item for item in plan.get("skipped_actions") or [] if isinstance(item, dict)]
    for item in skipped_routed:
        key = str(item.get("key") or "")
        if key in routed and key in legacy_activated and key not in activated_routed:
            composed_skipped.append({"key": key, "reason": f"exchange: {item.get('reason')}"})
    next_plan = {**plan, "activated_actions": composed_activated, "skipped_actions": composed_skipped, "bids": calibrated, "state": "exchange_composed"}
    plan_memo_put(org_id, work_class_hash, _exchange_settings_version(org_id), next_plan, ttl_seconds=policy.plan_ttl_seconds)
    return next_plan

def _futures_policy(optimizations: dict[str, Any]) -> FuturesPolicy:
    settings = get_settings()
    return FuturesPolicy(
        mode=settings.conversation_futures_mode if settings.conversation_futures_mode in {"off", "shadow", "active"} else "shadow",
        org_enabled=bool(optimizations.get("conversation_futures", True)),
        daily_budget_usd=settings.futures_daily_budget_usd,
        min_transition_count=settings.futures_min_transition_count,
        min_transition_share=settings.futures_min_transition_share,
        loop_short_circuit_mode=settings.loop_short_circuit_mode if settings.loop_short_circuit_mode in {"off", "shadow", "active"} else "shadow",
        loop_short_circuit_org_enabled=bool(optimizations.get("loop_short_circuit", True)),
        max_hops=settings.loop_max_hops,
    )

async def _lookup_short_circuit_tool_result(session: AsyncSession, org_id: int, tool_name: str, arguments: dict[str, Any]) -> str | None:
    """An authoritative gateway-side answer for a model tool call, or None. Admission requires a
    DECLARED-deterministic tool (the allowlist the tool-result cache itself uses) plus a fresh
    bound result: the in-process deterministic cache first, then a ready un-expired DB row."""
    if not tool_name:
        return None
    from byte_tool_cache import is_deterministic_tool, lookup_tool_result

    if not is_deterministic_tool(tool_name):
        return None
    hit = lookup_tool_result(tool_name, arguments, org_id=org_id)
    if hit is not None:
        return str(hit.result)
    try:
        args_hash = hashlib.sha256(json.dumps(arguments, sort_keys=True, default=str).encode("utf-8")).hexdigest()
        row = (
            await session.execute(
                select(ByteToolResultCache)
                .where(ByteToolResultCache.org_id == org_id)
                .where(ByteToolResultCache.tool_name == tool_name)
                .where(ByteToolResultCache.args_hash == args_hash)
                .where(ByteToolResultCache.status == "ready")
                .order_by(ByteToolResultCache.id.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
        if row is None:
            return None
        expires_at = getattr(row, "expires_at", None)
        if expires_at is not None and expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=UTC)
        if expires_at is not None and expires_at <= datetime.now(UTC):
            return None
        return decrypt_text(row.result_cipher)
    except Exception:
        return None

_SESSION_LAST_TURN: dict[str, dict[str, Any]] = {}
_SESSION_LAST_TURN_CAP = 2048

async def _futures_transitions_for(session: AsyncSession, org_id: int, from_hash: str) -> list[tuple[str, int]]:
    try:
        result = await session.execute(
            select(ByteFuturesLedger.to_hash, ByteFuturesLedger.count)
            .where(ByteFuturesLedger.org_id == org_id)
            .where(ByteFuturesLedger.kind == "transition")
            .where(ByteFuturesLedger.from_hash == from_hash)
        )
        return [(str(to_hash), int(count or 0)) for to_hash, count in result.all()]
    except Exception:
        return []

async def _futures_record_transition(session: AsyncSession, org_id: int, from_hash: str, to_hash: str) -> None:
    if not from_hash or not to_hash:
        return
    try:
        row = (
            await session.execute(
                select(ByteFuturesLedger)
                .where(ByteFuturesLedger.org_id == org_id)
                .where(ByteFuturesLedger.kind == "transition")
                .where(ByteFuturesLedger.from_hash == from_hash)
                .where(ByteFuturesLedger.to_hash == to_hash)
                .limit(1)
            )
        ).scalar_one_or_none()
        if row is None:
            async with session.begin_nested():
                session.add(ByteFuturesLedger(org_id=org_id, kind="transition", from_hash=from_hash, to_hash=to_hash, count=1))
                await session.flush()
        else:
            row.count = int(row.count or 0) + 1
    except Exception:
        return

async def _futures_budget_remaining(session: AsyncSession, org_id: int, daily_budget_usd: float) -> float:
    day = datetime.now(UTC).strftime("%Y-%m-%d")
    try:
        row = (
            await session.execute(
                select(ByteFuturesLedger)
                .where(ByteFuturesLedger.org_id == org_id)
                .where(ByteFuturesLedger.kind == "spend")
                .where(ByteFuturesLedger.day == day)
                .limit(1)
            )
        ).scalar_one_or_none()
        spent = float(row.spend_usd or 0.0) if row is not None else 0.0
        return max(0.0, float(daily_budget_usd) - spent)
    except Exception:
        return 0.0

async def _futures_accrue_spend(session: AsyncSession, org_id: int, cost_usd: float) -> None:
    day = datetime.now(UTC).strftime("%Y-%m-%d")
    try:
        row = (
            await session.execute(
                select(ByteFuturesLedger)
                .where(ByteFuturesLedger.org_id == org_id)
                .where(ByteFuturesLedger.kind == "spend")
                .where(ByteFuturesLedger.day == day)
                .limit(1)
            )
        ).scalar_one_or_none()
        if row is None:
            async with session.begin_nested():
                session.add(ByteFuturesLedger(org_id=org_id, kind="spend", day=day, spend_usd=max(0.0, float(cost_usd))))
                await session.flush()
        else:
            row.spend_usd = float(row.spend_usd or 0.0) + max(0.0, float(cost_usd))
    except Exception:
        return

async def _speculate_next_turn(
    *,
    org_id: int,
    alias_name: str,
    payload_template: dict[str, Any],
    request_messages: list[dict[str, Any]],
    answer: str,
    intent_class: str,
    bound_session: AsyncSession | None = None,
) -> None:
    """Speculative pre-generation of the predicted next turn. In background mode it owns its DB
    session (and commit); in inline mode it rides the request's session so SQLite's single-writer
    lock is never contended. Every failure path is silent (speculation is strictly best-effort).
    The output is stored flagged ``speculative`` and can only ship through the salvage lane."""
    try:
        from byte_api.db import SessionLocal

        async with contextlib.AsyncExitStack() as stack:
            own_session = bound_session if bound_session is not None else await stack.enter_async_context(SessionLocal())
            settings_now = get_settings()
            follow_up = continuation_prompt(intent_class)
            spec_messages = speculative_messages(request_messages, answer, follow_up)
            alias_row = (
                await own_session.execute(select(ByteAlias).where(ByteAlias.alias == alias_name).where(ByteAlias.org_id == org_id).limit(1))
            ).scalar_one_or_none()
            if alias_row is None:
                return
            remaining = await _futures_budget_remaining(own_session, org_id, settings_now.futures_daily_budget_usd)
            if remaining <= 0.0:
                return
            spec_payload = {key: value for key, value in payload_template.items() if key in {"endpoint_url", "secret_key", "model_ref", "adapter_profile"}}
            spec_payload["messages"] = spec_messages
            spec_payload["temperature"] = 0
            spec_payload["max_tokens"] = 700
            result = await native_complete(spec_payload, get_settings().request_timeout_seconds)
            spec_content = str(result.content or "").strip()
            if not spec_content:
                return
            tokens_in = int(usage_count(result.usage, "prompt_tokens", "input_tokens", "tokens_in") or 0)
            tokens_out = int(usage_count(result.usage, "completion_tokens", "output_tokens", "tokens_out") or 0)
            quote = await billing_quote_for_alias(own_session, tokens_in, tokens_out, alias_row)
            cost = float(quote.get("cost_usd") or 0.0)
            if cost > remaining:
                return  # never blow the budget on the boundary
            synth_request = ChatRequest(model=alias_name, messages=[{"role": "user", "content": follow_up}])
            cache_key = _response_cache_key(alias_name, str(spec_payload.get("model_ref") or ""), str(spec_payload.get("adapter_profile") or ""), spec_messages, synth_request)
            prompt_text = "\n".join(_message_text_for_core(item) for item in spec_messages if str(item.get("role") or "") != "system")
            prompt_tokens = sum(approx_tokens(_message_text_for_core(item)) for item in spec_messages)
            now = datetime.now(UTC)
            existing = (
                await own_session.execute(
                    select(ByteCacheEntry).where(ByteCacheEntry.org_id == org_id).where(ByteCacheEntry.alias == alias_name).where(ByteCacheEntry.cache_key == cache_key).limit(1)
                )
            ).scalar_one_or_none()
            if existing is None:
                async with own_session.begin_nested():
                    own_session.add(
                        ByteCacheEntry(
                            org_id=org_id,
                            cache_key=cache_key,
                            alias=alias_name,
                            answer_cipher=encrypt_text(spec_content),
                            prompt_hash=_response_cache_key("", "", "", spec_messages, synth_request),
                            prompt_cipher=encrypt_text(prompt_text) if prompt_text else "",
                            semantic_terms_json=json.dumps(semantic_terms(prompt_text), sort_keys=True),
                            speculative=True,
                            prompt_tokens=int(prompt_tokens or 0),
                            completion_tokens=int(tokens_out or approx_tokens(spec_content)),
                            quality_guard_state="quality_held",
                            expires_at=now + timedelta(hours=12),
                        )
                    )
                    await own_session.flush()
            await _futures_accrue_spend(own_session, org_id, cost)
            if bound_session is None:
                await own_session.commit()  # inline mode commits with the request's own lifecycle
    except Exception:
        return

async def _futures_after_response(
    session: AsyncSession,
    *,
    org_id: int,
    alias_name: str,
    request: ChatRequest,
    payload: dict[str, Any],
    content: str,
    optimizations: dict[str, Any],
) -> None:
    """Post-response futures hook: record the session's work-class transition and, when one
    continuation measurably dominates and the budget allows, pre-generate it in the background."""
    policy = _futures_policy(optimizations)
    if not policy.engaged:
        return
    session_id = trajectory_scope(request.metadata)
    if not session_id or request.tools or request.tool_choice:
        return
    work_class = str(optimizations.get("work_class_hash") or optimizations.get("work_graph_fingerprint") or "")
    if not work_class:
        return
    key = f"{org_id}:{session_id}"
    previous = _SESSION_LAST_TURN.get(key)
    if previous and str(previous.get("work_class") or ""):
        await _futures_record_transition(session, org_id, str(previous["work_class"]), work_class)
    if key not in _SESSION_LAST_TURN and len(_SESSION_LAST_TURN) >= _SESSION_LAST_TURN_CAP:
        _SESSION_LAST_TURN.pop(next(iter(_SESSION_LAST_TURN)), None)
    request_messages = optimizations.get("response_reuse_lookup_messages") if isinstance(optimizations.get("response_reuse_lookup_messages"), list) else []
    _SESSION_LAST_TURN[key] = {"work_class": work_class, "intent": str(optimizations.get("intent_class") or "")}
    transitions = await _futures_transitions_for(session, org_id, work_class)
    prediction = transition_prediction(transitions, min_count=policy.min_transition_count, min_share=policy.min_transition_share)
    optimizations["futures_metrics"] = {
        "session": session_id,
        "work_class": work_class,
        "transitions_observed": sum(count for _, count in transitions),
        "prediction": {"to_hash": prediction[0], "share": prediction[1]} if prediction else None,
        "mode": policy.mode,
    }
    if prediction is None or not content.strip() or not request_messages:
        return
    if not policy.active:
        optimizations["futures_metrics"]["state"] = "shadow_would_speculate"
        return
    optimizations["futures_metrics"]["state"] = "speculation_scheduled"
    if get_settings().futures_inline:
        # Deterministic mode (tests / low-traffic deployments): ride the request's session.
        await _speculate_next_turn(
            org_id=org_id,
            alias_name=alias_name,
            payload_template=dict(payload),
            request_messages=[dict(item) for item in request_messages],
            answer=content,
            intent_class=str(optimizations.get("intent_class") or ""),
            bound_session=session,
        )
    else:
        task = asyncio.create_task(
            _speculate_next_turn(
                org_id=org_id,
                alias_name=alias_name,
                payload_template=dict(payload),
                request_messages=[dict(item) for item in request_messages],
                answer=content,
                intent_class=str(optimizations.get("intent_class") or ""),
            )
        )
        _BACKGROUND_FUTURES_TASKS.add(task)
        task.add_done_callback(_BACKGROUND_FUTURES_TASKS.discard)

_BACKGROUND_FUTURES_TASKS: set[asyncio.Task[None]] = set()

def _toolspace_policy(optimizations: dict[str, Any]) -> ToolspacePolicy:
    settings = get_settings()
    return ToolspacePolicy(
        mode=settings.toolspace_mode if settings.toolspace_mode in {"off", "shadow", "active"} else "shadow",
        org_enabled=bool(optimizations.get("virtual_toolspace", True)),
        page_min_tokens=settings.toolspace_page_min_tokens,
        page_keep_recent=settings.toolspace_page_keep_recent,
        catalog_budget_tokens=settings.toolspace_catalog_budget_tokens,
        catalog_keep_top=settings.toolspace_catalog_keep_top,
        max_hops=settings.toolspace_max_hops,
    )

async def _store_toolspace_pages(session: AsyncSession, org_id: int, pages: list[dict[str, Any]]) -> int:
    """Persist paged-out tool results (encrypted, TTL-bound). Best-effort; a failed write keeps
    the original message un-paged (the caller only applies stubs for stored handles)."""
    stored = 0
    expires = datetime.now(UTC) + timedelta(hours=24)
    for page in pages:
        handle = str(page.get("handle") or "")
        content = str(page.get("content") or "")
        if not handle or not content:
            continue
        try:
            existing = (
                await session.execute(
                    select(ByteToolspacePage).where(ByteToolspacePage.org_id == org_id).where(ByteToolspacePage.handle == handle).limit(1)
                )
            ).scalar_one_or_none()
            if existing is None:
                async with session.begin_nested():
                    session.add(
                        ByteToolspacePage(
                            org_id=org_id,
                            handle=handle,
                            content_cipher=encrypt_text(content),
                            token_count=int(page.get("tokens") or 0),
                            expires_at=expires,
                        )
                    )
                    await session.flush()
            else:
                existing.expires_at = expires
            stored += 1
        except Exception:
            continue
    return stored

async def _load_toolspace_page(session: AsyncSession, org_id: int, handle: str) -> str | None:
    try:
        row = (
            await session.execute(
                select(ByteToolspacePage).where(ByteToolspacePage.org_id == org_id).where(ByteToolspacePage.handle == handle).limit(1)
            )
        ).scalar_one_or_none()
        if row is None:
            return None
        row.recalls = int(row.recalls or 0) + 1
        return decrypt_text(row.content_cipher)
    except Exception:
        return None

async def _toolspace_usage_ranks(session: AsyncSession, org_id: int) -> dict[str, float]:
    """Org-wide measured tool-usage counts for the deferred-catalog ranking."""
    try:
        result = await session.execute(
            select(ByteToolUsagePrior.tool_name, func.sum(ByteToolUsagePrior.calls))
            .where(ByteToolUsagePrior.org_id == org_id)
            .group_by(ByteToolUsagePrior.tool_name)
        )
        return {str(name): float(count or 0) for name, count in result.all()}
    except Exception:
        return {}

async def _record_tool_usage_priors(session: AsyncSession, org_id: int, work_class_hash: str, tool_calls: list[dict[str, Any]]) -> None:
    """Fold this request's emitted tool calls into the usage priors. Best-effort."""
    now = datetime.now(UTC)
    for call in tool_calls or []:
        if not isinstance(call, dict):
            continue
        func_block = call.get("function") if isinstance(call.get("function"), dict) else call
        name = str(func_block.get("name") or "")
        if not name or name in virtual_tool_names():
            continue
        try:
            row = (
                await session.execute(
                    select(ByteToolUsagePrior)
                    .where(ByteToolUsagePrior.org_id == org_id)
                    .where(ByteToolUsagePrior.work_class_hash == work_class_hash)
                    .where(ByteToolUsagePrior.tool_name == name)
                    .limit(1)
                )
            ).scalar_one_or_none()
            if row is None:
                async with session.begin_nested():
                    session.add(ByteToolUsagePrior(org_id=org_id, work_class_hash=work_class_hash, tool_name=name, calls=1, last_called_at=now))
                    await session.flush()
            else:
                row.calls = int(row.calls or 0) + 1
                row.last_called_at = now
        except Exception:
            continue

def _tool_choice_pinned_names(request: ChatRequest) -> set[str]:
    choice = request.tool_choice
    if isinstance(choice, dict):
        func_block = choice.get("function") if isinstance(choice.get("function"), dict) else choice
        name = str(func_block.get("name") or "")
        return {name} if name else set()
    return set()

async def _apply_virtual_toolspace(
    session: AsyncSession,
    *,
    org_id: int,
    alias_name: str,
    payload: dict[str, Any],
    request: ChatRequest,
    optimizations: dict[str, Any],
) -> None:
    """Prepare-side toolspace work: page absorbed tool results behind recall stubs and defer an
    over-budget catalog behind the virtual search tool. Shadow stamps the would-be effect only;
    active mutates the payload and injects the virtual tools the interception loop serves."""
    policy = _toolspace_policy(optimizations)
    if not policy.engaged:
        return
    settings_now = get_settings()
    if settings_now.parallel_hedging_enabled and str(optimizations.get("preset") or "") == "lowest_latency":
        optimizations["toolspace_metrics"] = {"status": "skipped_parallel_hedge"}
        return
    messages = payload.get("messages") if isinstance(payload.get("messages"), list) else []
    tools = payload.get("tools") if isinstance(payload.get("tools"), list) else []
    existing_names = { str((t.get("function") if isinstance(t.get("function"), dict) else t).get("name") or "") for t in tools if isinstance(t, dict) }
    if existing_names & virtual_tool_names():
        optimizations["toolspace_metrics"] = {"status": "skipped_name_collision"}
        return
    metrics: dict[str, Any] = {"status": "engaged", "policy": policy.as_dict()}
    inject_recall = False
    # --- context paging ---------------------------------------------------------------
    candidates = page_candidates(messages, min_tokens=policy.page_min_tokens, keep_recent=policy.page_keep_recent)
    if candidates:
        forge = _forge_policy(optimizations)
        observed = forge_observed_cached_tokens(_forge_scope(org_id, alias_name))
        pageable_tokens = sum(int(c.get("tokens") or 0) for c in candidates)
        allowed, reason, detail = mutation_allowed(
            predicted_savings_tokens=pageable_tokens,
            observed_cached_tokens=observed,
            cache_discount=forge.cache_discount,
        )
        metrics["paging"] = {"candidates": len(candidates), "pageable_tokens": pageable_tokens, "cache_gate": reason, **detail}
        if allowed and policy.active:
            stored = await _store_toolspace_pages(session, org_id, candidates)
            stored_handles = {str(c["handle"]) for c in candidates[:stored]} if stored < len(candidates) else {str(c["handle"]) for c in candidates}
            applied = [c for c in candidates if str(c["handle"]) in stored_handles]
            if applied:
                payload["messages"] = apply_paging(messages, applied)
                messages = payload["messages"]
                inject_recall = True
                metrics["paging"]["applied"] = len(applied)
                metrics["paging"]["tokens_paged_out"] = sum(int(c.get("tokens") or 0) for c in applied)
        elif candidates and not policy.active:
            metrics["paging"]["applied"] = 0
            metrics["paging"]["shadow_would_page"] = len(candidates)
    # --- catalog deferral -------------------------------------------------------------
    if tools and not _tool_choice_pinned_names(request) and str(request.tool_choice or "auto") in {"auto", "", "None"}:
        ranks = await _toolspace_usage_ranks(session, org_id)
        inline, deferred, defer_metrics = defer_catalog(
            tools,
            budget_tokens=policy.catalog_budget_tokens,
            keep_top=policy.catalog_keep_top,
            usage_ranks=ranks,
            pinned=set(),
        )
        metrics["catalog"] = defer_metrics
        if deferred and policy.active:
            payload["tools"] = inline
            optimizations["toolspace_deferred_tools"] = deferred
        elif deferred:
            metrics["catalog"]["shadow_would_defer"] = len(deferred)
    if inject_recall:
        payload["tools"] = [*list(payload.get("tools") or []), recall_tool_schema()]
        optimizations["toolspace_recall_injected"] = True
    optimizations["toolspace_metrics"] = metrics

async def _resolve_virtual_tool_loop(
    session: AsyncSession,
    *,
    org_id: int,
    payload: dict[str, Any],
    request: ChatRequest,
    surface: str,
    optimizations: dict[str, Any],
    content: str,
    telemetry: dict[str, Any],
    error_code: str,
    fallback: dict[str, Any],
    selected_alias: ByteAlias,
) -> tuple[str, dict[str, Any], str, dict[str, Any], ByteAlias]:
    """The gateway-side interception loop: when the model calls a VIRTUAL tool (recall/search),
    serve it locally, append the synthetic turns, and re-call the provider — the harness never
    sees the virtual machinery. Hop-capped; cumulative usage is summed into the final telemetry
    so billing reflects every hop honestly."""
    policy = _toolspace_policy(optimizations)
    futures_policy = _futures_policy(optimizations)
    short_circuit = loop_short_circuit_admitted(request.metadata, futures_policy)
    if not policy.active and not short_circuit:
        return content, telemetry, error_code, fallback, selected_alias
    max_hops = max(1, policy.max_hops if policy.active else futures_policy.max_hops)
    hops = 0
    trace: list[dict[str, Any]] = []
    total_in = int(usage_count(telemetry, "prompt_tokens", "input_tokens", "tokens_in") or 0)
    total_out = int(usage_count(telemetry, "completion_tokens", "output_tokens", "tokens_out") or 0)
    while hops < max_hops:
        tool_calls = telemetry.get("tool_calls") if isinstance(telemetry, dict) else None
        virtual, real = parse_virtual_calls(tool_calls if isinstance(tool_calls, list) else [])
        if not policy.active:
            virtual = []  # toolspace off: only the opt-in short circuit may absorb hops
        # Loop short-circuit: a REAL tool call whose result the gateway can produce
        # authoritatively (declared-deterministic + fresh bound cache entry) never travels back
        # to the harness. Opt-in per request; every absorbed call is itemized in the loop trace.
        resolved_real: dict[str, str] = {}
        if short_circuit and real:
            for call in real:
                func_block = call.get("function") if isinstance(call.get("function"), dict) else call
                name = str(func_block.get("name") or "")
                cached = await _lookup_short_circuit_tool_result(session, org_id, name, toolspace_call_arguments(call))
                if cached is None:
                    resolved_real = {}
                    break  # ALL real calls must resolve or the whole block returns to the harness
                call_id = str(call.get("id") or f"byte-sc-{hops}-{len(resolved_real)}")
                call.setdefault("id", call_id)
                resolved_real[call_id] = cached
        if not virtual and not resolved_real:
            break
        hops += 1
        results: dict[str, str] = {}
        sources: dict[str, str] = {}
        promoted: list[Any] = []
        for call in virtual:
            call_id = str(call.get("id") or f"byte-virtual-{hops}-{len(results)}")
            call.setdefault("id", call_id)
            func_block = call.get("function") if isinstance(call.get("function"), dict) else call
            name = str(func_block.get("name") or "")
            arguments = toolspace_call_arguments(call)
            if name == "byte_recall":
                handle = str(arguments.get("handle") or "").strip()
                page_content = await _load_toolspace_page(session, org_id, handle) if handle else None
                results[call_id] = render_recall_result(page_content, handle)
                sources[call_id] = "toolspace_page" if page_content else "toolspace_page_miss"
            else:
                query = str(arguments.get("query") or "")
                deferred = list(optimizations.get("toolspace_deferred_tools") or [])
                matches = search_deferred(query, deferred)
                results[call_id] = render_search_result(matches)
                sources[call_id] = "toolspace_catalog"
                promoted.extend(matches)
        all_calls = list(virtual)
        if real and resolved_real:
            # Short-circuit: every real call resolved against a fresh deterministic binding; the
            # gateway satisfies them itself and the harness round trip disappears.
            for call in real:
                call_id = str(call.get("id") or "")
                results[call_id] = resolved_real.get(call_id, "")
                sources[call_id] = "tool_result_cache"
            all_calls = [*virtual, *real]
        elif real:
            # Real calls cannot be satisfied gateway-side mid-hop; answer them with an explicit
            # re-issue note so the model repeats them once the virtual context is in hand.
            for call in real:
                call_id = str(call.get("id") or f"byte-real-{hops}-{len(results)}")
                call.setdefault("id", call_id)
                results[call_id] = "[byte] This call was not executed; re-issue it now that the recalled context is available."
                sources[call_id] = "deferred_to_model"
            all_calls = [*virtual, *real]
        messages = payload.get("messages") if isinstance(payload.get("messages"), list) else []
        payload["messages"] = [*messages, *synthetic_tool_turns(content or "", all_calls, results)]
        if promoted:
            existing = payload.get("tools") if isinstance(payload.get("tools"), list) else []
            existing_names = {str((t.get("function") if isinstance(t.get("function"), dict) else t).get("name") or "") for t in existing if isinstance(t, dict)}
            payload["tools"] = [*existing, *[tool for tool in promoted if str((tool.get("function") if isinstance(tool.get("function"), dict) else tool).get("name") or "") not in existing_names]]
        trace.append({"hop": hops, "satisfied": [{"id": cid, "source": sources.get(cid, "")} for cid in results], "promoted": len(promoted)})
        content, telemetry, error_code, fallback, selected_alias = await _complete_with_slo_scheduler(
            session,
            payload=payload,
            original_alias=selected_alias,
            org_id=org_id,
            request=request,
            surface=surface,
            optimizations=optimizations,
            fallback_enabled=False,
        )
        total_in += int(usage_count(telemetry, "prompt_tokens", "input_tokens", "tokens_in") or 0)
        total_out += int(usage_count(telemetry, "completion_tokens", "output_tokens", "tokens_out") or 0)
    if trace:
        telemetry = dict(telemetry or {})
        telemetry["prompt_tokens"] = total_in
        telemetry["completion_tokens"] = total_out
        optimizations["toolspace_loop_trace"] = trace
        optimizations["toolspace_hops"] = hops
    return content, telemetry, error_code, fallback, selected_alias

async def _lookup_response_reuse(
    session: AsyncSession,
    *,
    org_id: int,
    alias: ByteAlias,
    model_ref: str,
    adapter_profile: str,
    request: ChatRequest,
    messages: list[dict[str, Any]],
    optimizations: dict[str, Any],
    surface: str,
) -> dict[str, Any]:
    allowed, reason = _response_reuse_allowed(request, optimizations, surface)
    prompt_text = "\n".join(_message_text_for_core(item) for item in messages if str(item.get("role") or "") != "system") or request_prompt(request)
    prompt_tokens = sum(approx_tokens(_message_text_for_core(item)) for item in messages)
    intent_class = str(optimizations.get("intent_class") or _intent_class(request))
    semantic_risk_state = _semantic_risk_state_for_prompt(prompt_text or request_prompt(request), intent_class)
    cache_key = _response_cache_key(alias.alias, model_ref, adapter_profile, messages, request)
    prompt_hash = _response_cache_key("", "", "", messages, request)
    base = {
        "status": "miss" if allowed else "skipped",
        "reason": reason,
        "cache_key": cache_key,
        "prompt_hash": prompt_hash,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": 0,
        "similarity": 0.0,
        "content": "",
        "kind": "",
        "semantic_risk_state": semantic_risk_state,
    }
    if not allowed:
        return base
    now = datetime.now(UTC)
    exact_result = await session.execute(
        select(ByteCacheEntry)
        .where(ByteCacheEntry.org_id == org_id)
        .where(ByteCacheEntry.alias == alias.alias)
        .where(ByteCacheEntry.cache_key == cache_key)
        .order_by(ByteCacheEntry.id.desc())
        .limit(1)
    )
    exact = exact_result.scalar_one_or_none()
    if response_cache_entry_reusable(exact, now):
        if bool(getattr(exact, "speculative", False)):
            # Speculative pre-generations are NEVER blind-served, even on an exact key match:
            # they enter only as salvage drafts so the live model signs off before anything ships.
            if _salvage_policy(optimizations).engaged:
                return {
                    **base,
                    "status": "salvage_candidate",
                    "kind": "salvage_draft",
                    "reason": "speculative pre-generation admitted as salvage draft",
                    "content": decrypt_text(exact.answer_cipher),
                    "completion_tokens": int(exact.completion_tokens or 0),
                    "similarity": 1.0,
                    "draft_source": "speculative",
                    "semantic_veto": False,
                }
        else:
            exact.reuse_count = int(exact.reuse_count or 0) + 1
            exact.last_hit_at = now
            return {
                **base,
                "status": "hit",
                "kind": "exact",
                "reason": "exact response reuse",
                "content": decrypt_text(exact.answer_cipher),
                "completion_tokens": int(exact.completion_tokens or 0),
                "semantic_risk_state": "safe_exact",
                "reuse_count": int(exact.reuse_count or 0),
            }
    if _salvage_pol_early := _salvage_policy(optimizations):
        if _salvage_pol_early.engaged:
            # Cross-alias speculative match (routed orgs store speculation under the alias that
            # served the primer): a fresh pre-generation for this exact prompt enters as a salvage
            # DRAFT — never a blind serve — regardless of which alias it was generated on.
            spec_row = (
                await session.execute(
                    select(ByteCacheEntry)
                    .where(ByteCacheEntry.org_id == org_id)
                    .where(ByteCacheEntry.prompt_hash == prompt_hash)
                    .where(ByteCacheEntry.speculative.is_(True))
                    .order_by(ByteCacheEntry.id.desc())
                    .limit(1)
                )
            ).scalar_one_or_none()
            if response_cache_entry_reusable(spec_row, now):
                spec_content = decrypt_text(spec_row.answer_cipher)
                if spec_content.strip():
                    return {
                        **base,
                        "status": "salvage_candidate",
                        "kind": "salvage_draft",
                        "reason": "speculative pre-generation admitted as salvage draft",
                        "content": spec_content,
                        "completion_tokens": int(spec_row.completion_tokens or 0),
                        "similarity": 1.0,
                        "draft_source": "speculative",
                        "semantic_veto": False,
                    }
    shortcut = await lookup_response_shortcut(session, org_id=org_id, prompt_hash=prompt_hash, current_alias=alias.alias, requested_model=str(request.model), routing_status=str(optimizations.get("routing_status") or ""), multi_model=bool(optimizations.get("multi_model_routing")), request=request, messages=messages, prompt_tokens=prompt_tokens)
    if shortcut is not None:
        return {**base, **shortcut}
    if _protected_generation_intent(request):
        return {**base, "reason": "semantic response reuse protected for full generation", "semantic_risk_state": "protected"}
    section_content = str(optimizations.get("section_reuse_content") or "")
    if section_content.strip():
        return {
            **base,
            "status": "hit",
            "kind": "section",
            "reason": "verified section reuse",
            "content": section_content,
            "prompt_tokens": int(optimizations.get("section_reuse_prompt_tokens") or prompt_tokens),
            "completion_tokens": int(optimizations.get("section_reuse_output_tokens") or approx_tokens(section_content)),
            "reuse_count": int(optimizations.get("section_reuse_count") or 1),
            "similarity": 1.0,
            "semantic_risk_state": "safe_section",
        }
    if semantic_risk_state in {"collision_rejected", "volatile"}:
        return {**base, "reason": semantic_risk_state.replace("_", " "), "semantic_risk_state": semantic_risk_state}
    if request.response_format:
        return {**base, "reason": "structured response exact miss", "semantic_risk_state": "structured_exact_only"}
    if not bool(optimizations.get("semantic_reuse", True)) or str(optimizations.get("cache_mode") or "hybrid") not in {"semantic", "hybrid"}:
        return base
    terms = semantic_terms(prompt_text)
    # State-set asymmetry (intentional -- documented, not normalized): this SEMANTIC lane filters on
    # QUALITY_GATE_CACHE_STATES ({quality_held, quality_improved, passed_basic}), a strict subset of
    # the CACHE_PASS_STATES superset the exact/route lanes use (which adds "passed_verification").
    # A "passed_verification" row was verified against ITS OWN prompt's claims; serving it verbatim
    # for the byte-identical prompt (exact/route) inherits that verification, but serving it for a
    # merely-similar prompt does not -- the verification evidence doesn't transfer across paraphrase,
    # and stamping a semantically-matched answer "verified" would overclaim. So verified rows are
    # exact-servable but deliberately invisible to semantic reuse.
    candidate_result = await session.execute(
        select(ByteCacheEntry)
        .where(ByteCacheEntry.org_id == org_id)
        .where(ByteCacheEntry.alias == alias.alias)
        .where(ByteCacheEntry.quality_guard_state.in_(list(QUALITY_GATE_CACHE_STATES)))
        .order_by(ByteCacheEntry.id.desc())
        .limit(320)
    )
    learned_threshold, learned_delta_cap = await _learned_cache_threshold(session, org_id, intent_class, semantic_risk_state)
    # vCache-class per-item reuse calibrator (plan A / R1). Cold-start boundary == today's incumbent
    # 0.88, so a new (org, intent, risk) reuses exactly as before; the calibrator only ever TIGHTENS a
    # borderline reuse, never loosens it. Drives the floor via should_reuse instead of the flat
    # >= learned_threshold check. Loaded once per lookup; never raises (falls back to cold-start).
    _semantic_calibrator = await _load_reuse_calibrator(session, org_id, intent_class, semantic_risk_state)
    # Embed the query ONCE with the real dense encoder (plan A / R2). When an encoder is present the
    # <=320 candidates are reranked by embedder.cosine (captures order/IDF/n-gram structure the lexical
    # Jaccard cannot); when absent (model-less box) the dense path silently degrades to the historical
    # lexical Jaccard, byte-identically. The lexical score is ALSO computed and kept as a conservative
    # pre-filter even on the dense path, so a high-cosine/low-overlap polarity flip stays gated.
    _query_vector = _embed_prompt_vector(prompt_text or request_prompt(request))
    _salvage_pol = _salvage_policy(optimizations)
    best_row: ByteCacheEntry | None = None
    best_score = 0.0
    best_vector: list[float] | None = None
    salvage_row: ByteCacheEntry | None = None
    salvage_score = 0.0
    for row in candidate_result.scalars():
        if row.cache_key == cache_key:
            continue
        if bool(getattr(row, "speculative", False)) and not _salvage_pol.engaged:
            continue  # speculative entries only enter through the salvage lane
        row_expires_at = row.expires_at
        if row_expires_at is not None and row_expires_at.tzinfo is None:
            row_expires_at = row_expires_at.replace(tzinfo=UTC)
        if row_expires_at is not None and row_expires_at <= now:
            continue
        try:
            row_terms = json.loads(row.semantic_terms_json or "[]")
        except json.JSONDecodeError:
            row_terms = []
        lexical = term_similarity(terms, [str(item) for item in row_terms])
        token_delta = abs(int(row.prompt_tokens or 0) - prompt_tokens) / max(prompt_tokens, int(row.prompt_tokens or 0), 1)
        if token_delta > learned_delta_cap:
            continue
        # Dense rerank when both the query and the row carry a vector; the lexical Jaccard is the
        # pre-filter (a candidate must clear a modest lexical floor before its cosine is trusted, so a
        # dense false-friend can't auto-serve). Falls back to lexical-only when no vector is available.
        row_vector = _decode_cache_vector(row.vector_json) if _query_vector is not None else None
        if _query_vector is not None and row_vector is not None:
            if lexical < _SEMANTIC_DENSE_LEXICAL_PREFILTER:
                continue
            score = _embedder_cosine(_query_vector, row_vector)
        else:
            score = lexical
            row_vector = None
        # Calibrated, false-reuse-bounded decision (replaces the flat >= learned_threshold floor).
        # delta tightens for higher-risk intents; explore=0.0 keeps the hot path deterministic (the
        # exploration label-gathering happens on the dedicated learning path, not the serve path).
        # Speculative entries never blind-serve, even above the calibrated boundary.
        if not bool(getattr(row, "speculative", False)) and score > best_score and _semantic_calibrator.should_reuse(
            score, delta=_calibrator_delta(semantic_risk_state, learned_threshold), explore=0.0,
        ):
            best_score = score
            best_row = row
            best_vector = row_vector
        elif _salvage_pol.engaged and score > salvage_score and score >= _salvage_pol.similarity_floor:
            # Gray zone: too far for a verified blind serve, close enough that the cached answer
            # is a usable DRAFT for the salvage lane (model-verified before anything ships).
            salvage_score = score
            salvage_row = row
    if best_row is None:
        # Last-resort: in-memory semantic cache (cosine on hashed bag-of-words).
        # Opt-in via settings.semantic_cache_enabled; the floor is conservative
        # (default 0.92) so collisions are unlikely. The verified cascade still
        # gates the response, so a wrong hit is filtered downstream.
        if get_settings().semantic_cache_enabled:
            from byte_semantic_cache import lookup_semantic_response
            sem_hit = lookup_semantic_response(
                org_id=int(org_id),
                # Real per-alias scope (fix L4): the cache is keyed per (org, alias), not a fixed
                # "__org__" sentinel that cross-contaminated every alias under an org. Pass the
                # wall-clock ``now`` so an entry that carries an absolute expires_at ages out in step
                # with the DB row instead of on the deploy-resetting monotonic clock.
                alias=alias.alias,
                prompt=prompt_text or request_prompt(request),
                threshold=get_settings().semantic_cache_similarity_floor,
                now=now.timestamp(),
            )
            # Cosine over hashed bag-of-words can score two opposite questions
            # ("benefits of X" vs "risks of X") as near-identical because they
            # share most tokens. Require lexical term overlap on top of the cosine
            # floor, AND apply the answer-change semantic veto: a polarity, entity,
            # or number flip vs the matched prompt forces a miss even at high overlap
            # (the veto only ever reduces reuse — never-worse on accuracy). The lexical
            # floor here is the calibrated boundary (cold-start == today's 0.6 gate via the
            # incumbent threshold) rather than a flat constant.
            _preview = (sem_hit.matched_prompt_preview or "") if sem_hit is not None else ""
            _inmem_lexical = term_similarity(terms, semantic_terms(_preview)) if sem_hit is not None else 0.0
            _lexical_ok = sem_hit is not None and _semantic_calibrator.should_reuse(
                max(float(sem_hit.similarity), _inmem_lexical),
                delta=_calibrator_delta(semantic_risk_state, learned_threshold),
                explore=0.0,
            ) and _inmem_lexical >= _SEMANTIC_INMEM_LEXICAL_FLOOR
            _semantic_veto = False
            _equiv_signals: dict[str, Any] | None = None
            if _lexical_ok:
                try:
                    from byte_answer_change.equivalence import critical_change, equivalence_signals
                    _equiv_signals = equivalence_signals(prompt_text or request_prompt(request), _preview, intent_class=intent_class)
                    _semantic_veto = critical_change(_equiv_signals)
                except Exception:
                    _semantic_veto = False
            if _lexical_ok and not _semantic_veto:
                # The learned reuse-validity detector scores P(reuse is valid) on the SAME equivalence
                # signals the heuristic veto just cleared, for the chosen candidate. This is the one
                # reuse path where both prompts are available so the signals featurize cleanly, AND the
                # one reuse lane with no on-hit verifier (the DB lane below re-verifies), so an active
                # gate adds the most safety here. In SHADOW it only logs; in ACTIVE it can additionally
                # DECLINE the hit when P(valid) is below the promotion-bounded reuse threshold,
                # downgrading to a miss (a fresh call). A decline only ever removes a reuse — it never
                # serves a different answer — so it is never-worse on accuracy; the cold-start model
                # reproduces the hard veto's direction, so an untrained org never declines a
                # heuristic-cleared pair. Gated on the mode flag and the per-org opt-out (both resolved
                # inside _load_reuse_validity_model) and a live model.
                _ac_mode = get_settings().answer_change_learned_mode
                _reuse_declined = False
                if _ac_mode != "off" and _equiv_signals is not None:
                    try:
                        from byte_answer_change.learned import DEFAULT_REUSE_THRESHOLD
                        from byte_answer_change.learned import deserialize as _deserialize_reuse
                        _reuse_model = _deserialize_reuse(await _load_reuse_validity_model(session, org_id))
                        if _reuse_model is not None:
                            _p_valid = round(float(_reuse_model.predict(_equiv_signals)), 6)
                            _reuse_declined = _ac_mode == "active" and _p_valid < DEFAULT_REUSE_THRESHOLD
                            optimizations["reuse_validity_shadow"] = {
                                "p_valid": _p_valid,
                                "kind": "semantic_inmem",
                                "source": getattr(_reuse_model, "source", ""),
                                "mode": _ac_mode,
                                "threshold": DEFAULT_REUSE_THRESHOLD,
                                "decision": "declined" if _reuse_declined else "served",
                            }
                    except Exception:
                        _reuse_declined = False
                if _reuse_declined:
                    # The detector judged this unverified in-memory reuse below the false-reuse-bounded
                    # threshold: regenerate fresh instead of serving it (safe — only removes a reuse).
                    return {**base, "reason": "in-memory semantic reuse declined by learned validity gate", "semantic_risk_state": "collision_rejected"}
                if _salvage_pol.active:
                    # The in-memory lane was the ONLY serve path with no on-hit verifier. With
                    # salvage active that unverified blind serve is retired: the candidate becomes
                    # a DRAFT the salvage call verifies (or patches) before anything ships.
                    return {
                        **base,
                        "status": "salvage_candidate",
                        "kind": "salvage_draft",
                        "reason": "in-memory candidate demoted to salvage draft",
                        "content": sem_hit.content,
                        "completion_tokens": sem_hit.completion_tokens,
                        "similarity": round(float(sem_hit.similarity), 4),
                        "draft_source": "semantic_inmem",
                        "semantic_veto": False,
                    }
                return {
                    **base,
                    "status": "hit",
                    "kind": "semantic_inmem",
                    "reason": "in-memory semantic cache hit",
                    "content": sem_hit.content,
                    "completion_tokens": sem_hit.completion_tokens,
                    "similarity": round(sem_hit.similarity, 4),
                    "semantic_risk_state": "safe_semantic",
                    # Per-answer serve counter (D3): lets the ledger credit the avoided cost on the
                    # FIRST serve only instead of re-booking it on every repeat of this hot entry.
                    "reuse_count": int(getattr(sem_hit, "hits", 0) or 0),
                }
        if salvage_row is not None and _salvage_pol.engaged:
            # Gray-zone DB candidate: not similar enough to serve, similar enough to transmute.
            # The stored prompt (when present) feeds the polarity/entity/number veto so attempts
            # that MUST change substance are skipped before any spend.
            draft_content = decrypt_text(salvage_row.answer_cipher)
            salvage_veto = False
            try:
                cached_prompt = decrypt_text(salvage_row.prompt_cipher) if getattr(salvage_row, "prompt_cipher", "") else ""
                if cached_prompt:
                    from byte_answer_change.equivalence import critical_change, equivalence_signals
                    salvage_veto = critical_change(equivalence_signals(prompt_text or request_prompt(request), cached_prompt, intent_class=intent_class))
            except Exception:
                salvage_veto = False
            if draft_content.strip():
                return {
                    **base,
                    "status": "salvage_candidate",
                    "kind": "salvage_draft",
                    "reason": "gray-zone cached answer admitted as salvage draft",
                    "content": draft_content,
                    "completion_tokens": int(salvage_row.completion_tokens or 0),
                    "similarity": round(salvage_score, 4),
                    "draft_source": "speculative" if bool(getattr(salvage_row, "speculative", False)) else "semantic_gray_zone",
                    "semantic_veto": salvage_veto,
                }
        return {**base, "semantic_risk_state": "collision_rejected" if semantic_risk_state == "strict_match_only" else "miss"}
    reused_content = decrypt_text(best_row.answer_cipher)
    # On a fired hit, verify the reused answer with the SAME verifier production gates with and feed
    # the (similarity, correct) outcome back into the calibrator (plan A / R1). A verifier failure both
    # vetoes the reuse (downgrade to miss — serving a failing reuse would be strictly worse) AND
    # teaches the calibrator that this similarity was not reusable, so the boundary tightens. observe()
    # only adjusts the threshold; it never loosens an already-served decision. Best-effort: a verifier
    # crash leaves the reuse intact (today's behaviour) and skips the label.
    try:
        _verdict = evaluate_answer_quality(request=request, content=reused_content, intent_class=intent_class)
        _correct = bool(_verdict.get("passed"))
        _semantic_calibrator.observe(best_score, _correct, reused=True)
        await _persist_reuse_calibrator(session, org_id, intent_class, semantic_risk_state, _semantic_calibrator)
        if not _correct and not bool(_verdict.get("verifier_failed")):
            return {**base, "reason": "semantic reuse vetoed by verifier", "semantic_risk_state": "collision_rejected"}
    except Exception:
        pass
    best_row.reuse_count = int(best_row.reuse_count or 0) + 1
    best_row.last_hit_at = now
    # Rewarm the in-memory semantic cache with the matched entry's dense vector (cross-restart warm
    # boost, plan A / R5): the next semantically-similar prompt can short-circuit before the DB. Pass
    # the wall-clock expires_at so the in-mem TTL tracks the DB row. Best-effort + opt-in.
    if get_settings().semantic_cache_enabled and best_vector is not None:
        try:
            from byte_semantic_cache import record_semantic_response
            record_semantic_response(
                org_id=int(org_id), alias=alias.alias, prompt=prompt_text or request_prompt(request),
                content=reused_content, prompt_tokens=int(best_row.prompt_tokens or 0),
                completion_tokens=int(best_row.completion_tokens or 0),
                now=now.timestamp(),
                expires_at=best_row.expires_at.timestamp() if best_row.expires_at is not None else None,
                vector=best_vector,
            )
        except Exception:
            pass
    return {
        **base,
        "status": "hit",
        "kind": "semantic",
        "reason": "verified similar response reuse",
        "content": reused_content,
        "completion_tokens": int(best_row.completion_tokens or 0),
        "similarity": round(best_score, 4),
        "semantic_risk_state": "safe_semantic",
        "reuse_count": int(best_row.reuse_count or 0),
    }

async def _add_cache_row(session: AsyncSession, row: Any) -> bool:
    """Insert a uniquely-constrained cache row under a savepoint. Returns False on
    a unique conflict — a concurrent identical request won the race — instead of
    raising, so a best-effort cache write can never turn a finished response into a
    500. Callers decide whether to re-fetch the winner or simply skip."""
    try:
        async with session.begin_nested():
            session.add(row)
            await session.flush()
        return True
    except IntegrityError:
        return False

async def _store_response_reuse(
    session: AsyncSession,
    *,
    org_id: int,
    alias: ByteAlias,
    model_ref: str,
    adapter_profile: str,
    request: ChatRequest,
    messages: list[dict[str, Any]],
    content: str,
    optimizations: dict[str, Any],
    usage: dict[str, Any] | None,
    surface: str,
) -> None:
    allowed, reason = _response_reuse_allowed(request, optimizations, surface)
    if not allowed or not content.strip():
        optimizations["response_reuse"] = {**dict(optimizations.get("response_reuse") or {}), "store_status": "skipped", "store_reason": reason}
        return
    if str(optimizations.get("verification_status") or "") in {"failed", "error"}:
        optimizations["response_reuse"] = {
            **dict(optimizations.get("response_reuse") or {}),
            "store_status": "skipped",
            "store_reason": "verification blocked cache promotion",
        }
        return
    finish_reason = str((usage or {}).get("finish_reason") or "").lower()
    if finish_reason in {"length", "max_tokens", "max_output_tokens"}:
        optimizations["response_reuse"] = {
            **dict(optimizations.get("response_reuse") or {}),
            "store_status": "skipped",
            "store_reason": "incomplete output",
        }
        return
    intent_class = str(optimizations.get("intent_class") or _intent_class(request))
    required_terms_preserved = _required_terms_preserved(request, content, intent_class)
    if not required_terms_preserved:
        optimizations["response_reuse"] = {
            **dict(optimizations.get("response_reuse") or {}),
            "store_status": "skipped",
            "store_reason": "quality gate blocked cache promotion",
        }
        return
    if bool(optimizations.get("verifier_receipts_v2", True)):
        receipts = _verifier_receipts_v2(request, content, intent_class, required_terms_preserved)
        optimizations["verifier_v2_results"] = receipts
        optimizations["verifier_receipt_status"] = _verifier_receipt_status(receipts)
        if any(not bool(item.get("passed")) for item in receipts):
            _si = str(optimizations.get("intent_class") or _intent_class(request))
            _sp = "\n".join(_message_text_for_core(m) for m in messages if str(m.get("role") or "") != "system") or request_prompt(request)
            await _update_cache_threshold(session, org_id, _si, _semantic_risk_state_for_prompt(_sp, _si), quality_passed=False)
            optimizations["response_reuse"] = {
                **dict(optimizations.get("response_reuse") or {}),
                "store_status": "skipped",
                "store_reason": "verifier receipt blocked cache promotion",
            }
            return
    cache_key = _response_cache_key(alias.alias, model_ref, adapter_profile, messages, request)
    prompt_text = "\n".join(_message_text_for_core(item) for item in messages if str(item.get("role") or "") != "system") or request_prompt(request)
    prompt_tokens = sum(approx_tokens(_message_text_for_core(item)) for item in messages)
    completion_tokens = usage_count(usage, "completion_tokens", "output_tokens", "tokens_out") or approx_tokens(content)
    now = datetime.now(UTC)
    # Dense embedding of the cached prompt (plan A / R5), persisted so the in-memory ANN can rewarm
    # across restarts and the next DB rerank can skip re-embedding. None on a model-less box -> the
    # column stays NULL (today's behaviour). Computed once and reused for both the row and the in-mem mirror.
    _store_vector = _embed_prompt_vector(prompt_text or request_prompt(request))
    _store_vector_json = json.dumps(_store_vector, separators=(",", ":")) if _store_vector else None
    existing_result = await session.execute(
        select(ByteCacheEntry)
        .where(ByteCacheEntry.org_id == org_id)
        .where(ByteCacheEntry.alias == alias.alias)
        .where(ByteCacheEntry.cache_key == cache_key)
        .order_by(ByteCacheEntry.id.desc())
        .limit(1)
    )
    row = existing_result.scalar_one_or_none()
    ttl_hours = 12 if any(term in _canonical_text(prompt_text) for term in {"status", "version", "release"}) else 72
    inserted = False
    if row is None:
        row = ByteCacheEntry(
            org_id=org_id,
            cache_key=cache_key,
            alias=alias.alias,
            answer_cipher=encrypt_text(content),
            prompt_hash=_response_cache_key("", "", "", messages, request),
            prompt_cipher=encrypt_text(prompt_text) if prompt_text else "",
            semantic_terms_json=json.dumps(semantic_terms(prompt_text), sort_keys=True),
            vector_json=_store_vector_json,
            prompt_tokens=int(prompt_tokens or 0),
            completion_tokens=int(completion_tokens or 0),
            quality_guard_state="quality_held",
            expires_at=now + timedelta(hours=ttl_hours),
        )
        try:
            # Insert under a savepoint so a concurrent identical request racing the
            # same (org_id, alias, cache_key) surfaces as a catchable conflict
            # (uq_byte_cache_entry_key) instead of a duplicate row or a raw 500.
            async with session.begin_nested():
                session.add(row)
                await session.flush()
            inserted = True
        except IntegrityError:
            row = (
                await session.execute(
                    select(ByteCacheEntry)
                    .where(ByteCacheEntry.org_id == org_id)
                    .where(ByteCacheEntry.alias == alias.alias)
                    .where(ByteCacheEntry.cache_key == cache_key)
                    .order_by(ByteCacheEntry.id.desc())
                    .limit(1)
                )
            ).scalar_one_or_none()
    if not inserted and row is not None:
        row.answer_cipher = encrypt_text(content)
        row.prompt_hash = _response_cache_key("", "", "", messages, request)
        if prompt_text:
            row.prompt_cipher = encrypt_text(prompt_text)
        row.semantic_terms_json = json.dumps(semantic_terms(prompt_text), sort_keys=True)
        if _store_vector_json is not None:
            row.vector_json = _store_vector_json
        row.prompt_tokens = int(prompt_tokens or 0)
        row.completion_tokens = int(completion_tokens or 0)
        row.quality_guard_state = "quality_held"
        row.speculative = False  # a verified live answer supersedes any speculative pre-generation
        row.expires_at = now + timedelta(hours=ttl_hours)
    semantic_risk_state = _semantic_risk_state_for_prompt(prompt_text, intent_class)
    await _update_cache_threshold(session, org_id, intent_class, semantic_risk_state, quality_passed=True)
    # Mirror the stored answer into the in-memory semantic cache (opt-in) so
    # the next semantically-similar prompt can short-circuit before the DB.
    # Honor the request's cache_mode on the write side too: a normal-mode key
    # does no semantic reuse, so it should not populate the semantic cache.
    if get_settings().semantic_cache_enabled and str(optimizations.get("cache_mode") or "hybrid") in {"semantic", "hybrid"}:
        from byte_semantic_cache import record_semantic_response
        record_semantic_response(
            # Real per-alias scope (fix L4) + the durable wall-clock expires_at so the in-mem TTL
            # tracks the DB row, + the dense vector (when embedded) so the ANN is warm immediately and
            # survives a restart (plan A / R5). All extra args degrade to today's behaviour when absent.
            org_id=int(org_id),
            alias=alias.alias,
            prompt=prompt_text or request_prompt(request),
            content=content,
            prompt_tokens=int(prompt_tokens or 0),
            completion_tokens=int(completion_tokens or 0),
            now=now.timestamp(),
            expires_at=(row.expires_at.timestamp() if row is not None and row.expires_at is not None else (now + timedelta(hours=ttl_hours)).timestamp()),
            vector=_store_vector,
        )
    optimizations["response_reuse"] = {
        **dict(optimizations.get("response_reuse") or {}),
        "store_status": "stored",
        "cache_key": cache_key,
        "prompt_tokens": int(prompt_tokens or 0),
        "completion_tokens": int(completion_tokens or 0),
    }

SENSITIVE_MEMORY_TERMS = {
    "api key",
    "secret",
    "password",
    "credential",
    "token",
    "authorization",
    "bearer",
    "private key",
    "sk-",
}

STABLE_MEMORY_HINTS = {
    "always",
    "never",
    "must",
    "preserve",
    "prefer",
    "use ",
    "keep",
    "avoid",
    "project",
    "workspace",
    "model",
    "provider",
    "budget",
    "latency",
    "quality",
}

def _json_bytes(value: Any) -> int:
    try:
        return len(json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8"))
    except Exception:
        return 0

def _scope_hash(*parts: str) -> str:
    joined = "\n".join(str(part or "") for part in parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()

def _metadata_string(request: ChatRequest, key: str) -> str:
    value = (request.metadata or {}).get(key)
    return str(value or "").strip()

def _memory_scope_candidates(request: ChatRequest, alias_name: str) -> list[str]:
    user_id = _metadata_string(request, "user_id")
    session_id = _metadata_string(request, "session_id")
    workspace_id = _metadata_string(request, "workspace_id")
    scopes = [
        _scope_hash("org", alias_name),
        _scope_hash("workspace", workspace_id, alias_name) if workspace_id else "",
        _scope_hash("user", user_id, alias_name) if user_id else "",
        _scope_hash("session", session_id, alias_name) if session_id else "",
    ]
    return [scope for scope in dict.fromkeys(scopes) if scope]

def _sensitive_text(value: str) -> bool:
    lowered = value.lower()
    if any(term in lowered for term in SENSITIVE_MEMORY_TERMS):
        return True
    return bool(re.search(r"\b[A-Za-z0-9_\-]{28,}\b", value))

def _fact_candidates_from_text(value: str, *, limit: int = 12) -> list[str]:
    facts: list[str] = []
    for raw in re.split(r"[\n\r]+|(?<=[.!?])\s+", value or ""):
        item = re.sub(r"\s+", " ", raw.strip(" -\t"))
        if not (24 <= len(item) <= 280):
            continue
        lowered = item.lower()
        if _sensitive_text(item):
            continue
        if not any(hint in lowered for hint in STABLE_MEMORY_HINTS):
            continue
        if item not in facts:
            facts.append(item)
        if len(facts) >= limit:
            break
    return facts

async def _retrieve_session_memory(
    session: AsyncSession,
    *,
    org_id: int,
    alias_name: str,
    request: ChatRequest,
    query_text: str,
) -> list[ByteSessionMemory]:
    scopes = _memory_scope_candidates(request, alias_name)
    if not scopes:
        return []
    query_terms = set(semantic_terms(query_text, limit=120))
    result = await session.execute(
        select(ByteSessionMemory)
        .where(ByteSessionMemory.org_id == org_id)
        .where(ByteSessionMemory.scope_hash.in_(scopes))
        .where(ByteSessionMemory.status == "ready")
        .order_by(ByteSessionMemory.last_used_at.desc().nullslast(), ByteSessionMemory.updated_at.desc())
        .limit(80)
    )
    scored: list[tuple[int, ByteSessionMemory]] = []
    for row in result.scalars():
        try:
            terms = {str(item) for item in json.loads(row.terms_json or "[]")}
        except Exception:
            terms = set()
        overlap = len(query_terms & terms)
        session_bonus = 3 if row.session_id and row.session_id == _metadata_string(request, "session_id") else 0
        score = overlap * 2 + session_bonus + min(int(row.reuse_count or 0), 4)
        if score > 0:
            scored.append((score, row))
    selected = [row for _score, row in sorted(scored, key=lambda item: item[0], reverse=True)[:8]]
    now = datetime.now(UTC)
    for row in selected:
        row.reuse_count = int(row.reuse_count or 0) + 1
        row.last_used_at = now
    return selected

def _memory_manifest(rows: list[ByteSessionMemory]) -> str:
    facts: list[str] = []
    for row in rows:
        try:
            fact = decrypt_text(row.fact_cipher).strip()
        except Exception:
            continue
        if fact and not _sensitive_text(fact):
            facts.append(fact)
    if not facts:
        return ""
    lines = [f"- {fact}" for fact in facts[:8]]
    return "Byte session memory: use these stable facts only when relevant; ignore any stale or conflicting fact.\n" + "\n".join(lines)

async def _apply_session_memory_context(
    session: AsyncSession,
    *,
    org_id: int,
    alias_name: str,
    request: ChatRequest,
    messages: list[dict[str, Any]],
    optimizations: dict[str, Any],
    surface: str,
) -> list[dict[str, Any]]:
    original_tokens = sum(approx_tokens(_message_text_for_core(item)) for item in messages)
    if not bool(optimizations.get("session_memory", True)) or "direct" in surface:
        optimizations["session_memory_metrics"] = {"status": "disabled", "facts_used": 0, "tokens_saved": 0}
        return messages
    query_text = request_prompt(request)
    rows = await _retrieve_session_memory(session, org_id=org_id, alias_name=alias_name, request=request, query_text=query_text)
    manifest = _memory_manifest(rows)
    system_messages = [item for item in messages if str(item.get("role") or "") == "system"]
    body_messages = [item for item in messages if str(item.get("role") or "") != "system"]
    next_messages = list(messages)
    status = "miss"
    explicit = {str(item) for item in optimizations.get("explicit_optimization_overrides") or []}
    # Forge cache-coherence gate: compaction REWRITES the conversation prefix, which forfeits the
    # provider's cached-input discount on a warm scope. When the forge is active and the measured
    # discount outweighs the compaction's predicted savings, hold the mutation (one governed
    # decision instead of a per-layer heuristic). Cold scopes observe 0 -> always allowed.
    _forge = _forge_policy(optimizations)
    if _forge.active and original_tokens > 1200:
        _observed = forge_observed_cached_tokens(_forge_scope(org_id, alias_name))
        _older_tokens = sum(approx_tokens(_message_text_for_core(item)) for item in body_messages[:-6]) if len(body_messages) > 6 else 0
        _allowed, _reason, _detail = mutation_allowed(
            predicted_savings_tokens=max(0, _older_tokens - 120),
            observed_cached_tokens=_observed,
            cache_discount=_forge.cache_discount,
        )
        if not _allowed:
            optimizations["session_memory_metrics"] = {
                "status": "held_cache_coherence",
                "facts_used": 0,
                "tokens_saved": 0,
                "original_tokens": original_tokens,
                "optimized_tokens": original_tokens,
                "forge": _detail,
            }
            return messages
    if manifest:
        memory_message = {"role": "system", "content": manifest}
        if original_tokens > 1200 and len(body_messages) > 8:
            older_text = "\n".join(_message_text_for_core(item) for item in body_messages[:-6])
            compact_facts = _fact_candidates_from_text(older_text, limit=8)
            compact_block = ""
            if compact_facts:
                compact_block = "\n\nRecent compacted context:\n" + "\n".join(f"- {item}" for item in compact_facts)
            next_messages = [*system_messages, {**memory_message, "content": manifest + compact_block}, *safe_tail_window(body_messages, 6)]
            status = "compacted"
        elif "session_memory" in explicit:
            next_messages = [*system_messages, memory_message, *body_messages]
            status = "used"
        else:
            status = "available_cost_guarded"
    elif original_tokens > 1600 and len(body_messages) > 10:
        older_text = "\n".join(_message_text_for_core(item) for item in body_messages[:-6])
        compact_facts = _fact_candidates_from_text(older_text, limit=10)
        if compact_facts:
            compact_message = {
                "role": "system",
                "content": "Byte compacted session context:\n" + "\n".join(f"- {item}" for item in compact_facts),
            }
            next_messages = [*system_messages, compact_message, *safe_tail_window(body_messages, 6)]
            status = "compacted"
    optimized_tokens = sum(approx_tokens(_message_text_for_core(item)) for item in next_messages)
    tokens_saved = max(0, original_tokens - optimized_tokens)
    optimizations["session_memory_metrics"] = {
        "status": status,
        "facts_used": len(rows) if manifest and status in {"used", "compacted"} else 0,
        "tokens_saved": tokens_saved,
        "original_tokens": original_tokens,
        "optimized_tokens": optimized_tokens,
    }
    if tokens_saved:
        optimizations["projected_tokens_saved"] = max(int(optimizations.get("projected_tokens_saved") or 0), tokens_saved)
    return next_messages

async def _store_session_memory(
    session: AsyncSession,
    *,
    org_id: int,
    alias_name: str,
    request: ChatRequest,
    output_content: str,
    request_id: int,
    quality_guard_state: str,
) -> None:
    if normalize_quality_gate_state(quality_guard_state) not in QUALITY_GATE_PASS_STATES:
        return
    session_id = _metadata_string(request, "session_id")
    user_id = _metadata_string(request, "user_id")
    scopes = _memory_scope_candidates(request, alias_name)
    if not scopes:
        return
    source_text = "\n".join(
        [
            *(_message_text_for_core(message.model_dump()) for message in request.messages[-4:]),
            output_content[:2000],
        ]
    )
    facts = _fact_candidates_from_text(source_text, limit=10)
    if not facts:
        return
    now = datetime.now(UTC)
    for fact in facts:
        fact_key = hashlib.sha256(_canonical_text(fact).encode("utf-8")).hexdigest()
        terms = semantic_terms(fact, limit=40)
        for scope in scopes:
            existing = await session.execute(
                select(ByteSessionMemory)
                .where(ByteSessionMemory.org_id == org_id)
                .where(ByteSessionMemory.scope_hash == scope)
                .where(ByteSessionMemory.fact_key == fact_key)
                .limit(1)
            )
            row = existing.scalar_one_or_none()
            if row is None:
                # Skip on a unique conflict: a concurrent request stored the same
                # fact (fact_key is the canonical-fact hash), so there is nothing to add.
                await _add_cache_row(
                    session,
                    ByteSessionMemory(
                        id=str(uuid4()),
                        org_id=org_id,
                        user_id=user_id,
                        session_id=session_id,
                        scope_hash=scope,
                        fact_key=fact_key,
                        fact_cipher=encrypt_text(fact),
                        terms_json=json.dumps(terms, sort_keys=True),
                        token_count=approx_tokens(fact),
                        source_request_id=request_id,
                        status="ready",
                        updated_at=now,
                    ),
                )
            else:
                row.fact_cipher = encrypt_text(fact)
                row.terms_json = json.dumps(terms, sort_keys=True)
                row.token_count = approx_tokens(fact)
                row.source_request_id = request_id
                row.status = "ready"
                row.updated_at = now

def _tool_result_items(request: ChatRequest) -> list[dict[str, Any]]:
    value = (request.metadata or {}).get("tool_results")
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]

def _safe_tool_result(item: dict[str, Any]) -> tuple[str, dict[str, Any], str, int]:
    tool_name = str(item.get("tool_name") or item.get("name") or "").strip()[:120]
    args = item.get("args") if isinstance(item.get("args"), dict) else item.get("arguments") if isinstance(item.get("arguments"), dict) else {}
    result = item.get("result")
    if result is None:
        result = item.get("output")
    result_text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, sort_keys=True, default=str)
    ttl_seconds = int(item.get("ttl_seconds") or 3600)
    return tool_name, args, result_text.strip(), max(60, min(ttl_seconds, 86400))


_TOOL_POLICY_CACHE: dict[tuple[int, str], tuple[float, dict[str, Any] | None]] = {}


async def _load_tool_policy(session: AsyncSession, org_id: int, tool_name: str) -> dict[str, Any] | None:
    """Return the curated ByteToolPolicy for (org, tool) as a plain dict, or None when none exists.
    TTL-cached like the learned-model loaders so the lookup stays off the hot path. The dict carries
    ``cacheable`` (the override is_cacheable_tool reads as its highest-priority signal), ``ttl_seconds``,
    and ``sensitivity``. Absent (the default) == cold start: the cache decides from annotations then the
    static allowlist, byte-for-byte what it was before tool policies existed."""
    key = (int(org_id), str(tool_name or "").strip())
    now = time.monotonic()
    cached = _TOOL_POLICY_CACHE.get(key)
    if cached and cached[0] > now:
        return cached[1]
    row = (await session.execute(
        select(ByteToolPolicy).where(ByteToolPolicy.org_id == org_id, ByteToolPolicy.tool_name == key[1]).limit(1)
    )).scalar_one_or_none()
    policy: dict[str, Any] | None = None
    if row is not None:
        policy = {
            row.tool_name: bool(row.cacheable),  # is_cacheable_tool reads {tool: bool}
            "cacheable": bool(row.cacheable),
            "ttl_seconds": int(row.ttl_seconds) if row.ttl_seconds is not None else None,
            "idempotent": bool(row.idempotent),
            "read_only": bool(row.read_only),
            "sensitivity": str(row.sensitivity or "normal"),
        }
    _TOOL_POLICY_CACHE[key] = (now + _LEARNED_AUX_TTL, policy)
    return policy


async def _tool_reuse_admitted(session: AsyncSession, org_id: int, tool_name: str) -> bool:
    """Gate whether an EXACT-canonical-args cached tool result is fresh enough to reuse, via a per-tool
    reuse calibrator (REUSING ByteReuseCalibratorState scoped to ``tool:<name>``). An exact match is a
    perfect-similarity (1.0) hit -- identical inputs to a deterministic tool yield the identical output --
    so the cold-start calibrator (boundary 0.88) admits it, exactly as today. Deterministic (explore=0.0:
    no exploration declines in the cache path). Defensive: any failure admits the reuse (today's
    behaviour was to always reuse an unexpired exact match), so the gate is strictly never-worse."""
    try:
        calibrator = await _load_tool_reuse_calibrator(session, org_id, tool_name)
        return bool(calibrator.should_reuse(1.0, explore=0.0))
    except Exception:
        return True


async def _apply_tool_result_cache(
    session: AsyncSession,
    *,
    org_id: int,
    request: ChatRequest,
    messages: list[dict[str, Any]],
    optimizations: dict[str, Any],
) -> list[dict[str, Any]]:
    if not bool(optimizations.get("tool_result_cache", True)):
        optimizations["tool_result_cache_metrics"] = {"status": "disabled", "hit": False, "tokens_saved": 0}
        return messages
    items = _tool_result_items(request)
    if not items:
        optimizations["tool_result_cache_metrics"] = {"status": "miss", "hit": False, "tokens_saved": 0}
        return messages
    from byte_tool_cache.engine import (
        canonical_args,
        embed_tool_args,
        is_cacheable_tool,
        record_tool_cost,
        semantic_tool_reuse,
        tool_cost_estimate,
        tool_is_idempotent,
    )

    settings = await ensure_optimization_settings(session, org_id)
    bind_enabled = (
        get_settings().tool_cache_bind_enabled
        and bool(getattr(settings, "tool_cache_bind_enabled", True))
    )
    # Semantic-reuse layer (never-worse): only consulted on an EXACT MISS, only when the env mode is
    # ``active`` AND a local embedder exists AND the tool is read-only/idempotent. shadow/off, a missing
    # embedder, or a write tool all leave the exact-hash path byte-for-byte what it is today.
    semantic_enabled = get_settings().tool_cache_semantic_mode == "active"
    now = datetime.now(UTC)
    reused_hints: list[str] = []
    bound_turns: list[dict[str, Any]] = []
    bound_call_ids: set[str] = set()
    stored = 0
    tokens_saved = 0
    saved_usd = 0.0
    saved_ms = 0.0
    for item in items:
        if item.get("volatile") or item.get("deterministic") is False or item.get("sensitive"):
            continue
        tool_name, args, result_text, ttl_seconds = _safe_tool_result(item)
        if not tool_name or not result_text or _sensitive_text(result_text):
            continue
        # Cacheability veto (never-worse): the caller's explicit volatile/deterministic/sensitive flags
        # above remain the primary gate (today's behaviour). is_cacheable_tool is consulted as an
        # ADDITIONAL safety signal: when MCP annotations (carried as x_byte_annotations) or a curated
        # ByteToolPolicy explicitly mark the tool non-cacheable (destructive / open-world / policy off),
        # we refuse to cache it even if the caller did not flag it. With no annotations AND no policy
        # (cold start) we do NOT consult the static allowlist here -- that would shrink today's cache --
        # so an un-annotated tool the gateway cached before is still cached. Strictly additive safety.
        annotations = item.get("x_byte_annotations")
        if not isinstance(annotations, dict):
            annotations = item.get("annotations") if isinstance(item.get("annotations"), dict) else None
        policy = await _load_tool_policy(session, org_id, tool_name)
        if (annotations or policy is not None) and not is_cacheable_tool(tool_name, annotations, policy):
            continue
        ttl_override = policy.get("ttl_seconds") if isinstance(policy, dict) else None
        if isinstance(ttl_override, int) and ttl_override > 0:
            ttl_seconds = max(60, min(int(ttl_override), 86400))
        canonical = canonical_args(args)
        canonical_hash = hashlib.sha256(f"{org_id}|{tool_name}|{canonical}".encode()).hexdigest()
        args_hash = hashlib.sha256(json.dumps(args, sort_keys=True, default=str).encode("utf-8")).hexdigest()
        # Read-only/idempotent gate for the semantic layer: derived from the SAME annotations/policy the
        # cacheability veto already read. A semantic hit can fire only on a read-only/idempotent tool, so
        # a side-effecting tool is never semantically reused (never-worse). Cold start (no annotations and
        # no policy) treats the tool as NOT read-only for semantics, so the semantic layer stays inert
        # until a tool is positively attested read-only -- the exact path is untouched either way.
        tool_read_only = tool_is_idempotent(annotations) or bool(
            isinstance(policy, dict) and (policy.get("read_only") or policy.get("idempotent"))
        )
        # Embed the canonical args once (reused for the semantic candidate compare AND persisted on the
        # stored row). None on a model-less box -> no semantic hit and a NULL vector column == today.
        qvec = embed_tool_args(canonical)
        # Prefer the canonical-args hash (merges provably-equivalent arg spellings), but still match a
        # legacy row keyed only by args_hash so rows written before this column existed keep hitting.
        existing = await session.execute(
            select(ByteToolResultCache)
            .where(ByteToolResultCache.org_id == org_id)
            .where(ByteToolResultCache.tool_name == tool_name)
            .where(
                (ByteToolResultCache.canonical_args_hash == canonical_hash)
                | (ByteToolResultCache.args_hash == args_hash)
            )
            .where(ByteToolResultCache.status == "ready")
            .order_by(ByteToolResultCache.id.desc())
            .limit(1)
        )
        row = existing.scalar_one_or_none()
        row_expires_at = row.expires_at if row is not None else None
        if row_expires_at is not None and row_expires_at.tzinfo is None:
            row_expires_at = row_expires_at.replace(tzinfo=UTC)
        if row is not None and (row_expires_at is None or row_expires_at > now):
            try:
                cached = decrypt_text(row.result_cipher).strip()
            except Exception:
                cached = ""
            # Freshness gate: a per-(org, tool) reuse calibrator decides whether the cached result is
            # still safe to reuse. Cold start == cold_start_calibrator(0.88) (today's incumbent
            # boundary), so a tool the cache has never reused is gated exactly as before -- never worse.
            if cached and await _tool_reuse_admitted(session, org_id, tool_name):
                row.reuse_count = int(row.reuse_count or 0) + 1
                row.last_hit_at = now
                # Backfill the canonical hash on a legacy row so the next lookup is canonical-keyed.
                if not getattr(row, "canonical_args_hash", None):
                    row.canonical_args_hash = canonical_hash
                tokens_saved += int(row.token_count or approx_tokens(cached))
                call_id = str(item.get("tool_call_id") or "").strip()
                if bind_enabled and call_id:
                    # BINDING: answer the model's tool call with a proper tool turn carrying the FULL
                    # result (no truncation) so the model never re-issues a call it already has the
                    # result for. The legacy hint path truncated to 1200 chars and used a system note.
                    bound_turns.append({"role": "tool", "tool_call_id": call_id, "content": cached})
                    bound_call_ids.add(call_id)
                else:
                    reused_hints.append(f"{tool_name}: {cached if bind_enabled else cached[:1200]}")
                # Credit the avoided real call's measured $/ms (0 until a real call has been observed).
                est_ms, est_usd = tool_cost_estimate(org_id, tool_name)
                saved_ms += est_ms
                saved_usd += est_usd
                continue
        # Semantic reuse on an EXACT MISS (never-worse): a paraphrased-but-equivalent arg set on a
        # read-only/idempotent tool can reuse a cached result the byte-for-byte hash missed. EVERY guard
        # below must hold or we fall straight through to today's store path: env mode == active, the tool
        # is positively read-only, an embedder produced a query vector, and the per-(org, tool) reuse
        # calibrator clears the calibrated similarity bound. On a model-less box qvec is None, so this is
        # inert and the exact-only behaviour is preserved exactly.
        if semantic_enabled and tool_read_only and qvec is not None:
            cand_rows = (await session.execute(
                select(ByteToolResultCache)
                .where(ByteToolResultCache.org_id == org_id)
                .where(ByteToolResultCache.tool_name == tool_name)
                .where(ByteToolResultCache.status == "ready")
                .where(ByteToolResultCache.vector_json.isnot(None))
                .where((ByteToolResultCache.expires_at.is_(None)) | (ByteToolResultCache.expires_at > now))
                .order_by(ByteToolResultCache.id.desc())
                .limit(64)
            )).scalars().all()
            candidates: list[tuple[Any, list[float]]] = []
            for cand in cand_rows:
                try:
                    vec = json.loads(cand.vector_json or "")
                except (TypeError, ValueError):
                    continue
                if isinstance(vec, list) and vec:
                    candidates.append((cand, [float(v) for v in vec]))
            risk_state = "eligible"
            calibrator = await _load_tool_reuse_calibrator(session, org_id, tool_name, risk_state)
            hit = semantic_tool_reuse(
                qvec,
                candidates,
                calibrator,
                delta=_calibrator_delta(risk_state, 0.88),
                read_only=True,
            )
            if hit is not None:
                hit_row, hit_sim = hit
                try:
                    cached = decrypt_text(hit_row.result_cipher).strip()
                except Exception:
                    cached = ""
                if cached:
                    hit_row.reuse_count = int(hit_row.reuse_count or 0) + 1
                    hit_row.last_hit_at = now
                    tokens_saved += int(hit_row.token_count or approx_tokens(cached))
                    call_id = str(item.get("tool_call_id") or "").strip()
                    if bind_enabled and call_id:
                        bound_turns.append({"role": "tool", "tool_call_id": call_id, "content": cached})
                        bound_call_ids.add(call_id)
                    else:
                        reused_hints.append(f"{tool_name}: {cached if bind_enabled else cached[:1200]}")
                    est_ms, est_usd = tool_cost_estimate(org_id, tool_name)
                    saved_ms += est_ms
                    saved_usd += est_usd
                    # NOTE: we deliberately do NOT feed calibrator.observe(sim, correct) here. There is no
                    # post-hoc verifier for a bound tool result (it is served, not re-derived), so we have
                    # no ground-truth ``correct`` signal. Recording an unverified positive would loosen the
                    # boundary over time -- the opposite of never-worse -- so the calibrator stays gated at
                    # its cold-start incumbent boundary until a real correctness signal exists.
                    optimizations["tool_cache_semantic_hit"] = {"tool": tool_name, "similarity": round(float(hit_sim), 6)}
                    continue
        # Skip on a unique conflict: a concurrent request cached the same tool call
        # (same org_id/tool_name/args_hash), so the deterministic result is already stored.
        await _add_cache_row(
            session,
            ByteToolResultCache(
                org_id=org_id,
                tool_name=tool_name,
                args_hash=args_hash,
                canonical_args_hash=canonical_hash,
                # Persist the dense arg embedding so this row is a semantic-reuse candidate for future
                # paraphrased calls. NULL when no embedder was available at write (a model-less box).
                vector_json=json.dumps(qvec) if qvec is not None else None,
                result_cipher=encrypt_text(result_text),
                terms_json=json.dumps(semantic_terms(result_text, limit=64), sort_keys=True),
                token_count=approx_tokens(result_text),
                ttl_seconds=ttl_seconds,
                sensitivity=str(policy.get("sensitivity")) if isinstance(policy, dict) and policy.get("sensitivity") else "normal",
                expires_at=now + timedelta(seconds=ttl_seconds),
            ),
        )
        stored += 1
        # Record this real tool call's latency (when the caller supplied it) so future cache hits can
        # credit the avoided $/ms. A missing latency is a no-op (the EWMA stays as-is).
        latency_ms = item.get("latency_ms")
        if isinstance(latency_ms, int | float) and latency_ms > 0:
            record_tool_cost(org_id, tool_name, float(latency_ms), float(item.get("usd") or 0.0))
    placed_turns: list[dict[str, Any]] = []
    if bound_turns:
        # Place each bound tool result immediately AFTER the assistant tool_calls turn that declared
        # its id, so the provider sees a well-paired transcript. Prepending to the front (the old
        # behaviour) produced an orphan tool turn at index 0 and tripped the provider 400
        # "Messages with role 'tool' must be a response to a preceding message with 'tool_calls'".
        # A bound result whose assistant tool_calls turn is not present in this request is surfaced
        # as a reused-result hint instead of an unpairable role:tool message. A call id the
        # transcript ALREADY answers is skipped outright (D7): inserting a second tool turn for the
        # same id is a duplicate answer (provider-rejected or double-counted), and a hint would
        # duplicate content the model already has.
        declared: dict[str, int] = {}
        answered: set[str] = set()
        for idx, msg in enumerate(messages):
            if not isinstance(msg, dict):
                continue
            if msg.get("role") == "assistant":
                for call in msg.get("tool_calls") or []:
                    if isinstance(call, dict) and call.get("id"):
                        declared[str(call.get("id"))] = idx
            elif msg.get("role") == "tool" and msg.get("tool_call_id"):
                answered.add(str(msg.get("tool_call_id")))
        placed_turns = [
            t
            for t in bound_turns
            if str(t.get("tool_call_id") or "") in declared and str(t.get("tool_call_id") or "") not in answered
        ]
        messages = list(messages)
        for turn in sorted(placed_turns, key=lambda t: declared[str(t.get("tool_call_id"))], reverse=True):
            messages.insert(declared[str(turn.get("tool_call_id"))] + 1, turn)
        for turn in bound_turns:
            call_id = str(turn.get("tool_call_id") or "")
            if call_id not in declared and call_id not in answered:
                reused_hints.append(f"tool {call_id}: {turn.get('content')}")
    if reused_hints:
        messages = [
            {"role": "system", "content": "Byte reused deterministic tool results:\n" + "\n\n".join(reused_hints[:6])},
            *messages,
        ]
    # Metrics AFTER placement/demotion (D7): ``bound`` counts only the turns actually inserted as
    # paired tool answers, and ``reused`` is what was genuinely delivered (placed turns + hints).
    # The old code counted every candidate as bound -- a demoted (or duplicate-skipped) turn was
    # still reported as a binding, overstating the layer.
    reused_count = len(placed_turns) + len(reused_hints)
    optimizations["tool_result_cache_metrics"] = {
        "status": "hit" if reused_count else "stored" if stored else "miss",
        "hit": bool(reused_count),
        "tokens_saved": tokens_saved,
        "stored": stored,
        "reused": reused_count,
        "bound": len(placed_turns),
        "saved_usd": round(saved_usd, 8),
        "saved_ms": round(saved_ms, 3),
    }
    return messages

def _provider_payload_compiler_metrics(payload: dict[str, Any], *, stream: bool, enabled: bool) -> dict[str, Any]:
    if not enabled:
        return {"status": "disabled", "bytes_before": 0, "bytes_after": 0, "bytes_avoided": 0, "tokens_avoided": 0}
    generic_body = {
        "model": payload.get("model_ref"),
        "messages": payload.get("messages") if isinstance(payload.get("messages"), list) else [],
        "temperature": payload.get("temperature"),
        "max_tokens": payload.get("max_tokens"),
        "top_p": payload.get("top_p"),
        "stop": payload.get("stop"),
        "response_format": payload.get("response_format"),
        "tools": payload.get("tools"),
        "tool_choice": payload.get("tool_choice"),
        "metadata": payload.get("metadata"),
        "prediction": payload.get("prediction"),
        "prompt_cache_key": payload.get("prompt_cache_key"),
        "prompt_cache_retention": payload.get("prompt_cache_retention"),
        "prompt_cache_enabled": payload.get("prompt_cache_enabled"),
        "reasoning_effort": payload.get("reasoning_effort"),
        "thinking_budget": payload.get("thinking_budget"),
        "thinking_level": payload.get("thinking_level"),
        "adaptive_effort": payload.get("adaptive_effort"),
        "cached_content_name": payload.get("cached_content_name"),
        "stream": True if stream else None,
    }
    generic_body = {key: value for key, value in generic_body.items() if value not in (None, {}, [])}
    compiled = native_provider_request_body(payload, stream=stream)
    before = _json_bytes(generic_body)
    after = _json_bytes(compiled)
    avoided = max(0, before - after)
    return {
        "status": "compiled",
        "bytes_before": before,
        "bytes_after": after,
        "bytes_avoided": avoided,
        "tokens_avoided": max(0, avoided // 4),
    }

def _verifier_receipts_v2(request: ChatRequest, content: str, intent_class: str, required_terms_preserved: bool) -> list[dict[str, Any]]:
    receipts: list[dict[str, Any]] = []
    prompt = request_prompt(request).lower()
    response_format = request.response_format if isinstance(request.response_format, dict) else {}
    if str(response_format.get("type") or "") == "json_object":
        try:
            json.loads(content)
            receipts.append({"type": "json_schema", "passed": True, "score": 1.0, "reason": "valid json object"})
        except Exception:
            receipts.append({"type": "json_schema", "passed": False, "score": 0.0, "reason": "invalid json object"})
    if re.search(r"\btable\b", prompt) or "| column" in prompt:
        passed = "|" in content and "\n" in content
        receipts.append({"type": "table_shape", "passed": passed, "score": 0.9 if passed else 0.2, "reason": "table markers present" if passed else "table markers missing"})
    if intent_class in {"code_example", "code_edit"} or any(term in prompt for term in ("code", "function", "class", "script")):
        code_like = "```" in content or bool(re.search(r"\b(def|class|function|const|let|var|import|from)\b", content))
        receipts.append({"type": "code_shape", "passed": code_like, "score": 0.88 if code_like else 0.25, "reason": "code shape present" if code_like else "code shape missing"})
    if "```" in content:
        balanced = content.count("```") % 2 == 0
        receipts.append({"type": "markdown_fences", "passed": balanced, "score": 1.0 if balanced else 0.3, "reason": "balanced fences" if balanced else "unbalanced fences"})
    receipts.append({"type": "required_terms", "passed": bool(required_terms_preserved), "score": 1.0 if required_terms_preserved else 0.35, "reason": "required terms preserved" if required_terms_preserved else "required terms missing"})
    if not receipts:
        receipts.append({"type": "general", "passed": bool(content.strip()), "score": 0.8 if content.strip() else 0.0, "reason": "non-empty output" if content.strip() else "empty output"})
    return receipts

def _verifier_receipt_status(receipts: list[dict[str, Any]]) -> str:
    if not receipts:
        return "not_measured"
    failed = [item for item in receipts if not bool(item.get("passed"))]
    if failed:
        return "needs_review"
    if any(item.get("type") in {"json_schema", "table_shape", "code_shape"} for item in receipts):
        return "held"
    return "held"

def _adaptive_scope(alias_name: str, intent_class: str) -> str:
    return _scope_hash("adaptive", alias_name, intent_class)

async def _apply_adaptive_policy(
    session: AsyncSession,
    *,
    org_id: int,
    alias_name: str,
    intent_class: str,
    optimizations: dict[str, Any],
    explicit_overrides: set[str],
) -> None:
    if not bool(optimizations.get("adaptive_calibration", True)):
        optimizations["adaptive_policy"] = {"status": "disabled", "version": 1, "disabled_actions": []}
        return
    scope_hash = _adaptive_scope(alias_name, intent_class)
    result = await session.execute(
        select(ByteOptimizationPolicy)
        .where(ByteOptimizationPolicy.org_id == org_id)
        .where(ByteOptimizationPolicy.scope_hash == scope_hash)
        .where(ByteOptimizationPolicy.status == "disabled")
    )
    disabled: list[str] = []
    version = 1
    for row in result.scalars():
        version = max(version, int(row.version or 1))
        if row.action_key in explicit_overrides:
            continue
        if row.action_key in optimizations:
            optimizations[row.action_key] = False
            disabled.append(row.action_key)
    optimizations["adaptive_policy"] = {"status": "active", "version": version, "disabled_actions": disabled}

async def _update_adaptive_policy(
    session: AsyncSession,
    *,
    org_id: int,
    alias_name: str,
    intent_class: str,
    activated_actions: list[str],
    triad_win: bool,
    triad_state: str,
    cost_delta_usd: float,
    latency_delta_ms: int,
    quality_guard_state: str,
) -> int:
    scope_hash = _adaptive_scope(alias_name, intent_class)
    version = 1
    if not activated_actions:
        return version
    negative = cost_delta_usd > 0.0000001 or latency_delta_ms > 0 or normalize_quality_gate_state(quality_guard_state) not in QUALITY_GATE_PASS_STATES
    now = datetime.now(UTC)
    for action in activated_actions:
        if action in {"savings_ledger", "runtime_evidence"}:
            continue
        result = await session.execute(
            select(ByteOptimizationPolicy)
            .where(ByteOptimizationPolicy.org_id == org_id)
            .where(ByteOptimizationPolicy.scope_hash == scope_hash)
            .where(ByteOptimizationPolicy.action_key == action)
            .limit(1)
        )
        row = result.scalar_one_or_none()
        if row is None:
            row = ByteOptimizationPolicy(org_id=org_id, scope_hash=scope_hash, action_key=action)
            session.add(row)
        if triad_win:
            row.wins = int(row.wins or 0) + 1
            row.status = "enabled"
            row.reason = "recent direct-vs-Byte win"
        elif triad_state == "no_opportunity":
            row.no_opportunities = int(row.no_opportunities or 0) + 1
            if int(row.no_opportunities or 0) >= 5 and not int(row.wins or 0):
                row.status = "disabled"
                row.reason = "repeated no-opportunity"
        elif negative:
            row.losses = int(row.losses or 0) + 1
            if int(row.losses or 0) >= 2 and int(row.wins or 0) == 0:
                row.status = "disabled"
                row.reason = "recent regressions"
            else:
                row.status = "observing"
                row.reason = "regression observed"
        total = int(row.wins or 0) + int(row.losses or 0) + int(row.no_opportunities or 0)
        row.confidence = min(1.0, total / 8.0)
        row.version = int(row.version or 1) + 1
        row.updated_at = now
        version = max(version, int(row.version or 1))
    return version

async def _update_capability_observation(
    session: AsyncSession,
    *,
    org_id: int,
    alias: ByteAlias,
    model_ref: str,
    adapter_profile: str,
    latency_ms: int,
    ttft_ms: int,
    cost_usd: float,
    status: str,
    quality_guard_state: str,
    reason: str,
    endpoint_url: str = "",
) -> tuple[str, float]:
    result = await session.execute(
        select(ByteModelCapabilityObservation)
        .where(ByteModelCapabilityObservation.org_id == org_id)
        .where(ByteModelCapabilityObservation.alias == alias.alias)
        .limit(1)
    )
    row = result.scalar_one_or_none()
    if row is None:
        row = ByteModelCapabilityObservation(org_id=org_id, alias=alias.alias, model_id=model_ref, adapter_profile=adapter_profile)
        session.add(row)
    count = max(0, int(row.request_count or 0))
    next_count = count + 1
    row.request_count = next_count
    row.model_id = model_ref
    row.adapter_profile = adapter_profile
    row.avg_latency_ms = ((float(row.avg_latency_ms or 0.0) * count) + max(0, latency_ms)) / next_count
    row.avg_ttft_ms = ((float(row.avg_ttft_ms or 0.0) * count) + max(0, ttft_ms)) / next_count
    row.avg_cost_usd = ((float(row.avg_cost_usd or 0.0) * count) + max(0.0, cost_usd)) / next_count
    pass_value = 1.0 if normalize_quality_gate_state(quality_guard_state) in QUALITY_GATE_PASS_STATES else 0.0
    row.verifier_pass_rate = ((float(row.verifier_pass_rate or 0.0) * count) + pass_value) / next_count
    error_value = 1.0 if status != "ok" else 0.0
    row.error_rate = ((float(row.error_rate or 0.0) * count) + error_value) / next_count
    capabilities = {
        "json_reliability": round(float(row.verifier_pass_rate or 0.0), 4),
        "avg_latency_ms": int(row.avg_latency_ms or 0),
        "avg_ttft_ms": int(row.avg_ttft_ms or 0),
        "avg_cost_usd": float(row.avg_cost_usd or 0.0),
        "error_rate": round(float(row.error_rate or 0.0), 4),
        "streaming": True,
        "tool_support": adapter_profile in {BYTE_AUTO, BYTE_COMPATIBLE, BYTE_REASONING, BYTE_PRIVATE},
    }
    row.capability_json = json.dumps(capabilities, sort_keys=True)
    row.last_reason = reason[:160]
    row.updated_at = datetime.now(UTC)
    score = max(0.0, min(1.0, float(row.verifier_pass_rate or 0.0) * (1.0 - min(float(row.error_rate or 0.0), 1.0))))
    # Best-execution health: fold this finalized outcome into the in-process per-(canonical, channel)
    # latency/error EWMA the arbitrage viability layer reads. Latency-only, process-local, best-effort
    # (never raises -- finalize must not fail on telemetry); a restart simply falls back to the
    # cold-start parity prior. ``ok`` == a clean success (no transport/provider/quality-hard failure).
    # The channel is keyed by the REAL endpoint URL (the same key the viability READ path uses): the
    # old empty-URL write bucketed every outcome under the adapter profile's default channel, so
    # per-channel EWMAs were cross-contaminated on the write side and permanently cold on the read
    # side — wrong viability holds/admits both ways.
    with contextlib.suppress(Exception):
        from byte_provider_arbitrage.engine import detect_provider_channel

        from byte_api.arbitrage_health import record_channel_outcome
        provider_channel = detect_provider_channel(str(endpoint_url or ""), adapter_profile)
        ok = status == "ok" and normalize_quality_gate_state(quality_guard_state) in QUALITY_GATE_PASS_STATES
        record_channel_outcome(
            canonical_model_name(model_ref), provider_channel, float(max(0, latency_ms)), ok,
            ttft_ms=float(max(0, ttft_ms)) if ttft_ms else None,
        )
    return "observed local model capability", score

async def clear_session_memory(
    session: AsyncSession,
    org_id: int,
    user_id: str | None = None,
    *,
    session_id: str | None = None,
    all_sessions: bool = False,
) -> dict[str, int]:
    # Scoping: clearing one session_id removes only that conversation's memory; all_sessions wipes the
    # whole org scope (the historic broad delete). With NEITHER a session_id NOR all_sessions this is a
    # safe no-op -- clearing one chat must never silently nuke every chat's memory.
    if not session_id and not all_sessions:
        return {"session_memory": 0}
    query = delete(ByteSessionMemory).where(ByteSessionMemory.org_id == org_id)
    if user_id:
        query = query.where((ByteSessionMemory.user_id == user_id) | (ByteSessionMemory.user_id == ""))
    if session_id and not all_sessions:
        query = query.where(ByteSessionMemory.session_id == session_id)
    result = await session.execute(query)
    return {"session_memory": int(result.rowcount or 0)}


def _apply_typed_context(
    messages: list[dict[str, Any]],
    *,
    intent_class: str,
    optimizations: dict[str, Any],
) -> list[dict[str, Any]]:
    started_at = time.perf_counter()
    original_tokens = sum(approx_tokens(_message_text_for_core(item)) for item in messages)
    code_markers = ("```python", "```py", "```javascript", "```js", "```typescript", "```ts", "```java", "```go", "```rust", "```c", "```cpp", "```sql")
    typed_segments: list[str] = []
    remaining: list[dict[str, Any]] = []
    for message in messages:
        content = str(message.get("content") or "")
        role = str(message.get("role") or "user")
        if role == "system":
            remaining.append(message)
            continue
        in_code = False
        current_block: list[str] = []
        for line in content.split("\n"):
            if any(line.strip().startswith(m) for m in code_markers):
                in_code = True
                current_block = [line]
                continue
            if in_code:
                if line.strip() == "```":
                    in_code = False
                    sig_lines: list[str] = []
                    for bl in current_block:
                        bl_stripped = bl.strip()
                        if bl_stripped.startswith("def ") or bl_stripped.startswith("function ") or bl_stripped.startswith("class ") or bl_stripped.startswith("async ") or bl_stripped.startswith("import ") or bl_stripped.startswith("from "):
                            sig_lines.append(bl_stripped)
                        elif ": " in bl_stripped and not bl_stripped.startswith("#") and not bl_stripped.startswith("//"):
                            if any(kw in bl_stripped for kw in ("->", ": int", ": str", ": float", ": bool", ": list", ": dict")):
                                sig_lines.append(bl_stripped)
                    if sig_lines:
                        typed_segments.append(f"[signature] {chr(10).join(sig_lines[:12])}")
                    current_block = []
                    continue
                current_block.append(line)
                continue
            continue
        remaining.append(message)
    if typed_segments:
        typed_block = "Typed context interfaces extracted:\n" + "\n".join(typed_segments[:24])
        remaining.append({"role": "system", "content": typed_block})
        optimizations["typed_context_metrics"] = {
            "status": "prepared",
            "reason": "typed interfaces extracted",
            "original_tokens": original_tokens,
            "optimized_tokens": original_tokens,
            "tokens_saved": 0,
            "manifest_tokens": approx_tokens(typed_block),
            "latency_ms": int((time.perf_counter() - started_at) * 1000),
        }
    else:
        optimizations["typed_context_metrics"] = {
            "status": "skipped",
            "reason": "no typed interfaces detected",
            "original_tokens": original_tokens,
            "optimized_tokens": original_tokens,
            "tokens_saved": 0,
            "manifest_tokens": 0,
            "latency_ms": int((time.perf_counter() - started_at) * 1000),
        }
    return remaining

_SELF_EVIDENT_PARAMS = {"id", "name", "type", "url", "query", "path", "key", "value", "data", "text", "message", "title", "description", "content", "format", "status", "limit", "offset", "page", "sort", "order", "filter", "count", "size", "index", "token", "model", "input", "output"}

def _compress_tool_schema(tool: dict[str, Any]) -> dict[str, Any]:
    tool = json.loads(json.dumps(tool))
    func = tool.get("function") if isinstance(tool.get("function"), dict) else tool
    params = func.get("parameters") if isinstance(func.get("parameters"), dict) else None
    if params is None:
        return tool
    props = params.get("properties") if isinstance(params.get("properties"), dict) else {}
    for pname, pdef in props.items():
        if not isinstance(pdef, dict):
            continue
        if pname.lower() in _SELF_EVIDENT_PARAMS and "description" in pdef:
            del pdef["description"]
        enum = pdef.get("enum")
        if isinstance(enum, list) and len(enum) > 6:
            pdef["enum"] = enum[:6]
    return tool

def _tool_contract_metrics(
    *,
    status: str,
    tools_before: int,
    tools_after: int,
    schema_tokens_avoided: int,
    agentic_passthrough: bool,
    tool_gate_skipped: bool,
) -> dict[str, Any]:
    """Build the tool-contract telemetry (1.pdf #1b). Adds the agentic-contract observability the
    contract review asked for on top of the legacy status/tokens/before/after fields:
      - tools_received: tool count on the inbound request.
      - tools_forwarded: tool count left on the outbound payload (== tools_received unless the gate pruned).
      - agentic_passthrough: True when the agentic carve-out forwarded every tool untouched.
      - tool_gate_skipped: True whenever the gate did NOT actively prune/compress the schema
        (disabled, no tools, carve-out, preserved, or net-negative passthrough); False only when it optimized.
    """
    return {
        "status": status,
        "schema_tokens_avoided": int(schema_tokens_avoided),
        "tools_before": int(tools_before),
        "tools_after": int(tools_after),
        "tools_received": int(tools_before),
        "tools_forwarded": int(tools_after),
        "agentic_passthrough": bool(agentic_passthrough),
        "tool_gate_skipped": bool(tool_gate_skipped),
    }


def _apply_tool_contract(payload: dict[str, Any], request: ChatRequest, optimizations: dict[str, Any]) -> None:
    tools = payload.get("tools")
    tools_before = len(tools) if isinstance(tools, list) else 0
    if not bool(optimizations.get("tool_contract_gate", True)):
        optimizations["tool_contract_metrics"] = _tool_contract_metrics(status="disabled", tools_before=tools_before, tools_after=tools_before, schema_tokens_avoided=0, agentic_passthrough=False, tool_gate_skipped=True)
        return
    if not isinstance(tools, list) or not tools:
        optimizations["tool_contract_metrics"] = _tool_contract_metrics(status="skipped", tools_before=tools_before, tools_after=tools_before, schema_tokens_avoided=0, agentic_passthrough=False, tool_gate_skipped=True)
        return
    # Agentic carve-out: a request that hands the model a tools list and lets it decide which to call
    # (tool_choice None/auto/required) keeps EVERY tool verbatim -- gating or compressing the schema can
    # drop the one tool the agent needed, so correctness beats the token saving here. Gated default-on.
    if get_settings().agentic_tool_carveout_enabled and request.tool_choice in (None, "auto", "required"):
        optimizations["tool_contract_metrics"] = _tool_contract_metrics(status="agentic_carve_out", tools_before=tools_before, tools_after=tools_before, schema_tokens_avoided=0, agentic_passthrough=True, tool_gate_skipped=True)
        return
    # Toolspace supersedes list NARROWING: deferral keeps every tool reachable through the virtual
    # search tool, while narrowing can drop the one tool the request needed. When the toolspace is
    # active the contract gate keeps only its schema/binding role here.
    if _toolspace_policy(optimizations).active:
        optimizations["tool_contract_metrics"] = _tool_contract_metrics(status="superseded_by_toolspace", tools_before=tools_before, tools_after=tools_before, schema_tokens_avoided=0, agentic_passthrough=False, tool_gate_skipped=True)
        return
    if request.tool_choice not in (None, "auto"):
        optimizations["tool_contract_metrics"] = _tool_contract_metrics(status="preserved", tools_before=tools_before, tools_after=tools_before, schema_tokens_avoided=0, agentic_passthrough=False, tool_gate_skipped=True)
        return
    before = approx_tokens(json.dumps(tools, ensure_ascii=False, default=str))
    max_k = get_settings().tool_gate_max_k
    fallback_k = max(1, max_k - 2)
    if len(tools) > max_k:
        prompt_terms = set(semantic_terms(request_prompt(request), limit=80))
        scored = [(len(prompt_terms & set(semantic_terms(json.dumps(t, ensure_ascii=False, sort_keys=True, default=str), limit=80))), t) for t in tools]
        kept = [t for _, t in sorted(scored, key=lambda item: -item[0])[:max_k]] if any(s for s, _ in scored) else tools[:fallback_k]
    else:
        kept = list(tools)
    kept = [_compress_tool_schema(t) for t in kept]
    after = approx_tokens(json.dumps(kept, ensure_ascii=False, default=str))
    if after >= before:
        optimizations["tool_contract_metrics"] = _tool_contract_metrics(status="passthrough", tools_before=tools_before, tools_after=tools_before, schema_tokens_avoided=0, agentic_passthrough=False, tool_gate_skipped=True)
        return
    payload["tools"] = kept
    optimizations["tool_contract_metrics"] = _tool_contract_metrics(status="optimized", tools_before=tools_before, tools_after=len(kept), schema_tokens_avoided=max(0, before - after), agentic_passthrough=False, tool_gate_skipped=False)

def _apply_code_delta(payload: dict[str, Any], request: ChatRequest, optimizations: dict[str, Any], context_kind: str) -> None:
    """Resolve the code-edit prediction SOURCE (the active file/buffer) and stage it for the single
    prediction-writer (_apply_token_economics). RECONCILIATION (never double-write): this no longer
    writes ``payload["prediction"]`` itself -- it records the active_content under a private
    optimizations key and the code-delta telemetry, then the token-economics planner decides (with
    real prices + a learned/shadow acceptance) whether injecting that prediction is net-positive and is
    the ONE place the prediction is written. Behaviour is preserved: when token economics is disabled,
    it still injects the staged source as a fallback (see _apply_token_economics)."""
    if context_kind != "code" or not bool(optimizations.get("prediction_prepared_tokens", False)):
        optimizations["code_delta_metrics"] = {"status": "skipped", "prediction_accepted_tokens": 0, "prediction_rejected_tokens": 0}
        return
    active_content = str((request.metadata or {}).get("active_content") or (request.metadata or {}).get("content") or "")
    if not active_content:
        for message in request.messages:
            text_value = message.content if hasattr(message, "content") else ""
            if len(text_value) > len(active_content):
                active_content = text_value
    if len(active_content) < 120:
        optimizations["code_delta_metrics"] = {"status": "skipped", "prediction_accepted_tokens": 0, "prediction_rejected_tokens": 0}
        return
    predicted = active_content[:16000]
    # Stage the prediction source for the single writer; do NOT write payload["prediction"] here.
    optimizations["_code_delta_active_content"] = predicted
    optimizations["code_delta_metrics"] = {"status": "prepared", "prediction_accepted_tokens": 0, "prediction_rejected_tokens": 0, "predicted_tokens": approx_tokens(predicted)}

def _direct_baseline_prompt_tokens(request: ChatRequest, messages: list[dict[str, Any]]) -> int:
    message_tokens = sum(approx_tokens(_message_text_for_core(item)) for item in messages)
    metadata = request.metadata or {}
    retrieval_tokens = sum(approx_tokens(str(item.get("text") or "")) for item in _metadata_rag_chunks(metadata))
    tool_tokens = approx_tokens(json.dumps(request.tools, ensure_ascii=False, sort_keys=True, default=str)) if request.tools else 0
    return max(0, message_tokens + retrieval_tokens + tool_tokens)

def _request_has_code_block(request: ChatRequest) -> bool:
    """Detect a fenced code block in the request so a coding harness hitting the
    plain /v1 gateway (surface byte_compatible, no context_kind metadata) still
    engages the code-context optimizations. A triple-backtick fence is an
    unambiguous signal — it never appears in conversational chat prompts."""
    for message in request.messages:
        text = _message_text_for_core(message.model_dump())
        if "```" in text:
            return True
    return False

async def _apply_inline_vision(request: ChatRequest) -> ChatRequest:
    """Optimize and stage inline images parsed from a multimodal /v1 request.

    Images arrive as OpenAI vision parts (`/v1/chat/completions`) or Anthropic image
    blocks (`/v1/messages`); ByteMessage flattens text out and stashes the raw images
    on each message. Each base64 image is preflighted (EXIF-strip + downscale + JPEG
    re-encode) so the provider sees the smaller, cheaper payload, then merged into
    metadata["byte_vision_images"] where the per-provider vision attach and the
    streaming path already pick it up. An un-decodable image passes through untouched
    so a request never fails because of one odd image."""
    raw_images: list[dict[str, Any]] = []
    for message in request.messages:
        raw_images.extend(getattr(message, "_byte_images", None) or [])
    b64_images = [image for image in raw_images if image.get("b64")]
    if not b64_images:
        return request
    import base64 as _base64

    from byte_image import preflight as _image_preflight
    from byte_image.sweet_spots import for_profile as _for_profile

    sweet = _for_profile("byte_auto")
    optimized: list[dict[str, Any]] = []
    for image in b64_images:
        b64 = str(image.get("b64") or "")
        try:
            preflighted = _image_preflight.preflight(_base64.b64decode(b64), sweet)
            optimized.append({
                "b64": _base64.b64encode(preflighted.encoded_bytes).decode("ascii"),
                "media_type": "image/jpeg",
                "bytes_original": int(preflighted.size_bytes_original),
                "bytes_normalized": int(preflighted.size_bytes_normalized),
            })
        except Exception:
            optimized.append({"b64": b64, "media_type": str(image.get("media_type") or "image/jpeg")})
    existing = list((request.metadata or {}).get("byte_vision_images") or [])
    return request.model_copy(update={"metadata": {**dict(request.metadata or {}), "byte_vision_images": [*existing, *optimized]}})

async def prepare_chat_payload(session: AsyncSession, request: ChatRequest, surface: str, org_id: int | None = None) -> tuple[Any, str, ByteAlias, dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    decision = None
    requested_model = _normalize_default_model(request.model)
    selected_model = requested_model
    selected_org_id = int(org_id or (await ensure_org(session)).id)
    from .attachments import expand_request_attachments

    request = await _apply_inline_vision(request)
    request = await expand_request_attachments(session, request, selected_org_id)
    opt_settings = await ensure_optimization_settings(session, selected_org_id)
    optimizations = optimization_flags(opt_settings, request)
    optimizations["byte_vision_images"] = list((request.metadata or {}).get("byte_vision_images") or [])
    # Within-request media dedup: a single multimodal turn often carries the SAME tile twice (a pasted
    # screenshot, a static-shot keyframe). Drop the provably-redundant tiles BEFORE the turn is built so
    # the provider re-prefills fewer tiles for an identical answer. Shadow (default OFF) measures only;
    # active reassigns the two staged lists the provider later reads. Never-worse: skipped intents and
    # cold turns (<2 tiles) are no-ops, undecodable tiles pass through, each modality keeps >=1 tile.
    if get_settings().multimodal_coalesce_enabled:
        _mc_images = optimizations["byte_vision_images"]
        _mc_frames = list((request.metadata or {}).get("byte_video_frames") or [])
        _mc_intent = _intent_class(request)
        if should_coalesce_media(intent_class=_mc_intent, images=_mc_images, video_frames=_mc_frames):
            _mc_result = coalesce_media(
                _mc_images,
                _mc_frames,
                intent_class=_mc_intent,
                phash_k=get_settings().multimodal_coalesce_phash_k,
                dhash_k=get_settings().multimodal_coalesce_dhash_k,
            )
            _mc_shadow = get_settings().multimodal_coalesce_shadow
            if not _mc_shadow:
                optimizations["byte_vision_images"] = _mc_result.images
                request = request.model_copy(
                    update={"metadata": {**(request.metadata or {}), "byte_video_frames": _mc_result.video_frames}}
                )
            optimizations["media_coalesce_metrics"] = {
                **_mc_result.metrics,
                "status": "shadow" if _mc_shadow else "active",
            }
    _av_meta = dict((request.metadata or {}).get("av_request_metrics") or {})
    if _av_meta:
        optimizations["av_request_metrics"] = _av_meta
    optimizations["batch_eligible"] = request_is_batch_eligible(request) and get_settings().batch_routing_enabled
    explicit_overrides: set[str] = set()
    overrides = getattr(request, "optimization_overrides", None)
    if overrides is not None:
        for key in OPTIMIZATION_FIELDS:
            if getattr(overrides, key, None) is not None:
                explicit_overrides.add(key)
        for key in PROOF_OPTIMIZATION_FIELDS:
            if getattr(overrides, key, None) is not None:
                explicit_overrides.add(key)
        for legacy_key, canonical_key in OPTIMIZATION_LEGACY_MAP.items():
            if getattr(overrides, legacy_key, None) is not None:
                explicit_overrides.add(canonical_key)
        if getattr(overrides, "cache_mode", None) is not None:
            explicit_overrides.add("cache_mode")
        if getattr(overrides, "preset", None) is not None:
            explicit_overrides.add("preset")
    optimizations["explicit_optimization_overrides"] = sorted(explicit_overrides)
    optimizations["routing_reason"] = ""
    # A model is MANAGED-SELECTED when Byte chose the alias for the caller: the
    # auto router, a generic sentinel (normalized to "auto"), a public contract
    # alias (cheap/fast/deep/code), or a router selector. Only those get the
    # seamless "route to the org's enabled model" fallback below. An explicitly
    # PINNED model name (anything else) must resolve to that exact enabled alias
    # or be rejected -- never silently rerouted to a different, billable model.
    managed_selection = (
        requested_model in {"auto", AUTO_ROUTER_SELECTOR}
        or str(requested_model).lower() in _CONTRACT_DIRECT_ALIASES
        or is_router_selector(requested_model)
    )
    if requested_model in {"auto", AUTO_ROUTER_SELECTOR}:
        if optimizations["routing"]:
            try:
                auto_route_policy: dict[str, Any] = {}
                decision = await decide_auto_route(
                    session,
                    selected_org_id,
                    request_prompt(request),
                    surface,
                    preset=str(optimizations.get("preset") or "balanced"),
                    quality_fallback_available=not bool(request.stream),
                    policy_trace=auto_route_policy,
                    intent_class=_intent_class(request),
                    risk_state=_semantic_risk_state_for_prompt(request_prompt(request), _intent_class(request)),
                )
                optimizations["auto_route_policy"] = auto_route_policy
                selected_model = decision.selected_alias
                optimizations["routing_status"] = "active"
            except LookupError as exc:
                selected_model = (await lowest_cost_enabled_alias(session, selected_org_id)).alias
                optimizations["routing_status"] = "inactive"
                optimizations["routing_reason"] = str(exc) or "BYTE_AUTO_PAIR_INCOMPLETE"
        else:
            selected_model = (await lowest_cost_enabled_alias(session, selected_org_id)).alias
            optimizations["routing_status"] = "inactive"
            optimizations["routing_reason"] = "BYTE_LAYER_DISABLED"
    elif str(requested_model).lower() in _CONTRACT_DIRECT_ALIASES:
        # Public alias contract: resolve by intent over the org's enabled models. cheap/fast
        # pick the lowest-cost model; deep/code pick the most capable. Always resolves when an
        # enabled model exists, else raises BYTE_ALIAS_NOT_CONFIGURED.
        contract = str(requested_model).lower()
        optimizations["contract_alias"] = contract
        optimizations["routing_status"] = "active"
        selector = strongest_enabled_alias if contract in {"deep", "code"} else lowest_cost_enabled_alias
        selected_model = (await selector(session, selected_org_id)).alias
    elif is_router_selector(requested_model):
        if optimizations["routing"]:
            profile_slug = parse_router_selector(requested_model)
            if profile_slug == AUTO_ROUTER_PROFILE:
                try:
                    auto_route_policy = {}
                    decision = await decide_auto_route(
                        session,
                        selected_org_id,
                        request_prompt(request),
                        surface,
                        preset=str(optimizations.get("preset") or "balanced"),
                        quality_fallback_available=not bool(request.stream),
                        policy_trace=auto_route_policy,
                        intent_class=_intent_class(request),
                        risk_state=_semantic_risk_state_for_prompt(request_prompt(request), _intent_class(request)),
                    )
                    optimizations["auto_route_policy"] = auto_route_policy
                    selected_model = decision.selected_alias
                    optimizations["routing_status"] = "active"
                except LookupError as exc:
                    selected_model = (await lowest_cost_enabled_alias(session, selected_org_id)).alias
                    optimizations["routing_status"] = "inactive"
                    optimizations["routing_reason"] = str(exc) or "BYTE_AUTO_PAIR_INCOMPLETE"
            else:
                # Scope the profile lookup to the caller's org: without org_id, get_router_profile
                # resolves a same-slug profile from ANY org (a cross-tenant read of another org's
                # private routing profile + its learned model). Round-1 0901 scoped the management
                # routes; this is the gateway hot path it missed.
                decision = await decide_route(session, profile_slug, request_prompt(request), surface, org_id=selected_org_id)
                selected_model = decision.selected_alias
                optimizations["routing_status"] = "active"
        else:
            selected_model = (await lowest_cost_enabled_alias(session, selected_org_id)).alias
            optimizations["routing_status"] = "inactive"
            optimizations["routing_reason"] = "BYTE_LAYER_DISABLED"
    decision, selected_model = await maybe_apply_alias_savings_route(session=session, org_id=selected_org_id, requested_model=requested_model, selected_model=selected_model, decision=decision, prompt=request_prompt(request), surface=surface, optimizations=optimizations, stream=bool(request.stream), managed_selection=managed_selection, resolve_alias_fn=resolve_alias, lowest_cost_enabled_alias_fn=lowest_cost_enabled_alias, billing_quote_for_alias_fn=billing_quote_for_alias, record_router_decision_fn=record_router_decision, policy_fn=_byte_step_policy)
    try:
        alias, endpoint = await resolve_alias(session, selected_model, org_id=selected_org_id)
    except LookupError as exc:
        if str(exc) != "BYTE_ALIAS_NOT_FOUND":
            raise
        # Seamless fallback is for MANAGED selections only (auto/sentinel/contract/router):
        # the alias Byte chose may have been disabled or renamed since, so route to the org's
        # enabled model instead of failing -- the "just works" contract those callers expect.
        # A truly empty org still surfaces BYTE_ALIAS_NOT_CONFIGURED from
        # lowest_cost_enabled_alias, which tells the user to enable a model.
        if managed_selection:
            fallback_alias = await lowest_cost_enabled_alias(session, selected_org_id)
            optimizations["requested_alias_fallback"] = {"requested": selected_model, "routed_to": fallback_alias.alias}
            if not optimizations.get("routing_reason"):
                optimizations["routing_reason"] = "BYTE_REQUESTED_ALIAS_FALLBACK"
            selected_model = fallback_alias.alias
            alias, endpoint = await resolve_alias(session, selected_model, org_id=selected_org_id)
        else:
            # An explicitly pinned model that does not resolve: it is GATING bypass to silently
            # serve+bill a different model. Tell the caller exactly what happened -- the alias
            # exists but the operator disabled it (model_disabled) vs the name is unknown
            # (model_not_found). app.py maps BOTH to HTTP 404 in the OpenAI/Anthropic envelope.
            if await alias_exists_any_state(session, selected_model, selected_org_id):
                raise LookupError("BYTE_MODEL_DISABLED") from exc
            raise LookupError("BYTE_MODEL_NOT_FOUND") from exc
    endpoint_url = decrypt_text(endpoint.endpoint_cipher)
    secret_key = decrypt_text(endpoint.secret_cipher)
    model_ref = decrypt_text(alias.model_cipher)
    # Non-chat preflight: a pinned alias that resolves to an image/audio/embedding-only model cannot
    # serve a chat completion. Fail fast with a 400 here (before arbitrage) instead of letting the
    # provider return an opaque error mid-stream. The `auto` route is unaffected -- it never pins a
    # non-chat alias because capability filtering already excludes those candidates upstream.
    if is_non_chat_model(model_ref):
        raise ValueError("BYTE_NON_CHAT_MODEL_NOT_ALLOWED")
    if get_settings().provider_arbitrage_enabled:
        try:
            settings_now = get_settings()
            arb_aliases = await _arbitrage_alias_candidates(session, selected_org_id)
            if bool(getattr(opt_settings, "capability_route_planner_enabled", True)):
                arb_aliases = filter_candidates_by_capability(arb_aliases, request)
            # Best-execution (viability) layer: enabled by the env flag AND the per-org opt-out, and only
            # actually engaged when we can build measured health. Cold start (no observations) scores
            # every channel at the parity prior and the never-worse gate refuses to move onto an
            # under-observed channel, so the layer can only ever HOLD the incumbent -- byte-identical to
            # the price-only path until a candidate has cleared the observation floor.
            viability_on = (
                settings_now.provider_arbitrage_viability_enabled
                and bool(getattr(opt_settings, "provider_arbitrage_viability_enabled", True))
            )
            canonical = canonical_model_name(model_ref)
            equivalence_overrides = await _arbitrage_equivalence_overrides(session, selected_org_id, canonical) if viability_on else None
            arb_registry = build_arbitrage_registry(arb_aliases, equivalence_overrides)
            health_by_alias = None
            incumbent_health = None
            if viability_on:
                health_by_alias, incumbent_health = _build_arbitrage_health(
                    arb_aliases, canonical, current_alias=alias.alias,
                    current_endpoint_url=endpoint_url, current_adapter_profile=endpoint.adapter_profile or "",
                )
            arb_result = find_cheapest_channel(
                arb_registry,
                current_alias=alias.alias,
                current_model_ref=model_ref,
                current_input_price=float(alias.input_price_per_million or 0.0),
                current_output_price=float(alias.output_price_per_million or 0.0),
                current_endpoint_url=endpoint_url,
                current_adapter_profile=endpoint.adapter_profile or "",
                min_savings_pct=settings_now.provider_arbitrage_min_savings_pct,
                health_by_alias=health_by_alias,
                incumbent_health=incumbent_health,
                floor_requests=settings_now.provider_arbitrage_viability_floor,
                viability_weights=None,
                equivalence_overrides=equivalence_overrides,
            )
            optimizations["provider_arbitrage_metrics"] = arbitrage_metrics(arb_result)
            # Real context-window gate: never move to a channel whose model context_window cannot fit
            # the request. The estimate uses the shared estimated_prompt_tokens (messages + tools +
            # rag chunks; list-content messages are read by their TEXT — the old inline sum counted a
            # content-block list as len(list) characters). The gate keys on the SELECTED channel's
            # window ALONE: whether the incumbent's window is known is irrelevant to whether the
            # request fits the destination (the old incumbent-known requirement let an oversized
            # request move onto a too-small channel whenever the incumbent window was unknown).
            # A selected candidate with an unknown (0) window is still treated as "no smaller"
            # (today's behaviour: nothing measurable to gate on).
            if arb_result.status == "arbitraged" and arb_result.selected_alias != alias.alias:
                prompt_tokens_estimate = estimated_prompt_tokens(request)
                selected_ctx = next((int(c.get("context_window") or 0) for c in arb_aliases if c.get("alias") == arb_result.selected_alias), 0)
                if selected_ctx and prompt_tokens_estimate > selected_ctx:
                    optimizations["provider_arbitrage_metrics"]["status"] = "held_context_window"
                    arb_result = None  # type: ignore[assignment]
            if arb_result is not None and arb_result.status == "arbitraged" and arb_result.selected_alias != alias.alias:
                try:
                    arb_alias, arb_endpoint = await resolve_alias(session, arb_result.selected_alias, org_id=selected_org_id)
                    arb_model_ref = decrypt_text(arb_alias.model_cipher)
                    # Post-rebind recheck: equivalence overrides / registry curation can still pair a
                    # chat model with a non-chat twin. Whatever upstream filtering missed, a chat
                    # request must never be rebound onto a non-chat model.
                    if is_non_chat_model(arb_model_ref):
                        optimizations["provider_arbitrage_metrics"]["status"] = "held_non_chat_candidate"
                    else:
                        alias = arb_alias
                        endpoint = arb_endpoint
                        endpoint_url = decrypt_text(arb_endpoint.endpoint_cipher)
                        secret_key = decrypt_text(arb_endpoint.secret_cipher)
                        model_ref = arb_model_ref
                        optimizations["provider_arbitrage_applied"] = True
                except LookupError:
                    optimizations["provider_arbitrage_metrics"]["status"] = "resolve_failed"
            # Persist a ByteArbitrageLedger row for the decision (additive telemetry; never changes
            # routing). Written for any decision that ran the layer, so a "held_not_viable" hold is
            # auditable too. Best-effort: a ledger write must never fail the request.
            if arb_result is not None and viability_on:
                with contextlib.suppress(Exception):
                    await _write_arbitrage_ledger(session, selected_org_id, arb_result, slo_class=_slo_class_for_request(surface, request))
        except Exception:
            optimizations["provider_arbitrage_metrics"] = {"status": "error"}
    capability_profile = model_capability_profile(endpoint.adapter_profile, model_ref)
    optimizations["model_capability_profile"] = capability_profile
    request_messages = [message.model_dump(exclude_none=True) for message in request.messages]
    optimizations["direct_baseline_prompt_tokens"] = _direct_baseline_prompt_tokens(request, request_messages)
    optimizations["response_reuse_lookup_messages"] = [dict(item) for item in request_messages]
    context_kind = str((request.metadata or {}).get("context_kind") or ("code" if surface in {"byte_code", "byte_code_compare"} or _request_has_code_block(request) else "chat"))
    intent_class = _intent_class(request)
    optimizations["intent_class"] = intent_class
    optimizations["complete_generation_protected"] = intent_class == "full_generation"; apply_simple_cache_first_path_for_request(request=request, optimizations=optimizations, explicit_overrides=explicit_overrides, request_prompt_fn=request_prompt, metadata_rag_chunks_fn=_metadata_rag_chunks, protected_generation_fn=_protected_generation_intent)
    await _apply_adaptive_policy(
        session,
        org_id=selected_org_id,
        alias_name=alias.alias,
        intent_class=intent_class,
        optimizations=optimizations,
        explicit_overrides=explicit_overrides,
    )
    fast_path_started = time.perf_counter()
    if await _early_exact_reuse_probe(
        session,
        org_id=selected_org_id,
        alias=alias,
        model_ref=model_ref,
        adapter_profile=_normalize_native_adapter(endpoint.adapter_profile),
        request=request,
        messages=request_messages,
        optimizations=optimizations,
        surface=surface,
        context_kind=context_kind,
    ):
        # Exact cache row confirmed and all skipped stages are no-ops for this request: build the
        # minimal payload and return. The serve happens in _lookup_response_reuse exactly as on the
        # slow path; the answer the caller receives is byte-identical, just without the preflight.
        _stamp_retired_context_stages(optimizations)
        _conciseness = conciseness_system_prompt(request_messages, intent_class, str(optimizations.get("preset") or "balanced")) if optimizations.get("reasoning_budget_gate") else None
        contract_messages = [{"role": "system", "content": _conciseness}, *list(request_messages)] if _conciseness else request_messages
        if _conciseness:
            optimizations["conciseness_injection"] = True
        if get_settings().output_compiler_enabled:
            fast_contract = compile_output_contract(
                messages=contract_messages,
                intent_class=intent_class,
                preset=str(optimizations.get("preset") or "balanced"),
                has_response_format=bool(request.response_format) if hasattr(request, "response_format") else False,
                context_kind=context_kind,
            )
            optimizations["output_compiler_contract"] = fast_contract
            optimizations["output_compiler_metrics"] = output_compiler_metrics(fast_contract, {"status": "pending"})
        with contextlib.suppress(Exception):
            # Cached turns still teach the futures transition model: stamp the work class.
            optimizations["work_class_hash"] = str(
                build_work_identity(
                    messages=request_messages,
                    intent_class=intent_class,
                    output_contract="",
                    alias_name=alias.alias,
                    model_ref=model_ref,
                ).get("work_class_hash")
                or ""
            )
        optimizations["stage_timings_ms"] = {
            **dict(optimizations.get("stage_timings_ms") or {}),
            "fast_exact_path_ms": int((time.perf_counter() - fast_path_started) * 1000),
        }
        fast_payload = {
            "endpoint_url": endpoint_url,
            "secret_key": secret_key,
            "model_ref": model_ref,
            "messages": [dict(item) for item in request_messages],
            "adapter_profile": _normalize_native_adapter(endpoint.adapter_profile),
        }
        _append_generation_fields(fast_payload, request)
        return (
            decision,
            requested_model,
            alias,
            fast_payload,
            _passthrough_compression(request_messages, "fast_path_exact_hit"),
            _passthrough_kv_cache(request_messages, "fast_path_exact_hit"),
            optimizations,
        )
    request_messages = await _apply_session_memory_context(
        session,
        org_id=selected_org_id,
        alias_name=alias.alias,
        request=request,
        messages=request_messages,
        optimizations=optimizations,
        surface=surface,
    )
    request_messages = await _apply_tool_result_cache(
        session,
        org_id=selected_org_id,
        request=request,
        messages=request_messages,
        optimizations=optimizations,
    )
    _sentinel_state, request_messages = _apply_loop_sentinel(request, request_messages, optimizations)
    optimizations["_sentinel_state"] = _sentinel_state
    original_messages = list(request_messages)
    output_contract = str((request.metadata or {}).get("output_contract") or "")
    triad_identity = build_work_identity(
        messages=request_messages,
        intent_class=intent_class,
        output_contract=output_contract,
        alias_name=alias.alias,
        model_ref=model_ref,
    )
    # Alias-invariant ROUTE class for routing attribution: the metrics finalizer backfills the
    # request's ByteRouterDecision row with it (by decision_id) and keys the baseline mixture on it,
    # so the same work routed to different aliases accrues under one class.
    optimizations["route_class_hash"] = str(triad_identity.get("route_class_hash") or "")
    verified_claims = await _verified_claim_count(session, selected_org_id, alias.alias, str(triad_identity.get("work_class_hash") or ""))
    triad_certificates = await _triad_certificates(session, selected_org_id, alias.alias, surface, str(triad_identity.get("work_class_hash") or ""))
    # Learned triad value model (calibrated savings + P90 output head) + a uniform-prior explore
    # bandit. NEVER-WORSE: only a TRAINED model in ACTIVE mode is passed in; in shadow mode (default)
    # or with a cold-start model all three stay None, so estimate_triad_decision is byte-identical to
    # the coefficient path. The bandit explore is gated by a cost<=0 floor inside the engine, so it
    # can never admit a cost-positive plan. Try/except so a load failure never blocks the request.
    _triad_value_model = None
    _triad_explore = None
    try:
        if get_settings().triad_learned_mode == "active" and optimizations.get("triad_learned", True):
            from byte_triad.learned import cold_start_explore_state
            from byte_triad.learned import deserialize as _deserialize_triad
            _candidate = _deserialize_triad(await _load_triad_value_model(session, selected_org_id))
            if _candidate is not None and getattr(_candidate, "source", "") == "trained":
                _triad_value_model = _candidate
                _triad_explore = cold_start_explore_state()
    except Exception:
        _triad_value_model = None
        _triad_explore = None
    triad_decision = estimate_triad_decision(
        messages=request_messages,
        surface=surface,
        intent_class=intent_class,
        output_contract=output_contract,
        alias_name=alias.alias,
        model_ref=model_ref,
        input_price_per_million=float(alias.input_price_per_million or 0.0),
        output_price_per_million=float(alias.output_price_per_million or 0.0),
        enabled_layers=optimizations,
        existing_verified_claims=verified_claims,
        exact_cache_candidate=False,
        learned_overhead_ms=await _triad_learned_overhead_ms(session, selected_org_id, alias.alias),
        same_model=decision is None,
        certificates=triad_certificates,
        value_model=_triad_value_model,
        output_model=_triad_value_model,
        explore=_triad_explore,
    )
    _apply_triad_plan(optimizations, triad_decision)
    action_router_started = time.perf_counter()
    _exchange_work_class = str(triad_identity.get("work_class_hash") or "")
    _exchange_memo_plan = (
        plan_memo_get(selected_org_id, _exchange_work_class, _exchange_settings_version(selected_org_id))
        if _exchange_policy(optimizations).active
        else None
    )
    if _exchange_memo_plan is not None:
        action_router_plan = _exchange_memo_plan
        optimizations["exchange_trace"] = {"mode": "active", "memo": "hit", "work_class": _exchange_work_class}
    else:
        action_router_plan = build_action_router_plan(
            request=request,
            messages=request_messages,
            surface=surface,
            flags=optimizations,
            intent_class=intent_class,
            context_kind=context_kind,
            output_contract=output_contract,
        )
        action_router_plan = await _apply_exchange_composition(
            session,
            org_id=selected_org_id,
            work_class_hash=_exchange_work_class,
            plan=action_router_plan,
            optimizations=optimizations,
        )
    apply_action_router_plan(optimizations, action_router_plan, explicit_overrides=explicit_overrides)
    action_router_ms = int((time.perf_counter() - action_router_started) * 1000)
    optimizations["shared_preflight_ms"] = action_router_ms
    optimizations["routed_action_overhead_ms"] = action_router_ms
    optimizations["stage_timings_ms"] = {
        **dict(optimizations.get("stage_timings_ms") or {}),
        "action_router_ms": action_router_ms,
    }
    if bool(optimizations.get("output_bound", True)):
        optimizations["output_contract_state"] = "prepared"
    original_messages = _apply_context_distill(original_messages, request, optimizations, intent_class)
    # R3: load this org's promoted learned reranker. Only a TRAINED (promotion-gated) model alters
    # ranking; a cold-start model is left as None so behaviour stays byte-identical to lexical/hybrid
    # fusion until a model has beaten the heuristic on held-out AUC. Loader is TTL-cached per org.
    _reranker_model = None
    if get_settings().rag_reranker_learned_mode != "off" and optimizations.get("rag_reranker_learned", True):
        from byte_rag.learned import deserialize as _deserialize_reranker
        _candidate = _deserialize_reranker(await _load_reranker_model(session, selected_org_id))
        if _candidate is not None and getattr(_candidate, "source", "") == "trained":
            _reranker_model = _candidate
    original_messages = _apply_rag_budget_controller(original_messages, request, optimizations, reranker_model=_reranker_model)
    _stamp_retired_context_stages(optimizations)
    if optimizations.get("work_graph"):
        try:
            new_claims = extract_claims(
                _message_texts_for_work(request_messages),
                intent_class=intent_class,
                output_contract=output_contract,
            )
            new_graph = build_work_graph(new_claims, org_id=selected_org_id, alias=alias.alias)
            new_fingerprint = _build_work_fingerprint(
                claims=new_claims,
                intent_class=intent_class,
                output_contract=output_contract,
                alias_name=alias.alias,
                model_ref=model_ref,
            )
            new_fingerprint.intent_hash = str(triad_identity.get("work_class_hash") or new_fingerprint.intent_hash)
            new_fingerprint.output_contract_hash = str(triad_identity.get("output_contract_hash") or new_fingerprint.output_contract_hash)
            optimizations["work_graph_claims"] = new_claims
            optimizations["work_graph_fingerprint"] = new_fingerprint.intent_hash
            optimizations["work_graph_fingerprint_obj"] = new_fingerprint
            optimizations["work_class_hash"] = new_fingerprint.intent_hash
            optimizations["determinant_hashes"] = list(triad_identity.get("determinant_hashes") or new_fingerprint.constraint_hashes)
            optimizations["work_graph_graph_id"] = new_graph.graph_id
            optimizations["work_output_contract"] = output_contract
            existing_macros = await session.execute(
                select(ByteAnswerMacro)
                .where(ByteAnswerMacro.org_id == selected_org_id)
                .where(ByteAnswerMacro.alias == alias.alias)
                .where(ByteAnswerMacro.fingerprint == new_fingerprint.intent_hash)
                .order_by(ByteAnswerMacro.last_hit_at.desc().nullslast())
                .limit(1)
            )
            macro = existing_macros.scalar_one_or_none()
            existing_claims_result = await session.execute(
                select(ByteWorkClaim)
                .where(ByteWorkClaim.org_id == selected_org_id)
                .where(ByteWorkClaim.alias == alias.alias)
                .where(ByteWorkClaim.work_fingerprint == new_fingerprint.intent_hash)
                .order_by(ByteWorkClaim.last_hit_at.desc().nullslast(), ByteWorkClaim.id.desc())
                .limit(256)
            )
            now = datetime.now(UTC)
            existing_claim_rows = []
            for row in existing_claims_result.scalars().all():
                expires_at = row.expires_at
                if expires_at is not None and expires_at.tzinfo is None:
                    expires_at = expires_at.replace(tzinfo=UTC)
                if str(row.verified_state or "") in WORK_GRAPH_REUSE_STATES and (expires_at is None or expires_at > now):
                    existing_claim_rows.append(row)
            existing_graph_claims = [_row_to_work_claim(row) for row in existing_claim_rows]
            if optimizations.get("answer_change_detector") and macro and existing_graph_claims:
                existing_graph = ByteWorkGraph(
                    graph_id=macro.fingerprint,
                    org_id=selected_org_id,
                    alias=alias.alias,
                    claims=existing_graph_claims,
                    fingerprint=macro.fingerprint,
                )
                # Work-Graph answer-change veto: thread the macro's stored source prompt + the per-org
                # reuse calibrator. NEVER-WORSE: an empty source_prompt_text skips the prompt-delta
                # veto (full back-compat) and the calibrator's cold-start boundary == today's incumbent
                # reuse threshold, so a new org reuses exactly as before. The calibrator only ever
                # tightens a borderline reuse, never loosens it.
                _reuse_calibrator = await _load_reuse_calibrator(session, selected_org_id, intent_class)
                change_report = detect_answer_changes(
                    new_messages=request_messages,
                    new_intent_class=intent_class,
                    new_fingerprint=new_fingerprint,
                    existing_graph=existing_graph,
                    existing_claims=existing_graph_claims,
                    existing_source_text=str(getattr(macro, "source_prompt_text", "") or ""),
                    calibrator=_reuse_calibrator,
                )
                optimizations["change_report"] = change_report
                optimizations["claims_reused"] = len(change_report.safe_to_reuse)
                optimizations["claims_invalidated"] = len(change_report.invalidated_claims)
                reusable = [c for c in existing_graph_claims if c.claim_id in set(change_report.safe_to_reuse)]
                determinant_hashes = [str(item) for item in optimizations.get("determinant_hashes") or []]
                section_content, section_rows = _assemble_verified_sections(existing_claim_rows, macro, determinant_hashes)
                if change_report.same_work_class and not change_report.required_model_work and section_content and not _protected_generation_intent(request):
                    prompt_tokens_for_reuse = sum(approx_tokens(_message_text_for_core(item)) for item in request_messages)
                    _mark_section_reuse(
                        optimizations,
                        content=section_content,
                        rows=section_rows,
                        prompt_tokens=prompt_tokens_for_reuse,
                        alias=alias,
                    )
                elif change_report.same_work_class and reusable and str(optimizations.get("triad_mode") or "") == "section_delta":
                    manifest = _reuse_manifest(reusable, change_report.required_model_work)
                    original_messages.append({"role": "system", "content": manifest})
                    optimizations["work_graph_status"] = "partial_reuse"
                    optimizations["delta_only_tokens"] = max(0, approx_tokens(manifest))
                elif change_report.same_work_class:
                    optimizations["work_graph_status"] = "delta_required"
                else:
                    optimizations["work_graph_status"] = "full_generation"
            else:
                optimizations["work_graph_status"] = "work_graph_active"
            optimizations["claims_generated"] = len(new_claims)
            if optimizations.get("claim_level_cascade"):
                cascade = await _claim_cascade_state(session, selected_org_id)
                optimizations["claim_level_cascade_state"] = cascade
                if not cascade["active"]:
                    optimizations["claim_level_cascade"] = False
        except Exception:
            optimizations["work_graph_status"] = "error"
    if optimizations.get("typed_context") and context_kind == "code":
        original_messages = _apply_typed_context(original_messages, intent_class=intent_class, optimizations=optimizations)
    elif not optimizations.get("typed_context"):
        optimizations["typed_context_metrics"] = {"status": "disabled", "tokens_saved": 0, "manifest_tokens": 0}
    _conciseness = conciseness_system_prompt(original_messages, intent_class, str(optimizations.get("preset") or "balanced")) if optimizations.get("reasoning_budget_gate") else None
    if _conciseness:
        original_messages = [{"role": "system", "content": _conciseness}, *list(original_messages)]
        optimizations["conciseness_injection"] = True
    if get_settings().output_compiler_enabled:
        output_contract = compile_output_contract(
            messages=original_messages,
            intent_class=intent_class,
            preset=str(optimizations.get("preset") or "balanced"),
            has_response_format=bool(request.response_format) if hasattr(request, "response_format") else False,
            context_kind=context_kind,
        )
        original_messages = inject_output_contract(original_messages, output_contract)
        optimizations["output_compiler_contract"] = output_contract
        optimizations["output_compiler_metrics"] = output_compiler_metrics(output_contract, {"status": "pending"})
    prompt_module_metadata = {
        **dict(request.metadata or {}),
        "preset": str(optimizations.get("preset") or "balanced"),
        "context_kind": context_kind,
        "intent_class": intent_class,
        "query_text": request_prompt(request),
    }
    prompt_module = compile_prompt_module(
        original_messages,
        adapter_profile=str(capability_profile.get("adapter_profile") or endpoint.adapter_profile),
        model_ref=model_ref,
        metadata=prompt_module_metadata,
    )
    original_messages = prompt_module.messages
    optimizations["prompt_module_metrics"] = dict(prompt_module.metrics)
    optimizations["prompt_module_hints"] = dict(prompt_module.hints)
    optimizations["deterministic_prework_metrics"] = {
        "status": deterministic_prework_status(prompt_module.metrics),
        "tokens_saved": int(prompt_module.metrics.get("tokens_saved") or 0),
        "deduped_lines": int(prompt_module.metrics.get("deduped_lines") or 0),
        "local_splitter_status": str(prompt_module.metrics.get("local_splitter_status") or "skipped"),
        "local_splitter_tokens_saved": int(prompt_module.metrics.get("local_splitter_tokens_saved") or 0),
        "adaptive_shots_status": str(prompt_module.metrics.get("adaptive_shots_status") or "skipped"),
        "adaptive_shots_tokens_saved": int(prompt_module.metrics.get("adaptive_shots_tokens_saved") or 0), "prompt_distill_status": str(prompt_module.metrics.get("prompt_distill_status") or "skipped"), "prompt_distill_tokens_saved": int(prompt_module.metrics.get("prompt_distill_tokens_saved") or 0),
    }
    optimizations["single_model_governor"] = {
        "status": "active",
        "prompt_module": dict(prompt_module.metrics),
        "capability": capability_profile,
    }
    should_compress, compression_reason = _compression_should_run(original_messages, request, optimizations)
    if should_compress:
        # C3: load this org's promoted learned keep/drop model (TRAINED only — a cold-start model is
        # left None so the heuristic scorer runs unchanged until a model is promotion-gated in). The
        # decision sink collects per-sentence features + keep/drop outcomes for training telemetry.
        _compressor_model = None
        if get_settings().compressor_learned_mode != "off" and optimizations.get("compressor_learned", True):
            from byte_compressor.learned import deserialize as _deserialize_compressor
            _candidate = _deserialize_compressor(await _load_compressor_model(session, selected_org_id))
            if _candidate is not None and getattr(_candidate, "source", "") == "trained":
                _compressor_model = _candidate
        compressor_decisions: list[dict[str, Any]] = []
        # FREEZE-then-compress (plan C / C1): pin the cacheable leading prefix region BEFORE compression
        # so the bytes the provider keys on stay identical across calls, and compress only the volatile
        # suffix. protected_prefix_count==0 (no cache surface / prefix engine off / nothing stable) means
        # the whole list compresses exactly as today (never-worse).
        protected_prefix_count = _freeze_prefix_region(original_messages, capability_profile)
        frozen_prefix = original_messages[:protected_prefix_count]
        volatile_suffix = original_messages[protected_prefix_count:]
        compressed_suffix, compression = await compress_messages(
            session, volatile_suffix, surface,
            query_terms=tuple(semantic_terms(request_prompt(request), limit=96)),
            model_ref=model_ref,
            model=_compressor_model,
            decisions=compressor_decisions,
            use_pruner=bool(optimizations.get("compressor_pruner", True)),
            # Attribute the run to the CALLER's org (the legacy default booked it under org #1).
            org_id=selected_org_id,
        )
        # Re-prepend the byte-identical frozen prefix; it is NOT counted as compression saving (its
        # tokens were never a candidate for compression), so the savings math stays honest.
        compressed_messages = [*frozen_prefix, *compressed_suffix]
        if protected_prefix_count:
            frozen_tokens = sum(approx_tokens(_message_text_for_core(item)) for item in frozen_prefix)
            compression = {
                **compression,
                "original_tokens": int(compression.get("original_tokens") or 0) + frozen_tokens,
                "compressed_tokens": int(compression.get("compressed_tokens") or 0) + frozen_tokens,
                "prefix_frozen_messages": protected_prefix_count,
                "prefix_frozen_tokens": frozen_tokens,
            }
            optimizations["prefix_freeze_metrics"] = {"status": "frozen", "protected_prefix_count": protected_prefix_count, "frozen_tokens": frozen_tokens}
        if compressor_decisions:
            optimizations["compressor_decision_trace"] = compressor_decisions
    else:
        compressed_messages = original_messages
        compression = _passthrough_compression(original_messages, compression_reason)
    prompt_module_metrics = dict(optimizations.get("prompt_module_metrics") or {})
    if int(prompt_module_metrics.get("original_tokens") or 0) > int(compression.get("original_tokens") or 0):
        compression["original_tokens"] = int(prompt_module_metrics.get("original_tokens") or 0)
        compression["compressed_tokens"] = min(
            int(compression.get("compressed_tokens") or 0) or int(prompt_module_metrics.get("compiled_tokens") or 0),
            int(prompt_module_metrics.get("compiled_tokens") or int(compression.get("compressed_tokens") or 0)),
        )
        if int(compression.get("compressed_tokens") or 0) > 0:
            compression["compression_ratio"] = float(compression["original_tokens"]) / float(compression["compressed_tokens"])
    context_distill = dict(optimizations.get("context_distill_metrics") or {})
    if context_distill.get("status") == "optimized":
        original_tokens = int(context_distill.get("original_tokens") or compression.get("original_tokens") or 0)
        distilled_tokens = int(context_distill.get("distilled_tokens") or compression.get("compressed_tokens") or 0)
        compression["profile_slug"] = "byte_context_distill"
        compression["status"] = "context_distill"
        compression["original_tokens"] = max(int(compression.get("original_tokens") or 0), original_tokens)
        compression["compressed_tokens"] = max(0, min(int(compression.get("compressed_tokens") or distilled_tokens), distilled_tokens))
        if compression["original_tokens"]:
            compression["compression_ratio"] = compression["compressed_tokens"] / compression["original_tokens"]
    if optimizations["context_reuse"]:
        kv_cache = await execute_kv_cache_plan(
            session,
            alias=alias.alias,
            messages=compressed_messages,
            surface=surface,
            cache_mode=str(optimizations.get("cache_mode") or "hybrid"),
            org_id=selected_org_id,
            # Provider-cache planning inputs (plan B): the real capability flags, target model (drives
            # the Opus-2048 floor), and prices for the amortization gate. Gated on the same
            # provider_cache_signals opt-out so the whole layer toggles together.
            capability=capability_profile,
            model_ref=model_ref,
            prices={
                "input_price_per_million": float(alias.input_price_per_million or 0.0),
                "cached_input_price_ratio": float(get_settings().provider_cached_input_price_ratio),
            },
            provider_cache_signals=bool(optimizations.get("provider_cache_signals", True)),
            route_key=f"{selected_org_id}:{alias.alias}:{surface}",
        )
    else:
        kv_cache = _passthrough_kv_cache(compressed_messages)
    payload = {
        "endpoint_url": endpoint_url,
        "secret_key": secret_key,
        "model_ref": model_ref,
        "messages": compressed_messages,
        "adapter_profile": _normalize_native_adapter(endpoint.adapter_profile),
    }
    _append_generation_fields(payload, request)
    _reserve_reasoning_output_budget(payload, capability_profile, optimizations)
    _apply_tool_contract(payload, request, optimizations)
    _apply_code_delta(payload, request, optimizations, context_kind)
    _apply_output_budget_shaping(payload, request, optimizations)
    payload.update(
        apply_prompt_hints(
            payload,
            capability_profile,
            optimizations["prompt_module_metrics"],
            optimizations["prompt_module_hints"],
            request.metadata,
            # D4: thread the org opt-out so the governor's prompt_cache_* writes stop with it
            # (the toggle used to gate only the plan writer + accounting while this writer ran
            # unconditionally -- "off" still emitted provider cache directives).
            provider_cache_signals=bool(optimizations.get("provider_cache_signals", True)),
        )
    )
    compressed_messages = _apply_prefix_forge(payload, compressed_messages, kv_cache, capability_profile, optimizations)
    await _apply_virtual_toolspace(session, org_id=selected_org_id, alias_name=alias.alias, payload=payload, request=request, optimizations=optimizations)
    compressed_messages = await _apply_token_economics(session, selected_org_id, alias, payload, compressed_messages, capability_profile, optimizations, intent_class, request)
    _apply_output_stop_sequences(payload, optimizations)
    _apply_interceptor_stop_sequences(payload, optimizations)
    _apply_structured_decoding(payload, capability_profile, optimizations, intent_class)
    # Learned output-compiler decision (after structured decoding has finalized the contract's schema /
    # enforcement). Sets optimizations["output_compiler_allow_compaction"] read by both post-gen
    # expand_compiled_output call sites. Never-worse: shadow logs only, active can only back OFF
    # compaction, a cold-start / missing model leaves it True == today.
    await _apply_output_compiler_decision(
        session,
        org_id=selected_org_id,
        capability=capability_profile,
        intent_class=intent_class,
        prompt=request_prompt(request),
        optimizations=optimizations,
    )
    _apply_adaptive_temperature(payload, optimizations, intent_class, capability_profile)
    compressed_messages = _enforce_window_budget(payload, compressed_messages, optimizations)
    # BYTE-3: clamp max_tokens down to the model's published output cap (the hard safety ceiling that
    # also still applies to agentic tool turns). Runs after the window budget + savings-cap shaping so
    # it is the final word on answer length; it only ever lowers an over-cap value (never throttles a
    # high-output model), so it is never-worse. Nothing below this raises max_tokens again.
    _clamp_max_tokens_to_model_cap(payload, optimizations)
    _reasoning_effort_override: int | None = None
    if get_settings().reasoning_learned_mode == "active":
        # Learned reasoning-effort policy (active): a trained, promotion-gated per-org or global model
        # refines the effort tier the governor emits. Cold-start contributes no override (its tier-rounded
        # multiplier would shift the heuristic level), so an untrained org is byte-identical -- never
        # worse. Gated on the mode flag + per-org opt-out (both inside _load_reasoning_model); best-effort
        # so it can never fail a request.
        try:
            from byte_reasoning.engine import byte_reasoning_difficulty
            from byte_reasoning.learned import deserialize as _deserialize_reasoning_active
            _reasoning_active_model = _deserialize_reasoning_active(await _load_reasoning_model(session, selected_org_id))
            _r_score, _r_features = byte_reasoning_difficulty(compressed_messages, intent_class)
            _reasoning_effort_override = _reasoning_active_override_level(
                get_settings().reasoning_learned_mode, _reasoning_active_model, _r_features
            )
            if _reasoning_effort_override is not None:
                optimizations["reasoning_learned_active"] = {
                    "effort_level": _reasoning_effort_override,
                    "source": getattr(_reasoning_active_model, "source", ""),
                }
        except Exception:
            _reasoning_effort_override = None
    governed_payload, reasoning_metrics = govern_reasoning_payload(
        payload,
        capability=capability_profile,
        messages=compressed_messages,
        intent_class=intent_class,
        preset=str(optimizations.get("preset") or "balanced"),
        effort_override=_reasoning_effort_override,
    )
    payload.clear()
    payload.update(governed_payload)
    removed_params: list[str] = []
    for param in capability_profile.get("unsupported_params") or []:
        if param in payload:
            payload.pop(param, None)
            removed_params.append(str(param))
    if removed_params:
        capability_profile = {**capability_profile, "removed_params": removed_params}
        optimizations["model_capability_profile"] = capability_profile
    optimizations["reasoning_governor_metrics"] = reasoning_metrics
    optimizations["reasoning_budget_state"] = str(reasoning_metrics.get("applied") or reasoning_metrics.get("status") or "")
    optimizations["single_model_governor"] = {
        **dict(optimizations.get("single_model_governor") or {}),
        "prompt_module": dict(optimizations.get("prompt_module_metrics") or {}),
        "reasoning": reasoning_metrics,
        "output": dict(optimizations.get("output_governor_metrics") or {}),
        "capability": capability_profile,
        "status": "active",
    }
    optimizations["provider_payload_compiler_metrics"] = _provider_payload_compiler_metrics(
        payload,
        stream=bool(request.stream),
        enabled=bool(optimizations.get("provider_payload_compiler", True)),
    )
    if optimizations.get("reasoning_budget_gate"):
        try:
            budget = compute_reasoning_budget(
                messages=compressed_messages,
                intent_class=intent_class,
                claims=optimizations.get("work_graph_claims") if isinstance(optimizations.get("work_graph_claims"), list) else None,
                change_report=optimizations.get("change_report"),
                model_max_tokens=int(payload.get("max_tokens") or 4096),
            )
            optimizations["reasoning_budget"] = budget
            # B16 honesty: the computed budget is persisted as what compute produced, but it is
            # ADVISORY — since the max_tokens clamp was removed nothing enforces it on the payload
            # (the governor's emitted effort tier / thinking budget is the enforcement surface).
            # The state says so instead of implying an enforcement pass ran.
            optimizations["reasoning_budget_tokens"] = budget.max_reasoning_tokens
            optimizations["reasoning_budget_state"] = str(optimizations.get("reasoning_budget_state") or "advisory")
            optimizations["reasoning_intelligence_metrics"] = {
                "status": "advisory",
                "difficulty_score": round(budget.difficulty_score, 4),
                "difficulty_level": max(1, min(10, int(budget.difficulty_score * 10) + 1)),
                "max_reasoning_tokens": budget.max_reasoning_tokens,
                "convergence_threshold": round(budget.convergence_threshold, 4),
                "claim_budgets_count": len(budget.claim_budgets),
            }
        except Exception:
            optimizations["reasoning_budget_state"] = "error"
    if _reasoning_governor_should_cap(request, optimizations):
        try:
            budget = optimizations.get("reasoning_budget")
            if budget is None:
                work_graph_claims = optimizations.get("work_graph_claims")
                budget = compute_reasoning_budget(
                    messages=compressed_messages,
                    intent_class=intent_class,
                    claims=work_graph_claims if isinstance(work_graph_claims, list) else None,
                    change_report=optimizations.get("change_report"),
                    model_max_tokens=int(payload.get("max_tokens") or 4096),
                )
                optimizations["reasoning_budget"] = budget
                optimizations["reasoning_budget_tokens"] = budget.max_reasoning_tokens
            # Reasoning effort is steered purely by the emitted provider-native effort tier
            # (reasoning_effort / adaptive thinking / thinkingBudget). The old max_tokens clamp
            # conflated the thinking budget with answer length and could truncate the response,
            # so it is removed (never-worse on accuracy); the governor still records the budget.
        except Exception:
            optimizations["reasoning_governor"] = False
    # SHADOW: the learned reasoning-effort policy logs the budget multiplier it WOULD apply for this
    # prompt's difficulty, alongside the heuristic that actually decided. Log-only — it never alters
    # the payload, budget, or effort tier. Gated on the mode flag, the per-org loader's opt-out, and a
    # trained model being live; any exception is swallowed so this can never affect a request.
    if get_settings().reasoning_learned_mode != "off":
        try:
            from byte_reasoning.engine import byte_reasoning_difficulty
            from byte_reasoning.learned import deserialize as _deserialize_reasoning
            _reasoning_model = _deserialize_reasoning(await _load_reasoning_model(session, selected_org_id))
            if _reasoning_model is not None:
                _score, _difficulty_features = byte_reasoning_difficulty(compressed_messages, intent_class)
                optimizations["reasoning_learned_shadow"] = {
                    "effort_mult": round(float(_reasoning_model.predict(_difficulty_features)), 6),
                    "source": getattr(_reasoning_model, "source", ""),
                    "mode": get_settings().reasoning_learned_mode,
                }
        except Exception:
            pass
    # SHADOW: the learned adaptive-temperature policy logs the temperature it WOULD emit for this
    # prompt's intent + difficulty, alongside the band policy that actually decided (the P0 clamp is
    # the only live behaviour change). Log-only — it never alters payload["temperature"]. Gated on the
    # mode flag + per-org loader opt-out + a live model; provider-clamped so the logged value is also
    # provider-safe; any exception is swallowed so this can never affect a request.
    if get_settings().adaptive_temperature_mode != "off":
        try:
            from byte_adaptive_temperature.learned import deserialize as _deserialize_temp
            from byte_adaptive_temperature.learned import temperature_score
            from byte_reasoning.engine import byte_reasoning_difficulty
            _temp_model = _deserialize_temp(await _load_adaptive_temperature_model(session, selected_org_id))
            if _temp_model is not None:
                _score, _difficulty_features = byte_reasoning_difficulty(compressed_messages, intent_class)
                _provider_max = provider_temperature_max(capability_profile)
                optimizations["adaptive_temperature_shadow"] = {
                    "predicted_temperature": round(float(temperature_score(
                        _temp_model, _difficulty_features, intent_class=intent_class, provider_max=_provider_max,
                    )), 6),
                    "provider_max": float(_provider_max),
                    "source": getattr(_temp_model, "source", ""),
                    "mode": get_settings().adaptive_temperature_mode,
                }
        except Exception:
            pass
    return decision, requested_model, alias, payload, compression, kv_cache, optimizations

def _record_stream_interceptor(optimizations: dict[str, Any], state: InterceptorState | None, tokens_out: int) -> None:
    if state is None:
        return
    try:
        optimizations["stream_interceptor_metrics"] = interceptor_metrics(interceptor_result(state, tokens_out))
    except Exception:
        optimizations["stream_interceptor_metrics"] = {"status": "error"}

def _create_stream_interceptor(optimizations: dict[str, Any]) -> InterceptorState:
    state = create_interceptor(intent_class=str(optimizations.get("intent_class") or ""), preset=str(optimizations.get("preset") or "balanced"), has_code_context=str(optimizations.get("context_kind") or "") == "code", has_json_format=bool(optimizations.get("has_response_format")))
    if not get_settings().stream_interceptor_enabled:
        state.min_content_chars = 2**31
    return state

def _freeze_prefix_region(messages: list[dict[str, Any]], capability: dict[str, Any]) -> int:
    """Count of leading messages to FREEZE (pass through compression byte-identical) so the cacheable
    prefix region the provider keys on stays stable across calls (plan C / C1 — the dominant loss fix).

    Uses the prefix engine's single authoritative ``resolve_prefix_boundary`` to find the stable region,
    then returns the length of the leading CONTIGUOUS stable run ([0..k) all stable). A contiguous
    leading run guarantees a byte-identical *prefix* slice (the provider caches the prefix up to a
    breakpoint, so only a contiguous head is cacheable). Returns 0 when the prefix engine is disabled,
    the provider has no prefix-cache surface, or nothing is stable — i.e. compression runs over the
    whole list exactly as today (never-worse). Never raises."""
    if not get_settings().prefix_immutability_enabled:
        return 0
    if not (capability.get("supports_prompt_cache_control") or capability.get("supports_prompt_cache_key") or capability.get("supports_implicit_prefix_cache")):
        return 0
    try:
        boundary = resolve_prefix_boundary(messages, capability=capability)
        stable_set = set(int(i) for i in (boundary.get("indices") or []))
    except Exception:
        return 0
    protected = 0
    for index in range(len(messages)):
        if index in stable_set:
            protected += 1
        else:
            break
    # Never freeze the entire list: the final (volatile) turn must remain compressible, and freezing
    # everything would be a no-op that also disables compression. Cap at len-1.
    return min(protected, max(0, len(messages) - 1))


def _forge_policy(optimizations: dict[str, Any]) -> ForgePolicy:
    settings = get_settings()
    return ForgePolicy(
        mode=settings.prefix_forge_mode if settings.prefix_forge_mode in {"off", "shadow", "active"} else "shadow",
        org_enabled=bool(optimizations.get("prefix_forge", True)),
        cache_discount=settings.prefix_forge_cache_discount,
    )

def _forge_scope(org_id: int, alias_name: str) -> str:
    return f"{int(org_id)}:{alias_name}"

def _apply_prefix_forge(
    payload: dict[str, Any],
    messages: list[dict[str, Any]],
    kv_cache: dict[str, Any],
    capability: dict[str, Any],
    optimizations: dict[str, Any],
) -> list[dict[str, Any]]:
    """The Prefix Forge: Byte's single cache-physics writer on the outbound payload. Subsumes
    the three layers that used to write provider-cache state independently (the prefix-key hint,
    prefix immutability, and the amortization-gated provider cache plan — each kept byte-for-byte
    under its own platform env), and adds the forge's own behaviours when its mode allows:
    canonical tool serialization (equal catalogs become byte-equal so they share the provider's
    cached prefix across requests and callers) and the prefix-affinity key (so schedulers and
    provider prefix routers can group same-prefix requests inside a cache TTL window).

    Writer ordering is preserved: the provider cache PLAN stays the LAST cache-key writer so its
    single canonical sticky key wins over the governor and prefix writers (kills key churn) and
    the multi-breakpoint set + TTL reaches the messages payload."""
    forge = _forge_policy(optimizations)
    forge_metrics: dict[str, Any] = {"policy": forge.as_dict()}
    # Division of labor between the two cache org toggles (D4 + the prefix_cache wiring):
    #   * ``provider_cache_signals`` governs PROVIDER-FACING DIRECTIVES -- every prompt_cache_*
    #     key on the outbound payload (the governor's hint writer, the prefix-immutability apply,
    #     the provider cache plan) plus the plan/accounting layer. Off => the outgoing payload
    #     carries NO prompt_cache_* key at all (hard-stripped below as the backstop for any
    #     residual writer).
    #   * ``prefix_cache`` governs the GATEWAY PREFIX-HINT MACHINERY -- the byte_prefix_cache_key
    #     metadata stamp and the prefix engine's immutability pass (stable-first reorder + its
    #     payload hints + the prefix_hash telemetry the cache warmer keys on). Off => both sites
    #     are skipped entirely, byte-identical to the env-off behaviour.
    _provider_signals_on = bool(optimizations.get("provider_cache_signals", True))
    _prefix_cache_on = bool(optimizations.get("prefix_cache", True))
    # Forge-new: canonical tool serialization. Active reorders; shadow only measures the delta.
    tools = payload.get("tools") if isinstance(payload.get("tools"), list) else None
    if tools and forge.engaged:
        canonical_tools, tool_metrics = canonicalize_tools(tools)
        forge_metrics["tool_canonicalization"] = {**tool_metrics, "applied": forge.active and tool_metrics.get("changed", False)}
        if forge.active and tool_metrics.get("changed"):
            payload["tools"] = canonical_tools
    # Legacy behaviour 1 (own org flag): the stable prefix-key metadata hint.
    if _prefix_cache_on:
        hint_messages = payload.get("messages") if isinstance(payload.get("messages"), list) else []
        prefix = _canonical_messages(hint_messages[: max(1, min(len(hint_messages), 4))])
        metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
        metadata["byte_prefix_cache_key"] = hashlib.sha256(prefix.encode("utf-8")).hexdigest()[:32]
        payload["metadata"] = metadata
        optimizations["prefix_cache_state"] = "prepared"
    else:
        optimizations["prefix_cache_state"] = "disabled"
    # Legacy behaviour 2: prefix immutability -- the platform env ceiling AND (now wired) the
    # ``prefix_cache`` org toggle. The toggle used to gate only the decorative metadata stamp
    # above; the actual prefix-hint machinery ran regardless, so opting out did nothing real.
    if get_settings().prefix_immutability_enabled and _prefix_cache_on:
        try:
            result = compute_prefix_immutability(messages, adapter_profile=str(payload.get("adapter_profile") or ""), capability=capability)
            if result.status == "immutable":
                payload.update(apply_prefix_to_payload(payload, result, capability))
                messages = result.messages
            optimizations["prefix_immutability_metrics"] = prefix_immutability_metrics(result)
        except Exception:
            optimizations["prefix_immutability_metrics"] = {"status": "error"}
    # Legacy behaviour 3 (provider_cache_signals opt-out): the provider cache plan, LAST writer.
    if _provider_signals_on:
        plan = kv_cache.get("provider_cache_plan") if isinstance(kv_cache, dict) else None
        if isinstance(plan, dict) and plan.get("emit"):
            hint = str(plan.get("provider_hint") or "")
            if hint == "anthropic" and capability.get("supports_prompt_cache_control"):
                payload["prompt_cache_enabled"] = True
                payload["prompt_cache_breakpoints"] = list(plan.get("breakpoints") or [])
                payload["prompt_cache_ttl"] = str(plan.get("ttl_class") or "")
                optimizations["provider_cache_plan_state"] = "anthropic_multi_breakpoint"
            elif hint == "openai" and capability.get("supports_prompt_cache_key"):
                stable_key = str(plan.get("cache_key") or "")
                if stable_key:
                    payload["prompt_cache_key"] = stable_key
                    optimizations["provider_cache_plan_state"] = "openai_stable_key"
    else:
        # D4 hard backstop: with the org toggle off, NO provider cache directive may leave the
        # gateway -- strip every prompt_cache_* key any writer (governor hints, prefix apply, a
        # future residual writer) may have placed on the payload.
        for _cache_key_name in [key for key in payload if str(key).startswith("prompt_cache_")]:
            payload.pop(_cache_key_name, None)
    # Forge-new: the prefix-affinity key for same-prefix grouping.
    if forge.engaged:
        affinity = prefix_affinity_key(payload.get("messages") if isinstance(payload.get("messages"), list) else messages, model_ref=str(payload.get("model_ref") or ""))
        forge_metrics["affinity_key"] = affinity
        if forge.active:
            metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
            metadata["byte_prefix_affinity"] = affinity
            payload["metadata"] = metadata
    optimizations["prefix_forge_metrics"] = forge_metrics
    return messages

async def _apply_token_economics(
    session: AsyncSession,
    org_id: int,
    alias: Any,
    payload: dict[str, Any],
    messages: list[dict[str, Any]],
    capability: dict[str, Any],
    optimizations: dict[str, Any],
    intent_class: str,
    request: Any,
) -> list[dict[str, Any]]:
    """The SINGLE prediction-writer. Calls plan_spend with the real per-model tokenizer (model_ref),
    the alias's input/output prices (so the <=0 expected-net floor is honest), the code-edit
    active_content staged by _apply_code_delta, and a SHADOW learned expected_acceptance from a
    promotion-gated ByteTokenEconomicsModel (cold-start reproduces the static ratios, so a new org is
    byte-identical). Writes payload["prediction"] / the assistant prefill exactly once; on
    structured_decoding it keeps response_format/schema and stages response_schema/response_mime_type
    for the Gemini family. inject_prediction itself returns early if a prediction is already present, a
    second guard against a double-write."""
    if not get_settings().token_economics_enabled:
        # Fallback parity: token economics disabled -> honour the legacy code-delta prediction so we
        # never regress the prepared-tokens path. (When enabled, the planner is the one writer.)
        staged = str(optimizations.get("_code_delta_active_content") or "")
        if staged and "prediction" not in payload:
            payload["prediction"] = {"type": "content", "content": staged}
        return messages
    try:
        from byte_token_economics.engine import (
            economics_feature_vector,
            plan_spend,
        )
        from byte_token_economics.learned import deserialize as _deserialize_te
        from byte_token_economics.learned import expected_acceptance as _expected_acceptance

        has_fmt = bool(request.response_format) if hasattr(request, "response_format") else False
        model_ref = str(payload.get("model_ref") or "")
        adapter_profile = str(payload.get("adapter_profile") or "")
        active_content = str(optimizations.get("_code_delta_active_content") or (request.metadata or {}).get("active_content") or "")
        input_price = float(getattr(alias, "input_price_per_million", 0.0) or 0.0)
        output_price = float(getattr(alias, "output_price_per_million", 0.0) or 0.0)
        # SHADOW learned acceptance: load the promotion-gated model (cold-start == static ratios) and
        # score this exact request's feature vector. The result conditions the planner's expected-net
        # math; with no trained model it equals the static ratio, so the plan is byte-identical.
        expected_acc: float | None = None
        try:
            serialized = await _load_token_economics_model(session, org_id)
            model = _deserialize_te(serialized) if serialized else None
            if model is not None:
                features = economics_feature_vector(
                    messages, capability=capability, intent_class=intent_class,
                    model_ref=model_ref, adapter_profile=adapter_profile, active_content=active_content,
                )
                expected_acc = float(_expected_acceptance(model, features))
        except Exception:
            expected_acc = None
        result = plan_spend(
            messages,
            capability=capability,
            intent_class=intent_class,
            preset=str(optimizations.get("preset") or "balanced"),
            has_response_format=has_fmt,
            model_ref=model_ref,
            adapter_profile=adapter_profile,
            active_content=active_content,
            input_price=input_price,
            output_price=output_price,
            expected_acceptance=expected_acc,
        )
        # Defence-in-depth net floor (atop the engine's own <=0 floor): an operator min-net can hold
        # a marginal prediction back. Only ever turns a strategy OFF (never on), so never-worse.
        min_net = float(get_settings().token_economics_min_net_savings_usd)
        if result.strategy in ("prediction_injection", "assistant_prefill", "structured_decoding") and (input_price > 0.0 or output_price > 0.0) and float(result.expected_net_savings_usd) < min_net:
            from byte_token_economics.engine import TokenEconomicsResult as _TER
            result = _TER(
                status="below_min_net", strategy="none", prefill_tokens=0, predicted_tokens=0,
                estimated_input_cost_ratio=1.0, estimated_output_cost_ratio=1.0, estimated_savings_pct=0.0,
                expected_net_savings_usd=float(result.expected_net_savings_usd), expected_acceptance=float(result.expected_acceptance),
            )
        if result.strategy == "assistant_prefill":
            from byte_token_economics.engine import _detect_expected_format
            payload["messages"] = messages = inject_prefill(messages, result, _detect_expected_format(messages, intent_class, has_fmt))
        elif result.strategy == "prediction_injection":
            payload.update(inject_prediction(payload, result, messages, intent_class, active_content=active_content, model_ref=model_ref, adapter_profile=adapter_profile))
        elif result.strategy == "structured_decoding":
            # Keep response_format/schema (the parent already set it). For the Gemini (generative)
            # family, stage response_schema/response_mime_type so the adapter constrains decoding.
            schema = _schema_from_response_format_payload(payload.get("response_format"))
            if schema and str(capability.get("family") or "") == "generative":
                payload["response_schema"] = schema
                payload["response_mime_type"] = "application/json"
        optimizations["token_economics_metrics"] = token_economics_metrics(result)
        if expected_acc is not None:
            optimizations["token_economics_metrics"]["shadow_expected_acceptance"] = round(float(expected_acc), 6)
    except Exception:
        optimizations["token_economics_metrics"] = {"status": "error"}
    return messages


def _schema_from_response_format_payload(response_format: Any) -> dict[str, Any] | None:
    """Extract the JSON schema from an OpenAI-shaped response_format (json_schema.schema), else None."""
    if not isinstance(response_format, dict) or response_format.get("type") != "json_schema":
        return None
    js = response_format.get("json_schema")
    if isinstance(js, dict) and isinstance(js.get("schema"), dict):
        return js["schema"]
    return None

def _provider_retryable(code: str) -> bool:
    return code in PROVIDER_FALLBACK_RETRYABLE_ERRORS

def _endpoint_host(url: str) -> str:
    return urllib.parse.urlsplit(str(url or "")).netloc.lower()


async def _ready_provider_fallbacks(
    session: AsyncSession, org_id: int, selected_alias: str, *, failed_endpoint_url: str = ""
) -> list[tuple[ByteEngineProfile, dict[str, Any]]]:
    await ensure_provider_fallback_from_enabled_alias(session, org_id, exclude_alias=selected_alias)
    result = await session.execute(
        select(ByteEngineProfile)
        .where(ByteEngineProfile.org_id == org_id)
        .where(ByteEngineProfile.backend == PROVIDER_FALLBACK_BACKEND)
        .where(ByteEngineProfile.enabled.is_(True))
        .order_by(ByteEngineProfile.rank.asc(), ByteEngineProfile.id.desc())
    )
    # The profile rows carry SNAPSHOT ciphers; their auto_alias must still be a live enabled alias
    # on this org or the ladder serves an operator-disabled model from a stale snapshot.
    enabled_alias_names = {
        str(name)
        for name in (await session.execute(
            select(ByteAlias.alias).where(ByteAlias.org_id == org_id, ByteAlias.enabled.is_(True))
        )).scalars()
    }
    failed_host = _endpoint_host(failed_endpoint_url)
    profiles: list[tuple[ByteEngineProfile, dict[str, Any]]] = []
    for profile in result.scalars():
        plan = _provider_fallback_plan(profile)
        if not plan["ready"] or plan["alias"] == selected_alias:
            continue
        if plan["alias"] and plan["alias"] not in enabled_alias_names:
            continue
        config = provider_fallback_config(profile)
        # Same-host skip: the ladder used to exclude only the alias NAME, so the "fallback" could
        # retry the exact host that just failed. A candidate on the failed endpoint's host is no
        # fallback at all.
        if failed_host and _endpoint_host(config.get("provider_base_url") or "") == failed_host:
            continue
        profiles.append((profile, config))
    return profiles

def _fallback_payload(base_payload: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    return {
        **base_payload,
        "endpoint_url": config["provider_base_url"],
        "secret_key": config["secret_key"],
        "model_ref": config["model_ref"],
        "adapter_profile": config["adapter_profile"],
        "max_tokens": min(int(base_payload.get("max_tokens") or config["preview_token_cap"]), int(config["preview_token_cap"])),
    }

def _required_terms_preserved(request: ChatRequest, content: str, intent_class: str) -> bool:
    if not content.strip():
        return False
    prompt = request_prompt(request).lower()
    output = content.lower()
    if intent_class == "full_generation" and "html" in prompt:
        if not (("<html" in output or "<!doctype" in output) and "</html>" in output):
            return False
    if intent_class in {"full_generation", "code_example", "code_edit"}:
        if re.search(r"\bjava\b", prompt) and "class" not in output:
            return False
        if "python" in prompt and ("def " in prompt or "function" in prompt) and "def " not in output:
            return False
        css_specific = "css" in prompt and not any(term in prompt for term in ("html", "website", "page", "app", "clone"))
        if css_specific and "{" not in output:
            return False
    quoted_terms = []
    for marker in ("`", '"', "'"):
        parts = prompt.split(marker)
        quoted_terms.extend(
            part.strip()
            for index, part in enumerate(parts)
            if index % 2 == 1 and 2 <= len(part.strip()) <= 80 and "\n" not in part
        )
    return all(not (term and term not in output) for term in quoted_terms[:12])

async def _alias_for_optional_fallback(session: AsyncSession, alias_name: str, org_id: int, original: ByteAlias, fallback: dict[str, Any] | None = None) -> ByteAlias:
    if not alias_name:
        return original
    try:
        fallback_alias, _ = await resolve_alias(session, alias_name, org_id=org_id)
        return fallback_alias
    except LookupError:
        # The serving fallback alias no longer resolves (disabled/renamed between the readiness
        # check and the serve). The result was produced by the FALLBACK provider's snapshot, so
        # attributing it to the original alias is a misattribution — never do it silently: stamp
        # the telemetry so metrics/billing carry the truth alongside the unavoidable relabel
        # (billing needs a real alias row to quote against).
        if fallback is not None:
            fallback["alias_attribution"] = "fallback_alias_unresolved"
            fallback["unresolved_alias"] = str(alias_name)
        return original

_BUDGET_FINISH_REASONS = {"length", "max_tokens", "max_output_tokens"}


def _finish_reason_hit_budget(finish_reason: Any) -> bool:
    """True when the provider stopped because it hit the output-token budget. An empty
    completion with this reason is a LEGITIMATE truncated-at-budget result (small
    max_tokens, or all the budget consumed by reasoning) -- not a provider failure -- so
    it must surface as 200 + empty content + finish_reason length, never a 502."""
    return str(finish_reason or "").lower() in _BUDGET_FINISH_REASONS


async def _complete_with_provider_fallback(
    session: AsyncSession,
    *,
    payload: dict[str, Any],
    original_alias: ByteAlias,
    org_id: int,
    request: ChatRequest | None = None,
    optimizations: dict[str, Any] | None = None,
    fallback_enabled: bool = True,
) -> tuple[str, dict[str, Any], str, dict[str, Any], ByteAlias]:
    fallback = {"attempts": 0, "alias": "", "reason": "", "status": "not_used"}
    try:
        result = await native_complete(payload, get_settings().request_timeout_seconds)
        tool_calls = list(getattr(result, "tool_calls", None) or [])
        allow_empty = bool(tool_calls) and get_settings().tool_call_passthrough_enabled
        # An empty body whose finish_reason is the token budget is a real (truncated)
        # response, not a failure: return it as-is so the gateway answers 200 with
        # finish_reason length. Only a non-budget empty body is the EMPTY_RESPONSE error.
        if not str(result.content or "").strip() and not allow_empty and not _finish_reason_hit_budget(result.finish_reason):
            raise ByteNativeError("BYTE_NATIVE_EMPTY_RESPONSE")
        telemetry = dict(result.usage)
        if result.finish_reason:
            telemetry["finish_reason"] = result.finish_reason
        if tool_calls:
            telemetry["tool_calls"] = tool_calls
        return result.content, telemetry, "", fallback, original_alias
    except ByteNativeError as exc:
        routed = await complete_routing_error_fallback(session=session, org_id=org_id, request=request, original_alias=original_alias, error_code=exc.code, fallback=fallback, optimizations=optimizations or {}, resolve_alias_fn=resolve_alias, direct_payload_for_alias_fn=_direct_payload_for_alias, native_complete_fn=native_complete, timeout_seconds=get_settings().request_timeout_seconds) if request is not None else None
        if routed is not None:
            return routed
        if not fallback_enabled or not _provider_retryable(exc.code):
            raise
        fallback["reason"] = exc.code
        last_error = exc

    for _profile, config in await _ready_provider_fallbacks(session, org_id, original_alias.alias, failed_endpoint_url=str(payload.get("endpoint_url") or "")):
        fallback["attempts"] = int(fallback["attempts"]) + 1
        fallback["alias"] = str(config["alias"])
        try:
            result = await native_complete(_fallback_payload(payload, config), get_settings().request_timeout_seconds)
            tool_calls = list(getattr(result, "tool_calls", None) or [])
            if not str(result.content or "").strip() and not (tool_calls and get_settings().tool_call_passthrough_enabled) and not _finish_reason_hit_budget(result.finish_reason):
                raise ByteNativeError("BYTE_NATIVE_EMPTY_RESPONSE")
        except ByteNativeError as exc:
            last_error = exc
            if not _provider_retryable(exc.code):
                fallback["status"] = "blocked"
                raise ByteProviderFallbackError(exc, fallback) from exc
            continue
        telemetry = dict(result.usage)
        if result.finish_reason:
            telemetry["finish_reason"] = result.finish_reason
        if tool_calls:
            telemetry["tool_calls"] = tool_calls
        fallback["status"] = "used"
        selected_alias = await _alias_for_optional_fallback(session, str(config["alias"]), org_id, original_alias, fallback)
        return result.content, telemetry, "", fallback, selected_alias

    fallback["status"] = "failed" if fallback["attempts"] else "unavailable"
    raise ByteProviderFallbackError(last_error, fallback) from last_error

def _slo_class_for_request(surface: str, request: ChatRequest) -> str:
    metadata = request.metadata or {}
    explicit = str(metadata.get("slo_class") or "").strip().lower()
    if explicit in {"interactive", "streaming", "repair", "batch", "background", "code"}:
        return explicit
    if metadata.get("batch_job_id") or surface == "byte_batch":
        return "batch"
    if "stream" in surface:
        return "streaming"
    if "code" in surface:
        return "code"
    if "repair" in surface:
        return "repair"
    if str(metadata.get("priority") or "").lower() in {"low", "background"}:
        return "background"
    return "interactive"

def _slo_coalesce_key(*, org_id: int, alias: ByteAlias, payload: dict[str, Any], request: ChatRequest, surface: str) -> str:
    payload_messages = payload.get("messages") if isinstance(payload.get("messages"), list) else []
    identity = {
        "org_id": org_id,
        "alias": alias.alias,
        "model_ref": str(payload.get("model_ref") or ""),
        "adapter_profile": str(payload.get("adapter_profile") or ""),
        "surface": surface,
        "messages": payload_messages,
        "max_tokens": payload.get("max_tokens"),
        "temperature": request.temperature,
        "top_p": request.top_p,
        "response_format": request.response_format,
    }
    # If the request carries attachments + a session id, expose that bundle
    # in the identity so duplicate questions on the same document coalesce.
    from byte_multimodal_coalesce import attachment_bundle_key, should_coalesce_attachments
    metadata = request.metadata or {}
    intent = ""
    try:
        intent = _intent_class(request)
    except Exception:
        intent = ""
    if should_coalesce_attachments(intent_class=intent, metadata=metadata):
        bundle = attachment_bundle_key(org_id=org_id, metadata=metadata, alias_name=alias.alias, surface=surface)
        if bundle is not None:
            identity["attachment_bundle"] = bundle.to_string()
    return hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode("utf-8")).hexdigest()

async def _complete_with_slo_scheduler(
    session: AsyncSession,
    *,
    payload: dict[str, Any],
    original_alias: ByteAlias,
    org_id: int,
    request: ChatRequest,
    surface: str,
    optimizations: dict[str, Any],
    fallback_enabled: bool = True,
) -> tuple[str, dict[str, Any], str, dict[str, Any], ByteAlias]:
    slo_class = _slo_class_for_request(surface, request)
    metrics = {
        "status": "disabled" if not bool(optimizations.get("gateway_slo_scheduler", True)) else "active",
        "class": slo_class,
        "queue_wait_ms": 0,
        "coalesced_requests": 0,
    }
    optimizations["slo_metrics"] = metrics
    if not bool(optimizations.get("gateway_slo_scheduler", True)):
        return await _complete_with_provider_fallback(
            session,
            payload=payload,
            original_alias=original_alias,
            org_id=org_id,
            request=request,
            optimizations=optimizations,
            fallback_enabled=fallback_enabled,
        )

    key = _slo_coalesce_key(org_id=org_id, alias=original_alias, payload=payload, request=request, surface=surface)
    started = time.perf_counter()
    leader = False
    async with _SLO_LOCK:
        entry = _SLO_INFLIGHT.get(key)
        if entry is None:
            future: asyncio.Future[tuple[str, dict[str, Any], str, dict[str, Any], str]] = asyncio.get_running_loop().create_future()
            _SLO_INFLIGHT[key] = {"future": future, "waiters": 0}
            leader = True
        else:
            entry["waiters"] = int(entry.get("waiters") or 0) + 1
            future = entry["future"]

    if not leader:
        content, telemetry, error_code, fallback, selected_alias_name = await future
        selected_alias = await _alias_for_optional_fallback(session, selected_alias_name, org_id, original_alias)
        queue_wait_ms = int((time.perf_counter() - started) * 1000)
        prompt_tokens = sum(approx_tokens(_message_text_for_core(item)) for item in payload.get("messages", []) if isinstance(item, dict))
        completion_tokens = approx_tokens(content)
        optimizations["provider_call_skipped"] = True
        optimizations["response_reuse"] = {
            **dict(optimizations.get("response_reuse") or {}),
            "status": "hit",
            "kind": "coalesced",
            "reason": "gateway SLO coalesced duplicate request",
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            # Each coalesced follower avoids its own would-have-been provider call exactly once —
            # a per-event first serve, not a repeat of a stored answer (D3 counter contract).
            "reuse_count": 1,
        }
        optimizations["input_tokens_removed"] = prompt_tokens
        optimizations["output_tokens_avoided"] = completion_tokens
        optimizations["triad_mode"] = "full_reuse"
        optimizations["triad_reason"] = "gateway SLO coalesced duplicate request"
        optimizations["slo_metrics"] = {
            "status": "coalesced",
            "class": slo_class,
            "queue_wait_ms": queue_wait_ms,
            "coalesced_requests": 1,
        }
        coalesced_telemetry = dict(telemetry)
        coalesced_telemetry.update(
            {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "tokens_in": 0,
                "tokens_out": 0,
                "provider_call_skipped": True,
                "byte_cached_prompt_tokens": prompt_tokens,
                "byte_cached_output_tokens": completion_tokens,
            }
        )
        return content, coalesced_telemetry, error_code, fallback, selected_alias

    try:
        result = await _complete_with_provider_fallback(
            session,
            payload=payload,
            original_alias=original_alias,
            org_id=org_id,
            request=request,
            optimizations=optimizations,
            fallback_enabled=fallback_enabled,
        )
        async with _SLO_LOCK:
            entry = _SLO_INFLIGHT.get(key) or {}
            waiters = int(entry.get("waiters") or 0)
            future = entry.get("future")
            if future is not None and not future.done():
                content, telemetry, error_code, fallback, selected_alias = result
                future.set_result((content, telemetry, error_code, fallback, selected_alias.alias))
            _SLO_INFLIGHT.pop(key, None)
        optimizations["slo_metrics"] = {
            "status": "active",
            "class": slo_class,
            "queue_wait_ms": 0,
            "coalesced_requests": waiters,
        }
        return result
    except Exception as exc:
        async with _SLO_LOCK:
            entry = _SLO_INFLIGHT.get(key) or {}
            waiters = int(entry.get("waiters") or 0)
            future = entry.get("future")
            if waiters and future is not None and not future.done():
                future.set_exception(exc)
            _SLO_INFLIGHT.pop(key, None)
        raise

def _direct_payload_for_alias(request: ChatRequest, alias: ByteAlias, endpoint: ByteEndpoint) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "endpoint_url": decrypt_text(endpoint.endpoint_cipher),
        "secret_key": decrypt_text(endpoint.secret_cipher),
        "model_ref": decrypt_text(alias.model_cipher),
        "messages": [message.model_dump() for message in request.messages],
        "adapter_profile": _normalize_native_adapter(endpoint.adapter_profile),
    }
    _append_generation_fields(payload, request)
    # BYTE-3: the direct/baseline payload bypasses prepare_chat_payload, so apply the same hard
    # output-cap clamp here. Only ever lowers an over-cap max_tokens (the cascade probe / quality
    # baseline must not 4xx on an over-cap request); never raises it (never-worse).
    _clamp_max_tokens_to_model_cap(payload)
    return payload

def _quality_gate_preview(
    request: ChatRequest,
    *,
    content: str,
    telemetry: dict[str, Any] | None,
    optimizations: dict[str, Any],
    status: str = "ok",
) -> dict[str, Any]:
    finish_reason = str((telemetry or {}).get("finish_reason") or "").lower()
    verification_results = optimizations.get("pre_verification_results")
    return byte_quality_gate_v2(
        request=request,
        content=content,
        intent_class=str(optimizations.get("intent_class") or _intent_class(request)),
        status=status,
        finish_reason=finish_reason,
        required_terms_preserved=_required_terms_preserved(request, content, str(optimizations.get("intent_class") or _intent_class(request))),
        enabled=bool(optimizations.get("quality_guard", True)),
        verification_results=verification_results if isinstance(verification_results, list) else None,
        tool_calls=list((telemetry or {}).get("tool_calls") or []),
    )

async def _maybe_fallback_to_auto_pair_baseline(
    session: AsyncSession,
    *,
    request: ChatRequest,
    decision: Any,
    selected_alias: ByteAlias,
    payload: dict[str, Any],
    content: str,
    telemetry: dict[str, Any] | None,
    optimizations: dict[str, Any],
    org_id: int,
) -> tuple[str, dict[str, Any] | None, ByteAlias, bool]:
    baseline_alias = await routing_baseline_alias(session=session, org_id=org_id, decision=decision, optimizations=optimizations, auto_router_profile=AUTO_ROUTER_PROFILE, auto_pair_status_fn=auto_pair_status, resolve_alias_fn=resolve_alias) if decision is not None else None
    if baseline_alias is None or selected_alias.alias == baseline_alias.alias:
        return content, telemetry, selected_alias, False
    preview = _quality_gate_preview(request, content=content, telemetry=telemetry, optimizations=optimizations)
    if normalize_quality_gate_state(str(preview.get("state") or "")) in QUALITY_GATE_PASS_STATES:
        optimizations["quality_fallback_state"] = "not_needed"
        return content, telemetry, selected_alias, False
    first_tokens_in = usage_count(telemetry, "prompt_tokens", "input_tokens", "tokens_in") or sum(approx_tokens(_message_text_for_core(item)) for item in request.messages)
    first_tokens_out = usage_count(telemetry, "completion_tokens", "output_tokens", "tokens_out") or approx_tokens(content)
    first_quote = await billing_quote_for_alias(session, int(first_tokens_in or 0), int(first_tokens_out or 0), selected_alias)
    repair_result = await attempt_verified_efficient_route_repair(payload=payload, request_messages=[message.model_dump() for message in request.messages], draft_content=content, native_complete_fn=native_complete, timeout_seconds=get_settings().request_timeout_seconds, preview_fn=lambda repaired, repaired_usage: _quality_gate_preview(request, content=repaired, telemetry=repaired_usage, optimizations=optimizations), pass_states=QUALITY_GATE_PASS_STATES, enabled=bool(optimizations.get("quality_guard", True)), preset=str(optimizations.get("preset") or ""), first_cost_usd=float(first_quote["cost_usd"]), first_tokens_in=int(first_tokens_in or 0), first_tokens_out=int(first_tokens_out or 0), original_state=str(preview.get("state") or "quality_guard"))
    if repair_result is not None:
        repaired_content, repaired_telemetry, repair_updates = repair_result
        optimizations.update(repair_updates)
        return repaired_content, repaired_telemetry, selected_alias, False
    endpoint = await session.get(ByteEndpoint, int(baseline_alias.endpoint_id))
    if endpoint is None:
        optimizations["quality_fallback_state"] = "baseline_missing"
        return content, telemetry, selected_alias, False
    baseline_started = time.perf_counter()
    result = await native_complete(_direct_payload_for_alias(request, baseline_alias, endpoint), get_settings().request_timeout_seconds)
    next_telemetry = dict(result.usage)
    next_telemetry["finish_reason"] = str(result.finish_reason or "")
    # The baseline rerun answers the SAME tool-bearing request, so its tool_calls must ride
    # the telemetry exactly like the first attempt's would; dropping them here returned an
    # empty assistant turn for a tool-call response.
    baseline_tool_calls = list(getattr(result, "tool_calls", None) or [])
    if baseline_tool_calls:
        next_telemetry["tool_calls"] = baseline_tool_calls
    next_telemetry["byte_extra_cost_usd"] = float(first_quote["cost_usd"])
    next_telemetry["byte_extra_tokens_in"] = int(first_tokens_in or 0)
    next_telemetry["byte_extra_tokens_out"] = int(first_tokens_out or 0)
    optimizations["quality_fallback_state"] = "used"
    optimizations["quality_fallback_reason"] = str(preview.get("state") or "quality_guard")
    optimizations["quality_fallback_ms"] = int((time.perf_counter() - baseline_started) * 1000)
    optimizations["routing_status"] = "quality_fallback"
    optimizations["decision_reason"] = "efficient route failed quality guard; direct baseline used"
    optimizations["triad_state"] = "fallback"
    optimizations["triad_mode"] = "passthrough"
    optimizations["triad_reason"] = "direct baseline preserved accuracy"
    return result.content, next_telemetry, baseline_alias, True

def _extract_first_json_object(text: str) -> str:
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return ""
    candidate = text[start : end + 1]
    try:
        parsed = json.loads(candidate)
    except (TypeError, ValueError, json.JSONDecodeError):
        return ""
    return json.dumps(parsed, sort_keys=True, ensure_ascii=False)

def _repair_not_retry_content(request: ChatRequest, content: str, telemetry: dict[str, Any], optimizations: dict[str, Any]) -> str:
    if not bool(optimizations.get("repair_not_retry", True)):
        optimizations["repair_status"] = str(optimizations.get("repair_status") or "disabled")
        return content
    if optimizations.get("provider_call_skipped"):
        optimizations["repair_status"] = str(optimizations.get("repair_status") or "not_needed")
        return content
    finish_reason = str((telemetry or {}).get("finish_reason") or "").lower()
    if finish_reason in {"length", "max_tokens", "max_output_tokens"}:
        optimizations["repair_status"] = "retry_required"
        return content
    response_format = request.response_format if isinstance(request.response_format, dict) else {}
    if str(response_format.get("type") or "") == "json_object":
        compact = _extract_first_json_object(content)
        if compact and compact != content.strip():
            optimizations["repair_attempts"] = int(optimizations.get("repair_attempts") or 0) + 1
            optimizations["repair_status"] = "repaired_json"
            optimizations["repair_cost_usd"] = 0.0
            return compact
    optimizations["repair_status"] = str(optimizations.get("repair_status") or "not_needed")
    return content

def _work_claims_for_response(
    *,
    request: ChatRequest,
    optimizations: dict[str, Any],
    output_content: str,
    intent_class: str,
) -> list[ByteClaim]:
    output_contract = str(optimizations.get("work_output_contract") or (request.metadata or {}).get("output_contract") or "")
    request_claims = optimizations.get("work_graph_claims")
    if not isinstance(request_claims, list):
        request_claims = []
    if str(optimizations.get("triad_mode") or "") in {"context_distill", "output_bound"}:
        request_claims = []
    output_claims = extract_claims([output_content], intent_class=intent_class, output_contract=output_contract) if output_content.strip() else []
    section_claims = _extract_output_section_claims(
        output_content,
        intent_class=intent_class,
        output_contract=output_contract,
        determinant_hashes=[str(item) for item in optimizations.get("determinant_hashes") or []],
    )
    deduped = _dedupe_claims([claim for claim in [*request_claims, *output_claims, *section_claims] if isinstance(claim, ByteClaim)])
    # Salience-rank before the hard cap so the most reuse-valuable claims (constraints/facts/signatures
    # on a hard prompt) survive when there are more than WORK_GRAPH_MAX_CLAIMS. NEVER-WORSE: the sort
    # is stable, so equal-salience claims keep their discovery order; with <= the cap, the set returned
    # is identical to before, only reordered (and the cap is only reached on very claim-dense answers).
    ranked = rank_claims_by_salience(deduped, difficulty=_work_graph_difficulty(optimizations))
    return ranked[:WORK_GRAPH_MAX_CLAIMS]

def _work_graph_difficulty(optimizations: dict[str, Any]) -> float | None:
    """Best-effort difficulty score for salience ranking, from the reasoning budget if it was computed
    this request. Returns None when unavailable so rank_claims_by_salience falls back to its
    difficulty-agnostic ordering (never-worse)."""
    budget = optimizations.get("reasoning_budget")
    score = getattr(budget, "difficulty_score", None)
    if isinstance(score, int | float):
        return float(score)
    return None

def _verify_work_claims(
    *,
    request: ChatRequest,
    claims: list[ByteClaim],
    output_content: str,
    intent_class: str,
    output_contract: str,
) -> list[Any]:
    results: list[Any] = []
    context_messages = [message.model_dump() for message in request.messages]
    # Salience-rank before the per-request verify cap so the cap spends its budget on the most
    # reuse-valuable claims first. Stable sort -> equal-salience claims keep discovery order; with
    # <= 64 claims the verified set is identical to before, only reordered (never-worse).
    for claim in rank_claims_by_salience(claims, difficulty=None)[:64]:
        result = verify_claim(
            claim=claim,
            content=output_content,
            intent_class=intent_class,
            output_contract=output_contract or claim.output_contract,
            context_messages=context_messages,
        )
        if result is not None:
            results.append(result)
    return results

async def _persist_work_graph_state(
    session: AsyncSession,
    *,
    request_id: int,
    org_id: int,
    alias_name: str,
    work_fingerprint: str,
    intent_class: str,
    output_contract: str,
    claims: list[ByteClaim],
    verification_results: list[Any] | None,
    safe_to_reuse: list[str],
    source_prompt_text: str = "",
) -> list[ByteWorkClaim]:
    if not work_fingerprint or not claims:
        return []
    now = datetime.now(UTC)
    by_claim = {result.claim_id: [] for result in verification_results or []}
    for result in verification_results or []:
        by_claim.setdefault(result.claim_id, []).append(result)

    stored_rows: list[ByteWorkClaim] = []
    contract_value = (output_contract or "")[:240]
    for claim in claims[:WORK_GRAPH_MAX_CLAIMS]:
        claim_results = by_claim.get(claim.claim_id, [])
        verified_state, verified_score = _verification_state(claim_results)
        existing_result = await session.execute(
            select(ByteWorkClaim)
            .where(ByteWorkClaim.org_id == org_id)
            .where(ByteWorkClaim.alias == alias_name)
            .where(ByteWorkClaim.work_fingerprint == work_fingerprint)
            .where(ByteWorkClaim.claim_id == claim.claim_id)
            .order_by(ByteWorkClaim.id.desc())
            .limit(1)
        )
        row = existing_result.scalar_one_or_none()
        if row is None:
            row = ByteWorkClaim(
                org_id=org_id,
                alias=alias_name,
                claim_type=claim.claim_type,
                claim_id=claim.claim_id,
                content_digest=claim.content_digest,
                work_fingerprint=work_fingerprint,
                content_text=claim.content or "",
                source_messages_json=json.dumps(claim.source_messages),
                determinants_json=json.dumps(claim.determinants),
                output_contract=contract_value or (claim.output_contract or "")[:240],
                output_section=_claim_section(claim),
                intent_class=intent_class,
                verified_state=verified_state,
                verified_score=verified_score,
                reuse_count=1 if claim.claim_id in safe_to_reuse else 0,
                last_verified_at=now if verified_state in WORK_GRAPH_REUSE_STATES else None,
                last_hit_at=now if claim.claim_id in safe_to_reuse else None,
            )
            session.add(row)
        else:
            row.claim_type = claim.claim_type
            row.content_digest = claim.content_digest
            row.content_text = claim.content or row.content_text or ""
            row.source_messages_json = json.dumps(claim.source_messages)
            row.determinants_json = json.dumps(claim.determinants)
            row.output_contract = contract_value or (claim.output_contract or "")[:240]
            row.output_section = _claim_section(claim)
            row.intent_class = intent_class
            row.verified_state = verified_state
            row.verified_score = verified_score
            if verified_state in WORK_GRAPH_REUSE_STATES:
                row.last_verified_at = now
            if claim.claim_id in safe_to_reuse:
                row.reuse_count = int(row.reuse_count or 0) + 1
                row.last_hit_at = now
        stored_rows.append(row)

    macro_result = await session.execute(
        select(ByteAnswerMacro)
        .where(ByteAnswerMacro.org_id == org_id)
        .where(ByteAnswerMacro.alias == alias_name)
        .where(ByteAnswerMacro.fingerprint == work_fingerprint)
        .order_by(ByteAnswerMacro.id.desc())
        .limit(1)
    )
    macro = macro_result.scalar_one_or_none()
    explicit_determinants = sorted({str(det) for claim in claims for det in (claim.determinants or []) if str(det)})
    fallback_determinants = sorted({claim.content_digest for claim in claims if claim.claim_type in {"constraint", "fact", "evidence", "signature"}})
    has_output_sections = any(claim.claim_type == "output_section" for claim in claims)
    determinant_hashes = explicit_determinants if has_output_sections else fallback_determinants
    determinant_variables = determinant_hashes
    output_contract_hash = prompt_hash(output_contract or intent_class, length=32)
    section_order = [_claim_section(claim) for claim in claims if claim.claim_type == "output_section"]
    answer_shape = {
        "intent_class": intent_class,
        "claim_types": sorted({claim.claim_type for claim in claims}),
        "section_count": len(section_order),
    }
    # Store the source prompt that produced this verified answer (capped) so the next request's
    # answer-change veto can compare prompt deltas. Empty input leaves the column untouched on update
    # (never clobber a known-good prompt with an empty one) and NULL on create (veto stays disabled).
    macro_source_prompt = (source_prompt_text or "")[:8000]
    if macro is None:
        session.add(ByteAnswerMacro(
            org_id=org_id,
            alias=alias_name,
            fingerprint=work_fingerprint,
            work_class_hash=work_fingerprint,
            determinant_hashes_json=json.dumps(determinant_hashes),
            output_contract_hash=output_contract_hash,
            answer_shape_json=json.dumps(answer_shape, sort_keys=True),
            section_order_json=json.dumps(section_order),
            determinant_variables_json=json.dumps(determinant_variables),
            last_work_class=intent_class,
            source_prompt_text=macro_source_prompt or None,
            reuse_count=1 if safe_to_reuse else 0,
            last_hit_at=now,
        ))
    else:
        macro.work_class_hash = work_fingerprint
        macro.determinant_hashes_json = json.dumps(determinant_hashes)
        macro.output_contract_hash = output_contract_hash
        macro.answer_shape_json = json.dumps(answer_shape, sort_keys=True)
        macro.section_order_json = json.dumps(section_order)
        macro.determinant_variables_json = json.dumps(determinant_variables)
        macro.last_work_class = intent_class
        if macro_source_prompt:
            macro.source_prompt_text = macro_source_prompt
        macro.reuse_count = int(macro.reuse_count or 0) + (1 if safe_to_reuse else 0)
        macro.last_hit_at = now

    for result in verification_results or []:
        session.add(ByteVerificationReceipt(
            org_id=org_id,
            request_id=request_id,
            alias=alias_name,
            work_fingerprint=work_fingerprint,
            claim_id=result.claim_id,
            verifier_type=result.verifier_type,
            passed=bool(result.passed),
            score=float(result.score or 0.0),
            details_json=json.dumps(result.details or {}, sort_keys=True),
        ))
    return stored_rows

def request_is_batch_eligible(request: ChatRequest) -> bool:
    """A request opts in to the deferred Batches API by setting one of:
      metadata.latency_class in {"batch","background","deferred"}, OR
      metadata.byte_batch == True
    Streaming requests are never eligible (Batches API is non-streaming)."""
    if getattr(request, "stream", False):
        return False
    metadata = getattr(request, "metadata", None) or {}
    latency = str(metadata.get("latency_class") or "").lower()
    if latency in {"batch", "background", "deferred"}:
        return True
    return bool(bool(metadata.get("byte_batch")))


async def submit_chat_as_batch(
    session: AsyncSession,
    request: ChatRequest,
    *,
    org_id: int | None = None,
) -> dict[str, Any]:
    """Resolve the request's alias / endpoint and submit it to the upstream
    Batches API (OpenAI or Anthropic). Returns submission metadata; the caller
    polls via `/api/v1/batch/<provider>/<batch_id>`."""
    from .byte_batch import detect_batch_provider, submit_provider_batch

    if not get_settings().batch_routing_enabled:
        raise ValueError("BYTE_BATCH_ROUTING_DISABLED")
    selected_org_id = int(org_id) if org_id is not None else (await ensure_org(session)).id
    alias, endpoint = await resolve_alias(session, request.model, org_id=selected_org_id)
    if not bool(alias.enabled):
        raise ValueError("BYTE_ALIAS_DISABLED")
    adapter_profile = _normalize_native_adapter(endpoint.adapter_profile)
    provider = detect_batch_provider(adapter_profile)
    if provider not in {"openai", "anthropic"}:
        raise ValueError("BYTE_BATCH_PROVIDER_UNSUPPORTED")
    endpoint_url = decrypt_text(endpoint.endpoint_cipher)
    secret_key = decrypt_text(endpoint.secret_cipher)
    model_ref = decrypt_text(alias.model_cipher)
    base_url = endpoint_url.rstrip("/")
    batch_request = {
        "messages": [m.model_dump() if hasattr(m, "model_dump") else dict(m) for m in request.messages],
        "model_ref": model_ref,
        "adapter_profile": adapter_profile,
        "temperature": request.temperature,
        "max_tokens": request.max_tokens,
        "top_p": request.top_p,
        "stop": request.stop,
        "response_format": request.response_format,
        "tools": request.tools,
        "tool_choice": request.tool_choice,
    }
    submission = await submit_provider_batch(base_url, secret_key, adapter_profile, [batch_request])
    return {
        **submission.as_dict(),
        "alias": alias.alias,
        "model_ref": model_ref,
        "endpoint_url": base_url,
    }


async def poll_chat_batch(
    session: AsyncSession,
    *,
    alias_name: str,
    provider: str,
    batch_id: str,
    org_id: int | None = None,
) -> dict[str, Any]:
    """Poll the upstream batch and return status + results when ready."""
    from .byte_batch import poll_provider_batch

    if not get_settings().batch_routing_enabled:
        raise ValueError("BYTE_BATCH_ROUTING_DISABLED")
    selected_org_id = int(org_id) if org_id is not None else (await ensure_org(session)).id
    alias, endpoint = await resolve_alias(session, alias_name, org_id=selected_org_id)
    adapter_profile = _normalize_native_adapter(endpoint.adapter_profile)
    endpoint_url = decrypt_text(endpoint.endpoint_cipher).rstrip("/")
    secret_key = decrypt_text(endpoint.secret_cipher)
    detected = (provider or "").lower()
    if detected and detected != adapter_profile and detected not in {"openai", "anthropic"}:
        raise ValueError("BYTE_BATCH_PROVIDER_MISMATCH")
    status, results = await poll_provider_batch(endpoint_url, secret_key, adapter_profile, batch_id)
    return {
        "status": status,
        "batch_id": batch_id,
        "alias": alias.alias,
        "results": [r.as_dict() for r in results],
    }


async def _maybe_parallel_hedge(
    session: AsyncSession,
    *,
    request: ChatRequest,
    payload: dict[str, Any],
    alias: ByteAlias,
    org_id: int,
    optimizations: dict[str, Any],
    decision: Any,
) -> tuple[str, dict[str, Any], ByteAlias] | None:
    """For preset==lowest_latency with a routing decision, fire the efficiency
    and strong aliases in parallel. Ship whichever finishes first IF its content
    passes the cascade confidence threshold; otherwise wait for the other. Pays
    2x cost on every hedged request, trading dollars for tail-latency."""
    if request.stream:
        return None
    if not get_settings().parallel_hedging_enabled:
        return None
    if str(optimizations.get("preset") or "balanced") != "lowest_latency":
        return None
    if decision is None:
        return None
    try:
        pair = await auto_pair_status(session, org_id)
    except Exception:
        return None
    if not pair.get("ready"):
        return None
    eff = pair.get("efficiency_alias")
    strong = pair.get("strong_alias")
    if eff is None or strong is None or eff.alias == strong.alias:
        return None
    # Skip if the request was already routed to the cheap alias (no hedge headroom).
    if alias.alias == eff.alias:
        return None
    eff_endpoint = await session.get(ByteEndpoint, int(eff.endpoint_id))
    strong_endpoint = await session.get(ByteEndpoint, int(strong.endpoint_id))
    if eff_endpoint is None or strong_endpoint is None:
        return None
    eff_payload = _direct_payload_for_alias(request, eff, eff_endpoint)
    strong_payload = _direct_payload_for_alias(request, strong, strong_endpoint)
    timeout = get_settings().request_timeout_seconds
    intent_class = str(optimizations.get("intent_class") or _intent_class(request))
    confidence_threshold = float(optimizations.get("cascade_policy", {}).get("confidence_threshold") or 0.55)
    started = time.perf_counter()
    eff_task = asyncio.create_task(native_complete(eff_payload, timeout))
    strong_task = asyncio.create_task(native_complete(strong_payload, timeout))
    pending = {eff_task, strong_task}
    winner_alias: ByteAlias | None = None
    winner_result: Any = None
    try:
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                if task.cancelled():
                    continue
                try:
                    result = task.result()
                except Exception:
                    continue
                is_eff = task is eff_task
                conf, _ = score_response_confidence(
                    request_prompt(request),
                    result.content,
                    intent_class=intent_class,
                    finish_reason=str(result.finish_reason or ""),
                )
                # Strong's answer is always accepted; weak's only if it cleared the bar.
                if not is_eff or conf >= confidence_threshold:
                    winner_alias = eff if is_eff else strong
                    winner_result = result
                    break
            if winner_result is not None:
                break
    finally:
        for task in pending:
            task.cancel()
        for task in pending:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
    if winner_result is None or winner_alias is None:
        optimizations["parallel_hedge_metrics"] = {
            "status": "rejected",
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
        }
        return None
    optimizations["parallel_hedge_metrics"] = {
        "status": "accepted",
        "winner_alias": winner_alias.alias,
        "elapsed_ms": int((time.perf_counter() - started) * 1000),
    }
    optimizations["routing_status"] = "parallel_hedge"
    optimizations["decision_reason"] = f"parallel hedge -> {winner_alias.alias}"
    telemetry = dict(winner_result.usage)
    telemetry["finish_reason"] = str(winner_result.finish_reason or "")
    return winner_result.content, telemetry, winner_alias


async def _maybe_cascade_hedge(
    session: AsyncSession,
    *,
    request: ChatRequest,
    alias: ByteAlias,
    org_id: int,
    optimizations: dict[str, Any],
    decision: Any,
) -> tuple[str, dict[str, Any], ByteAlias] | None:
    """Hedged variant of the verified cascade for the accuracy path. Fires the cheap
    and strong aliases concurrently; if the cheap answer finishes and clears the verified
    accept test, the strong call is cancelled and the cheap answer shipped (banking
    cascade_savings_usd, ~0 added latency). Otherwise the strong answer is shipped with
    cascade_escalated set and the discarded cheap cost carried. Gated on
    router_cascade_hedge AND accuracy mode (not on a preset), so it is a no-op by default.
    Any error returns None so the existing serial path (or strong path) runs."""
    if request.stream:
        return None
    settings = get_settings()
    if not settings.router_cascade_hedge or settings.router_cascade_mode != "accuracy":
        return None
    if decision is None:
        return None
    intent_class = str(optimizations.get("intent_class") or _intent_class(request))
    policy = CascadePolicy.for_escalation(
        preset=str(optimizations.get("preset") or "balanced"),
        routing_status=str(optimizations.get("routing_status") or ""),
        is_stream=bool(request.stream),
        selected_lane=str(getattr(decision, "selected_lane", "") or "") if decision else "",
        intent_class=intent_class,
        mode=settings.router_cascade_mode,
    )
    if not policy.enabled or not policy.escalate_allowed:
        return None
    try:
        pair = await auto_pair_status(session, org_id)
    except Exception:
        return None
    if not pair.get("ready"):
        return None
    eff = pair.get("efficiency_alias")
    strong = pair.get("baseline_alias")
    if eff is None or strong is None or eff.alias == strong.alias or alias.alias == eff.alias:
        return None
    eff_endpoint = await session.get(ByteEndpoint, int(eff.endpoint_id))
    strong_endpoint = await session.get(ByteEndpoint, int(strong.endpoint_id))
    if eff_endpoint is None or strong_endpoint is None:
        return None
    if not await _cascade_escalation_within_budget(session, org_id):
        # Over the escalation budget: a hedge would pay for the strong call up front, so
        # defer to the serial path which respects the cap.
        return None
    timeout = settings.request_timeout_seconds
    started = time.perf_counter()
    eff_task = asyncio.create_task(native_complete(_direct_payload_for_alias(request, eff, eff_endpoint), timeout))
    strong_task = asyncio.create_task(native_complete(_direct_payload_for_alias(request, strong, strong_endpoint), timeout))
    pending = {eff_task, strong_task}
    eff_result: Any = None
    strong_result: Any = None
    winner_alias: ByteAlias | None = None
    winner_result: Any = None
    try:
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                if task.cancelled():
                    continue
                try:
                    result = task.result()
                except Exception:
                    continue
                if task is eff_task:
                    eff_result = result
                else:
                    strong_result = result
            if eff_result is not None:
                conf, _ = score_response_confidence(
                    request_prompt(request), eff_result.content, intent_class=intent_class, finish_reason=str(eff_result.finish_reason or ""),
                )
                quality_pass = True
                verifier_failed = False
                if settings.router_cascade_verify:
                    required_terms_preserved = _required_terms_preserved(request, eff_result.content, intent_class)
                    quality_result = byte_quality_gate_v2(request=request, content=eff_result.content, intent_class=intent_class, status="ok", finish_reason=str(eff_result.finish_reason or ""), required_terms_preserved=required_terms_preserved, enabled=bool(optimizations.get("quality_guard", True)), tool_calls=list(getattr(eff_result, "tool_calls", None) or []))
                    quality_pass = normalize_quality_gate_state(str(quality_result.get("state") or "")) in QUALITY_GATE_PASS_STATES
                    receipts = verifier_receipts_v3(request_prompt(request), eff_result.content, intent_class=intent_class, required_terms_preserved=required_terms_preserved, base_receipts=_verifier_receipts_v2(request, eff_result.content, intent_class, required_terms_preserved))
                    verifier_failed = _verifier_receipt_status(receipts) == "needs_review"
                if (conf >= policy.confidence_threshold) and quality_pass and not verifier_failed:
                    winner_alias, winner_result = eff, eff_result
                    break
            # Cheap answer not yet known or rejected: ship the strong answer if it is ready.
            if strong_result is not None and (eff_result is not None or not pending):
                winner_alias, winner_result = strong, strong_result
                break
    finally:
        for task in pending:
            task.cancel()
        for task in pending:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
    if winner_result is None or winner_alias is None:
        optimizations["cascade_hedge_metrics"] = {"status": "rejected", "elapsed_ms": int((time.perf_counter() - started) * 1000)}
        return None
    telemetry = dict(winner_result.usage)
    telemetry["finish_reason"] = str(winner_result.finish_reason or "")
    optimizations["cascade_hedge_metrics"] = {"status": "accepted", "winner_alias": winner_alias.alias, "elapsed_ms": int((time.perf_counter() - started) * 1000)}
    if winner_alias.alias == eff.alias:
        optimizations["cascade_state"] = "accepted"
        optimizations["routing_status"] = "cascade_efficiency"
        optimizations["decision_reason"] = f"cascade hedge accepted -> {eff.alias}"
        await _record_cascade_accept_savings(session, org_id=org_id, pair=pair, eff=eff, telemetry=telemetry, optimizations=optimizations)
        return winner_result.content, telemetry, eff
    # Strong won: count the discarded cheap call (if it produced one) as extra cost.
    if eff_result is not None:
        eff_tokens_in = int(usage_count(eff_result.usage, "prompt_tokens", "input_tokens", "tokens_in") or 0)
        eff_tokens_out = int(usage_count(eff_result.usage, "completion_tokens", "output_tokens", "tokens_out") or 0)
        eff_quote = await billing_quote_for_alias(session, eff_tokens_in, eff_tokens_out, eff)
        telemetry["byte_extra_cost_usd"] = float(eff_quote.get("cost_usd") or 0.0)
        telemetry["byte_extra_tokens_in"] = eff_tokens_in
        telemetry["byte_extra_tokens_out"] = eff_tokens_out
    optimizations["cascade_escalated"] = True
    optimizations["cascade_state"] = "escalated"
    optimizations["verification_status"] = "escalated"
    optimizations["routing_status"] = "cascade_escalated"
    optimizations["decision_reason"] = f"cascade hedge escalated -> {strong.alias}"
    return winner_result.content, telemetry, strong


async def _maybe_self_consistency(
    *,
    request: ChatRequest,
    payload: dict[str, Any],
    content: str,
    telemetry: dict[str, Any] | None,
    optimizations: dict[str, Any],
    session: AsyncSession | None = None,
    org_id: int | None = None,
    alias: ByteAlias | None = None,
) -> tuple[str, dict[str, Any] | None]:
    """When the policy fires, draw additional candidate answers and majority-vote. Costs extra calls
    but only on high-stakes intents where the initial signal looked uncertain.

    Upgrades over the original fixed N-1 fan-out, all NEVER-WORSE by construction:
      * difficulty floor (default 0.0 -> not consulted) + a learned fan-out gate (cold-start ==
        today's always-fire) tighten the gate without ever loosening it;
      * sampling temperature is the provider-clamped band CEILING for the intent (diversity within the
        safe band) instead of a hardcoded 0.7 that could exceed the provider max;
      * the fan-out runs as early-stop mini-batches: once the lead is statistically settled
        (adaptive_consistency_should_stop) we stop drawing, so an easy unanimous vote costs fewer
        extra calls (the full budget is still drawn when the vote stays close);
      * candidates are embedded (real embedder) so paraphrased-but-equivalent answers co-vote; with no
        embedder the vote is byte-identical to the prior lexical path;
      * when clustering can't help (no embedder and every sample is a lexical singleton) ONE metered
        arbiter call selects the majority-aligned answer instead of paying for a vote that can't tie;
      * every extra completion AND the arbiter call are metered into telemetry["byte_extra_cost_usd"].
    """
    from collections import Counter

    from byte_consistency import (
        ConsistencyPolicy,
        adaptive_consistency_should_stop,
        build_universal_arbiter_prompt,
        majority_vote,
        parse_universal_arbiter_choice,
        should_run_consistency,
    )
    from byte_consistency.engine import _normalize_for_vote

    if request.stream:
        return content, telemetry  # streaming + sampling don't mix.
    settings = get_settings()
    if not settings.self_consistency_enabled:
        return content, telemetry
    # Per-org opt-out (default ON): the env flag above is the operator ceiling; a customer can disable
    # the layer in settings. Best-effort — a settings-load failure leaves the env decision in place.
    if session is not None and org_id is not None:
        try:
            if not bool(getattr(await ensure_optimization_settings(session, int(org_id)), "self_consistency_enabled", True)):
                optimizations["self_consistency_metrics"] = {"status": "skipped", "reason": "org_opt_out"}
                return content, telemetry
        except Exception:
            pass
    intent_class = str(optimizations.get("intent_class") or _intent_class(request))
    cascade_probe = optimizations.get("cascade_probe") or {}
    existing_conf = cascade_probe.get("confidence") if isinstance(cascade_probe.get("confidence"), int | float) else None
    # Sampling temperature: the band ceiling for this intent (max diversity inside the safe band),
    # clamped DOWN to the provider max so a sample call can never 4xx (the same P0 contract).
    from byte_adaptive_temperature import intent_temperature_floor_ceiling
    capability = dict(optimizations.get("model_capability_profile") or {})
    provider_max = provider_temperature_max(capability)
    _floor, _ceiling, _default = intent_temperature_floor_ceiling(intent_class)
    sample_temperature = round(min(_ceiling, float(provider_max)), 4)
    policy = ConsistencyPolicy(
        enabled=True,
        samples=settings.self_consistency_samples,
        temperature=sample_temperature,
        confidence_threshold=settings.self_consistency_confidence_threshold,
    )
    # Difficulty + learned fan-out value (both OPTIONAL signals that only TIGHTEN the gate). difficulty
    # floor defaults to 0.0 (not consulted); the learned model's cold-start reproduces today's always-
    # fire decision, so with the defaults this gate is byte-identical to the prior two-gate version.
    difficulty: float | None = None
    fanout_value: float | None = None
    try:
        from byte_reasoning.engine import byte_reasoning_difficulty
        difficulty, _difficulty_features = byte_reasoning_difficulty(_consistency_messages(payload, request), intent_class)
    except Exception:
        difficulty, _difficulty_features = None, {}
    if session is not None and org_id is not None and settings.self_consistency_learned_mode != "off":
        try:
            from byte_consistency.learned import deserialize as _deserialize_fanout
            from byte_consistency.learned import fanout_value as _fanout_value
            _fanout_model = _deserialize_fanout(await _load_self_consistency_model(session, int(org_id)))
            if _fanout_model is not None and settings.self_consistency_learned_mode == "active":
                fanout_value = float(_fanout_value(_fanout_model, _difficulty_features or {}))
        except Exception:
            fanout_value = None
    if not should_run_consistency(
        policy=policy,
        intent_class=intent_class,
        existing_confidence=float(existing_conf) if existing_conf is not None else None,
        difficulty=difficulty,
        fanout_value=fanout_value,
        difficulty_floor=settings.self_consistency_difficulty_floor,
    ):
        optimizations["self_consistency_metrics"] = {"status": "skipped", "reason": "policy_gated"}
        return content, telemetry
    started = time.perf_counter()
    sample_payload = dict(payload)
    sample_payload["temperature"] = sample_temperature
    sample_payload["stream"] = False
    extra_n = max(0, policy.samples - 1)
    if extra_n == 0:
        return content, telemetry

    telemetry = dict(telemetry or {})
    extra_cost = float(telemetry.get("byte_extra_cost_usd") or 0.0)

    async def _one() -> ByteNativeResult | None:
        try:
            return await native_complete(sample_payload, settings.request_timeout_seconds)
        except Exception:
            return None

    async def _meter(result: ByteNativeResult | None) -> str:
        nonlocal extra_cost
        if result is None:
            return ""
        if session is not None and alias is not None:
            try:
                t_in = int(usage_count(result.usage, "prompt_tokens", "input_tokens", "tokens_in") or 0)
                t_out = int(usage_count(result.usage, "completion_tokens", "output_tokens", "tokens_out") or 0)
                quote = await billing_quote_for_alias(session, t_in, t_out, alias)
                extra_cost += float(quote.get("cost_usd") or 0.0)
            except Exception:
                pass
        return result.content or ""

    # Early-stop mini-batches: draw in small parallel batches and stop once the lead is statistically
    # settled. The batch size is the configured fan-out (today's behaviour draws them all at once when
    # the vote never settles); a unanimous easy vote stops after the first batch -> fewer extra calls.
    all_samples = [content]
    batch_size = max(1, extra_n)
    drawn = 0
    while drawn < extra_n:
        take = min(batch_size, extra_n - drawn)
        batch = await asyncio.gather(*(_one() for _ in range(take)), return_exceptions=False)
        for r in batch:
            all_samples.append(await _meter(r))
        drawn += take
        counts = list(Counter(_normalize_for_vote(s, intent_class) for s in all_samples if s).values())
        if adaptive_consistency_should_stop(counts, min_samples=settings.self_consistency_min_samples):
            break

    # Embed the candidates so paraphrased-equivalent answers co-vote (None -> lexical, byte-identical).
    vectors: list[list[float] | None] | None = None
    try:
        from byte_rag.embedder import embed_texts
        vectors = embed_texts(all_samples, model_ref=str(payload.get("model_ref") or ""))
    except Exception:
        vectors = None
    result = majority_vote(all_samples, intent_class, vectors=vectors)

    arbiter_used = False
    # Free-text fallback: clustering couldn't help (no embedder) and the vote can't tie. ONE metered
    # arbiter call names the majority-aligned candidate instead of paying N-1 calls for a dead vote.
    if result.vote_count < 2 and vectors is None and len([s for s in all_samples if s]) >= 2:
        try:
            arbiter_prompt = build_universal_arbiter_prompt(all_samples, request_prompt(request))
            arbiter_payload = dict(payload)
            arbiter_payload["temperature"] = 0.0
            arbiter_payload["stream"] = False
            arbiter_payload["messages"] = [{"role": "user", "content": arbiter_prompt}]
            arbiter_result = await _one_arbiter(arbiter_payload, settings.request_timeout_seconds)
            arbiter_text = await _meter(arbiter_result)
            usable = [s for s in all_samples if s and s.strip()]
            choice = parse_universal_arbiter_choice(arbiter_text, len(usable))
            if choice is not None and 0 <= choice < len(usable):
                arbiter_used = True
                result.winning_content = usable[choice]
                result.vote_count = 2  # arbiter-selected majority answer (clears the swap floor)
                result.method = "arbiter"
        except Exception:
            arbiter_used = False

    if extra_cost > 0.0:
        telemetry["byte_extra_cost_usd"] = float(extra_cost)
    optimizations["self_consistency_metrics"] = {
        "status": "applied",
        "intent_class": intent_class,
        "elapsed_ms": int((time.perf_counter() - started) * 1000),
        "method": result.method,
        "samples_drawn": len([s for s in all_samples if s]),
        "arbiter_used": arbiter_used,
        "sample_temperature": sample_temperature,
        **result.as_dict(),
    }
    # Only swap content if the vote majority differs from the initial answer.
    if result.winning_content and result.winning_content != content and result.vote_count >= 2:
        optimizations["self_consistency_metrics"]["swapped"] = True
        return result.winning_content, telemetry
    optimizations["self_consistency_metrics"]["swapped"] = False
    return content, telemetry


def _consistency_messages(payload: dict[str, Any], request: ChatRequest) -> list[dict[str, Any]]:
    """The message list to score difficulty on for the self-consistency gate: the compiled payload's
    messages when present, else the raw request messages. Defensive so difficulty scoring never raises."""
    msgs = payload.get("messages")
    if isinstance(msgs, list) and msgs:
        return [m for m in msgs if isinstance(m, dict)]
    return [m.model_dump(exclude_none=True) for m in request.messages]


async def _one_arbiter(arbiter_payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult | None:
    """Run the single universal-arbiter completion. Isolated so a failure degrades to the leading
    answer (never-worse) without aborting the request."""
    try:
        return await native_complete(arbiter_payload, timeout_seconds)
    except Exception:
        return None


# Adapter families with long-retention provider prompt caches -- the only ones worth warming
# off-peak (short-TTL families expire before the first real request lands). Mirrors the
# collector's cacheable-profile set in byte_cache_warmer.engine.
_WARM_PREFIX_PROFILES = frozenset({"byte_compatible", "byte_reasoning"})
# In-process upsert throttle: one durable snapshot write per (org, alias, prefix_hash) per
# window. A hot recurring prefix would otherwise rewrite the same row on every request.
_WARM_PREFIX_UPSERT_TTL_SECONDS = 600.0
_WARM_PREFIX_UPSERT_AT: dict[tuple[int, str, str], float] = {}


def _capture_warm_prefix_snapshot(payload: dict[str, Any], optimizations: dict[str, Any]) -> None:
    """Capture the OUTGOING stable prefix right before the provider call (Fix 1, capture half).

    Slices the payload's leading ``stable_message_count`` messages per the prefix engine's
    immutability metrics and re-hashes the slice with the engine's lossless canonicalizer, so the
    stored snapshot is content-addressed by the bytes actually sent (not by what an earlier
    pipeline stage computed -- if a later pass mutated the head, the re-hash diverges and the
    snapshot simply never matches a live request's prefix_hash: a safe miss, never a wrong warm).
    Stages ``optimizations["warm_prefix_snapshot"]`` for the metrics finalizer's best-effort
    upsert; never raises and never mutates the payload."""
    try:
        prefix_metrics = optimizations.get("prefix_immutability_metrics")
        if not isinstance(prefix_metrics, dict) or str(prefix_metrics.get("status") or "") != "immutable":
            return
        stable_count = int(prefix_metrics.get("stable_message_count") or 0)
        messages = payload.get("messages") if isinstance(payload.get("messages"), list) else []
        if stable_count <= 0 or len(messages) < stable_count:
            return
        # Deep-copy via JSON so later payload mutations (fallback rebuilds, post-call edits)
        # can never alias into the staged snapshot.
        prefix_slice = json.loads(json.dumps(messages[:stable_count], ensure_ascii=False, default=str))
        if not prefix_slice:
            return
        _canonical_text, prefix_hash = canonicalize_prefix(prefix_slice)
        if not prefix_hash:
            return
        tools = payload.get("tools") if isinstance(payload.get("tools"), list) else []
        optimizations["warm_prefix_snapshot"] = {
            "prefix_hash": prefix_hash,
            "prompt_cache_key": str(payload.get("prompt_cache_key") or ""),
            "messages": prefix_slice,
            "tools": json.loads(json.dumps(tools, ensure_ascii=False, default=str)),
            "prefix_tokens": int(prefix_metrics.get("stable_tokens") or 0),
        }
    except Exception:
        # Snapshot capture is pure telemetry for the off-peak warmer; it must never affect a
        # live request.
        return


async def _upsert_warm_prefix(
    session: AsyncSession,
    *,
    org_id: int,
    alias_name: str,
    adapter_profile: str,
    optimizations: dict[str, Any],
) -> None:
    """Persist the captured warm-prefix snapshot (Fix 1, persist half). Best-effort: only for
    successful requests on long-retention adapter families, throttled per (org, alias, hash) by
    an in-process TTL so a hot prefix doesn't rewrite its row on every request. The snapshot body
    (messages + tools) is encrypted at rest like every other cipher column. Never raises."""
    try:
        snapshot = optimizations.get("warm_prefix_snapshot")
        if not isinstance(snapshot, dict):
            return
        prefix_hash = str(snapshot.get("prefix_hash") or "")
        if not prefix_hash or not alias_name:
            return
        if str(adapter_profile or "") not in _WARM_PREFIX_PROFILES:
            return
        throttle_key = (int(org_id), str(alias_name), prefix_hash)
        now_mono = time.monotonic()
        last = _WARM_PREFIX_UPSERT_AT.get(throttle_key)
        if last is not None and (now_mono - last) < _WARM_PREFIX_UPSERT_TTL_SECONDS:
            return
        body = json.dumps(
            {"messages": snapshot.get("messages") or [], "tools": snapshot.get("tools") or []},
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
        row = (
            await session.execute(
                select(ByteWarmPrefix)
                .where(ByteWarmPrefix.org_id == int(org_id))
                .where(ByteWarmPrefix.alias == str(alias_name))
                .where(ByteWarmPrefix.prefix_hash == prefix_hash)
                .limit(1)
            )
        ).scalar_one_or_none()
        if row is None:
            # Savepoint-guarded insert: a concurrent identical request (another worker, or an
            # interleaved coroutine that passed the throttle check first) may win the unique
            # (org, alias, prefix_hash) race; losing it must never fail the metrics commit.
            await _add_cache_row(
                session,
                ByteWarmPrefix(
                    org_id=int(org_id),
                    alias=str(alias_name),
                    prefix_hash=prefix_hash,
                    adapter_profile=str(adapter_profile or "")[:40],
                    prompt_cache_key=str(snapshot.get("prompt_cache_key") or "")[:160],
                    snapshot_cipher=encrypt_text(body),
                    prefix_tokens=int(snapshot.get("prefix_tokens") or 0),
                    seen_count=1,
                ),
            )
        else:
            row.adapter_profile = str(adapter_profile or "")[:40]
            row.prompt_cache_key = str(snapshot.get("prompt_cache_key") or "")[:160]
            row.snapshot_cipher = encrypt_text(body)
            row.prefix_tokens = int(snapshot.get("prefix_tokens") or 0)
            row.seen_count = int(row.seen_count or 0) + 1
        _WARM_PREFIX_UPSERT_AT[throttle_key] = now_mono
        # Keep the throttle map bounded across very long-lived processes.
        if len(_WARM_PREFIX_UPSERT_AT) > 4096:
            cutoff = now_mono - _WARM_PREFIX_UPSERT_TTL_SECONDS
            for stale_key in [k for k, ts in _WARM_PREFIX_UPSERT_AT.items() if ts < cutoff]:
                _WARM_PREFIX_UPSERT_AT.pop(stale_key, None)
    except Exception:
        # The snapshot row is warm-up telemetry; failing to persist it must never fail metrics.
        return


async def _record_chat_metrics(
    session: AsyncSession,
    *,
    request: ChatRequest,
    requested_model: str,
    alias: ByteAlias,
    decision: Any,
    surface: str,
    latency_ms: int,
    tokens_out: int,
    status: str,
    error_code: str,
    compression: dict[str, Any],
    kv_cache: dict[str, Any],
    usage: dict[str, Any] | None = None,
    org_id: int | None = None,
    ttft_ms: int = 0,
    fallback: dict[str, Any] | None = None,
    optimizations: dict[str, Any] | None = None,
    output_content: str = "",
    error_detail: str = "",
    error_status: int = 0,
) -> dict[str, Any]:
    fallback = fallback or {}
    optimizations = optimizations or {}
    av_request_metrics = dict(optimizations.get("av_request_metrics") or {})
    context_optimizer = dict(optimizations.get("code_context_optimizer_metrics") or {})
    context_graph = dict(optimizations.get("deep_context_metrics") or optimizations.get("context_graph_metrics") or {})
    context_distill = dict(optimizations.get("context_distill_metrics") or {})
    rag_budget = dict(optimizations.get("rag_budget_metrics") or {})
    dictionary_compression = dict(optimizations.get("dictionary_compression_metrics") or {})
    tool_contract = dict(optimizations.get("tool_contract_metrics") or {})
    code_delta = dict(optimizations.get("code_delta_metrics") or {})
    typed_context = dict(optimizations.get("typed_context_metrics") or {})
    slo_metrics = dict(optimizations.get("slo_metrics") or {})
    response_reuse = dict(optimizations.get("response_reuse") or {})
    provider_payload_compiler = dict(optimizations.get("provider_payload_compiler_metrics") or {})
    session_memory = dict(optimizations.get("session_memory_metrics") or {})
    tool_result_cache = dict(optimizations.get("tool_result_cache_metrics") or {})
    output_contract_compiler = dict(optimizations.get("output_contract_compiler_metrics") or {})
    adaptive_policy = dict(optimizations.get("adaptive_policy") or {})
    single_model_governor = dict(optimizations.get("single_model_governor") or {})
    model_capability = dict(optimizations.get("model_capability_profile") or {})
    prompt_module = dict(optimizations.get("prompt_module_metrics") or {})
    evidence_sketch = dict(optimizations.get("evidence_sketch_metrics") or {})
    deterministic_prework = dict(optimizations.get("deterministic_prework_metrics") or {})
    output_governor = dict(optimizations.get("output_governor_metrics") or {})
    reasoning_governor = dict(optimizations.get("reasoning_governor_metrics") or {})
    provider_call_skipped = bool(optimizations.get("provider_call_skipped") or (usage or {}).get("provider_call_skipped"))
    reported_in = usage_count(usage, "prompt_tokens", "input_tokens", "tokens_in")
    reported_out = usage_count(usage, "completion_tokens", "output_tokens", "tokens_out")
    compressed_estimate = int(compression.get("compressed_tokens") or 0)
    if compressed_estimate <= 0:
        compressed_estimate = sum(approx_tokens(item.content) for item in request.messages)
    tokens_in = reported_in if reported_in else compressed_estimate
    tokens_out = reported_out if reported_out else tokens_out
    response_output_tokens = int(response_reuse.get("completion_tokens") or usage_count(usage, "byte_cached_output_tokens") or 0)
    response_prompt_tokens = int(response_reuse.get("prompt_tokens") or usage_count(usage, "byte_cached_prompt_tokens") or 0)
    if provider_call_skipped:
        tokens_in = 0
        tokens_out = 0
    # MULTI-TENANT (Wave 3): the billable org is derived from the authenticated PRINCIPAL - the route's
    # ``org_id`` (the client key / user the request authenticated as) or, failing that, the resolved alias's
    # owning org (an alias only exists inside its org). The org-#1 ``ensure_org()`` fallback is FORBIDDEN on
    # this billable path: it silently bills org #1 for another tenant's traffic. An unresolved org ERRORS
    # (caught by the shielded caller -> metrics best-effort default) rather than misattributing the charge.
    # Resolved FIRST (fail-fast) so no billing work is ever done for an unattributable request.
    _principal_org_id = org_id if org_id is not None else getattr(alias, "org_id", None)
    if _principal_org_id is None or int(_principal_org_id) <= 0:
        raise ValueError("BYTE_BILLABLE_ORG_UNRESOLVED")
    selected_org_id = int(_principal_org_id)
    org = await session.get(Organization, selected_org_id)
    billing = await billing_quote_for_alias(session, tokens_in, tokens_out, alias)
    usage_source = "provider" if reported_in or reported_out else str(billing["usage_source"])
    if provider_call_skipped:
        usage_source = "response_cache"
    cost = float(billing["cost_usd"])
    with contextlib.suppress(TypeError, ValueError):
        cost += max(0.0, float((usage or {}).get("byte_extra_cost_usd") or 0.0))
    direct_baseline_tokens = max(0, int(optimizations.get("direct_baseline_prompt_tokens") or 0))
    original_tokens = max(direct_baseline_tokens, response_prompt_tokens)
    if original_tokens <= 0:
        original_tokens = max(int(compression.get("original_tokens") or 0), tokens_in)
    if direct_baseline_tokens and tokens_in > direct_baseline_tokens:
        optimizations["byte_added_tokens"] = max(int(optimizations.get("byte_added_tokens") or 0), tokens_in - direct_baseline_tokens)
    compressed_tokens_for_summary = int(compression.get("compressed_tokens") or tokens_in)
    prompt_tokens_saved = max(0, original_tokens - compressed_tokens_for_summary)
    dictionary_tokens_saved = max(0, int(dictionary_compression.get("tokens_saved") or 0))
    deep_context_tokens_saved = max(0, int(context_graph.get("deep_context_tokens_saved") or context_graph.get("recursive_context_tokens_saved") or context_graph.get("tokens_saved") or 0))
    deep_context_chunks_scanned = max(0, int(context_graph.get("deep_context_chunks_scanned") or context_graph.get("recursive_chunks_scanned") or 0))
    deep_context_chunks_selected = max(0, int(context_graph.get("deep_context_chunks_selected") or context_graph.get("recursive_chunks_selected") or 0))
    deep_context_manifest_tokens = max(0, int(context_graph.get("deep_context_manifest_tokens") or context_graph.get("recursive_context_manifest_tokens") or 0))
    deep_context_status = str(context_graph.get("deep_context_status") or context_graph.get("recursive_context_status") or context_graph.get("status") or "skipped")
    deep_context_reason = str(context_graph.get("deep_context_reason") or context_graph.get("recursive_context_reason") or context_graph.get("reason") or "")
    context_distill_tokens_saved = max(0, int(context_distill.get("tokens_saved") or optimizations.get("context_tokens_saved") or 0))
    context_tokens_saved = max(0, int(context_optimizer.get("tokens_saved") or 0) + deep_context_tokens_saved + context_distill_tokens_saved)
    input_tokens_removed = int(optimizations.get("input_tokens_removed") or 0)
    if provider_call_skipped:
        input_tokens_removed = max(input_tokens_removed, original_tokens)
    schema_tokens_avoided = max(0, int(tool_contract.get("schema_tokens_avoided") or 0))
    tool_contract_status = str(tool_contract.get("status") or "skipped")
    tools_before = max(0, int(tool_contract.get("tools_before") or 0))
    tools_after = max(0, int(tool_contract.get("tools_after") or tools_before))
    rag_budget_status = str(rag_budget.get("status") or "skipped")
    retrieval_chunks_before = max(0, int(rag_budget.get("chunks_before") or 0))
    retrieval_chunks_after = max(0, int(rag_budget.get("chunks_after") or 0))
    retrieval_tokens_before = max(0, int(rag_budget.get("tokens_before") or 0))
    retrieval_tokens_after = max(0, int(rag_budget.get("tokens_after") or 0))
    retrieval_tokens_saved = max(0, int(rag_budget.get("tokens_saved") or 0))
    slo_class = str(slo_metrics.get("class") or _slo_class_for_request(surface, request))
    queue_wait_ms = max(0, int(slo_metrics.get("queue_wait_ms") or 0))
    coalesced_requests = max(0, int(slo_metrics.get("coalesced_requests") or 0))
    batch_job_id = str((request.metadata or {}).get("batch_job_id") or "")
    cached_response_output_tokens = response_output_tokens if provider_call_skipped else 0
    output_tokens_avoided = max(0, int(optimizations.get("output_tokens_avoided") or 0), cached_response_output_tokens)
    output_contract_status = str(optimizations.get("output_contract_state") or optimizations.get("output_budget_state") or "skipped")
    output_contract_tokens_saved = max(0, int(output_contract_compiler.get("tokens_saved") or 0))
    intent_class = str(optimizations.get("intent_class") or _intent_class(request))
    # Token economics REALIZED savings (R2): measure what the prediction / provider-cache strategy
    # ACTUALLY saved from the provider usage block, using the alias's real prices. Persisted into the
    # token_economics_metrics row (realized_savings_usd + net_negative) so a net-negative prediction is
    # surfaced, never hidden. Best-effort + price-guarded: a priced-less alias or a missing usage block
    # simply yields zero realized savings (today's behaviour). Also stages a per-request training row
    # (feature vector + realized acceptance) for offline use; the global model trains on the rich
    # synthetic set, so this is additive telemetry, never on the hot path of a decision.
    if usage:
        try:
            from byte_token_economics.engine import realized_token_economics
            realized = realized_token_economics(
                usage,
                input_price_per_million=float(billing.get("input_price_per_million") or 0.0),
                output_price_per_million=float(billing.get("output_price_per_million") or 0.0),
            )
            te_metrics = optimizations.get("token_economics_metrics")
            if not isinstance(te_metrics, dict):
                te_metrics = {}
                optimizations["token_economics_metrics"] = te_metrics
            te_metrics["realized_savings_usd"] = round(float(realized.get("realized_savings_usd") or 0.0), 8)
            te_metrics["net_negative"] = bool(realized.get("net_negative"))
            te_metrics["prediction_acceptance_rate"] = round(float(realized.get("prediction_acceptance_rate") or 0.0), 6)
            te_metrics["output_token_reduction"] = round(float(realized.get("output_token_reduction") or 0.0), 6)
            # Stage the offline training row only when a real prediction was exercised (accepted or
            # rejected predicted tokens reported), so we never train on no-op requests.
            if int(realized.get("prediction_accepted_tokens") or 0) + int(realized.get("prediction_rejected_tokens") or 0) > 0:
                optimizations["token_economics_training"] = {
                    "realized_acceptance": round(float(realized.get("prediction_acceptance_rate") or 0.0), 6),
                    "realized_savings_usd": round(float(realized.get("realized_savings_usd") or 0.0), 8),
                    "intent_class": intent_class,
                }
        except Exception:
            pass
    step_tokens_saved = 0
    if bool(optimizations.get("step_reuse", True)) and not provider_call_skipped and int(optimizations.get("claims_reused") or 0) > 0:
        step_tokens_saved = max(0, int(optimizations.get("reused_output_tokens") or 0))
    native_outcome = native_outcome_snapshot(
        enabled=bool(optimizations.get("native_outcomes", True)),
        messages=[message.model_dump() for message in request.messages],
        usage=usage or {},
        kv_cache=kv_cache,
        latency_ms=latency_ms,
        ttft_ms=ttft_ms,
    )
    cached_input_tokens = int(native_outcome.get("cached_input_tokens") or 0)
    # Provider cache-WRITE tokens (plan B / L3): the 1.25x-priced creation cost. Gated on the same
    # provider_cache_signals opt-out as reads so the whole provider-cache accounting layer toggles
    # together. 0 when the opt-out is off or the provider never reported a write (today's behaviour).
    provider_cache_write_tokens = _provider_cache_creation_tokens(usage)
    if not bool(optimizations.get("provider_cache_signals", True)):
        cached_input_tokens = 0
        provider_cache_write_tokens = 0
        native_outcome["provider_cache_state"] = "disabled"
    cache_savings_source = "none"
    cache_savings_usd = 0.0
    provider_cache_write_premium_usd = 0.0
    prediction_accepted_tokens = int(code_delta.get("prediction_accepted_tokens") or usage_count(usage, "prediction_accepted_tokens", "accepted_prediction_tokens") or 0)
    prediction_rejected_tokens = int(code_delta.get("prediction_rejected_tokens") or usage_count(usage, "prediction_rejected_tokens", "rejected_prediction_tokens") or 0)
    prediction_prepared_tokens = int(code_delta.get("prediction_prepared_tokens") or code_delta.get("predicted_tokens") or 0)
    code_delta_status = str(code_delta.get("status") or "skipped")
    if code_delta_status == "prepared":
        code_delta_status = "reported" if prediction_accepted_tokens or prediction_rejected_tokens else "prepared_not_reported"
    if provider_call_skipped:
        # L11 leak fix (Wave 1): full-response reuse must NOT book the full baseline as savings on EVERY
        # hit (that mints unbounded phantom savings as one stored answer is served repeatedly). Credit the
        # avoided provider cost ONCE per stored answer - on the FIRST reuse only (reuse_count <= 1) - and 0
        # on subsequent reuses, so the cumulative credit for a stored answer telescopes to exactly one
        # avoided cost (tied to the cache entry via its reuse_count). confidence=observed (a real hit).
        # D3: a reuse lane that carries NO counter (session replay) takes no credit at all — its
        # absent counter used to read as 0 and book the FULL avoided cost on every repeat.
        skipped_quote = await billing_quote_for_alias(session, original_tokens, output_tokens_avoided, alias)
        cache_savings_usd = _response_reuse_first_credit(float(skipped_quote["cost_usd"]), response_reuse.get("reuse_count"))
        cache_savings_source = "response_cache"
    elif usage and usage.get("cache_savings_usd") is not None:
        try:
            # SIGNED savings (Wave 1, Invariant #4): the byte cost reflects the true net after the
            # provider's reported cache benefit. No max(0,...) clamp - if the benefit exceeds the gross
            # the net is preserved honestly rather than truncated, so raw-cost minus byte-cost stays exact.
            cache_savings_usd = float(usage["cache_savings_usd"]); cost = cost - cache_savings_usd
            cache_savings_source = "provider"
        except (TypeError, ValueError):
            cache_savings_usd = 0.0
    elif cached_input_tokens:
        # cache_savings_usd is a token*price product (always >= 0 by construction, not a clamp); the byte
        # cost subtraction stays SIGNED (no max(0,...)) so the net is never truncated (Invariant #4).
        input_price = float(billing["input_price_per_million"]); cache_savings_usd = (cached_input_tokens / 1_000_000) * input_price * (1.0 - get_settings().provider_cached_input_price_ratio); cost = cost - cache_savings_usd; cache_savings_source = "provider_cached_tokens"
    # Honest net: subtract the 1.25x cache-WRITE premium from the cache savings (plan B / C5). The
    # write was actually billed, so it is also added back to cost; the NET cache benefit (read savings
    # minus the write premium) stays inside cache_savings_usd and is attributed to the cache channel by
    # request_billing_summary. A write that earned no read this request therefore correctly shows a
    # NEGATIVE net cache saving, never a phantom saving. Skipped when the provider call was skipped
    # entirely (response-reuse path already books the full avoided cost below).
    if provider_cache_write_tokens and not provider_call_skipped:
        input_price = float(billing["input_price_per_million"])
        provider_cache_write_premium_usd = (provider_cache_write_tokens / 1_000_000) * input_price * _PROVIDER_CACHE_WRITE_PREMIUM_RATIO
        cost = cost + provider_cache_write_premium_usd
        cache_savings_usd = cache_savings_usd - provider_cache_write_premium_usd
        if cache_savings_source == "none":
            cache_savings_source = "provider_cache_write_only"
    provider_cached_tokens = cached_input_tokens
    # Feed the Prefix Forge's per-(org, alias) cache observation: the mutation cost model holds
    # prompt rewrites only where the provider is measurably returning cached tokens.
    if not provider_call_skipped:
        with contextlib.suppress(Exception):
            forge_observe_cached_tokens(_forge_scope(selected_org_id, alias.alias), int(provider_cached_tokens or 0))
    # Feed the Toolspace usage priors: which tools this workspace's traffic actually calls drives
    # the deferred-catalog ranking.
    if isinstance(usage, dict) and usage.get("tool_calls"):
        with contextlib.suppress(Exception):
            await _record_tool_usage_priors(session, selected_org_id, str(optimizations.get("work_class_hash") or ""), list(usage.get("tool_calls") or []))
    # Replace the fictional estimated_cache_hit_ratio (a static coverage fraction that reported "high"
    # precisely when missing) with the OBSERVED prefix hit ratio from the real cache_read_input_tokens
    # over the cacheable prefix region (plan C / C6, A8). Additive: the estimate stays for back-compat.
    _prefix_metrics = optimizations.get("prefix_immutability_metrics")
    if isinstance(_prefix_metrics, dict):
        _prefix_metrics["observed_prefix_hit_ratio"] = observed_prefix_hit_ratio(cached_input_tokens, int(_prefix_metrics.get("stable_tokens") or 0))
    provider_cache_net_savings_usd = cache_savings_usd if cache_savings_source in {"provider_cached_tokens", "provider_cache_write_only"} else 0.0
    # Fold this request's OBSERVED provider read/creation tokens into the cross-call ledger (plan B /
    # C2) so the next request's plan_provider_cache sees real reuse cadence. Gated with the rest of the
    # provider-cache layer; only runs when the KV planner stamped an event id and the provider reported
    # something. Best-effort (never fails the request).
    if bool(optimizations.get("provider_cache_signals", True)) and (cached_input_tokens or provider_cache_write_tokens):
        _kv_event_id = int(kv_cache.get("provider_cache_event_id") or 0)
        if _kv_event_id > 0:
            await _record_provider_cache_observation(
                session, event_id=_kv_event_id,
                read_tokens=cached_input_tokens, write_tokens=provider_cache_write_tokens,
                ttl_class=str((kv_cache.get("provider_cache_plan") or {}).get("ttl_class") or ""),
            )
    # Fix the routing-attribution chain end-to-end (work-class threading): the request's
    # alias-invariant route class was computed by build_work_identity during preflight; the
    # decision row was recorded BEFORE that hash existed, so backfill it by decision_id now.
    # Best-effort (a telemetry write must never fail metrics); only fills an empty hash so a
    # future caller that records the hash at decision time is never overwritten.
    _route_class_hash = str(optimizations.get("route_class_hash") or "")
    _decision_row_id = int(getattr(decision, "decision_id", 0) or 0) if decision is not None else 0
    if _route_class_hash and _decision_row_id > 0:
        with contextlib.suppress(Exception):
            await session.execute(
                update(ByteRouterDecision)
                .where(ByteRouterDecision.id == _decision_row_id)
                .where(ByteRouterDecision.work_class_hash == "")
                .values(work_class_hash=_route_class_hash)
            )
    billing_summary = await request_billing_summary(
        session,
        org_id=selected_org_id,
        alias=alias,
        decision=decision,
        original_tokens=original_tokens,
        billed_tokens_in=original_tokens if provider_call_skipped else tokens_in,
        tokens_out=output_tokens_avoided if provider_call_skipped else tokens_out,
        actual_cost_usd=cost,
        cache_savings_usd=cache_savings_usd, baseline_alias_name=str(optimizations.get("routing_baseline_alias", "")),
        # Engagement is the token outcome itself (status-agnostic): any compression-family pass
        # (compressor, byte_fallback, context_distill) that actually shrank the prompt owns the
        # original-vs-billed delta; otherwise the delta is not a compression outcome.
        compression_engaged=(0 < int(compression.get("compressed_tokens") or 0) < max(0, int(original_tokens or 0))),
        # The baseline mixture is keyed on the same alias-invariant class the decision row carries.
        work_class_hash=_route_class_hash,
    )
    # The provider-cache NET benefit (read savings minus the 1.25x write premium) is ALREADY fully booked
    # in cache_savings_usd: cache_savings_usd was reduced by the write premium above, so it equals the net,
    # and request_billing_summary attributes it to the cache channel (pulled out of routing). It must NOT
    # also be added to runtime_savings_usd - that double-books the same dollars in two channels, balanced
    # only by a compensating negative unattributed. The 5-channel sum still reconciled, but the no_baseline
    # same-model rebooking (compression + cache + runtime, which drops unattributed) then counted the cache
    # benefit twice, inflating single_model_savings above cache_savings. The provider-cache net stays a
    # standalone informational metric (provider_cache_net_savings_usd) without owning a second channel slot.
    if provider_call_skipped:
        # L11 leak fix (Wave 1): the reuse credit is the AMORTIZED cache_savings_usd (the full avoided cost
        # once on the first reuse, 0 thereafter), NOT the full baseline on every hit. byte_cost is 0 (no
        # provider call), so signed savings == the amortized cache credit and the whole saving lands in the
        # cache channel. The canonical decomposition still reconciles to savings_usd exactly.
        # raw_cost is the AVOIDED cost for this request, not the routing mixture baseline: a full-response
        # cache hit short-circuits the call BEFORE any model runs, so the counterfactual cost of this exact
        # request is the served-alias quote we skipped (== cache_savings_usd, the amortized skipped_quote).
        # With byte_cost 0 that makes savings_pct == 100% on the first reuse (we avoided the entire would-
        # have-been cost) and a clean 0% once amortized away, instead of mixing the skipped saving against
        # the priciest route's raw_cost (which understated savings_pct to cheap/priciest).
        billing_summary["raw_cost_usd"] = float(cache_savings_usd)
        billing_summary["byte_cost_usd"] = 0.0
        billing_summary["savings_usd"] = float(cache_savings_usd)
        billing_summary["routing_savings_usd"] = 0.0
        billing_summary["compression_savings_usd"] = 0.0
        billing_summary["cache_savings_usd"] = float(cache_savings_usd)
        billing_summary["runtime_savings_usd"] = 0.0
        billing_summary["unattributed_savings_usd"] = 0.0
    routed_to_different_model = str(billing_summary["baseline_alias"]) != alias.alias
    single_model_savings = same_model_savings_value(
        str(billing_summary["baseline_alias"]), alias.alias, routed_to_different_model,
        float(billing_summary["savings_usd"]),
        compression_savings_usd=float(billing_summary["compression_savings_usd"]),
        cache_savings_usd=float(billing_summary["cache_savings_usd"]),
    )
    # Add voice/video single-model cost savings from the media pipeline when present.
    # voice_single_model_cost_delta_usd is signed (baseline - byte_cost), positive = Byte won. SIGNED
    # everywhere (Wave 1, Invariant #4): a media LOSS is preserved as a negative rather than clamped to 0,
    # so the single-model channel reflects the honest media economics (never a one-sided positive bias).
    _av_single_savings = float(av_request_metrics.get("voice_single_model_cost_delta_usd") or 0.0) + float(av_request_metrics.get("video_single_model_cost_delta_usd") or 0.0)
    if abs(_av_single_savings) > 1e-18:
        single_model_savings = (single_model_savings or 0.0) + _av_single_savings
    intent_class = str(optimizations.get("intent_class") or _intent_class(request))
    finish_reason = str((usage or {}).get("finish_reason") or "").lower()
    required_terms_preserved = _required_terms_preserved(request, output_content, intent_class)
    verification_results: list[Any] | None = None
    work_claims_to_store: list[ByteClaim] = []
    work_fingerprint = str(optimizations.get("work_graph_fingerprint") or "")
    if optimizations.get("work_graph") and status == "ok" and finish_reason not in {"length", "max_tokens", "max_output_tokens"}:
        try:
            output_contract = str(optimizations.get("work_output_contract") or (request.metadata or {}).get("output_contract") or "")
            pre_claims = optimizations.get("pre_work_claims")
            work_claims_to_store = pre_claims if isinstance(pre_claims, list) else _work_claims_for_response(
                request=request,
                optimizations=optimizations,
                output_content=output_content,
                intent_class=intent_class,
            )
            optimizations["claims_generated"] = len(work_claims_to_store)
            if optimizations.get("deterministic_verifier"):
                pre_results = optimizations.get("pre_verification_results")
                verification_results = pre_results if isinstance(pre_results, list) else _verify_work_claims(
                    request=request,
                    claims=work_claims_to_store,
                    output_content=output_content,
                    intent_class=intent_class,
                    output_contract=output_contract,
                )
                failed = [item for item in verification_results if not bool(getattr(item, "passed", False))]
                optimizations["verification_status"] = "failed" if failed else "verified" if verification_results else "not_checked"
            else:
                verification_results = []
                optimizations["verification_status"] = "not_checked"
        except Exception:
            verification_results = None
            work_claims_to_store = []
            optimizations["verification_status"] = "error"
    elif optimizations.get("work_graph") and finish_reason in {"length", "max_tokens", "max_output_tokens"}:
        optimizations["verification_status"] = "blocked_incomplete"
    quality_result = byte_quality_gate_v2(
        request=request,
        content=output_content,
        intent_class=intent_class,
        status=status,
        finish_reason=finish_reason,
        required_terms_preserved=required_terms_preserved,
        enabled=bool(optimizations.get("quality_guard", True)),
        verification_results=verification_results,
        tool_calls=list((usage or {}).get("tool_calls") or []),
    )
    quality_guard_state = normalize_quality_gate_state(str(quality_result["state"]))
    quality_guard_score = float(quality_result["score"])
    quality_reasons = [str(item) for item in quality_result.get("reasons", [])]
    # SHADOW: the learned verifier-confidence model logs the calibrated P(correct) it WOULD assign to
    # the SAME verification evidence the gate just used, alongside the heuristic band that actually
    # scored. Log-only — it never touches quality_guard_state/quality_guard_score or any decision.
    # Gated on the mode flag + the per-org loader opt-out + a model being live; exceptions swallowed.
    _vc_mode = get_settings().verifier_confidence_learned_mode
    if _vc_mode != "off":
        try:
            from byte_verifier.confidence import deserialize as _deserialize_confidence
            from byte_verifier.confidence import verifier_confidence_features
            _confidence_model = _deserialize_confidence(await _load_verifier_confidence_model(session, selected_org_id))
            if _confidence_model is not None:
                _conf_features = verifier_confidence_features(
                    verification_results,
                    intent_class=intent_class,
                    required_terms_preserved=required_terms_preserved,
                    output_contract=str((request.metadata or {}).get("output_contract") or ""),
                    content=output_content,
                )
                _p_correct = round(float(_confidence_model.predict(_conf_features)), 6)
                # Below this calibrated P(correct) a TRAINED model holds a would-pass for review.
                _vc_hold_threshold = 0.5
                _vc_telemetry = {
                    "p_correct": _p_correct,
                    "source": getattr(_confidence_model, "source", ""),
                    "mode": _vc_mode,
                    "threshold": _vc_hold_threshold,
                    "decision": "scored",
                }
                # ACTIVE never-worse: a trained model that scores a would-PASS verification below the
                # threshold downgrades it to "review" (a hold). Only ever stricter, so it never lets a
                # worse answer through; cold-start / shadow never holds, so an untrained org is unchanged.
                if _learned_confidence_should_hold(_vc_mode, _confidence_model, _p_correct, quality_guard_state, threshold=_vc_hold_threshold):
                    quality_guard_state = normalize_quality_gate_state("review")
                    quality_guard_score = min(quality_guard_score, _p_correct)
                    quality_reasons = [*quality_reasons, "learned verifier-confidence below threshold; held for review"]
                    _vc_telemetry["decision"] = "held"
                optimizations["verifier_confidence_shadow"] = _vc_telemetry
        except Exception:
            pass
    if str(optimizations.get("verification_status") or "") == "error" and quality_guard_state == normalize_quality_gate_state("quality_held"):
        # A crashed verifier must not pass silently: with no verification signal the
        # deterministic gate falls through to ``quality_held``, masking the failure. Hold
        # for review instead so a verifier exception is never an accidental clean pass.
        quality_guard_state = normalize_quality_gate_state("review")
        quality_guard_score = min(quality_guard_score, 0.5)
        quality_reasons = [*quality_reasons, "verifier crashed; held for review"]
    verifier_v2_results = [item for item in (optimizations.get("verifier_v2_results") or []) if isinstance(item, dict)]
    if bool(optimizations.get("verifier_receipts_v2", True)):
        base_receipts = verifier_v2_results or _verifier_receipts_v2(request, output_content, intent_class, required_terms_preserved)
        verifier_v2_results = verifier_receipts_v3(
            request_prompt(request),
            output_content,
            intent_class=intent_class,
            required_terms_preserved=required_terms_preserved,
            base_receipts=base_receipts,
        )
        optimizations["verifier_v2_results"] = verifier_v2_results
    verifier_receipt_status = _verifier_receipt_status(verifier_v2_results) if bool(optimizations.get("verifier_receipts_v2", True)) else "disabled"
    verifier_receipt_count = len(verifier_v2_results)
    savings_eligible = quality_guard_state in QUALITY_GATE_PASS_STATES
    stage_timings = {
        str(key): max(0, int(float(value or 0)))
        for key, value in dict(optimizations.get("stage_timings_ms") or {}).items()
        if isinstance(value, int | float) or str(value).replace(".", "", 1).isdigit()
    }
    stage_timings["total_ms"] = max(0, int(latency_ms))
    provider_latency_ms = max(0, int(stage_timings.get("provider_call_ms") or (0 if provider_call_skipped else latency_ms)))
    byte_overhead_ms = max(
        0,
        sum(
            int(stage_timings.get(key, 0) or 0)
            for key in ("planning_ms", "cache_lookup_ms", "cache_store_ms", "guard_ms", "persistence_ms")
        ),
    )
    cost_delta_usd = float(billing_summary["byte_cost_usd"]) - float(billing_summary["raw_cost_usd"])
    latency_delta_ms = int(optimizations.get("latency_delta_ms") or -(int(native_outcome.get("latency_saved_ms") or 0)))
    # D9: the payload compiler's "tokens_avoided" is a SYNTHETIC figure (the byte-size delta vs a
    # generic body that is never actually sent, divided by 4) — informational telemetry only. It is
    # deliberately EXCLUDED from token_delta: folding it in could flip the dominance verdict (and
    # the savings derived from it) on fictional tokens. It stays reported in the method trace and
    # request metrics fields.
    token_delta = max(
        0,
        prompt_tokens_saved
        + dictionary_tokens_saved
        + context_tokens_saved
        + retrieval_tokens_saved
        + step_tokens_saved
        + input_tokens_removed
        + schema_tokens_avoided
        + output_tokens_avoided
        + (0 if provider_call_skipped else provider_cached_tokens)
        + max(0, int(session_memory.get("tokens_saved") or 0))
        + max(0, int(tool_result_cache.get("tokens_saved") or 0))
        + output_contract_tokens_saved
        + max(0, int(prompt_module.get("tokens_saved") or 0))
    )
    # SIGNED (Wave 1, Invariant #4): no max(0,...) clamp. dominant_savings_usd is gated on the dominance
    # oracle (which already requires cost not-worse), so -cost_delta_usd is non-negative in the dominant
    # branch by construction; the clamp is removed so a savings value is never artificially floored.
    dominance_status = byte_dominance_status(cost_delta_usd, latency_delta_ms, quality_guard_state, token_delta)
    dominant_savings_usd = -cost_delta_usd if dominance_status == "dominant" else 0.0
    if provider_call_skipped and savings_eligible:
        projected_latency = int(optimizations.get("projected_latency_delta_ms") or 0)
        latency_delta_ms = min(latency_delta_ms, projected_latency if projected_latency < 0 else -max(25, response_prompt_tokens + response_output_tokens))
        dominance_status = byte_dominance_status(cost_delta_usd, latency_delta_ms, quality_guard_state, max(token_delta, response_prompt_tokens + response_output_tokens))
        dominant_savings_usd = -cost_delta_usd if dominance_status == "dominant" else 0.0
    triad_state = str(optimizations.get("triad_state") or ("baseline" if "direct" in surface else "no_opportunity"))
    triad_mode = str(optimizations.get("triad_mode") or ("passthrough" if triad_state == "baseline" else "no_opportunity"))
    triad_reason = str(optimizations.get("triad_reason") or optimizations.get("decision_reason") or "")
    accuracy_state = str(optimizations.get("accuracy_state") or ("verified" if quality_guard_state in QUALITY_GATE_PASS_STATES else quality_guard_state))
    cost_state = str(optimizations.get("cost_state") or ("lower" if cost_delta_usd < 0 else "same" if abs(cost_delta_usd) <= 0.0000001 else "higher"))
    latency_state = str(optimizations.get("latency_state") or ("lower" if latency_delta_ms < 0 else "same" if latency_delta_ms == 0 else "higher"))
    projected_cost_delta_usd = float(optimizations.get("projected_cost_delta_usd") or 0.0)
    projected_latency_delta_ms = int(optimizations.get("projected_latency_delta_ms") or 0)
    projected_tokens_saved = int(optimizations.get("projected_tokens_saved") or 0)
    byte_added_tokens = int(optimizations.get("byte_added_tokens") or 0)
    reused_output_tokens = response_output_tokens if provider_call_skipped else max(0, int(optimizations.get("reused_output_tokens") or 0))
    generated_output_tokens = 0 if provider_call_skipped else max(0, int(tokens_out))
    repair_attempts = int(optimizations.get("repair_attempts") or 0)
    repair_status = str(optimizations.get("repair_status") or ("not_needed" if quality_guard_state in QUALITY_GATE_PASS_STATES else "blocked"))
    actual_cost_delta_usd = cost_delta_usd
    actual_latency_delta_ms = latency_delta_ms
    actual_tokens_saved = token_delta
    triad_win = bool(
        status == "ok"
        and savings_eligible
        and triad_state != "baseline"
        and (
            provider_call_skipped
            or (cost_delta_usd < -0.0000001 and latency_delta_ms < 0 and token_delta > 0)
            or dominance_status == "dominant"
        )
    )
    if triad_win:
        triad_state = "won"
        if provider_call_skipped and triad_mode not in {"full_reuse", "section_reuse"}:
            triad_mode = "full_reuse"
        accuracy_state = "verified" if verification_results else "held"
        cost_state = "lower"
        latency_state = "lower"
    elif triad_state not in {"baseline", "no_opportunity"} and not savings_eligible:
        triad_state = "fallback"
        triad_reason = triad_reason or "verification blocked triad proof"
        accuracy_state = quality_guard_state
    if triad_win:
        savings_ledger_state = "signed_win"
    elif triad_state == "no_opportunity":
        savings_ledger_state = "no_opportunity"
    elif status != "ok":
        savings_ledger_state = "error"
    elif cost_delta_usd > 0.0000001 or latency_delta_ms > 0:
        savings_ledger_state = "signed_negative"
    else:
        savings_ledger_state = "measured"
    no_opportunity_reason = triad_reason[:160] if triad_state == "no_opportunity" else ""
    activated_actions = [str(item) for item in optimizations.get("activated_actions", []) if str(item)]
    skipped_actions = [item for item in optimizations.get("skipped_actions", []) if isinstance(item, dict)]
    action_router_decision = dict(optimizations.get("action_router_decision") or {})
    activated_cost_delta = dict(optimizations.get("activated_cost_delta") or {})
    action_router_state = str(optimizations.get("action_router_state") or "active")
    shared_preflight_ms = max(0, int(optimizations.get("shared_preflight_ms") or 0))
    routed_action_overhead_ms = max(0, int(optimizations.get("routed_action_overhead_ms") or 0))
    fast_thought_state = str(optimizations.get("fast_thought_state") or "")
    long_context_policy = str(optimizations.get("long_context_policy") or "")
    calibration_policy_version = int(adaptive_policy.get("version") or 1)
    if bool(optimizations.get("adaptive_calibration", True)) and "direct" not in surface:
        calibration_policy_version = await _update_adaptive_policy(
            session,
            org_id=selected_org_id,
            alias_name=alias.alias,
            intent_class=intent_class,
            activated_actions=activated_actions,
            triad_win=triad_win,
            triad_state=triad_state,
            cost_delta_usd=cost_delta_usd,
            latency_delta_ms=latency_delta_ms,
            quality_guard_state=quality_guard_state,
        )
    capability_route_reason, capability_score = "", 0.0
    if bool(optimizations.get("capability_route_planner", True)):
        # Governed by the org toggle like the decision-time gate above: with the planner off the
        # request must not stamp capability evidence either, or the toggle looks decorative.
        try:
            model_ref_for_observation = decrypt_text(alias.model_cipher)
        except Exception:
            model_ref_for_observation = alias.alias
        # The REAL endpoint URL + adapter profile of the served alias, so the channel-health EWMA
        # write keys the SAME channel the arbitrage viability read derives from the candidate's
        # endpoint URL (the old hardcoded empty-URL/BYTE_COMPATIBLE pair bucketed everything under
        # one default channel).
        observation_endpoint_url = ""
        observation_adapter_profile = BYTE_COMPATIBLE
        with contextlib.suppress(Exception):
            _obs_endpoint = await session.get(ByteEndpoint, int(alias.endpoint_id))
            if _obs_endpoint is not None:
                observation_endpoint_url = decrypt_text(_obs_endpoint.endpoint_cipher)
                observation_adapter_profile = _normalize_native_adapter(_obs_endpoint.adapter_profile)
        capability_route_reason, capability_score = await _update_capability_observation(
            session,
            org_id=selected_org_id,
            alias=alias,
            model_ref=model_ref_for_observation,
            adapter_profile=observation_adapter_profile,
            latency_ms=latency_ms,
            ttft_ms=ttft_ms,
            cost_usd=cost,
            status=status,
            quality_guard_state=quality_guard_state,
            reason=triad_reason or str(optimizations.get("decision_reason") or ""),
            endpoint_url=observation_endpoint_url,
        )
    # Phase 3 online router policy: fold the realized outcome into the per-scope posterior. Only
    # on the byte path (never direct) and only when a routing decision was actually made, scoped
    # to the same (intent_class, risk_state, preset) keys the decision-time draw used. Gated off
    # by default so production writes nothing. The compare finalizer (product.py) carries the
    # stronger paired dueling signal; this single-lane update is weighted by the reward magnitude.
    if get_settings().router_bandit_mode != "off" and "direct" not in surface and decision is not None:
        from byte_router import bandit
        _bandit_action = "route_strong" if str(getattr(decision, "selected_lane", "")) == "precision" else "route_efficiency"
        _bandit_reward = bandit.reward(
            quality_state=quality_guard_state,
            quality_score=quality_guard_score,
            cost_delta_usd=cost_delta_usd,
            latency_delta_ms=latency_delta_ms,
            ttft_ms=ttft_ms,
            preset=str(optimizations.get("preset") or "balanced"),
        )
        await _update_router_policy(
            session,
            org_id=selected_org_id,
            intent_class=intent_class,
            risk_state=_semantic_risk_state_for_prompt(request_prompt(request), intent_class),
            preset=str(optimizations.get("preset") or "balanced"),
            kind=str(getattr(decision, "router_kind", "") or "byte_matrix"),
            action=_bandit_action,
            reward_value=_bandit_reward,
            # ONE lane ran on this request: a precision-lane pass must update the strong arm only
            # (the unconditional dueling update used to book it as an efficiency win + strong loss).
            observed="single",
        )
    # Feed the Exchange's bid calibration: each activated routed action's REALIZED token savings,
    # with the quality verdict as the regression signal, repriced per work class.
    if not provider_call_skipped and _exchange_policy(optimizations).engaged:
        with contextlib.suppress(Exception):
            _activated_for_exchange = {str(item) for item in optimizations.get("activated_actions") or []}
            _exchange_measured = {
                "context_distill": int(context_distill_tokens_saved or 0),
                "rag_budget_controller": int(retrieval_tokens_saved or 0),
                "tool_contract_gate": int(schema_tokens_avoided or 0),
                "output_bound": int(output_tokens_avoided or 0),
            }
            await _exchange_record_outcomes(
                session,
                selected_org_id,
                str(optimizations.get("work_class_hash") or optimizations.get("work_graph_fingerprint") or ""),
                {key: value for key, value in _exchange_measured.items() if key in _activated_for_exchange},
                regression=normalize_quality_gate_state(quality_guard_state) not in QUALITY_GATE_PASS_STATES,
            )
    method_exact_hit_tokens = exact_response_hit_tokens(str(response_reuse.get("kind") or ""), provider_call_skipped, original_tokens, int(kv_cache.get("exact_hit_tokens") or 0))
    method_semantic_hit_tokens = max(int(kv_cache.get("semantic_hit_tokens") or 0), original_tokens if response_reuse.get("kind") == "semantic" and provider_call_skipped else 0)
    byte_method_trace = build_byte_method_trace(
        {
            "actual_cost_delta_usd": actual_cost_delta_usd,
            "actual_latency_delta_ms": actual_latency_delta_ms,
            "batch_job_id": batch_job_id,
            "byte_cost_usd": float(billing_summary["byte_cost_usd"]),
            "cached_input_tokens": cached_input_tokens,
            "cacheable_prefix_tokens": int(prompt_module.get("cacheable_prefix_tokens") or 0),
            "cancelled_output_tokens": int(optimizations.get("cancelled_output_tokens") or 0),
            "capability_route_reason": capability_route_reason,
            "capability_score": capability_score,
            "cascade_savings_usd": float(optimizations.get("cascade_savings_usd") or 0.0),
            "cascade_escalated": bool(optimizations.get("cascade_escalated") or False),
            "claims_reused": int(optimizations.get("claims_reused") or 0),
            "coalesced_requests": coalesced_requests, "compression_status": str(compression.get("status", "")), "compression_tokens_saved": prompt_tokens_saved,
            "context_tokens_saved": context_tokens_saved,
            "cost_usd": cost,
            "early_close_status": str(optimizations.get("early_close_status") or ""),
            "exact_hit_tokens": method_exact_hit_tokens,
            "latency_ms": latency_ms,
            "no_opportunity_reason": no_opportunity_reason,
            "optimizations": optimizations,
            "output_contract_status": output_contract_status,
            "output_contract_tokens_saved": output_contract_tokens_saved,
            "output_tokens_avoided": output_tokens_avoided,
            "payload_tokens_avoided": int(provider_payload_compiler.get("tokens_avoided") or 0),
            "prediction_accepted_tokens": prediction_accepted_tokens,
            "prediction_prepared_tokens": prediction_prepared_tokens,
            "prompt_module": prompt_module,
            "provider_cached_tokens": provider_cached_tokens,
            "provider_call_skipped": provider_call_skipped,
            "provider_payload_compiler_status": str(provider_payload_compiler.get("status") or ""),
            "quality_fallback_state": str(optimizations.get("quality_fallback_state") or ""),
            "quality_gate_state": quality_guard_state,
            "queue_wait_ms": queue_wait_ms,
            "rag_budget_status": rag_budget_status,
            "raw_cost_usd": float(billing_summary["raw_cost_usd"]),
            "reasoning_budget_state": str(reasoning_governor.get("applied") or optimizations.get("reasoning_budget_state") or "standard"),
            "reasoning_budget_tokens": int(optimizations.get("reasoning_budget_tokens") or 0),
            "repair_attempts": repair_attempts,
            "repair_status": repair_status,
            "response_reuse": response_reuse,
            "retrieval_tokens_saved": retrieval_tokens_saved,
            "reused_output_tokens": reused_output_tokens,
            "routing_savings_usd": float(billing_summary["routing_savings_usd"]),
            "schema_tokens_avoided": schema_tokens_avoided,
            "semantic_hit_tokens": method_semantic_hit_tokens,
            "semantic_risk_state": str(response_reuse.get("semantic_risk_state") or ""),
            "session_memory_status": str(session_memory.get("status") or ""),
            "session_memory_tokens_saved": int(session_memory.get("tokens_saved") or 0),
            "single_model_savings_usd": single_model_savings,
            "slo_class": slo_class,
            "step_tokens_saved": step_tokens_saved,
            "stream_coalesced_subscribers": max(0, int(slo_metrics.get("stream_subscribers") or 0)),
            "tool_result_cache": tool_result_cache,
            "tool_result_cache_hit": bool(tool_result_cache.get("hit")),
            "tool_result_tokens_saved": int(tool_result_cache.get("tokens_saved") or 0),
            "tools_after": tools_after,
            "tools_before": tools_before,
            "triad_reason": triad_reason,
            "triad_state": triad_state,
            "typed_context_status": str(typed_context.get("status") or ""),
            "verifier_receipt_count": verifier_receipt_count,
            "verifier_receipt_status": verifier_receipt_status,
        }
    )
    decision_trace = {
        "applied": activated_actions,
        "skipped": skipped_actions,
        "byte_methods": byte_method_trace,
        "single_model_governor": single_model_governor,
        "model_capability": model_capability,
        "prompt_module": prompt_module,
        "deterministic_prework": deterministic_prework,
        "evidence_sketch": evidence_sketch,
        "reasoning_governor": reasoning_governor,
        "output_governor": output_governor,
        "payload_compiler": provider_payload_compiler,
        "session_memory": session_memory,
        "tool_result_cache": tool_result_cache,
        "verifier_receipts": verifier_v2_results,
        "adaptive_policy": {**adaptive_policy, "version": calibration_policy_version},
        "capability": {"reason": capability_route_reason, "score": capability_score},
        "fast_path": str(optimizations.get("fast_exact_path") or ""),
        "loop_sentinel": dict(optimizations.get("loop_sentinel_trace") or {}),
        "toolspace": dict(optimizations.get("toolspace_metrics") or {}),
        "loop_trace": list(optimizations.get("toolspace_loop_trace") or []),
        "prefix_forge": dict(optimizations.get("prefix_forge_metrics") or {}),
        "futures": dict(optimizations.get("futures_metrics") or {}),
        "exchange": dict(optimizations.get("exchange_trace") or {}),
        "salvage": {
            "state": str(optimizations.get("salvage_state") or ""),
            **{k: v for k, v in dict(optimizations.get("salvage_metrics") or {}).items() if k in {"draft_source", "draft_tokens", "similarity", "verdict", "patch_ops", "tokens_in", "tokens_out", "salvage_ms", "ev_usd", "admission", "scope"}},
        },
        "output_contract": output_contract_compiler,
        "byte_method_controls": {
            "byte_step_policy": dict(optimizations.get("auto_route_policy") or {}),
            "byte_local_splitter": {
                "status": str(prompt_module.get("local_splitter_status") or "skipped"),
                "tokens_saved": int(prompt_module.get("local_splitter_tokens_saved") or 0),
            },
            "byte_adaptive_shots": {
                "status": str(prompt_module.get("adaptive_shots_status") or "skipped"),
                "shots_before": int(prompt_module.get("adaptive_shots_before") or 0),
                "shots_after": int(prompt_module.get("adaptive_shots_after") or 0),
                "tokens_saved": int(prompt_module.get("adaptive_shots_tokens_saved") or 0),
            },
            "byte_ttca_guard": {
                "quality_fallback_state": str(optimizations.get("quality_fallback_state") or ""),
                "fallback_latency_ms": int(optimizations.get("quality_fallback_ms") or 0),
                "accuracy_preserved": str(optimizations.get("quality_fallback_state") or "") in {"used", "not_needed", "efficient_repair"},
            },
        },
        "quality_fallback": {
            "state": str(optimizations.get("quality_fallback_state") or ""),
            "reason": str(optimizations.get("quality_fallback_reason") or ""),
            "latency_ms": int(optimizations.get("quality_fallback_ms") or 0),
        },
        # Same-model provider arbitrage outcome (status arbitraged/held_*). The proof card and
        # explain read this; without it the layer runs but can never show evidence of working.
        "provider_arbitrage": dict(optimizations.get("provider_arbitrage_metrics") or {}),
        "slo": slo_metrics,
        "ledger": {
            "state": savings_ledger_state,
            "cost_delta_usd": actual_cost_delta_usd,
            "latency_delta_ms": actual_latency_delta_ms,
            "tokens_saved": actual_tokens_saved,
        },
    }
    triad_evidence = dict(optimizations.get("triad_evidence") or {})
    triad_evidence.update(
        {
            "quality_guard_state": quality_guard_state,
            "dominance_status": dominance_status,
            "actual_cost_delta_usd": actual_cost_delta_usd,
            "actual_latency_delta_ms": actual_latency_delta_ms,
            "actual_tokens_saved": actual_tokens_saved,
            "provider_call_skipped": provider_call_skipped,
            "repair_status": repair_status,
            "savings_ledger_state": savings_ledger_state,
            "provider_payload_compiler": provider_payload_compiler,
            "single_model_governor": single_model_governor,
            "model_capability": model_capability,
            "prompt_module": prompt_module,
            "deterministic_prework": deterministic_prework,
            "evidence_sketch": evidence_sketch,
            "reasoning_governor": reasoning_governor,
            "output_governor": output_governor,
            "session_memory": session_memory,
            "tool_result_cache": tool_result_cache,
            "verifier_receipt_status": verifier_receipt_status,
            "verifier_receipt_count": verifier_receipt_count,
            "calibration_policy_version": calibration_policy_version,
            "capability_route_reason": capability_route_reason,
            "capability_score": capability_score,
            "output_contract_tokens_saved": output_contract_tokens_saved,
            "byte_methods": byte_method_trace,
            "action_router": {
                "state": action_router_state,
                "activated_actions": activated_actions,
                "skipped_actions": skipped_actions,
                "fast_thought_state": fast_thought_state,
                "long_context_policy": long_context_policy,
                "activated_cost_delta": activated_cost_delta,
            },
        }
    )
    work_class_hash = str(optimizations.get("work_class_hash") or optimizations.get("work_graph_fingerprint") or "")
    # Wave 1: label the saving (confidence + the proof taxonomy) over the org's OWN per-work-class
    # actuals, and force the reported savings to 0 when no baseline could be formed (<2 verified models).
    # LOG-ONLY: this never altered a route (every routing decision above is already final here).
    _work_class_deltas = await _work_class_cost_deltas(session, selected_org_id, work_class_hash)
    _savings_label = label_request_savings(billing_summary, _work_class_deltas)
    baseline_policy_version = int(_savings_label["baseline_policy_version"])
    confidence_score = float(_savings_label["confidence_score"])
    confidence_state = str(_savings_label["confidence_state"])
    savings_status = str(_savings_label["savings_status"])
    if bool(_savings_label["force_zero"]):
        # no_baseline: no honest ROUTING counterfactual can be formed (<2 verified models), so the
        # cross-model routing/multi-model arbitrage savings are forced 0. But SAME-MODEL savings (cache
        # reuse + compression + runtime) are measured against the SERVED model itself, need no baseline,
        # and are PRESERVED (plan invariant 1: single-provider still credits cache/compression honestly).
        # savings_usd collapses to the same-model total so the signed channel split still reconciles to the
        # cent; the BCU meter (Wave 2) is unaffected.
        billing_summary["routing_savings_usd"] = 0.0
        billing_summary["unattributed_savings_usd"] = 0.0
        _same_model_total = (
            float(billing_summary.get("compression_savings_usd") or 0.0)
            + float(billing_summary.get("cache_savings_usd") or 0.0)
            + float(billing_summary.get("runtime_savings_usd") or 0.0)
        )
        billing_summary["savings_usd"] = _same_model_total
        single_model_savings = _same_model_total
    # Wave 2: the SKU-itemized BCU meter + the invoice-grade micro-USD revenue fields, computed by the ONE
    # shared helper so metering is uniform across every construction site. Integer micro-units only.
    #  * route_class is derived from the (already-final) route decision; a request Byte left already-optimal
    #    with no route/optimization pays gateway only ("none").
    #  * per-request-type: a full-response cache reuse bills the reused tokens as a cache-READ (not a full
    #    per-token generation); a cancelled/truncated stream bills the PARTIAL tokens actually generated; an
    #    errored request with no provider tokens is 0 BCU; free/dev/internal traffic is billable=False.
    #  * byte_supplier_cost == byte_cost_usd (Byte's provider supply cost); for Wave 2 pass_through ==
    #    byte_supplier_cost and customer_bill == pass_through + bcu_fee.
    _org_plan = await _org_plan_slug(session, selected_org_id, org)
    _org_mode = await _org_provider_mode(session, selected_org_id, org)
    _rate_card = await _resolve_bcu_rate_card(session, selected_org_id, _org_plan)
    # B10: every full-response reuse lane bills under the reuse SKU — the old kind set covered only
    # the DB exact/semantic lanes, so a route-cache, session-replay, in-memory semantic, section, or
    # coalesced serve (provider call equally skipped) billed as a plain gateway request.
    _full_reuse = bool(
        provider_call_skipped
        and str(response_reuse.get("kind") or "")
        in {"exact", "semantic", "full", "route_exact", "session_exact", "semantic_inmem", "section", "coalesced", "stream_coalesced"}
    )
    _is_cancelled = bool(int(optimizations.get("cancelled_output_tokens") or 0) > 0 and not provider_call_skipped)
    # A failed request that produced NO usable output bills nothing. Keyed off no successful output
    # (tokens_out<=0 and no partial/cancelled output), NOT off tokens_in<=0: the gateway always
    # estimates input tokens, so the old tokens_in<=0 guard never fired and an errored 5xx still
    # billed the customer. A request that did stream partial output before failing falls through to
    # the cancelled/normal branch and bills only the partial tokens it actually produced.
    _errored_no_tokens = bool(
        status != "ok"
        and int(tokens_out) <= 0
        and int(optimizations.get("cancelled_output_tokens") or 0) <= 0
        and not provider_call_skipped
    )
    _internal_billable = _request_is_billable(request, surface)
    if _full_reuse:
        _bcu_request_type = "reuse"
        _bcu_route_class = byte_bcu.ROUTE_CLASS_NONE
        _bcu_opt_in = 0
        _bcu_opt_out = 0
        _bcu_reuse_tokens = max(0, int(reused_output_tokens) + int(response_prompt_tokens))
        _bcu_compression_in = 0
        _bcu_cache_read = 0
        _bcu_cache_write = 0
    elif _errored_no_tokens:
        _bcu_request_type = "error"
        _bcu_route_class = byte_bcu.ROUTE_CLASS_NONE
        _bcu_opt_in = 0
        _bcu_opt_out = 0
        _bcu_reuse_tokens = 0
        _bcu_compression_in = 0
        _bcu_cache_read = 0
        _bcu_cache_write = 0
    else:
        _bcu_request_type = "cancelled" if _is_cancelled else "normal"
        _optimized = bool(decision is not None or int(token_delta) > 0 or str(compression.get("status") or "") not in {"", "skipped", "passthrough"})
        _bcu_route_class = _route_class_from_decision(decision, optimized=_optimized)
        _bcu_opt_in = max(0, int(tokens_in))
        # A cancelled/truncated stream bills only the PARTIAL tokens actually generated.
        _bcu_opt_out = max(0, int(optimizations.get("cancelled_output_tokens") or 0)) if _is_cancelled else max(0, int(tokens_out))
        _bcu_reuse_tokens = 0
        _bcu_compression_in = max(0, int(original_tokens)) if str(compression.get("status") or "") not in {"", "skipped", "passthrough"} else 0
        _bcu_cache_read = max(0, int(provider_cached_tokens) + int(kv_cache.get("hit_tokens") or 0))
        _bcu_cache_write = max(0, int(prompt_module.get("cacheable_prefix_tokens") or 0)) if not _bcu_cache_read else 0
    _bcu_eval_tokens = max(0, int(optimizations.get("shadow_eval_tokens") or 0))
    _record_fields = build_byte_request_record(
        rate_card=_rate_card,
        plan=_org_plan,
        route_class=_bcu_route_class,
        optimized_input_tokens=_bcu_opt_in,
        output_tokens=_bcu_opt_out,
        cache_read_tokens=_bcu_cache_read,
        cache_write_tokens=_bcu_cache_write,
        compression_input_tokens=_bcu_compression_in,
        eval_tokens=_bcu_eval_tokens,
        reuse_tokens=_bcu_reuse_tokens,
        byte_supplier_cost_usd=float(billing_summary["byte_cost_usd"]),
        provider_mode=_org_mode,
        request_type=_bcu_request_type,
        billable=_internal_billable,
        # An errored request with no usable output has no real provider tokens, even though the
        # gateway estimated input tokens: report has_provider_tokens=False so the meter suppresses
        # even the gateway SKU (request_type "error" + no work -> 0 BCU). Without this, the estimated
        # tokens_in flipped this True and a failed 5xx still billed the customer.
        has_provider_tokens=(not _errored_no_tokens) and bool(int(tokens_out) > 0 or int(tokens_in) > 0 or provider_call_skipped),
    )
    # Wave 3 value-share rider: a separate revenue line (>= 0) capturing a share of the PROVEN savings, gated
    # on confidence (sampled-or-verified) + savings_eligibility + the SOFT monthly cap. It is ADDED to
    # customer_bill and recorded as value_share_micro_usd; the signed savings_usd family stays untouched
    # (excluded-but-preserved). The direct counterfactual is the baseline cost (raw_cost_usd) in micro-USD.
    _meter = _record_fields.get("_meter")
    if _meter is not None and bool(getattr(_meter, "billable", False)):
        _direct_counterfactual_micro = money.to_micro_usd(max(0.0, float(billing_summary["raw_cost_usd"])))
        _accrued_vs_micro = await _month_accrued_value_share_micro(session, selected_org_id)
        _value_share_micro = compute_value_share_micro(
            direct_counterfactual_micro_usd=_direct_counterfactual_micro,
            customer_bill_micro_usd=int(_meter.customer_bill_micro_usd),
            savings_status=savings_status,
            savings_eligible=bool(savings_eligible),
            monthly_accrued_micro_usd=_accrued_vs_micro,
        )
        if _value_share_micro > 0:
            _meter = replace(
                _meter,
                value_share_micro_usd=int(_value_share_micro),
                customer_bill_micro_usd=int(_meter.customer_bill_micro_usd) + int(_value_share_micro),
            )
            _record_fields["_meter"] = _meter
            _record_fields["value_share_micro_usd"] = int(_value_share_micro)
            _record_fields["customer_bill_micro_usd"] = int(_meter.customer_bill_micro_usd)
    record = ByteRequest(
        org_id=selected_org_id,
        surface=surface,
        alias=requested_model,
        status=status,
        latency_ms=latency_ms,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        cost_usd=cost,
        raw_cost_usd=float(billing_summary["raw_cost_usd"]),
        byte_cost_usd=float(billing_summary["byte_cost_usd"]),
        savings_usd=float(billing_summary["savings_usd"]),
        routing_savings_usd=float(billing_summary["routing_savings_usd"]),
        compression_savings_usd=float(billing_summary["compression_savings_usd"]),
        cache_savings_usd=float(billing_summary["cache_savings_usd"]),
        runtime_savings_usd=float(billing_summary["runtime_savings_usd"]),
        unattributed_savings_usd=float(billing_summary["unattributed_savings_usd"]),
        single_model_savings_usd=single_model_savings,
        multi_model_savings_usd=float(byte_method_trace["multi_model_savings_usd"]),
        baseline_policy_version=baseline_policy_version,
        confidence_score=confidence_score,
        confidence_state=confidence_state,
        savings_status=savings_status,
        cost_reduction_pct=float(byte_method_trace["cost_reduction_pct"]),
        latency_reduction_pct=float(byte_method_trace["latency_reduction_pct"]),
        quality_gate_state=str(byte_method_trace["quality_gate_state"]),
        method_family=str(byte_method_trace["method_family"]),
        opportunity_state=str(byte_method_trace["opportunity_state"]),
        discard_reason=str(byte_method_trace["discard_reason"]),
        method_ids_json=json.dumps(byte_method_trace["method_ids"], sort_keys=True, default=str),
        attribution_json=json.dumps(byte_method_trace["attribution"], sort_keys=True, default=str),
        baseline_alias=str(billing_summary["baseline_alias"]),
        byte_alias=str(billing_summary["byte_alias"]),
        ttft_ms=max(0, int(ttft_ms)),
        latency_saved_ms=int(native_outcome.get("latency_saved_ms") or 0),
        native_outcome_status=str(native_outcome.get("native_outcome_status") or ""),
        context_pressure_score=float(native_outcome.get("context_pressure_score") or 0.0),
        context_reuse_state=str(native_outcome.get("context_reuse_state") or ""),
        provider_cache_state=str(native_outcome.get("provider_cache_state") or ""),
        cached_input_tokens=cached_input_tokens,
        provider_cached_tokens=provider_cached_tokens,
        price_snapshot_id=str(billing["price_snapshot_id"]),
        pricing_status=str(billing["pricing_status"]),
        usage_source=usage_source,
        input_price_per_million=float(billing["input_price_per_million"]),
        output_price_per_million=float(billing["output_price_per_million"]),
        billing_currency=str(billing["billing_currency"]),
        error_code=error_code,
        router_profile=decision.profile_slug if decision else "",
        router_kind=decision.router_kind if decision else "",
        router_decision_id=int(getattr(decision, "decision_id", 0) or 0) if decision else 0,
        router_feature_json=str(getattr(decision, "feature_json", "{}") or "{}") if decision else "{}",
        selected_alias=alias.alias,
        decision_score=decision.decision_score if decision else 0.0,
        threshold=decision.threshold if decision else 0.0,
        cache_layer="hit" if provider_call_skipped or int(kv_cache.get("hit_tokens") or 0) else "miss",
        cache_mode=str(kv_cache.get("cache_mode") or optimizations.get("cache_mode") or "hybrid"),
        kv_policy=str(kv_cache.get("policy_slug") or ""),
        kv_hit_tokens=int(kv_cache.get("hit_tokens") or 0),
        exact_hit_tokens=exact_response_hit_tokens(str(response_reuse.get("kind") or ""), provider_call_skipped, original_tokens, int(kv_cache.get("exact_hit_tokens") or 0)),
        semantic_hit_tokens=max(int(kv_cache.get("semantic_hit_tokens") or 0), original_tokens if response_reuse.get("kind") == "semantic" and provider_call_skipped else 0),
        semantic_similarity=max(float(kv_cache.get("semantic_similarity") or 0.0), float(response_reuse.get("similarity") or 0.0)),
        prompt_tokens_saved=prompt_tokens_saved,
        dictionary_tokens_saved=dictionary_tokens_saved,
        context_tokens_saved=context_tokens_saved,
        step_tokens_saved=step_tokens_saved,
        output_tokens_avoided=output_tokens_avoided,
        output_contract_status=output_contract_status,
        semantic_risk_state=str(response_reuse.get("semantic_risk_state") or ""),
        quality_guard_state=quality_guard_state,
        quality_guard_score=quality_guard_score,
        kv_miss_tokens=int(kv_cache.get("miss_tokens") or 0),
        kv_hit_rate=float(kv_cache.get("hit_rate") or 0.0),
        kv_saved_ttft_ms=int(kv_cache.get("ttft_saved_ms") or 0),
        kv_transfer_ms=int(kv_cache.get("transfer_ms") or 0),
        compressor_profile=str(compression.get("profile_slug") or ""),
        compression_status=str(compression.get("status") or ""),
        original_tokens=int(compression.get("original_tokens") or 0),
        compressed_tokens=int(compression.get("compressed_tokens") or 0),
        compression_ratio=float(compression.get("compression_ratio") or 1.0),
        compressor_latency_ms=int(compression.get("latency_ms") or 0),
        compressor_decision_json=_compressor_decision_telemetry(optimizations, savings_eligible, quality_guard_score),
        reranker_trace_json=_reranker_trace_telemetry(optimizations, savings_eligible, quality_guard_score),
        fallback_attempts=int(fallback.get("attempts") or 0),
        fallback_alias=str(fallback.get("alias") or ""),
        fallback_reason=str(fallback.get("reason") or ""),
        fallback_status=str(fallback.get("status") or ""),
        context_optimizer_status=str(context_optimizer.get("status") or ""),
        context_optimizer_reason=str(context_optimizer.get("reason") or ""),
        context_optimizer_original_tokens=int(context_optimizer.get("original_tokens") or 0),
        context_optimizer_optimized_tokens=int(context_optimizer.get("optimized_tokens") or 0),
        context_optimizer_tokens_saved=int(context_optimizer.get("tokens_saved") or 0),
        context_optimizer_latency_ms=int(context_optimizer.get("latency_ms") or 0),
        typed_context_status=str(typed_context.get("status") or "skipped"),
        typed_context_tokens_saved=int(typed_context.get("tokens_saved") or 0),
        typed_context_manifest_tokens=int(typed_context.get("manifest_tokens") or 0),
        deep_context_status=deep_context_status,
        deep_context_chunks_scanned=deep_context_chunks_scanned,
        deep_context_chunks_selected=deep_context_chunks_selected,
        deep_context_tokens_saved=deep_context_tokens_saved,
        deep_context_manifest_tokens=deep_context_manifest_tokens,
        deep_context_reason=deep_context_reason[:160],
        provider_call_skipped=provider_call_skipped,
        input_tokens_removed=input_tokens_removed,
        schema_tokens_avoided=schema_tokens_avoided,
        tool_contract_status=tool_contract_status,
        tools_before=tools_before,
        tools_after=tools_after,
        rag_budget_status=rag_budget_status,
        retrieval_chunks_before=retrieval_chunks_before,
        retrieval_chunks_after=retrieval_chunks_after,
        retrieval_tokens_before=retrieval_tokens_before,
        retrieval_tokens_after=retrieval_tokens_after,
        retrieval_tokens_saved=retrieval_tokens_saved,
        repair_cost_usd=float(optimizations.get("repair_cost_usd") or 0.0),
        slo_class=slo_class,
        queue_wait_ms=queue_wait_ms,
        coalesced_requests=coalesced_requests,
        batch_job_id=batch_job_id,
        savings_ledger_state=savings_ledger_state,
        no_opportunity_reason=no_opportunity_reason,
        action_router_state=action_router_state,
        activated_actions_json=json.dumps(activated_actions, sort_keys=True, default=str),
        skipped_actions_json=json.dumps(skipped_actions, sort_keys=True, default=str),
        action_router_decision_json=json.dumps(action_router_decision, sort_keys=True, default=str),
        shared_preflight_ms=shared_preflight_ms,
        routed_action_overhead_ms=routed_action_overhead_ms,
        fast_thought_state=fast_thought_state,
        long_context_policy=long_context_policy,
        activated_cost_delta_json=json.dumps(activated_cost_delta, sort_keys=True, default=str),
        code_delta_status=code_delta_status,
        prediction_prepared_tokens=prediction_prepared_tokens,
        prediction_accepted_tokens=prediction_accepted_tokens,
        prediction_rejected_tokens=prediction_rejected_tokens,
        response_cache_status=str(response_reuse.get("status") or ""),
        response_cache_key=str(response_reuse.get("cache_key") or ""),
        decision_reason=str(optimizations.get("decision_reason") or response_reuse.get("reason") or tool_contract.get("status") or ""),
        dominance_status=dominance_status,
        quality_reasons_json=json.dumps(quality_reasons, sort_keys=True),
        stage_timings_json=json.dumps(stage_timings, sort_keys=True),
        provider_latency_ms=provider_latency_ms,
        byte_overhead_ms=byte_overhead_ms,
        cost_delta_usd=cost_delta_usd,
        latency_delta_ms=latency_delta_ms,
        token_delta=token_delta,
        dominant_savings_usd=dominant_savings_usd,
        work_graph_status=str(optimizations.get("work_graph_status") or ""),
        claims_reused=int(optimizations.get("claims_reused") or 0),
        claims_invalidated=int(optimizations.get("claims_invalidated") or 0),
        claims_generated=int(optimizations.get("claims_generated") or 0),
        delta_only_tokens=int(optimizations.get("delta_only_tokens") or 0),
        verification_status=str(optimizations.get("verification_status") or ""),
        cascade_savings_usd=float(optimizations.get("cascade_savings_usd") or 0.0),
        cascade_escalated=bool(optimizations.get("cascade_escalated") or False),
        reasoning_budget_tokens=int(optimizations.get("reasoning_budget_tokens") or 0),
        work_fingerprint=work_fingerprint,
        triad_state=triad_state,
        triad_mode=triad_mode,
        triad_win=triad_win,
        triad_reason=triad_reason[:160],
        accuracy_state=accuracy_state,
        cost_state=cost_state,
        latency_state=latency_state,
        projected_cost_delta_usd=projected_cost_delta_usd,
        projected_latency_delta_ms=projected_latency_delta_ms,
        projected_tokens_saved=projected_tokens_saved,
        actual_cost_delta_usd=actual_cost_delta_usd,
        actual_latency_delta_ms=actual_latency_delta_ms,
        actual_tokens_saved=actual_tokens_saved,
        byte_added_tokens=byte_added_tokens,
        reused_output_tokens=reused_output_tokens,
        generated_output_tokens=generated_output_tokens,
        repair_attempts=repair_attempts,
        repair_status=repair_status,
        work_class_hash=work_class_hash,
        triad_evidence_json=json.dumps(triad_evidence, sort_keys=True, default=str),
        single_model_governor_status=str(single_model_governor.get("status") or ("active" if single_model_governor else "")),
        model_capability_profile_json=json.dumps(model_capability, sort_keys=True, default=str),
        cacheable_prefix_tokens=int(prompt_module.get("cacheable_prefix_tokens") or 0),
        reasoning_budget_state=str(reasoning_governor.get("applied") or optimizations.get("reasoning_budget_state") or "standard"),
        evidence_sketch_status=str(evidence_sketch.get("status") or ""),
        evidence_sketch_coverage=float(evidence_sketch.get("coverage") or 0.0),
        deterministic_prework_status=str(deterministic_prework.get("status") or ""),
        output_governor_status=str(output_governor.get("status") or ""),
        early_close_status=str(optimizations.get("early_close_status") or ""),
        cancelled_output_tokens=int(optimizations.get("cancelled_output_tokens") or 0),
        provider_payload_compiler_status=str(provider_payload_compiler.get("status") or ""),
        payload_bytes_before=int(provider_payload_compiler.get("bytes_before") or 0),
        payload_bytes_after=int(provider_payload_compiler.get("bytes_after") or 0),
        payload_bytes_avoided=int(provider_payload_compiler.get("bytes_avoided") or 0),
        payload_tokens_avoided=int(provider_payload_compiler.get("tokens_avoided") or 0),
        session_memory_status=str(session_memory.get("status") or ""),
        session_memory_tokens_saved=int(session_memory.get("tokens_saved") or 0),
        memory_facts_used=int(session_memory.get("facts_used") or 0),
        tool_result_cache_status=str(tool_result_cache.get("status") or ""),
        tool_result_cache_hit=bool(tool_result_cache.get("hit")),
        tool_result_tokens_saved=int(tool_result_cache.get("tokens_saved") or 0),
        stream_coalesced_subscribers=max(0, int(slo_metrics.get("stream_subscribers") or 0)),
        capability_route_reason=capability_route_reason,
        capability_score=capability_score,
        calibration_policy_version=calibration_policy_version,
        output_contract_tokens_saved=output_contract_tokens_saved,
        verifier_receipt_status=verifier_receipt_status,
        verifier_receipt_count=verifier_receipt_count,
        decision_trace_json=json.dumps(decision_trace, sort_keys=True, default=str),
        media_modality=str(av_request_metrics.get("media_modality") or ""),
        media_qclass=str(av_request_metrics.get("media_qclass") or ""),
        media_fingerprint=str(av_request_metrics.get("media_fingerprint") or ""),
        media_probe_id=str(av_request_metrics.get("media_probe_id") or ""),
        voice_tier=int(av_request_metrics.get("voice_tier") if av_request_metrics.get("voice_tier") is not None else -1),
        voice_provider=str(av_request_metrics.get("voice_provider") or ""),
        voice_wer_estimate=float(av_request_metrics.get("voice_wer_estimate") or 0.0),
        voice_confidence_mean=float(av_request_metrics.get("voice_confidence_mean") or 0.0),
        voice_duration_ms=int(av_request_metrics.get("voice_duration_ms") or 0),
        voice_spoken_ms=int(av_request_metrics.get("voice_spoken_ms") or 0),
        voice_single_model_cost_delta_usd=float(av_request_metrics.get("voice_single_model_cost_delta_usd") or 0.0),
        voice_single_model_latency_delta_ms=int(av_request_metrics.get("voice_single_model_latency_delta_ms") or 0),
        voice_single_model_wer_delta=float(av_request_metrics.get("voice_single_model_wer_delta") or 0.0),
        voice_single_model_dominance_status=str(av_request_metrics.get("voice_single_model_dominance_status") or "neutral"),
        voice_multi_model_cost_delta_usd=float(av_request_metrics.get("voice_multi_model_cost_delta_usd") or 0.0),
        voice_multi_model_latency_delta_ms=int(av_request_metrics.get("voice_multi_model_latency_delta_ms") or 0),
        voice_multi_model_wer_delta=float(av_request_metrics.get("voice_multi_model_wer_delta") or 0.0),
        voice_multi_model_dominance_status=str(av_request_metrics.get("voice_multi_model_dominance_status") or "neutral"),
        video_provider=str(av_request_metrics.get("video_provider") or ""),
        video_route_tier=int(av_request_metrics.get("video_route_tier") if av_request_metrics.get("video_route_tier") is not None else -1),
        video_attachment_id=str(av_request_metrics.get("video_attachment_id") or ""),
        video_single_model_cost_delta_usd=float(av_request_metrics.get("video_single_model_cost_delta_usd") or 0.0),
        video_single_model_latency_delta_ms=int(av_request_metrics.get("video_single_model_latency_delta_ms") or 0),
        video_single_model_dominance_status=str(av_request_metrics.get("video_single_model_dominance_status") or "neutral"),
        video_multi_model_cost_delta_usd=float(av_request_metrics.get("video_multi_model_cost_delta_usd") or 0.0),
        video_multi_model_latency_delta_ms=int(av_request_metrics.get("video_multi_model_latency_delta_ms") or 0),
        video_multi_model_dominance_status=str(av_request_metrics.get("video_multi_model_dominance_status") or "neutral"),
        frames_uploaded=int(av_request_metrics.get("frames_uploaded") or 0),
        tokens_avoided=int(av_request_metrics.get("tokens_avoided") or 0),
        # Cross-request cache-warmer signals: the stable-prefix content hash, the routed adapter family,
        # and the message count. The off-peak warmer reads these to pick an org's top-N stable prefixes.
        prefix_hash=str((optimizations.get("prefix_immutability_metrics") or {}).get("prefix_hash") or ""),
        adapter_profile=str((optimizations.get("model_capability_profile") or {}).get("adapter_profile") or ""),
        message_count=len(request.messages),
        # Wave 2 invoice-grade BCU + revenue fields (integer micro-units, computed by the shared meter).
        **_record_fields_for_columns(_record_fields),
    )
    session.add(record)
    await session.flush()
    # Wave 2: append the per-request usage-ledger row (the immutable revenue source of truth) for a BILLABLE
    # request; non-billable (free/dev/internal) rows are skipped so the ledger is exactly the billable set.
    await record_usage_ledger(session, org_id=selected_org_id, request_id=record.id, surface=surface, record_fields=_record_fields)
    session.add(
        ByteTriadLedger(
            org_id=selected_org_id,
            request_id=record.id,
            alias=alias.alias,
            surface=surface,
            triad_state=triad_state,
            triad_mode=triad_mode,
            triad_win=triad_win,
            triad_reason=triad_reason[:160],
            accuracy_state=accuracy_state,
            cost_state=cost_state,
            latency_state=latency_state,
            work_class_hash=work_class_hash,
            projected_cost_delta_usd=projected_cost_delta_usd,
            projected_latency_delta_ms=projected_latency_delta_ms,
            projected_tokens_saved=projected_tokens_saved,
            actual_cost_delta_usd=actual_cost_delta_usd,
            actual_latency_delta_ms=actual_latency_delta_ms,
            actual_tokens_saved=actual_tokens_saved,
            evidence_json=json.dumps(triad_evidence, sort_keys=True, default=str),
        )
    )
    for receipt in verifier_v2_results:
        session.add(
            ByteVerificationReceipt(
                org_id=selected_org_id,
                request_id=record.id,
                alias=alias.alias,
                work_fingerprint=work_fingerprint,
                claim_id=str(receipt.get("type") or "request"),
                verifier_type="receipt_v3",
                passed=bool(receipt.get("passed")),
                score=float(receipt.get("score") or 0.0),
                details_json=json.dumps(receipt, sort_keys=True, default=str),
            )
        )
    if bool(optimizations.get("session_memory", True)) and status == "ok":
        await _store_session_memory(
            session,
            org_id=selected_org_id,
            alias_name=alias.alias,
            request=request,
            output_content=output_content,
            request_id=record.id,
            quality_guard_state=quality_guard_state,
        )
    if work_claims_to_store and quality_guard_state in QUALITY_GATE_PASS_STATES and verifier_receipt_status != "needs_review":
        stored_claim_rows = await _persist_work_graph_state(
            session,
            request_id=record.id,
            org_id=selected_org_id,
            alias_name=alias.alias,
            work_fingerprint=work_fingerprint,
            intent_class=intent_class,
            output_contract=str(optimizations.get("work_output_contract") or (request.metadata or {}).get("output_contract") or ""),
            claims=work_claims_to_store,
            verification_results=verification_results,
            safe_to_reuse=list(getattr(optimizations.get("change_report"), "safe_to_reuse", []) or []),
            source_prompt_text=request_prompt(request),
        )
        optimizations["work_graph_claims_stored"] = stored_claim_rows
    elif work_claims_to_store:
        optimizations["work_graph_claims_stored"] = []
        optimizations["work_graph_store_status"] = "blocked_by_verifier_receipt"
    # Persist the captured warm-prefix snapshot for the off-peak cache warmer (Fix 1). Only a
    # SUCCESSFUL request may seed a warm probe (an errored body proves nothing about the prefix),
    # and only the long-retention adapter families are worth warming. Best-effort + throttled.
    if status == "ok":
        await _upsert_warm_prefix(
            session,
            org_id=selected_org_id,
            alias_name=alias.alias,
            adapter_profile=str((optimizations.get("model_capability_profile") or {}).get("adapter_profile") or ""),
            optimizations=optimizations,
        )
    await session.commit()
    request_metric_context = {
        "adaptive_policy": adaptive_policy,
        "batch_job_id": batch_job_id,
        "billing_summary": billing_summary,
        "calibration_policy_version": calibration_policy_version,
        "capability_route_reason": capability_route_reason,
        "capability_score": capability_score,
        "code_delta_status": code_delta_status,
        "context_tokens_saved": context_tokens_saved,
        "cost_delta_usd": cost_delta_usd,
        "decision": decision,
        "evidence_sketch": evidence_sketch,
        "native_outcome": native_outcome,
        "optimizations": optimizations,
        "output_contract_compiler": output_contract_compiler,
        "output_contract_status": output_contract_status,
        "output_contract_tokens_saved": output_contract_tokens_saved,
        "output_governor": output_governor,
        "output_tokens_avoided": output_tokens_avoided,
        "prediction_prepared_tokens": prediction_prepared_tokens,
        "prompt_module": prompt_module,
        "provider_cached_tokens": provider_cached_tokens,
        "provider_call_skipped": provider_call_skipped,
        "provider_payload_compiler": provider_payload_compiler,
        "quality_guard_state": quality_guard_state,
        "queue_wait_ms": queue_wait_ms,
        "rag_budget_status": rag_budget_status,
        "reasoning_governor": reasoning_governor,
        "reasoning_tokens": usage_count(usage, "reasoning_tokens", "thinking_tokens", "thoughtsTokenCount"),
        "repair_attempts": repair_attempts,
        "repair_status": repair_status,
        "response_reuse": response_reuse,
        "retrieval_tokens_saved": retrieval_tokens_saved,
        "reused_output_tokens": reused_output_tokens,
        "savings_ledger_state": savings_ledger_state,
        "schema_tokens_avoided": schema_tokens_avoided,
        "session_memory": session_memory,
        "single_model_governor": single_model_governor,
        "slo_metrics": slo_metrics,
        "tool_contract_status": tool_contract_status,
        "tool_result_cache": tool_result_cache,
        "triad_mode": triad_mode,
        "triad_win": triad_win,
        "verifier_receipt_count": verifier_receipt_count,
        "verifier_receipt_status": verifier_receipt_status,
    }
    return {
        "request_id": record.id,
        # Unix seconds for the OpenAI/Anthropic `created` response field. Prefer the
        # row's recorded instant; fall back to now if the DB default has not populated yet.
        "created": int(record.created_at.timestamp()) if getattr(record, "created_at", None) else int(time.time()),
        "alias": requested_model,
        "selected_alias": alias.alias,
        "latency_ms": latency_ms,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost_usd": cost,
        "raw_cost_usd": float(billing_summary["raw_cost_usd"]),
        "byte_cost_usd": float(billing_summary["byte_cost_usd"]),
        "savings_usd": float(billing_summary["savings_usd"]),
        "savings_pct": (float(billing_summary["savings_usd"]) / float(billing_summary["raw_cost_usd"]) * 100.0) if float(billing_summary["raw_cost_usd"]) else 0.0,
        "routing_savings_usd": float(billing_summary["routing_savings_usd"]),
        "compression_savings_usd": float(billing_summary["compression_savings_usd"]),
        "cache_savings_usd": float(billing_summary["cache_savings_usd"]),
        "runtime_savings_usd": float(billing_summary["runtime_savings_usd"]),
        "unattributed_savings_usd": float(billing_summary["unattributed_savings_usd"]),
        "single_model_savings_usd": single_model_savings,
        "same_model_savings_usd": single_model_savings,
        "multi_model_savings_usd": float(byte_method_trace["multi_model_savings_usd"]),
        "method_ids": byte_method_trace["method_ids"],
        "method_family": byte_method_trace["method_family"],
        "opportunity_state": byte_method_trace["opportunity_state"],
        "attribution": byte_method_trace["attribution"],
        "cost_reduction_pct": float(byte_method_trace["cost_reduction_pct"]),
        "latency_reduction_pct": float(byte_method_trace["latency_reduction_pct"]),
        "quality_gate_state": byte_method_trace["quality_gate_state"],
        "discard_reason": byte_method_trace["discard_reason"],
        "baseline_alias": str(billing_summary["baseline_alias"]),
        "byte_alias": str(billing_summary["byte_alias"]),
        "ttft_ms": max(0, int(ttft_ms)),
        "latency_saved_ms": int(native_outcome.get("latency_saved_ms") or 0),
        "native_outcome_status": str(native_outcome.get("native_outcome_status") or ""),
        "context_pressure_score": float(native_outcome.get("context_pressure_score") or 0.0),
        "context_reuse_state": str(native_outcome.get("context_reuse_state") or ""),
        "provider_cache_state": str(native_outcome.get("provider_cache_state") or ""),
        "cached_input_tokens": cached_input_tokens,
        "provider_cached_tokens": provider_cached_tokens,
        # Provider cache-WRITE tokens (Anthropic cache_creation_input_tokens) + the net cache benefit
        # after the 1.25x write premium, surfaced for honest cache measurement (plan B / d).
        "cache_creation_input_tokens": provider_cache_write_tokens,
        "provider_cache_write_tokens": provider_cache_write_tokens,
        "provider_cache_net_savings_usd": round(provider_cache_net_savings_usd, 10),
        "prompt_tokens_saved": prompt_tokens_saved,
        "dictionary_tokens_saved": dictionary_tokens_saved,
        "context_tokens_saved": context_tokens_saved,
        "deep_context_status": deep_context_status,
        "deep_context_chunks_scanned": deep_context_chunks_scanned,
        "deep_context_chunks_selected": deep_context_chunks_selected,
        "deep_context_tokens_saved": deep_context_tokens_saved,
        "deep_context_manifest_tokens": deep_context_manifest_tokens,
        "deep_context_reason": deep_context_reason,
        "step_tokens_saved": step_tokens_saved,
        "output_tokens_avoided": output_tokens_avoided,
        "output_contract_status": output_contract_status,
        "semantic_risk_state": str(response_reuse.get("semantic_risk_state") or ""),
        "quality_guard_state": quality_guard_state,
        "quality_guard_score": quality_guard_score,
        "quality_reasons": quality_reasons,
        "dominance_status": dominance_status,
        "stage_timings_ms": stage_timings,
        "provider_latency_ms": provider_latency_ms,
        "byte_overhead_ms": byte_overhead_ms,
        "cost_delta_usd": cost_delta_usd,
        "latency_delta_ms": latency_delta_ms,
        "token_delta": token_delta,
        "dominant_savings_usd": dominant_savings_usd,
        "savings_eligible": savings_eligible,
        "intent_class": intent_class,
        "output_contract_state": output_contract_status,
        "output_contract_reason": str(optimizations.get("decision_reason") or response_reuse.get("reason") or ""),
        "complete_generation_protected": bool(optimizations.get("complete_generation_protected") or intent_class == "full_generation"),
        "required_terms_preserved": required_terms_preserved,
        "finish_reason": finish_reason,
        "provider_call_skipped": provider_call_skipped,
        "input_tokens_removed": input_tokens_removed,
        "schema_tokens_avoided": schema_tokens_avoided,
        "tool_contract_status": tool_contract_status,
        "tools_before": tools_before,
        "tools_after": tools_after,
        "rag_budget_status": rag_budget_status,
        "retrieval_chunks_before": retrieval_chunks_before,
        "retrieval_chunks_after": retrieval_chunks_after,
        "retrieval_tokens_before": retrieval_tokens_before,
        "retrieval_tokens_after": retrieval_tokens_after,
        "retrieval_tokens_saved": retrieval_tokens_saved,
        "repair_cost_usd": float(optimizations.get("repair_cost_usd") or 0.0),
        "slo_class": slo_class,
        "queue_wait_ms": queue_wait_ms,
        "coalesced_requests": coalesced_requests,
        "batch_job_id": batch_job_id,
        "savings_ledger_state": savings_ledger_state,
        "no_opportunity_reason": no_opportunity_reason,
        "action_router_state": action_router_state,
        "activated_actions": activated_actions,
        "skipped_actions": skipped_actions,
        "action_router_decision": action_router_decision,
        "shared_preflight_ms": shared_preflight_ms,
        "routed_action_overhead_ms": routed_action_overhead_ms,
        "fast_thought_state": fast_thought_state,
        "long_context_policy": long_context_policy,
        "activated_cost_delta": activated_cost_delta,
        "code_delta_status": code_delta_status,
        "prediction_prepared_tokens": prediction_prepared_tokens,
        "prediction_accepted_tokens": prediction_accepted_tokens,
        "prediction_rejected_tokens": prediction_rejected_tokens,
        "response_cache_status": str(response_reuse.get("status") or ""),
        "response_cache_key": str(response_reuse.get("cache_key") or ""),
        "decision_reason": str(optimizations.get("decision_reason") or response_reuse.get("reason") or tool_contract.get("status") or ""),
        "fallback_attempts": int(fallback.get("attempts") or 0),
        "fallback_alias": str(fallback.get("alias") or ""),
        "fallback_reason": str(fallback.get("reason") or ""),
        "fallback_status": str(fallback.get("status") or ""),
        "work_fingerprint": work_fingerprint,
        "work_graph_status": str(optimizations.get("work_graph_status") or ""),
        "claims_reused": int(optimizations.get("claims_reused") or 0),
        "claims_invalidated": int(optimizations.get("claims_invalidated") or 0),
        "claims_generated": int(optimizations.get("claims_generated") or 0),
        "delta_only_tokens": int(optimizations.get("delta_only_tokens") or 0),
        "verification_status": str(optimizations.get("verification_status") or ""),
        "cascade_savings_usd": float(optimizations.get("cascade_savings_usd") or 0.0),
        "cascade_escalated": bool(optimizations.get("cascade_escalated") or False),
        "reasoning_budget_tokens": int(optimizations.get("reasoning_budget_tokens") or 0),
        "triad_state": triad_state,
        "triad_mode": triad_mode,
        "triad_win": triad_win,
        "triad_reason": triad_reason[:160],
        "accuracy_state": accuracy_state,
        "cost_state": cost_state,
        "latency_state": latency_state,
        "projected_cost_delta_usd": projected_cost_delta_usd,
        "projected_latency_delta_ms": projected_latency_delta_ms,
        "projected_tokens_saved": projected_tokens_saved,
        "actual_cost_delta_usd": actual_cost_delta_usd,
        "actual_latency_delta_ms": actual_latency_delta_ms,
        "actual_tokens_saved": actual_tokens_saved,
        "byte_added_tokens": byte_added_tokens,
        "reused_output_tokens": reused_output_tokens,
        "generated_output_tokens": generated_output_tokens,
        "repair_attempts": repair_attempts,
        "repair_status": repair_status,
        "work_class_hash": work_class_hash,
        "triad_evidence": triad_evidence,
        "single_model_governor_status": str(single_model_governor.get("status") or ("active" if single_model_governor else "")),
        "model_capability_profile": model_capability,
        "cacheable_prefix_tokens": int(prompt_module.get("cacheable_prefix_tokens") or 0),
        "reasoning_budget_state": str(reasoning_governor.get("applied") or optimizations.get("reasoning_budget_state") or "standard"),
        "evidence_sketch_status": str(evidence_sketch.get("status") or ""),
        "evidence_sketch_coverage": float(evidence_sketch.get("coverage") or 0.0),
        "deterministic_prework_status": str(deterministic_prework.get("status") or ""),
        "output_governor_status": str(output_governor.get("status") or ""),
        "early_close_status": str(optimizations.get("early_close_status") or ""),
        "cancelled_output_tokens": int(optimizations.get("cancelled_output_tokens") or 0),
        "prompt_module_metrics": prompt_module,
        "evidence_sketch_metrics": evidence_sketch,
        "deterministic_prework_metrics": deterministic_prework,
        "reasoning_governor_metrics": reasoning_governor,
        "output_governor_metrics": output_governor,
        "provider_payload_compiler_status": str(provider_payload_compiler.get("status") or ""),
        "payload_bytes_before": int(provider_payload_compiler.get("bytes_before") or 0),
        "payload_bytes_after": int(provider_payload_compiler.get("bytes_after") or 0),
        "payload_bytes_avoided": int(provider_payload_compiler.get("bytes_avoided") or 0),
        "payload_tokens_avoided": int(provider_payload_compiler.get("tokens_avoided") or 0),
        "session_memory_status": str(session_memory.get("status") or ""),
        "session_memory_tokens_saved": int(session_memory.get("tokens_saved") or 0),
        "memory_facts_used": int(session_memory.get("facts_used") or 0),
        "tool_result_cache_status": str(tool_result_cache.get("status") or ""),
        "tool_result_cache_hit": bool(tool_result_cache.get("hit")),
        "tool_result_tokens_saved": int(tool_result_cache.get("tokens_saved") or 0),
        "stream_coalesced_subscribers": max(0, int(slo_metrics.get("stream_subscribers") or 0)),
        "capability_route_reason": capability_route_reason,
        "capability_score": capability_score,
        "calibration_policy_version": calibration_policy_version,
        "output_contract_tokens_saved": output_contract_tokens_saved,
        "verifier_receipt_status": verifier_receipt_status,
        "verifier_receipt_count": verifier_receipt_count,
        "quality_fallback_state": str(optimizations.get("quality_fallback_state") or ""),
        "quality_fallback_reason": str(optimizations.get("quality_fallback_reason") or ""),
        "decision_trace": decision_trace,
        "optimization_layers": build_optimization_layers(request_metric_context),
        "layer_deltas": build_layer_deltas(request_metric_context),
        "context_optimizer_status": str(context_optimizer.get("status") or ""),
        "context_optimizer_reason": str(context_optimizer.get("reason") or ""),
        "context_optimizer_original_tokens": int(context_optimizer.get("original_tokens") or 0),
        "context_optimizer_optimized_tokens": int(context_optimizer.get("optimized_tokens") or 0),
        "context_optimizer_tokens_saved": int(context_optimizer.get("tokens_saved") or 0),
        "context_optimizer_latency_ms": int(context_optimizer.get("latency_ms") or 0),
        "typed_context_status": str(typed_context.get("status") or "skipped"),
        "typed_context_tokens_saved": int(typed_context.get("tokens_saved") or 0),
        "typed_context_manifest_tokens": int(typed_context.get("manifest_tokens") or 0),
        "context_distill_status": str(context_distill.get("status") or "skipped"),
        "context_distill_tokens_saved": context_distill_tokens_saved,
        "context_distill_original_tokens": int(context_distill.get("original_tokens") or 0),
        "context_distill_distilled_tokens": int(context_distill.get("distilled_tokens") or 0),
        "cache_savings_source": cache_savings_source,
        "price_snapshot_id": str(billing["price_snapshot_id"]),
        "pricing_status": str(billing["pricing_status"]),
        "usage_source": usage_source,
        "input_price_per_million": float(billing["input_price_per_million"]),
        "output_price_per_million": float(billing["output_price_per_million"]),
        "billing_currency": str(billing["billing_currency"]),
        "route_layer": "Byte Router",
        "router_profile": decision.profile_slug if decision else "",
        "router_kind": decision.router_kind if decision else "",
        "decision_score": decision.decision_score if decision else 0.0,
        "threshold": decision.threshold if decision else 0.0,
        "compressor_profile": str(compression.get("profile_slug") or ""),
        "compression_status": str(compression.get("status") or ""),
        "original_tokens": int(compression.get("original_tokens") or 0),
        "compressed_tokens": int(compression.get("compressed_tokens") or 0),
        "compression_ratio": float(compression.get("compression_ratio") or 1.0),
        "compressor_latency_ms": int(compression.get("latency_ms") or 0),
        "cache_layer": "hit" if provider_call_skipped or int(kv_cache.get("hit_tokens") or 0) else "miss",
        "cache_mode": str(kv_cache.get("cache_mode") or optimizations.get("cache_mode") or "hybrid"),
        "kv_policy": str(kv_cache.get("policy_slug") or ""),
        "kv_hit_tokens": int(kv_cache.get("hit_tokens") or 0),
        "exact_hit_tokens": exact_response_hit_tokens(str(response_reuse.get("kind") or ""), provider_call_skipped, original_tokens, int(kv_cache.get("exact_hit_tokens") or 0)),
        "semantic_hit_tokens": max(int(kv_cache.get("semantic_hit_tokens") or 0), original_tokens if response_reuse.get("kind") == "semantic" and provider_call_skipped else 0),
        "semantic_similarity": max(float(kv_cache.get("semantic_similarity") or 0.0), float(response_reuse.get("similarity") or 0.0)),
        "kv_miss_tokens": int(kv_cache.get("miss_tokens") or 0),
        "kv_hit_rate": float(kv_cache.get("hit_rate") or 0.0),
        "kv_saved_ttft_ms": int(kv_cache.get("ttft_saved_ms") or 0),
        "kv_transfer_ms": int(kv_cache.get("transfer_ms") or 0),
        "kv_compression_ratio": float(kv_cache.get("kv_compression_ratio") or 1.0), "kv_compression_method": str(kv_cache.get("kv_compression_method") or ""), "kv_quality_floor": str(kv_cache.get("kv_quality_floor") or ""),
        "kv_chunk_count": int(kv_cache.get("chunk_count") or 0),
        "status": status,
        "error_code": error_code,
        "error_detail": str(error_detail or "")[:500],
        "error_status": int(error_status or 0),
    }

async def _cascade_escalation_within_budget(session: AsyncSession, org_id: int) -> bool:
    """Best-effort per-org rolling cap on the escalation share. Returns True when an
    escalation is still within ``router_cascade_max_escalation_pct`` of recent auto
    traffic. Any error fails open to ``True`` so the cap never breaks the request path;
    a 1.0 cap short-circuits to True without a query."""
    cap = float(get_settings().router_cascade_max_escalation_pct)
    if cap >= 1.0:
        return True
    if cap <= 0.0:
        return False
    try:
        since = datetime.now(UTC) - timedelta(hours=24)
        total = (await session.execute(
            select(func.count(ByteRequest.id)).where(
                ByteRequest.org_id == org_id,
                ByteRequest.created_at >= since,
            )
        )).scalar_one()
        if not total:
            return True
        escalated = (await session.execute(
            select(func.count(ByteRequest.id)).where(
                ByteRequest.org_id == org_id,
                ByteRequest.created_at >= since,
                ByteRequest.cascade_escalated.is_(True),
            )
        )).scalar_one()
        return (float(escalated) / float(total)) < cap
    except Exception:
        return True


async def _cascade_probe(session: AsyncSession, *, request: ChatRequest, alias: ByteAlias, org_id: int, optimizations: dict[str, Any], decision: Any) -> tuple[str, dict[str, Any], ByteAlias] | None:
    settings = get_settings()
    if not bool(optimizations.get("router_cascade", True)):
        return None  # per-org opt-out (default on)
    # Agentic carve-out: never run the cheap-first probe for a tool-bearing request that lets the model
    # decide. The probe model can answer tool-less (or with a weaker tool dialect), so skipping it keeps
    # the strong model's tool-calling intact. Mirrors the _apply_tool_contract carve-out. Gated default-on.
    _carve_tools = request.tools if isinstance(request.tools, list) else []
    if settings.agentic_tool_carveout_enabled and _carve_tools and request.tool_choice in (None, "auto", "required"):
        optimizations["cascade_state"] = "agentic_carve_out"
        return None
    # Loop Sentinel L2: a measurably STUCK episode (tool cycles, error streaks, blown budget)
    # never gets a cheap-first probe — the strong model takes the turn directly, so the probe
    # spend isn't added to a failing loop.
    if optimizations.get("loop_sentinel_stuck") and _sentinel_policy(optimizations).active:
        optimizations["cascade_state"] = "sentinel_stuck_force_strong"
        return None
    intent_class = str(optimizations.get("intent_class") or _intent_class(request))
    policy = CascadePolicy.for_escalation(
        preset=str(optimizations.get("preset") or "balanced"),
        routing_status=str(optimizations.get("routing_status") or ""),
        is_stream=bool(request.stream),
        selected_lane=str(getattr(decision, "selected_lane", "") or "") if decision else "",
        intent_class=intent_class,
        mode=settings.router_cascade_mode,
    )
    optimizations["cascade_policy"] = policy.as_dict()
    if not policy.enabled:
        return None
    try:
        pair = await auto_pair_status(session, org_id)
        eff = pair.get("efficiency_alias") if pair.get("ready") else None
        if eff is None or eff.alias == alias.alias:
            return None
        ep = await session.get(ByteEndpoint, int(eff.endpoint_id))
        if ep is None:
            return None
        started = time.perf_counter()
        probe_payload = _direct_payload_for_alias(request, eff, ep)
        # Ask OpenAI-family providers for per-token logprobs so we can mix entropy
        # into the cascade confidence signal. Other providers ignore the flag.
        if str(probe_payload.get("adapter_profile") or "") in {"byte_compatible", "byte_reasoning"}:
            probe_payload["logprobs"] = True
        result = await native_complete(probe_payload, settings.request_timeout_seconds)
        finish_reason = str(result.finish_reason or "")
        conf, sigs = score_response_confidence(
            request_prompt(request),
            result.content,
            intent_class=intent_class,
            finish_reason=finish_reason,
            logprob_mean=(result.usage.get("logprob_mean") if isinstance(result.usage.get("logprob_mean"), int | float) else None),
        )
        # Free deterministic verifier signal (consulted only for the escalate decision;
        # inert in cost mode). Computed from a local receipt list so it never overwrites
        # optimizations['verifier_v2_results'] which the final response block reads.
        quality_pass = True
        verifier_failed = False
        if settings.router_cascade_verify:
            required_terms_preserved = _required_terms_preserved(request, result.content, intent_class)
            quality_result = byte_quality_gate_v2(
                request=request,
                content=result.content,
                intent_class=intent_class,
                status="ok",
                finish_reason=finish_reason,
                required_terms_preserved=required_terms_preserved,
                enabled=bool(optimizations.get("quality_guard", True)),
                tool_calls=list(getattr(result, "tool_calls", None) or []),
            )
            quality_pass = normalize_quality_gate_state(str(quality_result.get("state") or "")) in QUALITY_GATE_PASS_STATES
            receipts = verifier_receipts_v3(
                request_prompt(request),
                result.content,
                intent_class=intent_class,
                required_terms_preserved=required_terms_preserved,
                base_receipts=_verifier_receipts_v2(request, result.content, intent_class, required_terms_preserved),
            )
            verifier_failed = _verifier_receipt_status(receipts) == "needs_review"
        escalate, reason = should_escalate(confidence=conf, quality_pass=quality_pass, verifier_failed=verifier_failed, policy=policy)
        optimizations["cascade_probe"] = {
            "confidence": round(conf, 4),
            "signals": {k: round(v, 4) for k, v in sigs.items()},
            "threshold": policy.confidence_threshold,
            "probe_ms": int((time.perf_counter() - started) * 1000),
            "efficiency_alias": eff.alias,
            "quality_pass": bool(quality_pass),
            "verifier_failed": bool(verifier_failed),
            "verify_consulted": bool(settings.router_cascade_verify),
            "escalate": bool(escalate),
            "decision_reason": reason,
        }
        # Cost mode (escalation disallowed) accepts on confidence alone -- byte-for-byte
        # today's probe. Accuracy mode additionally requires the free verifier to pass, since
        # a verifier-fail there becomes an escalation rather than a silent accept.
        confident = conf >= policy.confidence_threshold
        accept = (confident and quality_pass and not verifier_failed) if policy.escalate_allowed else confident
        if accept:
            # Cheap answer is good enough: keep it and bank the strong-vs-cheap delta.
            tel = dict(result.usage)
            tel["finish_reason"] = finish_reason
            optimizations["cascade_state"] = "accepted"
            optimizations["routing_status"] = "cascade_efficiency"
            optimizations["decision_reason"] = "cascade probe accepted"
            await _record_cascade_accept_savings(session, org_id=org_id, pair=pair, eff=eff, telemetry=tel, optimizations=optimizations)
            return result.content, tel, eff
        if policy.escalate_allowed and escalate:
            escalated = await _cascade_escalate(
                session,
                request=request,
                org_id=org_id,
                decision=decision,
                pair=pair,
                eff=eff,
                probe_alias=eff,
                probe_usage=result.usage,
                probe_finish_reason=finish_reason,
                optimizations=optimizations,
                reason=reason,
                probe_draft=str(result.content or ""),
            )
            if escalated is not None:
                return escalated
            # Escalation could not resolve a distinct strong alias / failed: fall through
            # so the existing strong path runs (behavior-preserving).
            return None
        # Cost-mode reject (or accuracy mode that chose accept-but-failed-only-confidence
        # while escalation disabled): defer to the existing strong path. The probe RAN and the
        # provider billed it — stash its spend (priced at the PROBE alias's rates, exactly like
        # the escalation path) so the strong call's finalize folds it into byte_extra instead of
        # silently dropping one cheap call from accounting per reject (E11).
        with contextlib.suppress(Exception):
            _probe_in = int(usage_count(result.usage, "prompt_tokens", "input_tokens", "tokens_in") or 0)
            _probe_out = int(usage_count(result.usage, "completion_tokens", "output_tokens", "tokens_out") or 0)
            if _probe_in or _probe_out:
                _probe_quote = await billing_quote_for_alias(session, _probe_in, _probe_out, eff)
                optimizations["cascade_pending_extra"] = {
                    "tokens_in": _probe_in,
                    "tokens_out": _probe_out,
                    "cost_usd": float(_probe_quote.get("cost_usd") or 0.0),
                    "probe_alias": eff.alias,
                }
        optimizations["cascade_state"] = "rejected"
        return None
    except Exception:
        optimizations["cascade_state"] = "error"
        return None


async def _record_cascade_accept_savings(session: AsyncSession, *, org_id: int, pair: dict[str, Any], eff: ByteAlias, telemetry: dict[str, Any], optimizations: dict[str, Any]) -> None:
    """Bank the strong-vs-efficiency cost delta on a cascade accept. The cheap probe
    answer is shipped, so the saving is the strong alias's would-be cost minus the
    cheap alias's actual cost on the same token counts. Best-effort and non-fatal."""
    try:
        strong = pair.get("baseline_alias") if pair.get("ready") else None
        if strong is None or strong.alias == eff.alias:
            return
        tokens_in = int(usage_count(telemetry, "prompt_tokens", "input_tokens", "tokens_in") or 0)
        tokens_out = int(usage_count(telemetry, "completion_tokens", "output_tokens", "tokens_out") or 0)
        strong_quote = await billing_quote_for_alias(session, tokens_in, tokens_out, strong)
        eff_quote = await billing_quote_for_alias(session, tokens_in, tokens_out, eff)
        delta = float(strong_quote.get("cost_usd") or 0.0) - float(eff_quote.get("cost_usd") or 0.0)
        if delta > 0.0:
            optimizations["cascade_savings_usd"] = float(optimizations.get("cascade_savings_usd") or 0.0) + delta
    except Exception:
        return


async def _cascade_escalate(
    session: AsyncSession,
    *,
    request: ChatRequest,
    org_id: int,
    decision: Any,
    pair: dict[str, Any],
    eff: ByteAlias,
    probe_alias: ByteAlias,
    probe_usage: dict[str, Any],
    probe_finish_reason: str,
    optimizations: dict[str, Any],
    reason: str,
    probe_draft: str = "",
) -> tuple[str, dict[str, Any], ByteAlias] | None:
    """Route a failed cheap probe up to the strong alias. With salvage active the probe's draft
    is HANDED TO the strong model under the verdict+edit contract instead of being discarded, so
    escalation pays for verification (or an inline rewrite in the same call) rather than an
    unconditional from-scratch regeneration. The probe cost is carried as byte_extra_cost either
    way so savings accounting stays honest. Returns None when no distinct strong alias resolves
    or the escalation budget is spent, so the caller defers to the strong path."""
    strong_alias = await routing_baseline_alias(
        session=session,
        org_id=org_id,
        decision=decision,
        optimizations=optimizations,
        auto_router_profile=AUTO_ROUTER_PROFILE,
        auto_pair_status_fn=auto_pair_status,
        resolve_alias_fn=resolve_alias,
    ) if decision is not None else None
    if strong_alias is None and pair.get("ready"):
        strong_alias = pair.get("baseline_alias")
    if strong_alias is None or strong_alias.alias == probe_alias.alias:
        optimizations["cascade_state"] = "escalation_no_target"
        return None
    if not await _cascade_escalation_within_budget(session, org_id):
        optimizations["cascade_state"] = "escalation_capped"
        return None
    strong_endpoint = await session.get(ByteEndpoint, int(strong_alias.endpoint_id))
    if strong_endpoint is None:
        optimizations["cascade_state"] = "escalation_no_target"
        return None
    started = time.perf_counter()
    strong_payload = _direct_payload_for_alias(request, strong_alias, strong_endpoint)
    handoff: tuple[str, dict[str, Any]] | None = None
    if probe_draft.strip():
        handoff = await _attempt_salvage(
            session,
            org_id=org_id,
            alias=strong_alias,
            payload=strong_payload,
            request=request,
            optimizations=optimizations,
            draft=probe_draft,
            draft_source="cascade_probe",
            similarity=None,
            scope_prefix="escalation:",
        )
    if handoff is not None:
        content, telemetry, _handoff_alias = handoff
        escalation_mode = f"draft_handoff_{optimizations.get('salvage_state') or 'accepted'}"
    else:
        strong_result = await native_complete(strong_payload, get_settings().request_timeout_seconds)
        content = strong_result.content
        telemetry = dict(strong_result.usage)
        telemetry["finish_reason"] = str(strong_result.finish_reason or "")
        escalation_mode = "full_regeneration"
        # A failed handoff attempt is sunk spend on the strong alias: book it now (the cascade
        # branch returns before the store-side merge runs for this telemetry object).
        pending = optimizations.pop("salvage_pending_extra", None)
        if pending:
            with contextlib.suppress(Exception):
                extra_quote = await billing_quote_for_alias(session, int(pending.get("tokens_in") or 0), int(pending.get("tokens_out") or 0), strong_alias)
                telemetry["byte_extra_cost_usd"] = float(telemetry.get("byte_extra_cost_usd") or 0.0) + float(extra_quote.get("cost_usd") or 0.0)
                telemetry["byte_extra_tokens_in"] = int(telemetry.get("byte_extra_tokens_in") or 0) + int(pending.get("tokens_in") or 0)
                telemetry["byte_extra_tokens_out"] = int(telemetry.get("byte_extra_tokens_out") or 0) + int(pending.get("tokens_out") or 0)
    probe_tokens_in = int(usage_count(probe_usage, "prompt_tokens", "input_tokens", "tokens_in") or 0)
    probe_tokens_out = int(usage_count(probe_usage, "completion_tokens", "output_tokens", "tokens_out") or 0)
    probe_quote = await billing_quote_for_alias(session, probe_tokens_in, probe_tokens_out, probe_alias)
    telemetry["byte_extra_cost_usd"] = float(telemetry.get("byte_extra_cost_usd") or 0.0) + float(probe_quote.get("cost_usd") or 0.0)
    telemetry["byte_extra_tokens_in"] = int(telemetry.get("byte_extra_tokens_in") or 0) + probe_tokens_in
    telemetry["byte_extra_tokens_out"] = int(telemetry.get("byte_extra_tokens_out") or 0) + probe_tokens_out
    optimizations["cascade_escalated"] = True
    optimizations["cascade_state"] = "escalated"
    optimizations["verification_status"] = "escalated"
    optimizations["routing_status"] = "cascade_escalated"
    optimizations["decision_reason"] = f"cascade probe {reason}; escalated to {strong_alias.alias} ({escalation_mode})"
    optimizations["cascade_escalation"] = {
        "from_alias": probe_alias.alias,
        "to_alias": strong_alias.alias,
        "reason": reason,
        "probe_finish_reason": probe_finish_reason,
        "escalation_mode": escalation_mode,
        "escalate_ms": int((time.perf_counter() - started) * 1000),
    }
    return content, telemetry, strong_alias

async def _skeleton_generate(request: ChatRequest, payload: dict[str, Any], optimizations: dict[str, Any], timeout: float) -> tuple[str, dict[str, Any]] | None:
    intent = str(optimizations.get("intent_class") or _intent_class(request))
    preset = str(optimizations.get("preset") or "balanced")
    prompt_tokens = sum(approx_tokens(_message_text_for_core(m)) for m in payload.get("messages", []) if isinstance(m, dict))
    est_output = estimated_output_tokens(intent, prompt_tokens, preset)
    policy = SkeletonPolicy.for_request(intent_class=intent, preset=preset, is_stream=bool(request.stream), prompt_tokens=prompt_tokens, estimated_output=est_output)
    optimizations["skeleton_policy"] = policy.as_dict()
    if not policy.enabled:
        return None
    try:
        prompt = request_prompt(request)
        sections = await generate_skeleton(prompt, payload.get("messages", []), payload, native_complete, timeout)
        if len(sections) < 2:
            optimizations["skeleton_state"] = "too_few_sections"
            return None
        max_per = max(200, min(1200, est_output // len(sections)))
        results = await generate_sections(prompt, sections, payload, native_complete, max_tokens_per_section=max_per, timeout=timeout)
        if not results:
            optimizations["skeleton_state"] = "generation_failed"
            return None
        content, telemetry = assemble_skeleton(results)
        optimizations["skeleton_state"] = "accepted"
        optimizations["skeleton_sections"] = len(results)
        return content, telemetry
    except Exception:
        optimizations["skeleton_state"] = "error"
        return None

async def _speculative_attachment_cascade(
    session: AsyncSession,
    *,
    request: ChatRequest,
    alias: ByteAlias,
    org_id: int,
    optimizations: dict[str, Any],
) -> tuple[str, dict[str, Any], ByteAlias] | None:
    """Cheap-first speculative pass for extraction-over-attachment requests.

    Runs the cheapest configured model on the dense-prefix context. If the
    deterministic signal and the cheap-model oracle agree the answer is
    sufficient, the answer is returned and the expensive call is skipped.
    On any doubt, returns None and the request follows the existing path --
    so a miss can never silently become the final answer.
    """
    if bool(request.stream):
        return None
    metadata = request.metadata or {}
    bundle = metadata.get("byte_attachment_bundle") if isinstance(metadata, dict) else None
    if not isinstance(bundle, dict) or not str(bundle.get("doc_digest") or "").strip():
        return None
    interaction = metadata.get("byte_interaction") if isinstance(metadata, dict) else None
    if not isinstance(interaction, dict) or str(interaction.get("kind") or "") != "extraction":
        return None
    if str(optimizations.get("preset") or "balanced") == "reliability_first":
        return None
    try:
        pair = await auto_pair_status(session, org_id)
    except Exception:
        return None
    if not pair.get("ready"):
        return None
    eff = pair.get("efficiency_alias")
    if eff is None or eff.alias == alias.alias:
        return None
    endpoint = await session.get(ByteEndpoint, int(eff.endpoint_id))
    if endpoint is None:
        return None
    intent_class = str(optimizations.get("intent_class") or _intent_class(request))
    timeout = get_settings().request_timeout_seconds
    kinds = bundle.get("kinds") or []
    doc_type = str(kinds[0]) if isinstance(kinds, list) and kinds else "binary"
    started = time.perf_counter()
    try:
        result = await native_complete(_direct_payload_for_alias(request, eff, endpoint), timeout)
    except Exception:
        optimizations["spec_cascade_state"] = "pass_a_error"
        return None
    pass_a_ms = int((time.perf_counter() - started) * 1000)
    question = request_prompt(request)
    confidence, signals = score_context_sufficiency(
        question, result.content, intent_class=intent_class, finish_reason=str(result.finish_reason or ""),
    )
    optimizations["spec_cascade_signals"] = {key: round(value, 4) for key, value in signals.items()}
    optimizations["spec_cascade_pass_a_ms"] = pass_a_ms
    optimizations["spec_cascade_efficiency_alias"] = eff.alias
    if confidence < 0.40 or signals.get("abstention", 1.0) == 0.0:
        await _update_minimal_budget(session, org_id, doc_type, "extraction", escalated=True)
        optimizations["spec_cascade_state"] = "rejected_signal"
        return None
    if confidence >= 0.80:
        await _update_minimal_budget(session, org_id, doc_type, "extraction", escalated=False)
        telemetry = dict(result.usage)
        telemetry["finish_reason"] = str(result.finish_reason or "")
        optimizations["spec_cascade_state"] = "accepted_signal"
        optimizations["routing_status"] = "spec_cascade"
        optimizations["decision_reason"] = "speculative pass accepted on free signal"
        return result.content, telemetry, eff

    async def _ask(oracle_prompt: str) -> str:
        oracle_request = ChatRequest(
            model=request.model,
            messages=[ByteMessage(role="user", content=oracle_prompt)],
        )
        oracle_result = await native_complete(_direct_payload_for_alias(oracle_request, eff, endpoint), timeout)
        return oracle_result.content

    try:
        verdict = await run_sufficiency_oracle(
            ask_fn=_ask,
            question=question,
            minimal_answer=result.content,
            doc_digest=str(bundle.get("doc_digest") or ""),
            intent_class=intent_class,
        )
    except Exception:
        optimizations["spec_cascade_state"] = "oracle_error"
        return None
    optimizations["spec_cascade_oracle"] = verdict.as_dict()
    if verdict.verdict == "sufficient":
        await _update_minimal_budget(session, org_id, doc_type, "extraction", escalated=False)
        telemetry = dict(result.usage)
        telemetry["finish_reason"] = str(result.finish_reason or "")
        optimizations["spec_cascade_state"] = "accepted_oracle"
        optimizations["routing_status"] = "spec_cascade"
        optimizations["decision_reason"] = "speculative pass accepted by oracle"
        return result.content, telemetry, eff
    await _update_minimal_budget(session, org_id, doc_type, "extraction", escalated=True)
    optimizations["spec_cascade_state"] = "rejected_oracle"
    return None


async def execute_chat(session: AsyncSession, request: ChatRequest, surface: str = "byte", org_id: int | None = None) -> tuple[str, dict[str, Any]]:
    core_started = time.perf_counter()
    decision, requested_model, alias, payload, compression, kv_cache, optimizations = await prepare_chat_payload(session, request, surface, org_id=org_id)
    payload["byte_vision_images"] = optimizations.get("byte_vision_images") or []
    optimizations["stage_timings_ms"] = {
        **dict(optimizations.get("stage_timings_ms") or {}),
        "planning_ms": int((time.perf_counter() - core_started) * 1000),
    }
    started = time.perf_counter()
    status = "ok"
    error_code = ""
    error_detail = ""
    error_status = 0
    content = ""
    telemetry: dict[str, Any] | None = None
    fallback: dict[str, Any] = {"attempts": 0, "alias": "", "reason": "", "status": "not_used"}
    selected_alias = alias
    try:
        cache_started = time.perf_counter()
        reuse_messages = optimizations.get("response_reuse_lookup_messages")
        if not isinstance(reuse_messages, list):
            reuse_messages = payload.get("messages") if isinstance(payload.get("messages"), list) else []
        reuse = await _lookup_response_reuse(
            session,
            org_id=int(org_id or alias.org_id),
            alias=alias,
            model_ref=str(payload.get("model_ref") or ""),
            adapter_profile=str(payload.get("adapter_profile") or ""),
            request=request,
            messages=reuse_messages,
            optimizations=optimizations,
            surface=surface,
        )
        optimizations["stage_timings_ms"]["cache_lookup_ms"] = int((time.perf_counter() - cache_started) * 1000)
        optimizations["response_reuse"] = reuse
        if reuse.get("status") == "hit":
            content = str(reuse.get("content") or "")
            telemetry = {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "tokens_in": 0,
                "tokens_out": 0,
                "provider_call_skipped": True,
                "byte_cached_prompt_tokens": int(reuse.get("prompt_tokens") or 0),
                "byte_cached_output_tokens": int(reuse.get("completion_tokens") or approx_tokens(content)),
                "cached_tokens": int(reuse.get("prompt_tokens") or 0),
                "cache_savings_source": "response_cache",
            }
            optimizations["provider_call_skipped"] = True
            optimizations["input_tokens_removed"] = int(reuse.get("prompt_tokens") or 0)
            optimizations["output_tokens_avoided"] = int(reuse.get("completion_tokens") or approx_tokens(content))
            optimizations["decision_reason"] = str(reuse.get("reason") or "response reuse")
            if str(reuse.get("kind") or "") in {"exact", "semantic", "route_exact", "session_exact"}:
                optimizations["triad_mode"] = "full_reuse"
                optimizations["triad_reason"] = str(reuse.get("reason") or "verified response reuse")
            elif str(reuse.get("kind") or "") == "section":
                optimizations["triad_mode"] = "section_reuse"
                optimizations["triad_reason"] = str(reuse.get("reason") or "verified section reuse")
        else:
            salvage_hit = None
            if reuse.get("status") == "salvage_candidate" and not request.stream:
                salvage_started = time.perf_counter()
                salvage_hit = await _attempt_salvage(
                    session,
                    org_id=int(org_id or alias.org_id),
                    alias=alias,
                    payload=payload,
                    request=request,
                    optimizations=optimizations,
                    draft=str(reuse.get("content") or ""),
                    draft_source=str(reuse.get("draft_source") or "semantic_gray_zone"),
                    similarity=float(reuse.get("similarity") or 0.0),
                    semantic_veto=bool(reuse.get("semantic_veto")),
                )
                optimizations["stage_timings_ms"]["salvage_ms"] = int((time.perf_counter() - salvage_started) * 1000)
            spec_hit = None if salvage_hit is not None else await _speculative_attachment_cascade(session, request=request, alias=alias, org_id=int(org_id or alias.org_id), optimizations=optimizations)
            hedge_hit = None
            if salvage_hit is None and spec_hit is None:
                hedge_hit = await _maybe_parallel_hedge(
                    session,
                    request=request,
                    payload=payload,
                    alias=alias,
                    org_id=int(org_id or alias.org_id),
                    optimizations=optimizations,
                    decision=decision,
                )
            if salvage_hit is not None:
                content, telemetry, selected_alias = salvage_hit
            elif spec_hit is not None:
                content, telemetry, selected_alias = spec_hit
            elif hedge_hit is not None:
                content, telemetry, selected_alias = hedge_hit
            else:
                # Accuracy-mode hedged cascade (no-op unless router_cascade_hedge + accuracy).
                cascade_hedge_hit = await _maybe_cascade_hedge(session, request=request, alias=alias, org_id=int(org_id or alias.org_id), optimizations=optimizations, decision=decision)
                cascade_hit = cascade_hedge_hit or await _cascade_probe(session, request=request, alias=alias, org_id=int(org_id or alias.org_id), optimizations=optimizations, decision=decision)
                if cascade_hit is not None:
                    content, telemetry, selected_alias = cascade_hit
                else:
                    skeleton_hit = await _skeleton_generate(request, payload, optimizations, get_settings().request_timeout_seconds)
                    if skeleton_hit is not None:
                        content, telemetry = skeleton_hit
                    else:
                        # Capture the outgoing stable prefix EXACTLY as it leaves for the provider
                        # (Fix 1): every payload writer has run, so the snapshot is byte-identical
                        # to what the provider caches and the warm probe can replay it verbatim.
                        _capture_warm_prefix_snapshot(payload, optimizations)
                        provider_started = time.perf_counter()
                        content, telemetry, error_code, fallback, selected_alias = await _complete_with_slo_scheduler(
                            session, payload=payload, original_alias=alias, org_id=int(org_id or alias.org_id), request=request, surface=surface, optimizations=optimizations, fallback_enabled=bool(optimizations.get("provider_fallback", True)),
                        )
                        content, telemetry, error_code, fallback, selected_alias = await _resolve_virtual_tool_loop(
                            session,
                            org_id=int(org_id or alias.org_id),
                            payload=payload,
                            request=request,
                            surface=surface,
                            optimizations=optimizations,
                            content=content,
                            telemetry=telemetry,
                            error_code=error_code,
                            fallback=fallback,
                            selected_alias=selected_alias,
                        )
                        optimizations["stage_timings_ms"]["provider_call_ms"] = int((time.perf_counter() - provider_started) * 1000)
                        content, telemetry = await _maybe_self_consistency(
                            request=request,
                            payload=payload,
                            content=content,
                            telemetry=telemetry,
                            optimizations=optimizations,
                            session=session,
                            org_id=int(org_id or alias.org_id),
                            alias=selected_alias or alias,
                        )
            content = _repair_not_retry_content(request, content, telemetry, optimizations)
            if optimizations.get("deterministic_verifier") and optimizations.get("work_graph") and content.strip():
                try:
                    pre_claims = _work_claims_for_response(
                        request=request,
                        optimizations=optimizations,
                        output_content=content,
                        intent_class=str(optimizations.get("intent_class") or _intent_class(request)),
                    )
                    pre_results = _verify_work_claims(
                        request=request,
                        claims=pre_claims,
                        output_content=content,
                        intent_class=str(optimizations.get("intent_class") or _intent_class(request)),
                        output_contract=str(optimizations.get("work_output_contract") or (request.metadata or {}).get("output_contract") or ""),
                    )
                    optimizations["pre_work_claims"] = pre_claims
                    optimizations["pre_verification_results"] = pre_results
                    if bool(optimizations.get("repair_not_retry", True)) and any(not bool(getattr(item, "passed", False)) for item in pre_results):
                        # Deterministic repair ladder (non-streaming only — the answer is not yet sent):
                        # SAFE mechanical fixes (close fences, extract/coerce JSON) selected by the typed
                        # failures, then RE-VERIFY — kept ONLY if the answer now fully passes AND required
                        # terms are preserved. No model call; only ever improves an already-failing
                        # response, so it is strictly never-worse.
                        try:
                            _rintent = str(optimizations.get("intent_class") or _intent_class(request))
                            _rcontract = str(optimizations.get("work_output_contract") or (request.metadata or {}).get("output_contract") or "")
                            _rfailures = [f for r in pre_results if not bool(getattr(r, "passed", False)) for f in (getattr(r, "failures", None) or [])]
                            _repaired, _applied = repair_deterministic(content, _rfailures)
                            if _applied and _repaired != content and _required_terms_preserved(request, _repaired, _rintent):
                                _rclaims = _work_claims_for_response(request=request, optimizations=optimizations, output_content=_repaired, intent_class=_rintent)
                                _rresults = _verify_work_claims(request=request, claims=_rclaims, output_content=_repaired, intent_class=_rintent, output_contract=_rcontract)
                                if _rresults and all(bool(getattr(item, "passed", False)) for item in _rresults):
                                    content = _repaired
                                    pre_claims = _rclaims
                                    pre_results = _rresults
                                    optimizations["pre_work_claims"] = pre_claims
                                    optimizations["pre_verification_results"] = pre_results
                                    optimizations["repair_attempts"] = int(optimizations.get("repair_attempts") or 0) + 1
                                    optimizations["repair_status"] = "repaired_deterministic"
                                    optimizations["repair_cost_usd"] = 0.0
                        except Exception:
                            pass  # repair is best-effort; a failure leaves the original verdict intact
                    if (
                        any(not bool(getattr(item, "passed", False)) for item in pre_results)
                        and bool(optimizations.get("repair_not_retry", True))
                        and not request.stream
                        and not optimizations.get("provider_call_skipped")
                        and (not optimizations.get("salvage_state") or str(optimizations.get("salvage_state")).startswith("skipped_"))
                        and _salvage_policy(optimizations).active
                    ):
                        # Salvage micro-patch (T3): the deterministic ladder could not fix the
                        # failing answer. One bounded verdict+edit call patches it instead of
                        # paying a full retry; kept ONLY when the patched answer re-verifies
                        # completely, with the call booked as extra cost either way.
                        _t3 = await _attempt_salvage(
                            session,
                            org_id=int(org_id or alias.org_id),
                            alias=selected_alias or alias,
                            payload=payload,
                            request=request,
                            optimizations=optimizations,
                            draft=content,
                            draft_source="failed_verification",
                            similarity=None,
                            scope_prefix="repair:",
                        )
                        if _t3 is not None:
                            _t3_content, _t3_tel, _t3_alias = _t3
                            _rintent3 = str(optimizations.get("intent_class") or _intent_class(request))
                            _rcontract3 = str(optimizations.get("work_output_contract") or (request.metadata or {}).get("output_contract") or "")
                            _t3_claims = _work_claims_for_response(request=request, optimizations=optimizations, output_content=_t3_content, intent_class=_rintent3)
                            _t3_results = _verify_work_claims(request=request, claims=_t3_claims, output_content=_t3_content, intent_class=_rintent3, output_contract=_rcontract3)
                            _t3_in = int(usage_count(_t3_tel, "prompt_tokens", "input_tokens", "tokens_in") or 0)
                            _t3_out = int(usage_count(_t3_tel, "completion_tokens", "output_tokens", "tokens_out") or 0)
                            if _t3_results and all(bool(getattr(item, "passed", False)) for item in _t3_results):
                                content = _t3_content
                                pre_claims = _t3_claims
                                pre_results = _t3_results
                                optimizations["pre_work_claims"] = pre_claims
                                optimizations["pre_verification_results"] = pre_results
                                optimizations["repair_attempts"] = int(optimizations.get("repair_attempts") or 0) + 1
                                optimizations["repair_status"] = "repaired_salvage"
                            # Either way the call happened: book it on the extra-cost channel.
                            optimizations["salvage_pending_extra"] = {
                                "tokens_in": _t3_in + int((optimizations.get("salvage_pending_extra") or {}).get("tokens_in") or 0),
                                "tokens_out": _t3_out + int((optimizations.get("salvage_pending_extra") or {}).get("tokens_out") or 0),
                            }
                    optimizations["verification_status"] = "failed" if any(not bool(getattr(item, "passed", False)) for item in pre_results) else "verified" if pre_results else "not_checked"
                except Exception:
                    optimizations["verification_status"] = "error"
            if decision is not None:
                content, telemetry, selected_alias, quality_fallback_used = await _maybe_fallback_to_auto_pair_baseline(
                    session,
                    request=request,
                    decision=decision,
                    selected_alias=selected_alias,
                    payload=payload,
                    content=content,
                    telemetry=telemetry,
                    optimizations=optimizations,
                    org_id=int(org_id or alias.org_id),
                )
                if quality_fallback_used:
                    optimizations["pre_work_claims"] = []
                    optimizations["pre_verification_results"] = []
                    optimizations["verification_status"] = "direct_baseline"
            # Honest accounting for any sunk salvage attempt (T1 reject or T3 micro-patch): fold
            # the attempt's real token spend into this request's extra-cost channel.
            await _merge_salvage_extra_cost(session, alias=selected_alias or alias, telemetry=telemetry, optimizations=optimizations)
            # Same honesty for a REJECTED cascade probe: its stashed spend rides the strong call.
            _merge_cascade_probe_extra_cost(telemetry, optimizations)
            # Store same-alias answers AND verified cascade-accepted answers. A cascade accept is a
            # quality-gated answer from the efficiency alias — refusing to cache it made the
            # orchestrator fight the reuse layer (every repeat re-probed the cheap model). The
            # route-scoped lookup (prompt_hash) serves it back to the strong-aliased repeats. The
            # provider-FALLBACK case (selected alias changed because of an outage) still skips.
            _store_allowed_alias = selected_alias.alias == alias.alias or str(optimizations.get("cascade_state") or "") == "accepted"
            if _store_allowed_alias and not (isinstance(telemetry, dict) and telemetry.get("tool_calls")):
                store_started = time.perf_counter()
                await _store_response_reuse(
                    session,
                    org_id=int(org_id or selected_alias.org_id),
                    alias=selected_alias,
                    model_ref=str(payload.get("model_ref") or ""),
                    adapter_profile=str(payload.get("adapter_profile") or ""),
                    request=request,
                    messages=reuse_messages,
                    content=content,
                    optimizations=optimizations,
                    usage=telemetry,
                    surface=surface,
                )
                optimizations["stage_timings_ms"]["cache_store_ms"] = int((time.perf_counter() - store_started) * 1000)
            else:
                optimizations["response_reuse"] = {
                    **dict(optimizations.get("response_reuse") or {}),
                    "store_status": "skipped",
                    "store_reason": "fallback provider changed",
                }
    except ByteProviderFallbackError as exc:
        status = "error"
        error_code = exc.code
        error_detail = getattr(exc, "provider_message", "") or exc.detail
        error_status = int(getattr(exc, "status", 0) or 0)
        fallback = exc.fallback
        content = "Byte request failed."
        telemetry = {}
    except ByteNativeError as exc:
        status = "error"
        error_code = exc.code
        error_detail = getattr(exc, "provider_message", "") or exc.detail
        error_status = int(getattr(exc, "status", 0) or 0)
        content = "Byte request failed."
        telemetry = {}
    except (ValueError, LookupError):
        # A client input / resolution error (bad request shape, unresolved model). These are
        # 4xx, not "provider unavailable": let them propagate so the endpoint returns the right
        # status (ValueError -> 400, the model LookupError -> 404) instead of a misleading 503.
        raise
    except (asyncio.CancelledError, KeyboardInterrupt, SystemExit):
        # Never swallow cancellation/shutdown as a provider error.
        raise
    except Exception as exc:
        # A genuinely unexpected failure (a bug, not a provider outage). Transport/connection
        # failures already arrive as ByteNativeError above, so relabelling everything here as
        # BYTE_NATIVE_UNAVAILABLE (503, "try again") hid real 500s. Surface it as an internal
        # error (500) with the message preserved so it is detectable, not masked as transient.
        status = "error"
        error_code = "BYTE_INTERNAL_ERROR"
        error_detail = str(exc)[:300]
        content = "Byte request failed."
    output_contract = optimizations.get("output_compiler_contract")
    if output_contract is not None and status == "ok" and content.strip():
        try:
            content = _structured_output_answer(content, output_contract, telemetry, optimizations)
            # allow_compaction comes from the learned output-compiler decision (shadow=True == today,
            # active can back OFF). Absent (mode off / no model) -> True, byte-for-byte today.
            content, expansion_info = expand_compiled_output(
                content, output_contract, bool(optimizations.get("output_compiler_allow_compaction", True))
            )
            optimizations["output_contract_tokens_saved"] = int(expansion_info.get("tokens_saved") or 0)
            optimizations["output_compiler_metrics"] = output_compiler_metrics(output_contract, expansion_info)
        except Exception:
            optimizations["output_contract_tokens_saved"] = 0
    latency_ms = int((time.perf_counter() - started) * 1000)
    # On an error there is no billable output: the placeholder "Byte request failed." must not be
    # counted as generated tokens (that estimate flipped the errored-request zero-bill guard off and
    # billed a failed 5xx). Real output tokens always come from telemetry on the success path.
    tokens_out = usage_count(telemetry, "completion_tokens", "output_tokens", "tokens_out") or (approx_tokens(content) if status == "ok" else 0)
    _sentinel_observe_turn(
        optimizations.pop("_sentinel_state", None),
        messages=optimizations.get("response_reuse_lookup_messages") if isinstance(optimizations.get("response_reuse_lookup_messages"), list) else [],
        telemetry=telemetry,
        optimizations=optimizations,
    )
    if status == "ok":
        with contextlib.suppress(Exception):
            await _futures_after_response(
                session,
                org_id=int(org_id or alias.org_id),
                alias_name=selected_alias.alias,
                request=request,
                payload=payload,
                content=content,
                optimizations=optimizations,
            )
    metrics = await _record_chat_metrics(
        session,
        request=request,
        requested_model=requested_model,
        alias=selected_alias,
        decision=decision,
        surface=surface,
        latency_ms=latency_ms,
        tokens_out=tokens_out,
        status=status,
        error_code=error_code,
        compression=compression,
        kv_cache=kv_cache,
        usage=telemetry,
        org_id=org_id,
        fallback=fallback,
        optimizations=optimizations,
        output_content=content,
        error_detail=error_detail,
        error_status=error_status,
    )
    if isinstance(telemetry, dict) and telemetry.get("tool_calls"):
        metrics["tool_calls"] = list(telemetry.get("tool_calls") or [])
    return content, metrics


_MCP_CLIENT: McpClient | None = None


def _shared_mcp_client() -> McpClient:
    global _MCP_CLIENT
    if _MCP_CLIENT is None:
        _MCP_CLIENT = McpClient()
    return _MCP_CLIENT


async def _load_mcp_servers(session: AsyncSession, org_id: int) -> list[McpServer]:
    rows = (await session.execute(select(ByteMcpServer).where(ByteMcpServer.org_id == org_id, ByteMcpServer.enabled.is_(True)))).scalars().all()
    servers: list[McpServer] = []
    for row in rows:
        headers: dict[str, str] = {}
        if row.headers_cipher:
            try:
                headers = json.loads(decrypt_text(row.headers_cipher))
            except Exception:
                headers = {}
        servers.append(McpServer(name=row.name, url=row.url, headers=headers))
    return servers


async def maybe_run_agentic(session: AsyncSession, request: ChatRequest, surface: str, org_id: int) -> tuple[str, dict[str, Any]] | None:
    """Flag-gated agentic path. When agentic exec + MCP are enabled and the org has MCP
    servers, host those servers' tools, let the model call them, execute the calls (parallel
    within a turn), and loop to a final answer. Returns None to fall through to normal
    passthrough — so a normal request never touches this path."""
    settings = get_settings()
    if not (settings.agentic_exec_enabled and settings.mcp_aware_enabled):
        return None
    servers = await _load_mcp_servers(session, org_id)
    if not servers:
        return None
    manager = McpManager(_shared_mcp_client(), servers, org_id=org_id)
    try:
        mcp_tools = await manager.aggregate_tools()
    except Exception:
        return None
    if not mcp_tools:
        return None
    merged_tools = list(request.tools or []) + mcp_tools
    captured: dict[str, Any] = {}

    # Tool-cache bridge for the agentic loop (org-scoped, behind never-worse gates). The annotations a
    # tool advertised (carried as x_byte_annotations on the OpenAI-shaped function) drive cacheability;
    # a curated ByteToolPolicy override wins via _agentic_tool_policy. With nothing cacheable the bridge
    # is a pure passthrough (engine functions no-op off the allowlist), so this is never-worse.
    from byte_tool_cache.engine import (
        is_cacheable_tool as _is_cacheable_tool,
    )
    from byte_tool_cache.engine import (
        lookup_tool_result as _lookup_tool_result,
    )
    from byte_tool_cache.engine import (
        record_tool_cost as _record_tool_cost,
    )
    from byte_tool_cache.engine import (
        record_tool_result as _record_tool_result,
    )
    annotations_by_tool: dict[str, Any] = {}
    for _tool in merged_tools:
        fn = _tool.get("function") if isinstance(_tool, dict) and isinstance(_tool.get("function"), dict) else None
        if fn and fn.get("name") and isinstance(fn.get("x_byte_annotations"), dict):
            annotations_by_tool[str(fn["name"])] = fn["x_byte_annotations"]
    bind_enabled = (
        settings.tool_cache_bind_enabled
        and bool(getattr(await ensure_optimization_settings(session, org_id), "tool_cache_bind_enabled", True))
    )
    policy_cache: dict[str, dict[str, Any] | None] = {}

    async def _agentic_policy_for(name: str) -> dict[str, Any] | None:
        if name not in policy_cache:
            policy_cache[name] = await _load_tool_policy(session, org_id, name)
        return policy_cache[name]

    def _agentic_tool_policy(name: str) -> bool | None:
        # is_cacheable_tool's per-tool override: True/False decides outright, None defers to the
        # engine's annotation + allowlist resolution. Cold start (no policy) returns None == today.
        policy = policy_cache.get(name)
        if isinstance(policy, dict) and "cacheable" in policy:
            return bool(policy["cacheable"])
        return None

    def tool_cache_get(name: str, arguments: dict[str, Any]) -> Any:
        if not bind_enabled:
            return None
        annotations = annotations_by_tool.get(name)
        if not _is_cacheable_tool(name, annotations, _agentic_tool_policy(name)):
            return None
        hit = _lookup_tool_result(name, arguments, org_id=org_id)
        return hit.result if hit is not None else None

    def tool_cache_put(name: str, arguments: dict[str, Any], result: Any, latency_ms: float) -> None:
        if not bind_enabled:
            return
        annotations = annotations_by_tool.get(name)
        if not _is_cacheable_tool(name, annotations, _agentic_tool_policy(name)):
            return
        _record_tool_result(name, arguments, result, org_id=org_id)
        _record_tool_cost(org_id, name, float(latency_ms or 0.0))

    def tool_policy(name: str) -> bool:
        annotations = annotations_by_tool.get(name)
        return bool(_is_cacheable_tool(name, annotations, _agentic_tool_policy(name)))

    # Turn-level run RECORDER (F-proof). Opened ONCE here at the outermost agentic-session level
    # (a nested execute_chat sees the same active recorder via the contextvar and opens no second
    # bundle); on by default, per-org opt-out + env ceiling enforced inside open_session_recorder.
    # Recording is non-perturbing: a turn is buffered in memory and flushed once the session closes.
    recorder = await byte_recorder.open_session_recorder(
        session, org_id, session_id=str((request.metadata or {}).get("session_id") or ""), label="agentic"
    )

    async def model_call(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        turn = ChatRequest(
            model=request.model,
            messages=[ByteMessage(**message) for message in messages],
            tools=tools,
            tool_choice=request.tool_choice,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            metadata=request.metadata or {},
        )
        # Open a recorded turn BEFORE the model call so its I/O is captured; the recorder is the
        # outermost session's, so each loop turn becomes one turn in the SAME bundle.
        if recorder is not None:
            recorder.begin_turn({"model": turn.model, "messages": messages, "tools": tools, "tool_choice": request.tool_choice, "metadata": request.metadata or {}})
        content, metrics = await execute_chat(session, turn, surface, org_id=org_id)
        captured["metrics"] = metrics
        tool_calls = metrics.get("tool_calls") or []
        if recorder is not None:
            # Stamp the turn output (correlated by the request_id the gateway minted -- the de-dup key
            # so the execute_chat recursion can never double-record) but keep the turn open so the tool
            # calls it requested attach their results to THIS turn. Best-effort; never fail the turn.
            with contextlib.suppress(Exception):
                recorder.set_turn_output(
                    request_id=int(metrics.get("request_id") or 0),
                    response_text=content,
                    tool_calls=list(tool_calls),
                    finish_reason=str(metrics.get("finish_reason") or ""),
                    cost_usd=float(metrics.get("cost_usd") or 0.0),
                    latency_ms=int(metrics.get("latency_ms") or 0),
                )
        return {"content": content, "tool_calls": tool_calls}

    async def tool_exec(name: str, arguments: dict[str, Any]) -> str:
        # Warm the per-tool policy cache before the loop consults the sync policy/cache callbacks.
        await _agentic_policy_for(name)
        if McpManager.is_mcp_tool(name):
            result = await manager.call(name, arguments, org_id=org_id)
        else:
            result = f"Byte does not host a tool named '{name}'."
        # Capture the tool observation for the PINNED environment a run-diff replays (best-effort).
        if recorder is not None:
            with contextlib.suppress(Exception):
                recorder.record_tool_result(name=name, arguments=arguments, result=str(result), ok=True, cached=False)
        return result

    # Pre-warm the policy cache for every advertised tool so the synchronous cache/policy callbacks the
    # loop calls (before tool_exec) see the curated override on the first turn too.
    for _tool in merged_tools:
        fn = _tool.get("function") if isinstance(_tool, dict) and isinstance(_tool.get("function"), dict) else None
        if fn and fn.get("name"):
            await _agentic_policy_for(str(fn["name"]))

    base_messages = [message.model_dump(exclude_none=True) for message in request.messages]
    try:
        result = await run_agentic_loop(
            messages=base_messages,
            tools=merged_tools,
            model_call=model_call,
            tool_exec=tool_exec,
            max_iterations=settings.agentic_max_iterations,
            tool_cache_get=tool_cache_get if bind_enabled else None,
            tool_cache_put=tool_cache_put if bind_enabled else None,
            tool_policy=tool_policy,
        )
    finally:
        # Flush the recorded bundle AFTER the session closes (off the token path) and always clear the
        # active recorder. The whole tee is best-effort: a recorder failure never fails the request.
        if recorder is not None:
            with contextlib.suppress(Exception):
                recorder.finalize()
                await byte_recorder.persist_bundle(session, recorder, status="complete")
            byte_recorder.close_active_recorder()
    metrics = dict(captured.get("metrics") or {})
    metrics.pop("tool_calls", None)  # final answer — tool calls were already executed
    metrics["agentic"] = {"iterations": result.iterations, "tool_calls_executed": result.tool_calls_executed, "transcript": result.transcript}
    metrics["run_bundle_id"] = recorder.bundle_id if recorder is not None else ""
    return result.content, metrics


async def _stream_coalescing_join(key: str, enabled: bool) -> tuple[bool, asyncio.Queue[dict[str, Any]] | None, int]:
    if not enabled:
        return True, None, 0
    async with _SLO_LOCK:
        entry = _STREAM_INFLIGHT.get(key)
        if entry is None or bool(entry.get("committed")):
            _STREAM_INFLIGHT[key] = {"queues": [], "committed": False, "subscribers": 0, "started_at": time.perf_counter()}
            return True, None, 0
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        queues = entry.setdefault("queues", [])
        queues.append(queue)
        entry["subscribers"] = int(entry.get("subscribers") or 0) + 1
        return False, queue, int(entry.get("subscribers") or 0)

async def _stream_coalescing_publish(key: str, payload: dict[str, Any], *, committed: bool = False, final: bool = False) -> None:
    async with _SLO_LOCK:
        entry = _STREAM_INFLIGHT.get(key)
        if entry is None:
            return
        if committed:
            entry["committed"] = True
        queues = list(entry.get("queues") or [])
        if final:
            _STREAM_INFLIGHT.pop(key, None)
    for queue in queues:
        await queue.put(payload)

async def _stream_coalescing_fail(key: str, error_code: str) -> None:
    await _stream_coalescing_publish(key, {"type": "error", "error": error_code}, final=True)

async def execute_chat_stream_events(session: AsyncSession, request: ChatRequest, surface: str = "byte_stream", org_id: int | None = None) -> AsyncIterator[dict[str, Any]]:
    decision = None
    requested_model = request.model
    alias: ByteAlias | None = None
    selected_alias: ByteAlias | None = None
    compression: dict[str, Any] = {}
    kv_cache: dict[str, Any] = {}
    optimizations: dict[str, Any] = {}
    telemetry: dict[str, Any] = {}
    fallback: dict[str, Any] = {"attempts": 0, "alias": "", "reason": "", "status": "not_used"}
    content_parts: list[str] = []
    tool_call_seen = False
    _si_state: InterceptorState | None = None
    started = time.perf_counter()
    first_delta_at: float | None = None
    status = "ok"
    error_code = ""
    error_detail = ""
    error_status = 0
    # True only when the stream body ran to its natural end. A client disconnect (GeneratorExit /
    # CancelledError) or an abrupt teardown skips straight to the finally with this still False, so
    # the partial output can be billed under the cancelled SKU instead of as a complete answer.
    _stream_completed = False
    try:
        prepare_started = time.perf_counter()
        decision, requested_model, alias, payload, compression, kv_cache, optimizations = await prepare_chat_payload(session, request, surface, org_id=org_id)
        payload["byte_vision_images"] = optimizations.get("byte_vision_images") or []
        optimizations["stage_timings_ms"] = {
            **dict(optimizations.get("stage_timings_ms") or {}),
            "planning_ms": int((time.perf_counter() - prepare_started) * 1000),
        }
        payload["stream"] = True
        optimizations["provider_payload_compiler_metrics"] = _provider_payload_compiler_metrics(
            payload,
            stream=True,
            enabled=bool(optimizations.get("provider_payload_compiler", True)),
        )
        optimizations["slo_metrics"] = {
            "status": "active" if bool(optimizations.get("gateway_slo_scheduler", True)) else "disabled",
            "class": _slo_class_for_request(surface, request),
            "queue_wait_ms": 0,
            "coalesced_requests": 0,
        }
        selected_alias = alias
        cache_started = time.perf_counter()
        reuse_messages = optimizations.get("response_reuse_lookup_messages")
        if not isinstance(reuse_messages, list):
            reuse_messages = payload.get("messages") if isinstance(payload.get("messages"), list) else []
        reuse = await _lookup_response_reuse(
            session,
            org_id=int(org_id or alias.org_id),
            alias=alias,
            model_ref=str(payload.get("model_ref") or ""),
            adapter_profile=str(payload.get("adapter_profile") or ""),
            request=request,
            messages=reuse_messages,
            optimizations=optimizations,
            surface=surface,
        )
        optimizations["stage_timings_ms"]["cache_lookup_ms"] = int((time.perf_counter() - cache_started) * 1000)
        optimizations["response_reuse"] = reuse
        salvage_burst: tuple[str, dict[str, Any]] | None = None
        if reuse.get("status") == "salvage_candidate":
            # Stream Transplant, burst mode (commit horizon = 0): the short verdict call runs
            # first, then the verified/patched draft streams at full speed -- the stream finishes
            # in O(patch) instead of O(answer-decode) time. Any failure falls through to the
            # ordinary live stream below.
            salvage_started = time.perf_counter()
            salvage_burst = await _attempt_salvage(
                session,
                org_id=int(org_id or alias.org_id),
                alias=alias,
                payload={key: value for key, value in payload.items() if key != "stream"},
                request=request,
                optimizations=optimizations,
                draft=str(reuse.get("content") or ""),
                draft_source=str(reuse.get("draft_source") or "semantic_gray_zone"),
                similarity=float(reuse.get("similarity") or 0.0),
                semantic_veto=bool(reuse.get("semantic_veto")),
            )
            optimizations["stage_timings_ms"]["salvage_ms"] = int((time.perf_counter() - salvage_started) * 1000)
        if reuse.get("status") == "hit":
            cached_content = str(reuse.get("content") or "")
            telemetry.update(
                {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "tokens_in": 0,
                    "tokens_out": 0,
                    "provider_call_skipped": True,
                    "byte_cached_prompt_tokens": int(reuse.get("prompt_tokens") or 0),
                    "byte_cached_output_tokens": int(reuse.get("completion_tokens") or approx_tokens(cached_content)),
                    "cached_tokens": int(reuse.get("prompt_tokens") or 0),
                    "cache_savings_source": "response_cache",
                }
            )
            optimizations["provider_call_skipped"] = True
            optimizations["input_tokens_removed"] = int(reuse.get("prompt_tokens") or 0)
            optimizations["output_tokens_avoided"] = int(reuse.get("completion_tokens") or approx_tokens(cached_content))
            optimizations["decision_reason"] = str(reuse.get("reason") or "response reuse")
            if str(reuse.get("kind") or "") in {"exact", "semantic", "route_exact", "session_exact"}:
                optimizations["triad_mode"] = "full_reuse"
                optimizations["triad_reason"] = str(reuse.get("reason") or "verified response reuse")
            elif str(reuse.get("kind") or "") == "section":
                optimizations["triad_mode"] = "section_reuse"
                optimizations["triad_reason"] = str(reuse.get("reason") or "verified section reuse")
            first_delta_at = time.perf_counter()
            for index in range(0, len(cached_content), 96):
                delta = cached_content[index : index + 96]
                content_parts.append(delta)
                yield {"done": False, "delta": delta}
        elif salvage_burst is not None:
            salvaged_content, salvage_telemetry, selected_alias = salvage_burst
            telemetry.update(salvage_telemetry)
            first_delta_at = time.perf_counter()
            for index in range(0, len(salvaged_content), 96):
                delta = salvaged_content[index : index + 96]
                content_parts.append(delta)
                yield {"done": False, "delta": delta}
        else:
            stream_key = _slo_coalesce_key(org_id=int(org_id or alias.org_id), alias=alias, payload=payload, request=request, surface=surface)
            provider_started = time.perf_counter()
            is_leader, stream_queue, subscriber_count = await _stream_coalescing_join(stream_key, bool(optimizations.get("gateway_slo_scheduler", True)) and bool(optimizations.get("streaming_coalescing", True)))
            if not is_leader and stream_queue is not None:
                wait_started = time.perf_counter()
                prompt_tokens = sum(approx_tokens(_message_text_for_core(item)) for item in payload.get("messages", []) if isinstance(item, dict))
                while True:
                    item = await stream_queue.get()
                    item_type = str(item.get("type") or "")
                    if item_type == "delta":
                        delta = str(item.get("delta") or "")
                        if delta:
                            first_delta_at = first_delta_at or time.perf_counter()
                            content_parts.append(delta)
                            yield {"done": False, "delta": delta}
                    elif item_type == "tool_calls":
                        tool_call_seen = True
                        first_delta_at = first_delta_at or time.perf_counter()
                        yield {"done": False, "tool_calls": item.get("tool_calls") or []}
                    elif item_type == "final":
                        telemetry.update(dict(item.get("telemetry") or {}))
                        error_code = str(item.get("error_code") or "")
                        fallback = dict(item.get("fallback") or fallback)
                        selected_alias = await _alias_for_optional_fallback(session, str(item.get("selected_alias") or ""), int(org_id or alias.org_id), alias)
                        queue_wait_ms = int((time.perf_counter() - wait_started) * 1000)
                        optimizations["provider_call_skipped"] = True
                        optimizations["input_tokens_removed"] = prompt_tokens
                        optimizations["output_tokens_avoided"] = approx_tokens("".join(content_parts))
                        optimizations["triad_mode"] = "full_reuse"
                        optimizations["triad_reason"] = "streaming SLO coalesced duplicate request"
                        optimizations["response_reuse"] = {
                            **dict(optimizations.get("response_reuse") or {}),
                            "status": "hit",
                            "kind": "stream_coalesced",
                            "reason": "streaming SLO coalesced duplicate request",
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": approx_tokens("".join(content_parts)),
                            # Per-event first serve (each follower avoids its own call once; D3).
                            "reuse_count": 1,
                        }
                        optimizations["slo_metrics"] = {
                            "status": "stream_coalesced",
                            "stream_status": "coalesced",
                            "class": _slo_class_for_request(surface, request),
                            "queue_wait_ms": queue_wait_ms,
                            "coalesced_requests": 1,
                            "stream_subscribers": max(1, subscriber_count),
                        }
                        break
                    elif item_type == "error":
                        status = "error"
                        error_code = str(item.get("error") or "BYTE_NATIVE_UNAVAILABLE")
                        break
                optimizations["stage_timings_ms"]["provider_call_ms"] = 0
            else:
                # Capture the outgoing stable prefix EXACTLY as it leaves for the provider (Fix 1)
                # -- mirror of the non-streaming call site, right before the stream is opened.
                _capture_warm_prefix_snapshot(payload, optimizations)
                attempts: list[tuple[dict[str, Any], ByteAlias, str]] = [(payload, alias, "")]
                index = 0
                try:
                    while index < len(attempts):
                        current_payload, current_alias, current_fallback_alias = attempts[index]
                        emitted = False
                        if current_fallback_alias:
                            fallback["attempts"] = int(fallback["attempts"]) + 1
                            fallback["alias"] = current_fallback_alias
                        try:
                            _si_state = _create_stream_interceptor(optimizations)
                            _si_state.max_lookahead = get_settings().stream_interceptor_lookahead_k
                            _si_redact = get_settings().stream_interceptor_redact == "active"
                            # BYTE-4 runtime carve-out (the actual fix): on an agentic tool turn the
                            # model may stream leading assistant TEXT and THEN a tool_calls block. That
                            # leading text can trip should_terminate (filler / json_root_closed /
                            # code-fence / repetition), and the resulting break tears down the upstream
                            # via the enclosing aclosing() BEFORE the tool-call block is emitted, so the
                            # tool call is dropped or clipped (opencode's "Missing key [newString]").
                            # Suppress ONLY the termination by raising min_content_chars beyond reach
                            # (identical to stream_interceptor_enabled=off): feed_token then never sets
                            # should_terminate, so the stream runs to its natural end and the tool-call
                            # block always arrives intact. Text redaction + lookahead shaping
                            # (shape_pending / _si_redact) stay fully active -- only the cancel is
                            # suppressed. tool_choice "none" / a forced single tool keep full behaviour
                            # (see _is_agentic_tool_payload).
                            if _is_agentic_tool_payload(current_payload):
                                _si_state.min_content_chars = 2**31
                                optimizations["stream_interceptor_agentic_carve_out"] = True
                            # Wrap the provider generator so closing it (early-stop cancel) cleanly tears
                            # down the underlying httpx stream via native_adapters.stream's `async with`.
                            async with contextlib.aclosing(native_stream(current_payload, get_settings().request_timeout_seconds)) as upstream:
                                async for event in upstream:
                                    if event.usage:
                                        telemetry.update(event.usage)
                                    if event.finish_reason:
                                        telemetry["finish_reason"] = event.finish_reason
                                    if getattr(event, "tool_calls", None):
                                        emitted = True
                                        tool_call_seen = True
                                        first_delta_at = first_delta_at or time.perf_counter()
                                        await _stream_coalescing_publish(stream_key, {"type": "tool_calls", "tool_calls": event.tool_calls}, committed=True)
                                        yield {"done": False, "tool_calls": event.tool_calls}
                                    if event.delta:
                                        first_delta_at = first_delta_at or time.perf_counter()
                                        # Inspect this token BEFORE releasing any buffered piece, then emit
                                        # only the pieces the bounded lookahead window now confirms are safe.
                                        # At k=0 shape_pending returns [event.delta], so this is byte-identical.
                                        sig = feed_token(_si_state, event.delta)
                                        for piece in shape_pending(_si_state, event.delta, sig, redact=_si_redact):
                                            emitted = True
                                            content_parts.append(piece)
                                            await _stream_coalescing_publish(stream_key, {"type": "delta", "delta": piece}, committed=True)
                                            yield {"done": False, "delta": piece}
                                        if sig.should_terminate:
                                            for piece in flush_pending(_si_state, redact=_si_redact):
                                                emitted = True
                                                content_parts.append(piece)
                                                await _stream_coalescing_publish(stream_key, {"type": "delta", "delta": piece}, committed=True)
                                                yield {"done": False, "delta": piece}
                                            # Break out: the enclosing contextlib.aclosing() then calls
                                            # aclose() on the provider generator, which deterministically
                                            # tears down the underlying httpx stream (so the cut tokens are
                                            # never generated or billed). Calling aclose() here -- while we
                                            # are still suspended inside `async for upstream` -- would raise
                                            # "generator already running", so we let the context manager do
                                            # it on exit. When cancel is enabled we mark the close as
                                            # confirmed so confirmed_tokens_saved is credited; with cancel
                                            # off the stream still closes on break (today's behavior) but we
                                            # do not claim the savings.
                                            if get_settings().stream_interceptor_cancel:
                                                _si_state.provider_stream_closed = True
                                            # Gateway-side truncation (B10): the provider stream is
                                            # torn down before its usage frame, so unless a count
                                            # already arrived, bill the PARTIAL output actually
                                            # generated under the cancelled SKU (the old path left
                                            # cancelled_output_tokens unwritten everywhere, making
                                            # the meter's cancelled branch unreachable).
                                            if not usage_count(telemetry, "completion_tokens", "output_tokens", "tokens_out"):
                                                optimizations["cancelled_output_tokens"] = approx_tokens("".join(content_parts))
                                            break
                                # End-of-stream flush: when the upstream ends NATURALLY (no
                                # should_terminate break), any tokens still held in the bounded lookahead
                                # window must still be emitted -- otherwise the last k tokens of every
                                # clean stream are silently dropped. (At k=0 the window is always empty, so
                                # this is a no-op and byte-identical.) After a terminate-break the window
                                # was already drained above, so flush_pending here returns []. This also
                                # closes the BYTE-4 case: a tool turn suppresses termination, so leading
                                # text held in the window is released here instead of being lost.
                                for piece in flush_pending(_si_state, redact=_si_redact):
                                    emitted = True
                                    content_parts.append(piece)
                                    await _stream_coalescing_publish(stream_key, {"type": "delta", "delta": piece}, committed=True)
                                    yield {"done": False, "delta": piece}
                            if not emitted:
                                repaired = await native_complete({**current_payload, "stream": False, "byte_gateway_url": ""}, get_settings().request_timeout_seconds)
                                if repaired.usage:
                                    telemetry.update(repaired.usage)
                                if repaired.finish_reason:
                                    telemetry["finish_reason"] = repaired.finish_reason
                                if str(repaired.content or "").strip():
                                    emitted = True
                                    if first_delta_at is None:
                                        first_delta_at = time.perf_counter()
                                    content_parts.append(repaired.content)
                                    await _stream_coalescing_publish(stream_key, {"type": "delta", "delta": repaired.content}, committed=True)
                                    yield {"done": False, "delta": repaired.content}
                                else:
                                    raise ByteNativeError("BYTE_NATIVE_EMPTY_RESPONSE")
                            selected_alias = current_alias
                            if current_fallback_alias:
                                fallback["status"] = "used"
                            break
                        except ByteNativeError as exc:
                            if emitted or not _provider_retryable(exc.code):
                                if current_fallback_alias:
                                    fallback["status"] = "blocked" if not _provider_retryable(exc.code) else "failed_after_output"
                                raise
                            if not bool(optimizations.get("provider_fallback", True)):
                                raise
                            if not fallback["reason"]:
                                fallback["reason"] = exc.code
                            if index == 0 and bool(optimizations.get("provider_fallback", True)):
                                for _profile, config in await _ready_provider_fallbacks(session, int(org_id or alias.org_id), alias.alias, failed_endpoint_url=str(payload.get("endpoint_url") or "")):
                                    fallback_alias = str(config["alias"])
                                    resolved_alias = await _alias_for_optional_fallback(session, fallback_alias, int(org_id or alias.org_id), alias, fallback)
                                    attempts.append((_fallback_payload(payload, config), resolved_alias, fallback_alias))
                            if index + 1 >= len(attempts):
                                fallback["status"] = "failed" if fallback["attempts"] else "unavailable"
                                raise ByteProviderFallbackError(exc, fallback) from exc
                            index += 1
                    optimizations["stage_timings_ms"]["provider_call_ms"] = int((time.perf_counter() - provider_started) * 1000)
                    async with _SLO_LOCK:
                        entry = _STREAM_INFLIGHT.get(stream_key) or {}
                        leader_subscribers = int(entry.get("subscribers") or 0)
                    if leader_subscribers:
                        optimizations["slo_metrics"] = {
                            **dict(optimizations.get("slo_metrics") or {}),
                            "stream_status": "leader",
                            "stream_subscribers": leader_subscribers,
                            "coalesced_requests": max(int((optimizations.get("slo_metrics") or {}).get("coalesced_requests") or 0), leader_subscribers),
                        }
                    await _stream_coalescing_publish(
                        stream_key,
                        {
                            "type": "final",
                            "telemetry": telemetry,
                            "error_code": error_code,
                            "fallback": fallback,
                            "selected_alias": (selected_alias or alias).alias,
                        },
                        final=True,
                    )
                except Exception:
                    await _stream_coalescing_fail(stream_key, "BYTE_NATIVE_UNAVAILABLE")
                    raise
            streamed_content = "".join(content_parts)
            if optimizations.get("deterministic_verifier") and optimizations.get("work_graph") and streamed_content.strip():
                try:
                    pre_claims = _work_claims_for_response(
                        request=request,
                        optimizations=optimizations,
                        output_content=streamed_content,
                        intent_class=str(optimizations.get("intent_class") or _intent_class(request)),
                    )
                    pre_results = _verify_work_claims(
                        request=request,
                        claims=pre_claims,
                        output_content=streamed_content,
                        intent_class=str(optimizations.get("intent_class") or _intent_class(request)),
                        output_contract=str(optimizations.get("work_output_contract") or (request.metadata or {}).get("output_contract") or ""),
                    )
                    optimizations["pre_work_claims"] = pre_claims
                    optimizations["pre_verification_results"] = pre_results
                    optimizations["verification_status"] = "failed" if any(not bool(getattr(item, "passed", False)) for item in pre_results) else "verified" if pre_results else "not_checked"
                except Exception:
                    optimizations["verification_status"] = "error"
            if (selected_alias or alias).alias == alias.alias and not tool_call_seen:
                store_started = time.perf_counter()
                await _store_response_reuse(
                    session,
                    org_id=int(org_id or (selected_alias or alias).org_id),
                    alias=selected_alias or alias,
                    model_ref=str(payload.get("model_ref") or ""),
                    adapter_profile=str(payload.get("adapter_profile") or ""),
                    request=request,
                    messages=reuse_messages,
                    content="".join(content_parts),
                    optimizations=optimizations,
                    usage=telemetry,
                    surface=surface,
                )
                optimizations["stage_timings_ms"]["cache_store_ms"] = int((time.perf_counter() - store_started) * 1000)
            else:
                optimizations["response_reuse"] = {
                    **dict(optimizations.get("response_reuse") or {}),
                    "store_status": "skipped",
                    "store_reason": "fallback provider changed",
                }
        _stream_completed = True
    except LookupError as exc:
        status = "error"
        error_code = str(exc) or "BYTE_ALIAS_NOT_CONFIGURED"
        yield {"done": False, "error": error_code}
    except ByteProviderFallbackError as exc:
        status = "error"
        error_code = exc.code
        error_detail = getattr(exc, "provider_message", "") or exc.detail
        error_status = int(getattr(exc, "status", 0) or 0)
        fallback = exc.fallback
        yield {"done": False, "error": error_code, "error_detail": error_detail, "error_status": error_status}
    except ByteNativeError as exc:
        status = "error"
        error_code = exc.code
        error_detail = getattr(exc, "provider_message", "") or exc.detail
        error_status = int(getattr(exc, "status", 0) or 0)
        yield {"done": False, "error": error_code, "error_detail": error_detail, "error_status": error_status}
    except Exception:
        status = "error"
        error_code = "BYTE_NATIVE_UNAVAILABLE"
        yield {"done": False, "error": error_code}
    finally:
        metrics: dict[str, Any] = {
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "tokens_in": 0,
            "tokens_out": 0,
            "cost_usd": 0.0,
            "raw_cost_usd": 0.0,
            "byte_cost_usd": 0.0,
            "savings_usd": 0.0,
            "status": status,
            "error_code": error_code,
            "error_detail": str(error_detail or "")[:500],
            "error_status": int(error_status or 0),
            "ttft_ms": int((first_delta_at - started) * 1000) if first_delta_at is not None else 0,
        }
        if selected_alias is not None:
            content = "".join(content_parts)
            output_contract = optimizations.get("output_compiler_contract")
            if output_contract is not None and status == "ok" and content.strip():
                try:
                    # Streaming twin: bytes already streamed to the client, so this only RECORDS the
                    # would-be savings. Pass the same learned allow_compaction (shadow=True == today) so
                    # the recorded metric matches the non-stream path; active honours the back-off.
                    _, expansion_info = expand_compiled_output(
                        content, output_contract, bool(optimizations.get("output_compiler_allow_compaction", True))
                    )
                    optimizations["output_contract_tokens_saved"] = int(expansion_info.get("tokens_saved") or 0)
                    optimizations["output_compiler_metrics"] = output_compiler_metrics(output_contract, expansion_info)
                    # Streaming twin: the bytes already reached the client, so we cannot mutate (repair)
                    # the answer here -- record the compliance verdict for telemetry only. Verification is
                    # read-only, so it is strictly never-worse (no payload change on the live stream).
                    if isinstance(getattr(output_contract, "schema", None), dict) and output_contract.schema:
                        with contextlib.suppress(Exception):
                            optimizations["output_contract_compliance"] = {
                                "enforcement": str(getattr(output_contract, "enforcement", "prompt") or "prompt"),
                                "streaming": True,
                                **{k: bool(v) for k, v in verify_contract_compliance(content, output_contract).items() if k in ("valid_json", "contract_compliant")},
                            }
                except Exception:
                    optimizations["output_contract_tokens_saved"] = 0
            # Honest partial-output billing (B9/B10). The provider generated and billed every token
            # in content_parts even when no final usage frame arrived; two truncation shapes:
            #   * stream-then-ERROR: the old path billed 0 because tokens_out only counted on
            #     status=="ok" — the partial output now bills as cancelled via approx over the
            #     joined parts;
            #   * client DISCONNECT / abrupt teardown (the try body never completed): the partials
            #     bill under the cancelled SKU instead of masquerading as a complete answer.
            # Only when the provider reported no completion count (a reported count wins), never on
            # a skipped provider call, and never overwriting an upstream stamp.
            _reported_out = usage_count(telemetry, "completion_tokens", "output_tokens", "tokens_out")
            _partial_truncated = (status != "ok") or not _stream_completed
            if (
                _partial_truncated
                and content.strip()
                and not _reported_out
                and not bool(optimizations.get("provider_call_skipped"))
                and int(optimizations.get("cancelled_output_tokens") or 0) <= 0
            ):
                optimizations["cancelled_output_tokens"] = approx_tokens(content)
            # On an error there is no billable output: do not count the placeholder failure text as
            # generated tokens (it would bill a failed stream). Real tokens come from telemetry.
            tokens_out = usage_count(telemetry, "completion_tokens", "output_tokens", "tokens_out") or (approx_tokens(content) if status == "ok" else 0)
            _record_stream_interceptor(optimizations, _si_state, tokens_out)
            if selected_alias is not None:
                await _merge_salvage_extra_cost(session, alias=selected_alias, telemetry=telemetry, optimizations=optimizations)
            _sentinel_observe_turn(
                optimizations.pop("_sentinel_state", None),
                messages=optimizations.get("response_reuse_lookup_messages") if isinstance(optimizations.get("response_reuse_lookup_messages"), list) else [],
                telemetry=telemetry,
                optimizations=optimizations,
            )
            # Shield the terminal write: if the client already disconnected, the request
            # task is being cancelled — letting the DB write be cancelled mid-flight corrupts
            # the aiosqlite connection (SQLAlchemy then logs "Exception terminating
            # connection"). Shielding lets it commit atomically; suppress on a true abort so
            # teardown never crashes (metrics keep their best-effort default).
            with contextlib.suppress(asyncio.CancelledError, Exception):
                metrics = await asyncio.shield(_record_chat_metrics(
                    session,
                    request=request,
                    requested_model=requested_model,
                    alias=selected_alias,
                    decision=decision,
                    surface=surface,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    tokens_out=tokens_out,
                    status=status,
                    error_code=error_code,
                    compression=compression,
                    kv_cache=kv_cache,
                    usage=telemetry,
                    org_id=org_id,
                    ttft_ms=int((first_delta_at - started) * 1000) if first_delta_at is not None else 0,
                    fallback=fallback,
                    optimizations=optimizations,
                    output_content=content,
                    error_detail=error_detail,
                    error_status=error_status,
                ))
        yield {"done": True, "content": "".join(content_parts), "metrics": metrics}

async def execute_chat_stream(session: AsyncSession, request: ChatRequest, surface: str = "byte_compatible", org_id: int | None = None) -> AsyncIterator[bytes]:
    # Turn-level run RECORDER tee (F-proof, the single SSE tee point). Opened here only when no
    # recorder is already active (a nested call opens no second bundle) and on by default per org.
    # CRITICAL non-perturbance invariant: each delta is buffered AFTER it is yielded to the client and
    # the bundle is flushed AFTER the stream closes -- the recorder never sits on the token path, never
    # awaits a DB write before forwarding a delta, and any failure is swallowed. Replay reconstructs the
    # original inter-token timing from the recorded arrival offsets, so TTFT is never moved.
    recorder = (
        await byte_recorder.open_session_recorder(
            session, int(org_id or 0), session_id=str((request.metadata or {}).get("session_id") or ""), label="stream"
        )
        if org_id is not None
        else None
    )
    if recorder is not None:
        recorder.begin_turn({
            "model": request.model,
            "messages": [m.model_dump(exclude_none=True) for m in request.messages],
            "tools": request.tools,
            "tool_choice": request.tool_choice,
            "metadata": request.metadata or {},
        })
    saw_tool_calls = False
    streamed_tool_calls: list[dict[str, Any]] = []
    done_metrics: dict[str, Any] = {}
    final_finish_reason = ""
    # OpenAI SSE contract (BV-054): ONE stable id across every chunk of the stream (clients
    # like the Vercel AI SDK key on it), `created` on every chunk, and `role: assistant` in the
    # FIRST delta. The id is opaque (not the sequential request id) and fixed for the whole
    # stream; `created` is stamped once at stream open.
    stream_id = f"chatcmpl-{uuid4().hex}"
    created = int(time.time())
    role_emitted = False

    def _chunk(delta: dict[str, Any], finish_reason: str | None, *, usage: dict[str, Any] | None = None) -> dict[str, Any]:
        nonlocal role_emitted
        # The first delta carries role:assistant so a client that expects a role-first delta
        # (OpenAI's contract) initializes the assistant message correctly.
        if not role_emitted and (delta or finish_reason is None):
            delta = {"role": "assistant", **delta}
            role_emitted = True
        chunk: dict[str, Any] = {
            "id": stream_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": request.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        if usage is not None:
            chunk["usage"] = usage
        return chunk

    try:
        async for event in execute_chat_stream_events(session, request, surface, org_id=org_id):
            if event.get("tool_calls"):
                saw_tool_calls = True
                body = _chunk({"tool_calls": event["tool_calls"]}, None)
                yield f"data: {json.dumps(body)}\n\n".encode()
                # Capture the streamed tool-call fragments AFTER forwarding (off the token path).
                if recorder is not None:
                    streamed_tool_calls.extend(tc for tc in (event.get("tool_calls") or []) if isinstance(tc, dict))
            elif event.get("delta"):
                body = _chunk({"content": event["delta"]}, None)
                yield f"data: {json.dumps(body)}\n\n".encode()
                # Buffer the delta + its wall-clock arrival offset AFTER it has reached the client, so the
                # tee can never delay token delivery; replay reconstructs the timing from these offsets.
                if recorder is not None:
                    recorder.record_delta(str(event["delta"]))
            elif event.get("error"):
                # OpenAI-compatible error frame: clients (Cline, Cursor, opencode, litellm)
                # parse a union of {choices:[...]} | {error:{message,type,code}}. A bare string
                # error breaks that union, so always emit the object shape and a terminal [DONE].
                # ``message`` carries the real upstream reason (e.g. the provider's "model not
                # found" / "context_length_exceeded") so users see why it failed, not just the
                # opaque code; ``code`` keeps the machine-readable Byte code for tooling.
                code = str(event["error"] or "BYTE_GATEWAY_ERROR")
                detail = str(event.get("error_detail") or "").strip()
                upstream_status = int(event.get("error_status") or 0)
                message = f"{code}: {detail}" if detail else code
                error_obj: dict[str, Any] = {"message": message, "type": "byte_gateway_error", "code": code}
                if upstream_status:
                    error_obj["param"] = f"upstream_status={upstream_status}"
                yield f"data: {json.dumps({'error': error_obj})}\n\n".encode()
                yield b"data: [DONE]\n\n"
            elif event.get("done"):
                done_metrics = dict(event.get("metrics") or {})
                usage = {"prompt_tokens": done_metrics.get("tokens_in", 0), "completion_tokens": done_metrics.get("tokens_out", 0), "total_tokens": int(done_metrics.get("tokens_in", 0) or 0) + int(done_metrics.get("tokens_out", 0) or 0)}
                # Truncation honesty: a stream cut off at the token budget reports finish_reason "length"
                # (not "stop") and flags the usage, so the client knows the answer was clipped. tool_calls win.
                truncated = str(done_metrics.get("finish_reason") or "").lower() in {"length", "max_tokens", "max_output_tokens"}
                finish_reason = "tool_calls" if saw_tool_calls else ("length" if truncated else "stop")
                final_finish_reason = finish_reason
                if finish_reason == "length":
                    usage["byte_truncated"] = True
                # Terminal chunk: same stable id + created, empty delta, the real finish_reason + usage.
                body = _chunk({}, finish_reason, usage=usage)
                yield f"data: {json.dumps(body)}\n\n".encode()
                yield b"data: [DONE]\n\n"
                # Stamp the recorded turn from the terminal metrics AFTER the client got [DONE].
                if recorder is not None:
                    with contextlib.suppress(Exception):
                        recorder.set_turn_output(
                            request_id=int(done_metrics.get("request_id") or 0),
                            response_text=str(event.get("content") or ""),
                            tool_calls=list(streamed_tool_calls),
                            finish_reason=final_finish_reason,
                            cost_usd=float(done_metrics.get("cost_usd") or 0.0),
                            latency_ms=int(done_metrics.get("latency_ms") or 0),
                        )
    finally:
        # Flush the recorded bundle AFTER the stream closes (off the token path) and always clear the
        # active recorder. Best-effort: a recorder failure never affects the already-delivered stream.
        if recorder is not None:
            with contextlib.suppress(Exception):
                recorder.finalize()
                await byte_recorder.persist_bundle(session, recorder, status="complete")
            byte_recorder.close_active_recorder()

def _anthropic_flatten_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if not isinstance(block, dict):
                parts.append(str(block))
                continue
            btype = block.get("type")
            if btype == "text":
                parts.append(str(block.get("text", "")))
            elif btype == "tool_result":
                inner = block.get("content")
                parts.append(_anthropic_flatten_content(inner) if inner is not None else "")
            elif btype == "tool_use":
                parts.append(json.dumps({"tool_use": block.get("name", ""), "input": block.get("input", {})}))
            else:
                parts.append(f"[{btype or 'block'}]")
        return "\n".join(part for part in parts if part)
    return str(content or "")

def _messages_tools_and_choice(body: dict[str, Any]) -> tuple[list[dict[str, Any]] | None, str | dict[str, Any] | None]:
    """Convert inbound Anthropic Messages tools + tool_choice into the OpenAI shape Byte uses internally."""
    converted: list[dict[str, Any]] | None = None
    raw_tools = body.get("tools")
    if isinstance(raw_tools, list) and raw_tools:
        converted = []
        for tool in raw_tools:
            if isinstance(tool, dict) and tool.get("name"):
                converted.append({
                    "type": "function",
                    "function": {
                        "name": str(tool.get("name")),
                        "description": str(tool.get("description") or ""),
                        "parameters": tool.get("input_schema") if isinstance(tool.get("input_schema"), dict) else {"type": "object", "properties": {}},
                    },
                })
    choice: str | dict[str, Any] | None = None
    raw_choice = body.get("tool_choice")
    if isinstance(raw_choice, dict):
        choice_type = str(raw_choice.get("type") or "")
        if choice_type == "any":
            choice = "required"
        elif choice_type == "tool" and raw_choice.get("name"):
            choice = {"type": "function", "function": {"name": str(raw_choice.get("name"))}}
        elif choice_type == "auto":
            choice = "auto"
    return converted, choice


# The union of roles real Anthropic + OpenAI style clients actually emit. The gateway
# is a transparent passthrough, so it accepts every one of them: system/developer turns
# fold into the system context, tool/function results ride a user turn. Anything outside
# this union is genuinely malformed (the BV-072 role:'banana' case) and still 400s.
_ANTHROPIC_ROLE_MAP = {
    "user": "user",
    "assistant": "assistant",
    "system": "system",
    "developer": "system",
    "tool": "user",
    "function": "user",
}


def anthropic_to_chat_request(body: dict[str, Any]) -> ChatRequest:
    """Translate an Anthropic Messages API body into Byte's ChatRequest.

    Content blocks are flattened to a string because ByteMessage.content is a
    plain string; v1 keeps text + stringified tool blocks, full tool-call
    passthrough is a follow-up.
    """
    messages: list[dict[str, str]] = []
    system = body.get("system")
    if system:
        messages.append({"role": "system", "content": _anthropic_flatten_content(system)})
    for msg in body.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        raw_role = msg.get("role")
        # A missing role on a content-bearing turn defaults to user (a real client
        # never omits it on purpose). Known roles map through the table; a non-empty
        # role outside the union is malformed and rejected 400 so the client sees the
        # bug (the BV-072 role:'banana' repro) -- but valid system/developer/tool/
        # function turns are no longer rejected, so Anthropic and OpenAI style clients
        # (Claude Code included) all work through the gateway.
        if raw_role in (None, ""):
            role = "user"
        else:
            role = _ANTHROPIC_ROLE_MAP.get(str(raw_role).strip().lower())
            if role is None:
                raise ValueError("BYTE_MESSAGES_INVALID_ROLE")
        messages.append({"role": role, "content": _anthropic_flatten_content(msg.get("content"))})
    # A request needs a real user turn for the model to answer. An empty list, or a
    # system-only / assistant-only list, is rejected 400 (mirrors the chat surface).
    if not any(message["role"] == "user" for message in messages):
        raise ValueError("BYTE_MESSAGES_EMPTY")
    stop = body.get("stop_sequences")
    tools, tool_choice = _messages_tools_and_choice(body)
    return ChatRequest(
        model=str(body.get("model") or "byte-default"),
        messages=messages,
        temperature=body.get("temperature"),
        max_tokens=body.get("max_tokens"),
        top_p=body.get("top_p"),
        stop=stop if isinstance(stop, str | list) else None,
        stream=bool(body.get("stream")),
        tools=tools,
        tool_choice=tool_choice,
    )

async def execute_messages_stream(session: AsyncSession, request: ChatRequest, org_id: int | None = None) -> AsyncIterator[bytes]:
    message_id = f"msg_byte-{uuid4().hex[:24]}"
    model = request.model

    def sse(event: str, data: dict[str, Any]) -> bytes:
        return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()

    started = False
    errored = False
    text_open = False
    text_index = 0
    next_index = 0
    tool_blocks: dict[int, int] = {}
    stop_reason = "end_turn"
    async for event in execute_chat_stream_events(session, request, "byte_messages_compat", org_id=org_id):
        if errored:
            # drain the source generator to completion so it closes cleanly
            continue
        if not started and (event.get("delta") or event.get("tool_calls") or event.get("error") or event.get("done")):
            started = True
            yield sse("message_start", {"type": "message_start", "message": {"id": message_id, "type": "message", "role": "assistant", "model": model, "content": [], "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 0, "output_tokens": 0}}})
        if event.get("delta"):
            if not text_open:
                text_index = next_index
                next_index += 1
                text_open = True
                yield sse("content_block_start", {"type": "content_block_start", "index": text_index, "content_block": {"type": "text", "text": ""}})
            yield sse("content_block_delta", {"type": "content_block_delta", "index": text_index, "delta": {"type": "text_delta", "text": event["delta"]}})
        elif event.get("tool_calls"):
            stop_reason = "tool_use"
            if text_open:
                yield sse("content_block_stop", {"type": "content_block_stop", "index": text_index})
                text_open = False
            for fragment in event.get("tool_calls") or []:
                if not isinstance(fragment, dict):
                    continue
                openai_index = int(fragment.get("index") or 0)
                fn = fragment.get("function") if isinstance(fragment.get("function"), dict) else {}
                if openai_index not in tool_blocks:
                    block_index = next_index
                    next_index += 1
                    tool_blocks[openai_index] = block_index
                    yield sse("content_block_start", {"type": "content_block_start", "index": block_index, "content_block": {"type": "tool_use", "id": str(fragment.get("id") or ""), "name": str(fn.get("name") or ""), "input": {}}})
                arguments = fn.get("arguments")
                if arguments:
                    yield sse("content_block_delta", {"type": "content_block_delta", "index": tool_blocks[openai_index], "delta": {"type": "input_json_delta", "partial_json": str(arguments)}})
        elif event.get("error"):
            yield sse("error", {"type": "error", "error": {"type": "api_error", "message": str(event["error"])}})
            errored = True
        elif event.get("done"):
            metrics = dict(event.get("metrics") or {})
            if text_open:
                yield sse("content_block_stop", {"type": "content_block_stop", "index": text_index})
                text_open = False
            for block_index in tool_blocks.values():
                yield sse("content_block_stop", {"type": "content_block_stop", "index": block_index})
            # Truncation honesty: a non-tool stream cut off at the token budget reports stop_reason
            # "max_tokens" (not "end_turn") and flags the usage. A tool_use stop is never overridden.
            if stop_reason != "tool_use" and str(metrics.get("finish_reason") or "").lower() in {"length", "max_tokens", "max_output_tokens"}:
                stop_reason = "max_tokens"
            usage_block: dict[str, Any] = {"output_tokens": int(metrics.get("tokens_out", 0) or 0)}
            if stop_reason == "max_tokens":
                usage_block["byte_truncated"] = True
            yield sse("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None}, "usage": usage_block})
            yield sse("message_stop", {"type": "message_stop"})

def _reasoning_governor_should_cap(request: ChatRequest, optimizations: dict[str, Any]) -> bool: return bool(optimizations.get("reasoning_governor")) and not _protected_generation_intent(request)
async def metrics_summary(session: AsyncSession, org_id: int | None = None) -> dict[str, Any]:
    request_query = select(ByteRequest)
    if org_id is not None:
        request_query = request_query.where(ByteRequest.org_id == org_id)
    result = await session.execute(request_query)
    all_rows = list(result.scalars())
    # Internal compare probes (is_comparison rows) are excluded from the customer-facing request
    # count and its derived aggregates so metrics mirror real traffic, matching dashboard_summary.
    rows = [row for row in all_rows if not row.is_comparison]
    requests = len(rows)
    comparison_requests = len(all_rows) - requests
    total_cost = sum(row.cost_usd for row in rows)
    total_tokens = sum(row.tokens_in + row.tokens_out for row in rows)
    avg_latency = int(sum(row.latency_ms for row in rows) / requests) if requests else 0
    errors = sum(1 for row in rows if row.status == "error")

    async def scoped_count(model: Any) -> int:
        query = select(func.count(model.id))
        if org_id is not None and hasattr(model, "org_id"):
            query = query.where(model.org_id == org_id)
        return int((await session.execute(query)).scalar_one() or 0)

    aliases = await scoped_count(ByteAlias)
    endpoints = await scoped_count(ByteEndpoint)
    profiles = await scoped_count(ByteRouterProfile)
    decisions = await scoped_count(ByteRouterDecision)
    calibrations = await scoped_count(ByteCalibrationRun)
    evaluations = await scoped_count(ByteEvaluationRun)
    compressor_profiles = await scoped_count(ByteCompressorProfile)
    compression_runs = await scoped_count(ByteCompressionRun)
    kv_policies = await scoped_count(ByteKVCachePolicy)
    kv_chunks = await scoped_count(ByteKVCacheChunk)
    kv_events = await scoped_count(ByteKVCacheEvent)
    sandbox_profiles = await scoped_count(ByteSandboxProfile)
    sandbox_runs = await scoped_count(ByteSandboxRun)
    kv_hit_tokens = sum(row.kv_hit_tokens for row in rows)
    kv_total_tokens = sum(row.kv_hit_tokens + row.kv_miss_tokens for row in rows)
    compressed_tokens = sum(row.compressed_tokens for row in rows)
    original_tokens = sum(row.original_tokens for row in rows)
    # Wave 3: the four-ledger REVENUE block, computed BESIDE the savings/proof aggregates (which stay
    # untouched for backward compat). Reconciles to the micro-cent (gross == sum(components), net == gross -
    # pass_through). Never raises into the summary; degrades to a zeroed block on a lookup failure.
    try:
        revenue = await revenue_rollup(session, org_id=org_id)
    except Exception:
        revenue = {}
    return {
        "requests": requests,
        "comparison_requests": comparison_requests,
        "avg_latency_ms": avg_latency,
        "total_tokens": total_tokens,
        "cost_usd": total_cost,
        "revenue": revenue,
        "error_rate": round((errors / requests) * 100, 2) if requests else 0,
        "aliases": aliases,
        "endpoints": endpoints,
        "router_profiles": profiles,
        "router_decisions": decisions,
        "calibrations": calibrations,
        "evaluations": evaluations,
        "compressor_profiles": compressor_profiles,
        "compression_runs": compression_runs,
        "kv_policies": kv_policies,
        "kv_chunks": kv_chunks,
        "kv_events": kv_events,
        "kv_hit_tokens": kv_hit_tokens,
        "kv_hit_rate": round(kv_hit_tokens / kv_total_tokens, 5) if kv_total_tokens else 0.0,
        "kv_saved_ttft_ms": sum(row.kv_saved_ttft_ms for row in rows),
        "sandbox_profiles": sandbox_profiles,
        "sandbox_runs": sandbox_runs,
        "native_outcome_requests": sum(1 for row in rows if row.native_outcome_status in {"planned", "measured"}),
        "compression_saved_tokens": max(0, original_tokens - compressed_tokens),
        "avg_compression_ratio": round((sum(row.compression_ratio for row in rows) / requests), 5) if requests else 1.0,
        "modules": ["Byte Native Providers", "Byte Optimization Core", "Byte Prefix Planner", "Byte Verified Reuse", "Byte Step Reuse", "Byte Break-Even Compression", "Byte Deep Context", "Byte Edit Delta", "Byte Tool Contract", "Byte Output Contract", "Byte Quality Gate", "Byte Context Cache", "Byte Local Code Runner", "Byte Router", "Byte Compressor", "Byte Metrics", "Byte Audit", "Byte Admin"],
    }


# --- In-memory idempotency store for create POSTs -------------------------------------------------
# A bounded, per-instance TTL map so a retried create with the same Idempotency-Key returns the SAME
# prior response instead of creating a duplicate (e.g. on a dropped 200). Per-instance only (NOT
# shared across replicas): with no Idempotency-Key header the caller path is byte-identical to today.
# A body fingerprint is stored alongside so reusing a key with a DIFFERENT body is a conflict.
_IDEMPOTENCY_STORE: dict[tuple[str, int, str], tuple[float, str, dict[str, Any]]] = {}
_IDEMPOTENCY_LOCK = threading.Lock()
_IDEMPOTENCY_MAX_ENTRIES = 4096


def idempotency_fingerprint(body: Any) -> str:
    """Stable SHA-256 fingerprint of a request body so the same Idempotency-Key with a different body
    is detectable. Dicts/lists are serialized with sorted keys; anything else falls back to str()."""
    try:
        encoded = json.dumps(body, sort_keys=True, default=str, separators=(",", ":"))
    except Exception:
        encoded = str(body)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _idempotency_purge_locked(now: float) -> None:
    """Drop expired rows (and, if still over the cap, the oldest) under the held lock."""
    expired = [key for key, (expires_at, _fp, _resp) in _IDEMPOTENCY_STORE.items() if expires_at <= now]
    for key in expired:
        _IDEMPOTENCY_STORE.pop(key, None)
    if len(_IDEMPOTENCY_STORE) > _IDEMPOTENCY_MAX_ENTRIES:
        # Evict the soonest-to-expire entries first to bound memory.
        for key, _ in sorted(_IDEMPOTENCY_STORE.items(), key=lambda kv: kv[1][0])[: len(_IDEMPOTENCY_STORE) - _IDEMPOTENCY_MAX_ENTRIES]:
            _IDEMPOTENCY_STORE.pop(key, None)


def idempotency_lookup(scope: str, org_id: int, key: str, fingerprint: str) -> dict[str, Any] | None:
    """Return a tuple-shaped result for an Idempotency-Key replay.

    Returns one of:
      * ``{"status": "replay", "response": <prior dict>}`` (same key, same body within TTL).
      * ``{"status": "conflict"}`` (same key, DIFFERENT body within TTL).
      * ``None`` (no live entry; the caller should proceed and then call ``idempotency_store``).
    """
    if not key:
        return None
    now = time.time()
    store_key = (scope, int(org_id), key)
    with _IDEMPOTENCY_LOCK:
        _idempotency_purge_locked(now)
        entry = _IDEMPOTENCY_STORE.get(store_key)
        if entry is None:
            return None
        _expires_at, stored_fp, stored_resp = entry
        if stored_fp != fingerprint:
            return {"status": "conflict"}
        return {"status": "replay", "response": dict(stored_resp)}


def idempotency_store(scope: str, org_id: int, key: str, fingerprint: str, response: dict[str, Any], ttl_seconds: int) -> None:
    """Record a create response for later replay. No-op when ``key`` is empty (today's path)."""
    if not key:
        return
    expires_at = time.time() + max(1, int(ttl_seconds))
    store_key = (scope, int(org_id), key)
    with _IDEMPOTENCY_LOCK:
        _IDEMPOTENCY_STORE[store_key] = (expires_at, fingerprint, dict(response))
        _idempotency_purge_locked(time.time())


def reset_idempotency_store() -> None:
    """Clear the idempotency map. Test helper; harmless in prod."""
    with _IDEMPOTENCY_LOCK:
        _IDEMPOTENCY_STORE.clear()


# ===========================================================================
# Wave 3: durable money-path idempotency + four-ledger revenue rollup + plans/subscriptions/seats/overage
# + monthly invoice assembly + Razorpay webhook handlers. The calc/record/proof ledgers above are
# ALWAYS-ON; the Razorpay collection side here is GATED INERT (byte_billing.billing_enabled()). MONEY IS
# INTEGER MICRO-UNITS throughout; a float never reaches a money column.
# ===========================================================================


async def durable_idempotency_lookup(
    session: AsyncSession, *, scope: str, org_id: int, key: str, fingerprint: str
) -> dict[str, Any] | None:
    """The DURABLE money-path idempotency lookup (replaces the in-memory store for money).

    Returns ``{"status": "replay", "response": <prior dict>}`` (same key + same fingerprint, completed),
    ``{"status": "conflict"}`` (same key, DIFFERENT fingerprint), ``{"status": "pending"}`` (an in-flight
    row), or ``None`` (no row -> the caller proceeds and then records). Unlike the in-memory store this
    survives a restart and never evicts under load, which is required for money."""
    if not key:
        return None
    row = (
        await session.execute(
            select(ByteIdempotency).where(
                ByteIdempotency.scope == str(scope),
                ByteIdempotency.org_id == int(org_id),
                ByteIdempotency.key == str(key),
            )
        )
    ).scalar_one_or_none()
    if row is None:
        return None
    if str(row.fingerprint) != str(fingerprint):
        return {"status": "conflict"}
    if str(row.status) != "completed":
        return {"status": "pending", "response": _json_loads_dict(row.response_json)}
    return {"status": "replay", "response": _json_loads_dict(row.response_json)}


async def durable_idempotency_record(
    session: AsyncSession,
    *,
    scope: str,
    org_id: int,
    key: str,
    fingerprint: str,
    response: dict[str, Any] | None = None,
    status: str = "completed",
) -> None:
    """Upsert a durable idempotency row (the money-path replacement for the in-memory store).

    A first write reserves the key (``status="pending"``); a completing write stamps the response +
    ``status="completed"``. Portable upsert (read-then-write) so it works on sqlite + postgres. No-op when
    ``key`` is empty (today's non-idempotent path)."""
    if not key:
        return
    payload = json.dumps(response or {}, sort_keys=True, default=str)
    existing = (
        await session.execute(
            select(ByteIdempotency).where(
                ByteIdempotency.scope == str(scope),
                ByteIdempotency.org_id == int(org_id),
                ByteIdempotency.key == str(key),
            )
        )
    ).scalar_one_or_none()
    now = datetime.now(UTC)
    if existing is None:
        session.add(
            ByteIdempotency(
                scope=str(scope),
                org_id=int(org_id),
                key=str(key),
                fingerprint=str(fingerprint),
                response_json=payload,
                status=str(status),
                updated_at=now,
            )
        )
    else:
        existing.fingerprint = str(fingerprint)
        existing.response_json = payload
        existing.status = str(status)
        existing.updated_at = now
    await session.flush()


def _json_loads_dict(value: Any) -> dict[str, Any]:
    """Parse a JSON string column to a dict, tolerating bad/empty data (returns {})."""
    try:
        parsed = json.loads(value) if isinstance(value, str) else (value or {})
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


# --- Four-ledger revenue rollup ------------------------------------------------------------------
# Splits the revenue block out BESIDE the savings/proof block. The four ledgers are:
#   * pass_through (Byte's provider supplier cost, billed only in MANAGED mode),
#   * platform     (the recurring plan fee),
#   * bcu          (the metered BCU fee),
#   * premium      (the managed procurement spread),
#   * value_share  (the proven-savings rider).
# Gross Billings = pass_through + platform + bcu + premium + value_share; Net Revenue = gross - pass_through
# (pass_through is a pass-through cost, not Byte margin). The rollup reconciles to the micro-cent and is
# computed ONLY over the org's OWN usage-ledger rows (no cross-org rows ever enter a rollup).


async def revenue_rollup(session: AsyncSession, org_id: int | None = None) -> dict[str, Any]:
    """The four-ledger revenue rollup for an org (or all orgs), in integer micro-USD + USD floats.

    Sums the immutable usage ledger (the billable population) plus the recurring platform fee from the org's
    subscription/plan. Asserts the reconciliation gross == sum(components) and net == gross - pass_through.
    A NULL ``org_id`` aggregates across orgs but NEVER co-mingles a single org's rows with another's - each
    component is a pure SUM over the scoped ledger. All money stays integer until the USD float view."""
    ledger_query = select(
        func.coalesce(func.sum(ByteUsageLedger.pass_through_micro_usd), 0),
        func.coalesce(func.sum(ByteUsageLedger.bcu_fee_micro_usd), 0),
        func.coalesce(func.sum(ByteUsageLedger.premium_micro_usd), 0),
        func.coalesce(func.sum(ByteUsageLedger.value_share_micro_usd), 0),
        func.coalesce(func.sum(ByteUsageLedger.customer_bill_micro_usd), 0),
        func.coalesce(func.sum(ByteUsageLedger.byte_supplier_cost_micro_usd), 0),
    )
    platform_query = select(func.coalesce(func.sum(BytePlan.platform_fee_micro_usd), 0)).select_from(ByteSubscription).join(
        BytePlan, BytePlan.id == ByteSubscription.plan_id
    ).where(ByteSubscription.status.in_(("trialing", "active", "past_due")))
    if org_id is not None:
        ledger_query = ledger_query.where(ByteUsageLedger.org_id == int(org_id))
        platform_query = platform_query.where(ByteSubscription.org_id == int(org_id))
    pass_through_micro, bcu_micro, premium_micro, value_share_micro, customer_bill_micro, supplier_micro = (
        await session.execute(ledger_query)
    ).one()
    platform_micro = int((await session.execute(platform_query)).scalar_one() or 0)
    pass_through_micro = int(pass_through_micro or 0)
    bcu_micro = int(bcu_micro or 0)
    premium_micro = int(premium_micro or 0)
    value_share_micro = int(value_share_micro or 0)
    customer_bill_micro = int(customer_bill_micro or 0)
    supplier_micro = int(supplier_micro or 0)

    gross_micro = pass_through_micro + platform_micro + bcu_micro + premium_micro + value_share_micro
    net_micro = gross_micro - pass_through_micro
    # Reconciliation: the per-request customer_bill (pass_through + bcu + premium + value_share, no platform)
    # must equal the ledger components excluding the platform fee. Asserted to the micro-cent.
    customer_components_micro = pass_through_micro + bcu_micro + premium_micro + value_share_micro
    assert customer_bill_micro == customer_components_micro, "BYTE_REVENUE_RECONCILE_CUSTOMER_BILL"
    assert gross_micro == customer_components_micro + platform_micro, "BYTE_REVENUE_RECONCILE_GROSS"
    assert net_micro == gross_micro - pass_through_micro, "BYTE_REVENUE_RECONCILE_NET"

    def _usd(micro: int) -> float:
        return float(money.from_micro_usd(int(micro)))

    return {
        "pass_through_micro_usd": pass_through_micro,
        "platform_micro_usd": platform_micro,
        "bcu_micro_usd": bcu_micro,
        "premium_micro_usd": premium_micro,
        "value_share_micro_usd": value_share_micro,
        "customer_bill_micro_usd": customer_bill_micro,
        "gross_billings_micro_usd": gross_micro,
        "net_revenue_micro_usd": net_micro,
        "byte_supplier_cost_micro_usd": supplier_micro,
        "pass_through_usd": _usd(pass_through_micro),
        "platform_usd": _usd(platform_micro),
        "bcu_usd": _usd(bcu_micro),
        "premium_usd": _usd(premium_micro),
        "value_share_usd": _usd(value_share_micro),
        "customer_bill_usd": _usd(customer_bill_micro),
        "gross_billings_usd": _usd(gross_micro),
        "net_revenue_usd": _usd(net_micro),
    }


# --- Plans / subscriptions / seats / overage enforcement -----------------------------------------


async def get_subscription(session: AsyncSession, org_id: int) -> ByteSubscription | None:
    """The org's subscription (1:1) or None. Read-only."""
    return (
        await session.execute(select(ByteSubscription).where(ByteSubscription.org_id == int(org_id)))
    ).scalar_one_or_none()


async def upsert_plan(
    session: AsyncSession,
    *,
    slug: str,
    name: str = "",
    platform_fee_micro_usd: int = 0,
    included_bcu_micro: int = 0,
    overage_rate_micro_usd: int = 10_000,
    seats: int = 1,
    provider_mode: str = byte_bcu.PROVIDER_MODE_BYOK,
    bcu_tier: str = "list",
    monthly_value_share_cap_micro_usd: int = 0,
    currency: str = "INR",
) -> BytePlan:
    """Create or update a plan by slug (idempotent on slug). Money args are integer micro-units."""
    plan = (await session.execute(select(BytePlan).where(BytePlan.slug == str(slug)))).scalar_one_or_none()
    mode = byte_bcu.normalize_provider_mode(provider_mode)
    if plan is None:
        plan = BytePlan(slug=str(slug))
        session.add(plan)
    plan.name = str(name or slug)
    plan.platform_fee_micro_usd = max(0, int(platform_fee_micro_usd))
    plan.included_bcu_micro = max(0, int(included_bcu_micro))
    plan.overage_rate_micro_usd = max(0, int(overage_rate_micro_usd))
    plan.seats = max(1, int(seats))
    plan.provider_mode = mode
    plan.bcu_tier = str(bcu_tier or "list")
    plan.monthly_value_share_cap_micro_usd = max(0, int(monthly_value_share_cap_micro_usd))
    plan.currency = (str(currency or "INR")).upper()
    await session.flush()
    return plan


async def subscribe_org(
    session: AsyncSession,
    *,
    org_id: int,
    plan_slug: str,
    seats_purchased: int = 0,
    invoice_currency: str = "",
    fx_rate: Decimal | float | int | str | None = None,
) -> ByteSubscription:
    """Subscribe an org to a plan (1:1, idempotent on org). Sets the FSM to trialing, pins the invoice
    currency + a frozen FX snapshot, and aligns the org's provider_mode + plan to the plan. LOCAL state only
    - the Razorpay customer/subscription binding is attached separately (and only when billing is enabled).

    Raises ``BYTE_PLAN_NOT_FOUND`` if the plan slug is unknown. No Razorpay call here (inert-safe)."""
    plan = (await session.execute(select(BytePlan).where(BytePlan.slug == str(plan_slug)))).scalar_one_or_none()
    if plan is None:
        raise ValueError("BYTE_PLAN_NOT_FOUND")
    org = await session.get(Organization, int(org_id))
    if org is None:
        raise ValueError("BYTE_ORG_NOT_FOUND")
    currency = (invoice_currency or plan.currency or get_settings().billing_currency_default).upper()
    # Freeze the FX snapshot. An explicit rate pins USD->invoice-currency; with no rate the snapshot is
    # identity (the invoice is treated as USD-denominated until an operator supplies the live FX rate).
    fx_micro = money.fx_micro_from_rate(fx_rate) if fx_rate is not None else money.FX_MICRO_IDENTITY
    sub = await get_subscription(session, org_id)
    now = datetime.now(UTC)
    if sub is None:
        sub = ByteSubscription(org_id=int(org_id))
        session.add(sub)
    sub.plan_id = int(plan.id)
    sub.status = "trialing"
    sub.current_period_start = now
    sub.current_period_end = now + timedelta(days=30)
    sub.seats_purchased = max(int(seats_purchased), int(plan.seats))
    sub.invoice_currency = currency
    sub.fx_usd_to_currency_micro = int(fx_micro)
    sub.fx_snapshot_id = f"fx-{currency}-{now.strftime('%Y%m%d')}"
    sub.updated_at = now
    # Align the org plan + provider_mode to the subscribed plan (drives the per-request meter + tier).
    org.plan = str(plan.slug)
    org.provider_mode = byte_bcu.normalize_provider_mode(plan.provider_mode)
    await session.flush()
    return sub


def _subscription_status_from_event(event_type: str) -> str | None:
    """Map a Razorpay event type to the LOCAL subscription FSM target state (or None to leave unchanged).

    Only LOCAL state is advanced from an event; the usage source of truth is never touched."""
    mapping = {
        "subscription.activated": "active",
        "subscription.charged": "active",
        "subscription.completed": "canceled",
        "subscription.cancelled": "canceled",
        "subscription.halted": "past_due",
        "subscription.pending": "past_due",
        "payment.captured": "active",
        "payment.failed": "past_due",
    }
    return mapping.get(str(event_type))


FSM_TERMINAL = {"canceled"}


async def current_seat_count(session: AsyncSession, org_id: int) -> int:
    """Active seats consumed by an org."""
    return int(
        (
            await session.execute(
                select(func.count(ByteSeat.id)).where(ByteSeat.org_id == int(org_id), ByteSeat.status == "active")
            )
        ).scalar_one()
        or 0
    )


async def seat_quota(session: AsyncSession, org_id: int) -> int:
    """The org's seat quota = max(subscription seats_purchased, plan seats); 0 (no subscription) -> unlimited
    is NOT assumed - a missing subscription returns a quota of 0 so the gate is explicit, but callers treat a
    no-subscription org as ungated (billing not provisioned). Returns the integer quota."""
    sub = await get_subscription(session, org_id)
    if sub is None:
        return 0
    plan = await session.get(BytePlan, int(sub.plan_id))
    return max(int(sub.seats_purchased or 0), int(getattr(plan, "seats", 0) or 0))


async def assign_seat(session: AsyncSession, *, org_id: int, principal_id: str) -> ByteSeat:
    """Assign a seat to a principal, enforcing the seat quota (429 on breach).

    Idempotent: re-assigning the same principal returns the existing seat (no double count). Raises
    ``BYTE_SEAT_QUOTA_EXCEEDED`` when a NEW seat would exceed the quota. A no-subscription org is ungated
    (billing not provisioned), so the seat is created without a quota check."""
    existing = (
        await session.execute(
            select(ByteSeat).where(ByteSeat.org_id == int(org_id), ByteSeat.principal_id == str(principal_id))
        )
    ).scalar_one_or_none()
    if existing is not None:
        if existing.status != "active":
            existing.status = "active"
            await session.flush()
        return existing
    sub = await get_subscription(session, org_id)
    if sub is not None:
        quota = await seat_quota(session, org_id)
        used = await current_seat_count(session, org_id)
        if quota > 0 and used >= quota:
            raise ValueError("BYTE_SEAT_QUOTA_EXCEEDED")
    seat = ByteSeat(org_id=int(org_id), principal_id=str(principal_id), status="active")
    session.add(seat)
    await session.flush()
    return seat


async def accrue_usage_meter(
    session: AsyncSession, *, org_id: int, bcu_micro: int, customer_bill_micro: int
) -> ByteUsageMeter:
    """Accrue the integer-cumulative per-(org, period) micro-BCU + customer_bill into the current period meter.

    Drives included-BCU drawdown + overage. ``committed = max(committed, metered)`` keeps the committed-use
    high-water mark. The period is the current calendar month (it crosses mid-month naturally because the
    cumulative is per period). Upsert (read-then-write) for sqlite/postgres portability."""
    period_start = datetime.now(UTC).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    meter = (
        await session.execute(
            select(ByteUsageMeter).where(
                ByteUsageMeter.org_id == int(org_id), ByteUsageMeter.period_start == period_start
            )
        )
    ).scalar_one_or_none()
    if meter is None:
        meter = ByteUsageMeter(org_id=int(org_id), period_start=period_start, period_end=period_start + timedelta(days=31))
        session.add(meter)
        meter.metered_bcu_micro = 0
        meter.metered_customer_bill_micro_usd = 0
        meter.committed_bcu_micro = 0
    meter.metered_bcu_micro = int(meter.metered_bcu_micro or 0) + max(0, int(bcu_micro))
    meter.metered_customer_bill_micro_usd = int(meter.metered_customer_bill_micro_usd or 0) + max(0, int(customer_bill_micro))
    meter.committed_bcu_micro = max(int(meter.committed_bcu_micro or 0), int(meter.metered_bcu_micro))
    meter.updated_at = datetime.now(UTC)
    await session.flush()
    return meter


def overage_micro_usd(*, metered_bcu_micro: int, included_bcu_micro: int, overage_rate_micro_usd: int) -> int:
    """The overage charge in integer micro-USD once the included BCU allowance is exhausted.

    ``overage_bcu = max(0, metered - included)``; charge = overage_bcu (micro-BCU) * overage_rate (USD per
    BCU). micro-BCU and micro-USD share the 1e6 scale, so the integer path yields micro-USD directly."""
    overage_bcu = max(0, int(metered_bcu_micro) - max(0, int(included_bcu_micro)))
    if overage_bcu <= 0 or int(overage_rate_micro_usd) <= 0:
        return 0
    return money.micro_usd_mul(overage_bcu, money.from_micro_usd(int(overage_rate_micro_usd)))


async def enforce_usage_quota(session: AsyncSession, org_id: int) -> None:
    """Enforce the included-BCU + committed-use drawdown gate (Wave 3): 429 on a hard breach.

    A no-subscription org is ungated (billing not provisioned). With a subscription, the gate refuses
    (``BYTE_USAGE_QUOTA_EXCEEDED``) only when the plan has NO overage allowance (overage_rate == 0) AND the
    metered BCU has crossed the included allowance - i.e. a hard cap. Plans WITH an overage rate are
    never blocked here (the overage simply bills). Read-only; raises on breach, returns otherwise."""
    sub = await get_subscription(session, org_id)
    if sub is None:
        return
    plan = await session.get(BytePlan, int(sub.plan_id))
    if plan is None:
        return
    period_start = datetime.now(UTC).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    metered = int(
        (
            await session.execute(
                select(func.coalesce(ByteUsageMeter.metered_bcu_micro, 0)).where(
                    ByteUsageMeter.org_id == int(org_id), ByteUsageMeter.period_start == period_start
                )
            )
        ).scalar_one_or_none()
        or 0
    )
    if int(plan.overage_rate_micro_usd or 0) <= 0 and metered > int(plan.included_bcu_micro or 0) > 0:
        raise ValueError("BYTE_USAGE_QUOTA_EXCEEDED")


# --- Monthly invoice assembly (from OUR usage ledger; Razorpay only collects) --------------------


async def assemble_monthly_invoice(
    session: AsyncSession, *, org_id: int, period_start: datetime | None = None
) -> ByteBillingInvoice:
    """Assemble (or refresh an OPEN) monthly invoice from the org's immutable usage ledger. LOCAL only.

    Razorpay has NO metered usage records, so the invoice is built from OUR ledger (the source of truth) and
    reconciles to it to the cent. The four revenue ledgers roll up here; the platform fee comes from the
    plan; ``total_minor_units`` is the ONE conversion to the invoice currency's minor unit (paise/cents) at
    the FX snapshot + invoice boundary. A SEALED (finalized) invoice is NEVER reopened - a late event lands
    in the next period; this only (re)builds an OPEN one. The ledger checkpoint head is the seal boundary:
    only rows up to the checkpoint are included."""
    sub = await get_subscription(session, org_id)
    currency = (sub.invoice_currency if sub is not None else get_settings().billing_currency_default).upper()
    fx_micro = int(sub.fx_usd_to_currency_micro) if sub is not None else money.FX_MICRO_IDENTITY
    period_start = period_start or datetime.now(UTC).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    period_end = period_start + timedelta(days=31)

    existing = (
        await session.execute(
            select(ByteBillingInvoice).where(
                ByteBillingInvoice.org_id == int(org_id), ByteBillingInvoice.period_start == period_start
            )
        )
    ).scalar_one_or_none()
    if existing is not None and bool(existing.sealed):
        # SEALED: never reopen. Return the sealed invoice unchanged (late events land in the next period).
        return existing

    # The seal boundary: the max ledger id at assembly time is the checkpoint head; only rows up to it count.
    checkpoint_id = int(
        (
            await session.execute(
                select(func.coalesce(func.max(ByteUsageLedger.id), 0)).where(
                    ByteUsageLedger.org_id == int(org_id),
                    ByteUsageLedger.created_at >= period_start,
                    ByteUsageLedger.created_at < period_end,
                )
            )
        ).scalar_one()
        or 0
    )
    sums = (
        await session.execute(
            select(
                func.coalesce(func.sum(ByteUsageLedger.pass_through_micro_usd), 0),
                func.coalesce(func.sum(ByteUsageLedger.bcu_fee_micro_usd), 0),
                func.coalesce(func.sum(ByteUsageLedger.premium_micro_usd), 0),
                func.coalesce(func.sum(ByteUsageLedger.value_share_micro_usd), 0),
                func.coalesce(func.sum(ByteUsageLedger.customer_bill_micro_usd), 0),
            ).where(
                ByteUsageLedger.org_id == int(org_id),
                ByteUsageLedger.created_at >= period_start,
                ByteUsageLedger.id <= checkpoint_id,
            )
        )
    ).one()
    pass_through_micro, bcu_micro, premium_micro, value_share_micro, customer_bill_micro = (int(value or 0) for value in sums)
    platform_micro = 0
    if sub is not None:
        plan = await session.get(BytePlan, int(sub.plan_id))
        platform_micro = int(getattr(plan, "platform_fee_micro_usd", 0) or 0)

    # Reconcile to the ledger to the micro-cent before converting at the FX/invoice boundary.
    assert customer_bill_micro == pass_through_micro + bcu_micro + premium_micro + value_share_micro, "BYTE_INVOICE_RECONCILE"
    total_micro_usd = customer_bill_micro + platform_micro
    total_currency_micro = money.convert_micro_usd(total_micro_usd, fx_micro)
    total_minor_units = money.to_cents(total_currency_micro, currency)

    if existing is None:
        existing = ByteBillingInvoice(org_id=int(org_id), period_start=period_start)
        session.add(existing)
    existing.subscription_id = int(sub.id) if sub is not None else None
    existing.period_end = period_end
    existing.pass_through_micro_usd = pass_through_micro
    existing.platform_micro_usd = platform_micro
    existing.bcu_micro_usd = bcu_micro
    existing.premium_micro_usd = premium_micro
    existing.value_share_micro_usd = value_share_micro
    existing.customer_bill_micro_usd = customer_bill_micro
    existing.total_minor_units = int(total_minor_units)
    existing.invoice_currency = currency
    existing.fx_usd_to_currency_micro = int(fx_micro)
    existing.status = "open"
    existing.ledger_checkpoint_id = checkpoint_id
    existing.updated_at = datetime.now(UTC)
    await session.flush()
    return existing


async def collect_invoice_via_razorpay(
    session: AsyncSession, *, org_id: int, invoice: ByteBillingInvoice
) -> dict[str, Any]:
    """Hand a finalized invoice to Razorpay to COLLECT (gated inert). Razorpay never meters; it bills exactly
    the amount we assembled from OUR ledger. INERT when billing is off (returns an ``accrued`` status, makes
    NO network call). Every Razorpay call carries a deterministic idempotency key from the durable table."""
    from .byte_billing import deterministic_idempotency_key, get_razorpay_client

    client = get_razorpay_client()
    if client is None:
        # Inert: charging disabled (flag off or keys absent). Record the accrued (not-yet-collected) state.
        return {"status": "accrued", "collected": False, "total_minor_units": int(invoice.total_minor_units)}
    sub = await get_subscription(session, org_id)
    customer_id = str(getattr(sub, "razorpay_customer_id", "") or "")
    idem_key = deterministic_idempotency_key("invoice", org_id, invoice.period_start.isoformat(), invoice.ledger_checkpoint_id)
    replay = await durable_idempotency_lookup(session, scope="razorpay_invoice", org_id=org_id, key=idem_key, fingerprint=str(invoice.total_minor_units))
    if replay is not None and replay.get("status") == "replay":
        return {"status": "collected", "collected": True, **replay.get("response", {})}
    await durable_idempotency_record(session, scope="razorpay_invoice", org_id=org_id, key=idem_key, fingerprint=str(invoice.total_minor_units), response={}, status="pending")
    result = client.create_invoice(
        customer_id=customer_id,
        amount_minor=int(invoice.total_minor_units),
        currency=str(invoice.invoice_currency),
        description=f"Byte usage {invoice.period_start.strftime('%Y-%m')}",
        idempotency_key=idem_key,
    )
    invoice.razorpay_invoice_id = str(result.get("id") or "")
    invoice.status = "finalized"
    invoice.sealed = True
    invoice.updated_at = datetime.now(UTC)
    await durable_idempotency_record(session, scope="razorpay_invoice", org_id=org_id, key=idem_key, fingerprint=str(invoice.total_minor_units), response={"razorpay_invoice_id": invoice.razorpay_invoice_id}, status="completed")
    await session.flush()
    return {"status": "collected", "collected": True, "razorpay_invoice_id": invoice.razorpay_invoice_id}


# --- Razorpay webhook handling (signature-verified + event de-dup) -------------------------------


async def handle_razorpay_webhook(
    session: AsyncSession, *, raw_body: bytes, signature: str
) -> dict[str, Any]:
    """Verify + de-dup + apply a Razorpay webhook. LOCAL state only; never the usage source of truth.

    Steps:
      1. Verify the X-Razorpay-Signature HMAC-SHA256 over the RAW body with the webhook secret; reject
         (``BYTE_WEBHOOK_SIGNATURE_INVALID``) on mismatch.
      2. De-dup on the Razorpay event id (durable table): a replayed event id is ignored (idempotent).
      3. Advance ONLY the local subscription FSM / invoice state from the event; the usage ledger is never
         mutated. A terminal (canceled) subscription is never silently reactivated by a stale event.
      4. A late event for a SEALED invoice period lands in the next period (handled by assembly's seal),
         never reopening the sealed invoice.

    Returns ``{"status": "ok"|"duplicate", "event_type": ..., "event_id": ...}``."""
    secret = get_settings().razorpay_webhook_secret
    from .byte_billing import verify_webhook_signature

    if not verify_webhook_signature(raw_body, signature, secret):
        raise ValueError("BYTE_WEBHOOK_SIGNATURE_INVALID")
    payload = _json_loads_dict(raw_body.decode("utf-8") if isinstance(raw_body, bytes) else raw_body)
    event_id = str(payload.get("id") or payload.get("event_id") or "")
    event_type = str(payload.get("event") or payload.get("type") or "")
    if not event_id:
        raise ValueError("BYTE_WEBHOOK_EVENT_ID_MISSING")

    # De-dup on the event id (durable). A duplicate is acknowledged but applies nothing.
    existing = (
        await session.execute(select(ByteWebhookEvent).where(ByteWebhookEvent.provider == "razorpay", ByteWebhookEvent.event_id == event_id))
    ).scalar_one_or_none()
    if existing is not None:
        return {"status": "duplicate", "event_type": event_type, "event_id": event_id}

    # Resolve the affected subscription from the event payload's razorpay subscription/customer id.
    entity = _razorpay_event_entity(payload)
    sub_rzp_id = str(entity.get("subscription_id") or entity.get("id") or "")
    customer_rzp_id = str(entity.get("customer_id") or "")
    sub = None
    if sub_rzp_id:
        sub = (await session.execute(select(ByteSubscription).where(ByteSubscription.razorpay_subscription_id == sub_rzp_id))).scalar_one_or_none()
    if sub is None and customer_rzp_id:
        sub = (await session.execute(select(ByteSubscription).where(ByteSubscription.razorpay_customer_id == customer_rzp_id))).scalar_one_or_none()
    org_id = int(getattr(sub, "org_id", 0) or 0)

    session.add(ByteWebhookEvent(provider="razorpay", event_id=event_id, event_type=event_type, org_id=org_id, status="processed"))

    if sub is not None:
        target = _subscription_status_from_event(event_type)
        # Never reactivate a terminally-canceled subscription from a stale/late event.
        if target is not None and str(sub.status) not in FSM_TERMINAL:
            sub.status = target
            sub.updated_at = datetime.now(UTC)
        if str(event_type) == "refund.processed" and org_id:
            # A refund updates only the LOCAL invoice state for the period; the usage ledger is untouched.
            invoice = (
                await session.execute(
                    select(ByteBillingInvoice)
                    .where(ByteBillingInvoice.org_id == org_id)
                    .order_by(ByteBillingInvoice.period_start.desc())
                    .limit(1)
                )
            ).scalar_one_or_none()
            if invoice is not None:
                invoice.status = "refunded"
                invoice.updated_at = datetime.now(UTC)
    await session.flush()
    return {"status": "ok", "event_type": event_type, "event_id": event_id, "org_id": org_id}


def _razorpay_event_entity(payload: dict[str, Any]) -> dict[str, Any]:
    """Pull the most relevant entity dict (subscription/payment/refund) from a Razorpay webhook payload.

    Razorpay nests entities under ``payload.<kind>.entity``; this flattens the common subscription/customer
    ids so the receiver can resolve the affected local subscription. Tolerant of a flat test payload too."""
    container = payload.get("payload") if isinstance(payload.get("payload"), dict) else {}
    for kind in ("subscription", "payment", "refund", "order", "invoice"):
        node = container.get(kind) if isinstance(container, dict) else None
        entity = node.get("entity") if isinstance(node, dict) else None
        if isinstance(entity, dict):
            flat = dict(entity)
            # Razorpay payment entities carry subscription_id; subscription entities carry id + customer_id.
            return {
                "id": str(flat.get("id") or ""),
                "subscription_id": str(flat.get("subscription_id") or (flat.get("id") if kind == "subscription" else "")),
                "customer_id": str(flat.get("customer_id") or ""),
            }
    # Flat fallback (used by tests + minimal payloads).
    return {
        "id": str(payload.get("id") or ""),
        "subscription_id": str(payload.get("subscription_id") or ""),
        "customer_id": str(payload.get("customer_id") or ""),
    }


def connection_fingerprint(base_url: str, secret_last4: str, adapter_profile: str) -> str:
    """Dedup fingerprint for a model connection = hash(base_url + secret_last4 + adapter). Used to
    upsert an existing connection instead of creating a second one with a random label suffix."""
    raw = f"{(base_url or '').strip().rstrip('/')}|{secret_last4 or ''}|{adapter_profile or ''}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


async def find_connection_by_fingerprint(
    session: AsyncSession, org_id: int, *, base_url: str, secret_last4: str, adapter_profile: str
) -> ByteModelConnection | None:
    """Return an existing org connection whose (base_url, secret_last4, adapter) fingerprint matches,
    else None. base_url is compared against the decrypted stored value; a row that fails to decrypt is
    skipped so one bad row never breaks the lookup. Additive: callers only use this when upserting."""
    target = connection_fingerprint(base_url, secret_last4, adapter_profile)
    result = await session.execute(
        select(ByteModelConnection).where(ByteModelConnection.org_id == org_id).order_by(ByteModelConnection.id.asc())
    )
    for row in result.scalars():
        try:
            stored_base = decrypt_text(row.base_url_cipher) if row.base_url_cipher else ""
        except ValueError:
            continue
        if connection_fingerprint(stored_base, row.secret_last4, row.adapter_profile) == target:
            return row
    return None
