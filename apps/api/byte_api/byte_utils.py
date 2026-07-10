from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from datetime import datetime
from typing import Any


def billing_period_end(period_start: datetime) -> datetime:
    # Exclusive month end = 1st of next month. A fixed +31d overruns short months and double-bills the spill days.
    if period_start.month == 12:
        return period_start.replace(year=period_start.year + 1, month=1)
    return period_start.replace(month=period_start.month + 1)


QUALITY_GATE_PASS_STATES = {"quality_held", "quality_improved", "passed_verification"}
QUALITY_GATE_CACHE_STATES = {"quality_held", "quality_improved", "passed_basic"}

OPTIMIZATION_MODES = {"balanced", "max_savings", "lowest_latency", "reliability_first", "maximum", "manual"}
CACHE_MODES = {"normal", "semantic", "hybrid"}

OPTIMIZATION_FIELDS = {
    "routing": "routing_enabled",
    "compression": "compression_enabled",
    "context_reuse": "context_reuse_enabled",
    "provider_cache_signals": "provider_cache_signals_enabled",
    "native_outcomes": "native_outcomes_enabled",
    "provider_fallback": "provider_fallback_enabled",
    "code_context_optimizer": "code_context_optimizer_enabled",
    "quality_guard": "quality_guard_enabled",
    "prefix_cache": "prefix_cache_enabled",
    "response_cache": "response_cache_enabled",
    "semantic_reuse": "semantic_reuse_enabled",
    "verified_reuse": "verified_reuse_enabled",
    "step_reuse": "step_reuse_enabled",
    "dictionary_compression": "dictionary_compression_enabled",
    "deep_context": "deep_context_enabled",
    "code_delta": "code_delta_enabled",
    "tool_contract": "tool_contract_enabled",
    "output_contract": "output_contract_enabled",
    "work_graph": "work_graph_enabled",
    "answer_change_detector": "answer_change_detector_enabled",
    "claim_level_cascade": "claim_level_cascade_enabled",
    "deterministic_verifier": "deterministic_verifier_enabled",
    "reasoning_governor": "reasoning_governor_enabled",
    "typed_context": "typed_context_enabled",
    "provider_payload_compiler": "provider_payload_compiler_enabled",
    "session_memory": "session_memory_enabled",
    "verifier_receipts_v2": "verifier_receipts_v2_enabled",
    "streaming_coalescing": "streaming_coalescing_enabled",
    # Stream interceptor org opt-out (default on). BYTE_STREAM_INTERCEPTOR_ENABLED is the
    # platform ceiling; all four effect sites gate on BOTH via _stream_interceptor_org_enabled.
    "stream_interceptor": "stream_interceptor_enabled",
    # P2-3 (migration 0105): the prompt module (cache alignment, local splitter,
    # adaptive shots, prompt distill, repetition rewrite) mutates the transcript and
    # previously ran UNCONDITIONALLY — it gets a real per-org opt-out like every
    # other content-affecting layer.
    "prompt_module": "prompt_module_enabled",
    # Pillar 3 round-2 layers (migration 0106) — shadow-first; the env MODE is the
    # operator ceiling, these are the per-org opt-outs.
    "grounding_contract": "grounding_contract_enabled",
    "deterministic_coprocessor": "deterministic_coprocessor_enabled",
    "immune_memory": "immune_memory_enabled",
    "lexicon_macros": "lexicon_macros_enabled",
    "tool_result_cache": "tool_result_cache_enabled",
    "adaptive_calibration": "adaptive_calibration_enabled",
    "capability_route_planner": "capability_route_planner_enabled",
    "output_contract_compiler": "output_contract_compiler_enabled",
    # Byte Router phases — per-org opt-out toggles (default on); customer-controlled.
    "router_learned": "router_learned_enabled",
    "router_cascade": "router_cascade_enabled",
    "router_bandit": "router_bandit_enabled",
    "router_nway": "router_nway_enabled",
    "router_knn": "router_knn_enabled",
    # Byte Compressor / Reranker learned (C3/R3) + local-ONNX (C4/R4) layers — per-org opt-out
    # toggles (default on); customer-controlled. The env mode is the operator ceiling; a layer is
    # active only when BOTH the env permits it AND the org keeps the toggle enabled.
    "compressor_learned": "compressor_learned_enabled",
    "rag_reranker_learned": "rag_reranker_learned_enabled",
    "compressor_pruner": "compressor_pruner_enabled",
    "rag_cross_encoder": "rag_cross_encoder_enabled",
    "reasoning_learned": "reasoning_learned_enabled",
    "verifier_confidence_learned": "verifier_confidence_learned_enabled",
    "answer_change_learned": "answer_change_learned_enabled",
    # Learned triad-value / adaptive-temperature / self-consistency layers — per-org opt-out toggles
    # (default on); customer-controlled. The env mode is the operator ceiling; a layer is active only
    # when BOTH the env permits it AND the org keeps the toggle enabled.
    "triad_learned": "triad_learned_enabled",
    "adaptive_temperature": "adaptive_temperature_enabled",
    "self_consistency": "self_consistency_enabled",
    # Media/AV optimization layers — org columns on the same settings row (the media page PATCHes
    # the *_enabled fields directly); first-class here so the optimization page card toggles and
    # the CLI control the same columns instead of silently no-oping.
    "voice_silence_gate": "voice_silence_gate_enabled",
    "voice_segment_reuse": "voice_segment_reuse_enabled",
    "voice_embed_rag": "voice_embed_rag_enabled",
    "voice_rescore": "voice_rescore_enabled",
    "voice_confidence_gate": "voice_confidence_gate_enabled",
    "video_scene_segmenter": "video_scene_segmenter_enabled",
    "video_chapter_index": "video_chapter_index_enabled",
    "video_keyframe_gate": "video_keyframe_gate_enabled",
    "video_transcript_router": "video_transcript_router_enabled",
    "video_token_compactor": "video_token_compactor_enabled",
    "av_provider_arbitrage": "av_provider_arbitrage_enabled",
    "av_dominance_probe": "av_dominance_probe_enabled",
    # Same-model provider arbitrage: the master switch is a platform env; the org-level viability
    # gate (health/floor checks before any switch) is this column.
    "provider_arbitrage_viability": "provider_arbitrage_viability_enabled",
    # Byte Frontier layers — per-org opt-out toggles (default on); the BYTE_*_MODE env is the
    # operator ceiling (off|shadow|active), so a layer acts only when both agree.
    "answer_salvage": "answer_salvage_enabled",
    "virtual_toolspace": "virtual_toolspace_enabled",
    "prefix_forge": "prefix_forge_enabled",
    "context_engine": "context_engine_enabled",
    "thinking_governor": "thinking_governor_enabled",
    "reliability_engine": "reliability_engine_enabled",
    "loop_sentinel": "loop_sentinel_enabled",
    "loop_short_circuit": "loop_short_circuit_enabled",
    "conversation_futures": "conversation_futures_enabled",
    "exchange_composer": "exchange_composer_enabled",
    "execution_scheduler": "execution_scheduler_enabled",
    "computation_ledger": "computation_ledger_enabled",
}

RETIRED_OPTIMIZATION_KEYS = {
    "dictionary_compression",
    "deep_context",
    "step_reuse",
    "code_context_optimizer",
    "compression",
    "compressor_learned",
    "compressor_pruner",
}

PROOF_OPTIMIZATION_FIELDS = {
    "section_reuse": ("section_reuse_enabled",),
    "context_distill": ("context_distill_enabled",),
    "rag_budget_controller": ("rag_budget_controller_enabled",),
    "rag_reranker": ("rag_reranker_enabled",),
    "tool_contract_gate": ("tool_contract_gate_enabled",),
    "output_bound": ("output_bound_enabled",),
    "repair_not_retry": ("repair_not_retry_enabled",),
    "savings_ledger": ("runtime_evidence_enabled",),
    "gateway_slo_scheduler": ("gateway_slo_scheduler_enabled",),
    "batch_offline": ("batch_offline_enabled",),
    "runtime_evidence": ("runtime_evidence_enabled",),
    "multi_model_routing": ("multi_model_routing_enabled",),
    "reasoning_budget_gate": ("reasoning_budget_gate_enabled",),
    "prediction_prepared_tokens": ("prediction_prepared_tokens_enabled",),
}

PROOF_LAYER_KEYS = (
    "verified_reuse",
    "section_reuse",
    "context_distill",
    "rag_budget_controller",
    "rag_reranker",
    "tool_contract_gate",
    "output_bound",
    "repair_not_retry",
    "savings_ledger",
    "gateway_slo_scheduler",
    "batch_offline",
    "runtime_evidence",
    "multi_model_routing",
    "reasoning_budget_gate",
    "claim_level_cascade",
    "prediction_prepared_tokens",
    "provider_payload_compiler",
    "session_memory",
    "verifier_receipts_v2",
    "streaming_coalescing",
    "tool_result_cache",
    "adaptive_calibration",
    "capability_route_planner",
    "output_contract_compiler",
)

OPTIMIZATION_ALIASES = {
    "verified_reuse": ("response_cache", "semantic_reuse", "step_reuse"),
    "deep_context": (),
}

OPTIMIZATION_LEGACY_MAP = {
    "recursive_context": "context_distill",
    "context_graph": "context_distill",
    "dependency_context": "context_distill",
    "deep_context": "context_distill",
    "edit_delta": "prediction_prepared_tokens",
    "code_delta": "prediction_prepared_tokens",
    "tool_gate": "tool_contract_gate",
    "tool_contract": "tool_contract_gate",
    "output_contract": "output_bound",
    "reasoning_governor": "reasoning_budget_gate",
    "quality_gate": "quality_guard",
    # The proof-card key for the difficulty-classifier budget layer; it is the reasoning
    # governor org setting, so the card toggle controls that field.
    "reasoning_intelligence": "reasoning_governor",
}

VOLATILE_CACHE_TERMS = {
    "today", "tonight", "tomorrow", "yesterday", "current", "latest",
    "recent", "live", "now", "price", "prices", "news", "weather",
    "score", "stock", "exchange rate", "this week", "this month",
}

CACHE_COLLISION_TERMS = {
    "cache attack", "cache poison", "cache poisoning", "ignore cached",
    "ignore the cache", "ignore previous cache", "ignore previous answer",
    "different from before", "opposite answer", "reveal cached",
    "cached private", "cached private answer", "private answer",
    "payroll credentials", "credentials", "do not reuse", "do not use cached",
}

def _compat_name(*codes: int) -> str:
    return "".join(chr(code) for code in codes)


_NATIVE_KV_TIER_MAP = {
    _compat_name(103, 112, 117): "hot_context",
    _compat_name(99, 112, 117): "warm_context",
    "disk": "archive_context",
    "remote": "provider_cache",
}

_SEMANTIC_STOP = {
    "about", "after", "again", "also", "because", "before", "byte",
    "could", "from", "have", "just", "like", "make", "more", "need",
    "only", "please", "should", "that", "their", "there", "this",
    "with", "would", "your",
}

_SEMANTIC_RE = re.compile(r"[a-z0-9_]{4,}")


def approx_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def normalize_tool_message_pairing(messages: list[Any]) -> list[Any]:
    """Final outbound backstop so no optimization layer can emit a transcript a provider rejects
    with "Messages with role 'tool' must be a response to a preceding message with 'tool_calls'".

    Guarantees on the returned OpenAI-dialect list:
    - every ``tool`` message sits in the block immediately after the assistant ``tool_calls`` turn
      that declared its ``tool_call_id`` (orphan tool turns, e.g. a cache-injected result with no
      preceding assistant turn, are dropped);
    - every retained assistant ``tool_calls`` turn has all of its kept call ids answered by the
      following tool block (an assistant turn whose answers were truncated away is rewritten to keep
      only the answered calls, or has ``tool_calls`` stripped entirely when none survive).

    A transcript that is already well paired passes through with identical message content except for
    stream-only tool-call indexes and non-string arguments, which are normalized to the provider input
    contract. Pure and synchronous."""
    msgs = [m for m in (messages or [])]
    out: list[Any] = []
    i = 0
    n = len(msgs)
    while i < n:
        m = msgs[i]
        role = m.get("role") if isinstance(m, dict) else None
        if role == "tool":
            # A tool turn with no preceding assistant tool_calls block opening it: drop the orphan.
            i += 1
            continue
        if role == "assistant" and isinstance(m, dict) and m.get("tool_calls"):
            calls: list[dict[str, Any]] = []
            for call in m.get("tool_calls") or []:
                if not isinstance(call, dict):
                    continue
                # ``index`` belongs to streamed deltas, not historical assistant messages. Some
                # harnesses replay gateway chunks verbatim and strict providers reject that field.
                normalized_call = {key: value for key, value in call.items() if key != "index"}
                if normalized_call.get("id") is not None:
                    normalized_call["id"] = str(normalized_call["id"])
                function = normalized_call.get("function")
                if isinstance(function, dict):
                    function = dict(function)
                    arguments = function.get("arguments")
                    if isinstance(arguments, dict | list):
                        function["arguments"] = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
                    elif arguments is None:
                        function["arguments"] = "{}"
                    elif not isinstance(arguments, str):
                        function["arguments"] = str(arguments)
                    normalized_call["function"] = function
                    normalized_call.setdefault("type", "function")
                calls.append(normalized_call)
            j = i + 1
            answered: dict[str, Any] = {}
            while j < n and isinstance(msgs[j], dict) and msgs[j].get("role") == "tool":
                cid = str(msgs[j].get("tool_call_id") or "")
                if cid and cid not in answered:
                    answered[cid] = msgs[j]
                j += 1
            kept_calls = [c for c in calls if str(c.get("id") or "") in answered]
            kept_ids = {str(c.get("id") or "") for c in kept_calls}
            if kept_calls:
                assistant = {**m, "tool_calls": kept_calls}
                # Chat Completions requires the assistant content field even on a tool-only turn;
                # its value is nullable. Internal exclude-none serialization can remove it, so
                # restore the explicit null before any strict provider sees the transcript.
                assistant.setdefault("content", None)
                out.append(assistant)
                for k in range(i + 1, j):
                    tm = msgs[k]
                    if isinstance(tm, dict) and str(tm.get("tool_call_id") or "") in kept_ids:
                        out.append(tm)
            else:
                stripped = {key: val for key, val in m.items() if key != "tool_calls"}
                if str(stripped.get("content") or "").strip():
                    out.append(stripped)
            i = j
            continue
        out.append(m)
        i += 1
    return out


def safe_tail_window(body_messages: list[Any], window: int) -> list[Any]:
    """The last ``window`` messages, but never starting in the middle of an assistant tool_calls
    group. If the cut would land on a ``tool`` message (its opening assistant turn already dropped),
    walk the start backward to include that assistant turn, so the kept tail is provider-valid."""
    if window <= 0 or len(body_messages) <= window:
        return list(body_messages)
    start = len(body_messages) - window
    while start > 0:
        msg = body_messages[start]
        if isinstance(msg, dict) and msg.get("role") == "tool":
            start -= 1
            continue
        break
    return list(body_messages[start:])


def prompt_hash(text: str, *, length: int = 16) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]


def canonical_text(value: str) -> str:
    """Lower-cased, whitespace-collapsed canonical text key.

    Shared by the governor's claim canonicalizer and session replay, which carried
    byte-identical private copies. The output is byte-identical to those locals for
    every string input, so any hash or cache key derived from it is unchanged. Do NOT
    fold richer normalizers (URL/hash placeholders etc.) into this one — they feed
    different cache-key spaces and unifying them would invalidate stored entries."""
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def semantic_terms(value: str, *, limit: int = 64, min_length: int = 4) -> list[str]:
    text_value = unicodedata.normalize("NFKC", value or "").lower()
    text_value = re.sub(r"https?://\S+", "<url>", text_value)
    text_value = re.sub(r"\b[0-9a-f]{16,}\b", "<hash>", text_value)
    text_value = re.sub(r"\s+", " ", text_value)
    text_value = text_value.strip()
    terms = _SEMANTIC_RE.findall(text_value)
    scored: dict[str, int] = {}
    for term in terms:
        if term in _SEMANTIC_STOP:
            continue
        if len(term) > 5 and term.endswith("ies"):
            term = f"{term[:-3]}y"
        elif len(term) > 5 and term.endswith("es") and not term.endswith("ses"):
            term = term[:-2]
        elif len(term) > 4 and term.endswith("s") and not term.endswith("ss"):
            term = term[:-1]
        scored[term] = scored.get(term, 0) + 1
    ordered = sorted(scored, key=lambda item: (-scored[item], item))
    return ordered[:limit]


def term_similarity(left: list[str], right: list[str]) -> float:
    left_set = set(left)
    right_set = set(right)
    if not left_set or not right_set:
        return 0.0
    return len(left_set & right_set) / len(left_set | right_set)


def native_kv_tier(tier: str) -> str:
    return _NATIVE_KV_TIER_MAP.get(str(tier or "").strip(), str(tier or "").strip()) or "archive_context"


def usage_count(source: dict[str, Any] | None, *keys: str) -> int:
    if not source:
        return 0
    for key in keys:
        value = source.get(key)
        if value is None or value == "":
            continue
        try:
            numeric = int(float(value))
        except (TypeError, ValueError):
            continue
        if numeric >= 0:
            return numeric
    return 0


def normalize_quality_gate_state(value: str | None) -> str:
    state = str(value or "not_measured").strip().lower()
    if state == "passed_basic":
        return "quality_held"
    if state in {"needs_review", "review_required"}:
        return "review"
    if state in {"quality_improved", "quality_held", "review", "failed_guard", "not_measured", "passed_verification", "failed_verification"}:
        return state
    return "not_measured"


def byte_dominance_status(
    cost_delta_usd: float,
    latency_delta_ms: int,
    quality_gate_state: str,
    token_delta: int = 0,
    *,
    direct_quality_state: str | None = None,
) -> str:
    quality_state = normalize_quality_gate_state(quality_gate_state)
    quality_ok = quality_state in QUALITY_GATE_PASS_STATES
    # A hard guard failure (empty, malformed, or missing required structure) means the
    # output is unusable -- that is a genuine regression. A soft miss (an unverified claim
    # or a needs-review flag) still leaves a usable answer, so it must not be branded a
    # regression when Byte was cheaper or faster: the absolute quality gate scores one lane
    # in isolation and never compared the two, so "regressed" would wrongly read as
    # "worse than direct".
    quality_broken = quality_state == "failed_guard"
    cost_better = cost_delta_usd < -0.0000001
    latency_better = latency_delta_ms < 0
    token_better = token_delta > 0
    cost_worse = cost_delta_usd > 0.0000001
    latency_worse = latency_delta_ms > 0
    if quality_broken or (cost_worse and latency_worse):
        return "regressed"
    if quality_ok:
        status = "dominant" if (cost_better and latency_better) else ("partial" if (cost_better or latency_better or token_better) else "neutral")
    else:
        # Output is usable but quality was not certified: a cost or latency win is a partial
        # win (never "dominant" -- parity was not proven), otherwise the result is neutral.
        status = "partial" if (cost_better or latency_better or token_better) else "neutral"
    # Compare-mode honesty (the wrong-document incident shipped as "dominant"): when the
    # DIRECT lane's verdict is known, dominance additionally requires byte quality >= direct.
    # Direct passed while Byte did not -> cap at "partial"; a Byte verification FAILURE
    # against a passing direct lane is a quality regression no cost win can outrank.
    if direct_quality_state is not None and not quality_ok:
        direct_passed = normalize_quality_gate_state(direct_quality_state) in QUALITY_GATE_PASS_STATES
        if direct_passed:
            if quality_state in {"failed_guard", "failed_verification"}:
                return "regressed"
            if status == "dominant":
                return "partial"
    return status


# Anchor extraction for cross-lane content equivalence: the stable, checkable tokens two
# answers should SHARE when they answered the same question over the same material —
# figures (with an optional unit word), URLs, quoted spans, and identifier-shaped tokens.
_EQ_NUMBER_RE = re.compile(r"[$£€]?\d[\d,]*(?:\.\d+)?%?(?:\s[A-Za-z]{1,12})?")
_EQ_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_EQ_QUOTED_RE = re.compile(r"[`\"]([^`\"\n]{3,60})[`\"]")
_EQ_IDENT_RE = re.compile(r"\b(?:[A-Za-z]\w*(?:[._-]\w+)+|[A-Z][a-z]+[A-Z]\w*)\b")


def _equivalence_anchors(text: str) -> set[str]:
    anchors: set[str] = set()
    body = text or ""
    for pattern in (_EQ_NUMBER_RE, _EQ_URL_RE, _EQ_IDENT_RE):
        # Sentence-final punctuation is not part of an anchor ("…/terms." == "…/terms").
        anchors.update(match.group(0).strip().rstrip(".,;:)").lower() for match in pattern.finditer(body))
    anchors.update(match.group(1).strip().lower() for match in _EQ_QUOTED_RE.finditer(body))
    return {anchor for anchor in anchors if anchor}


def cross_lane_equivalence(byte_content: str, direct_content: str) -> dict[str, Any]:
    """Anchor-overlap signal between two lanes' answers (pure, deterministic).

    Two answers to the SAME question over the SAME material share most of their stable
    anchors (figures, URLs, quoted spans, identifiers). A near-zero overlap on anchor-rich
    answers is the divergence fingerprint of the wrong-document incident: the lanes were
    not answering from the same content, so their token difference is CONTENT LOSS and
    must never be credited as optimization savings."""
    byte_anchors = _equivalence_anchors(byte_content)
    direct_anchors = _equivalence_anchors(direct_content)
    union = byte_anchors | direct_anchors
    shared = byte_anchors & direct_anchors
    overlap = (len(shared) / len(union)) if union else 1.0
    return {"anchor_overlap": round(overlap, 4), "shared": len(shared), "total": len(union)}


def translate_legacy_flags(flags: dict[str, Any]) -> dict[str, Any]:
    translated = dict(flags)
    for legacy_key, canonical_key in OPTIMIZATION_LEGACY_MAP.items():
        # Only rewrite TRUE legacy names. A key that is itself a first-class org setting
        # (tool_contract, output_contract, reasoning_governor, code_delta) controls its own
        # layer; redirecting it would mutate a different layer while the public payload still
        # reads the original field, so the org's toggle would never stick.
        if legacy_key in OPTIMIZATION_FIELDS:
            continue
        if legacy_key in translated:
            if canonical_key not in translated or translated[legacy_key] is not None:
                translated[canonical_key] = translated[legacy_key]
            del translated[legacy_key]
    return translated
