from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any

from byte_prefix_engine.engine import model_prefix_cache_floor, resolve_prefix_boundary
from byte_reasoning.engine import byte_reasoning_difficulty

from .byte_utils import approx_tokens, canonical_text, prompt_hash, semantic_terms
from .native_adapters import (
    BYTE_COMPATIBLE,
    BYTE_GENERATIVE,
    BYTE_MESSAGES,
    BYTE_PRIVATE,
    BYTE_REASONING,
    model_supports_vision,
    normalize_adapter_profile,
)


@dataclass(slots=True)
class PromptModuleResult:
    messages: list[dict[str, Any]]
    metrics: dict[str, Any]
    hints: dict[str, Any]


def model_capability_profile(adapter_profile: str | None, model_ref: str) -> dict[str, Any]:
    profile = normalize_adapter_profile(adapter_profile)
    model = str(model_ref or "")
    lowered = model.lower()
    compatible_family = profile in {BYTE_COMPATIBLE, BYTE_PRIVATE}
    reasoning_family = profile == BYTE_REASONING
    messages_family = profile == BYTE_MESSAGES
    generative_family = profile == BYTE_GENERATIVE
    is_modern_compatible = compatible_family and (
        lowered.startswith("gpt-")
        or lowered.startswith("o1")
        or lowered.startswith("o3")
        or lowered.startswith("o4")
        or "gpt" in lowered
    )
    supports_reasoning_effort = is_modern_compatible and (
        lowered.startswith("gpt-5")
        or lowered.startswith("o1")
        or lowered.startswith("o3")
        or lowered.startswith("o4")
        or "reason" in lowered
    )
    supports_extended_prompt_cache = is_modern_compatible and (
        lowered.startswith("gpt-5")
        or lowered.startswith("gpt-4.1")
    )
    supports_thinking_budget = generative_family and ("2.5" in lowered or "flash" in lowered)
    supports_thinking_level = generative_family and bool(re.search(r"(^|[-_/])3(\.|-|_|$)", lowered))
    # OpenAI json_object mode is widely supported on gpt-3.5-turbo-1106+ and
    # all gpt-4/o-series models. json_schema (strict) lands on gpt-4o (2024-08-06)+
    # and the o-series; the gpt-4o-mini/gpt-4o families and any gpt-5 also qualify.
    supports_json_object = is_modern_compatible
    supports_json_schema_strict = is_modern_compatible and (
        "4o" in lowered
        or lowered.startswith("o1")
        or lowered.startswith("o3")
        or lowered.startswith("o4")
        or lowered.startswith("gpt-5")
        or lowered.startswith("gpt-4.1")
    )
    return {
        "status": "active",
        "adapter_profile": profile,
        "model_ref": model,
        "family": "messages" if messages_family else "generative" if generative_family else "reasoning" if reasoning_family else "compatible",
        "supports_prompt_cache_key": is_modern_compatible,
        "supports_extended_prompt_cache": supports_extended_prompt_cache,
        "supports_prompt_cache_control": messages_family,
        "supports_implicit_prefix_cache": generative_family or is_modern_compatible,
        "supports_reasoning_effort": supports_reasoning_effort,
        "supports_adaptive_effort": messages_family and any(term in lowered for term in ("opus", "sonnet", "haiku")),
        "supports_thinking_budget": supports_thinking_budget,
        "supports_thinking_level": supports_thinking_level,
        "supports_prediction": is_modern_compatible,
        "supports_structured_output": compatible_family or generative_family,
        "supports_json_object": supports_json_object,
        "supports_json_schema_strict": supports_json_schema_strict,
        "supports_stream_usage": compatible_family or reasoning_family or messages_family,
        "supports_vision": model_supports_vision(adapter_profile, model),
        "unsupported_params": _unsupported_params(profile, lowered),
    }


# Per-family accepted reasoning_effort vocabulary. GPT-5 rejects "minimal" on the Chat
# Completions / Responses API (only low|medium|high are valid there), so the global effort
# tier (which can emit "minimal" at the lowest levels) MUST be clamped into the target
# family's accepted set before it is sent. The o-series (o1/o3/o4) is the one family that
# does accept "minimal", so it keeps the full vocabulary. Any other reasoning model whose
# family we cannot positively identify drops to the conservative low|medium|high set, so an
# unknown reasoning model can never emit "minimal" and 4xx the request. The clamp is order-
# preserving on the shared tier scale (minimal < low < medium < high): when the chosen tier
# is not in the family set we round UP to the nearest accepted tier (never below "low"), so a
# clamp never reduces effort below what the family supports -- never-worse on quality.
_REASONING_EFFORT_ORDER = ("minimal", "low", "medium", "high")
_GPT5_REASONING_EFFORTS = ("low", "medium", "high")
_O_SERIES_REASONING_EFFORTS = ("minimal", "low", "medium", "high")
_DEFAULT_REASONING_EFFORTS = ("low", "medium", "high")


def reasoning_effort_vocab(model_ref: str) -> tuple[str, ...]:
    """Return the ordered tuple of reasoning_effort values the model's provider family accepts.

    gpt-5* -> (low, medium, high)  -- the GPT-5 API rejects "minimal".
    o1/o3/o4 -> (minimal, low, medium, high) -- the o-series accepts the full vocabulary.
    any other reasoning model -> (low, medium, high) -- conservative; never emits "minimal".
    """
    lowered = str(model_ref or "").lower()
    if lowered.startswith("gpt-5"):
        return _GPT5_REASONING_EFFORTS
    if lowered.startswith(("o1", "o3", "o4")):
        return _O_SERIES_REASONING_EFFORTS
    return _DEFAULT_REASONING_EFFORTS


def _clamp_reasoning_effort_to_family(effort: str, model_ref: str) -> str:
    """Clamp a globally-chosen reasoning_effort tier into the model family's accepted set.

    Order-preserving on the minimal<low<medium<high scale: an accepted tier is returned
    unchanged; a rejected tier (e.g. "minimal" for gpt-5) is lifted to the nearest accepted
    tier at or above it (so it never drops effort below the family floor), falling back to the
    family's strongest tier if nothing at-or-above is accepted."""
    vocab = reasoning_effort_vocab(model_ref)
    if effort in vocab:
        return effort
    try:
        idx = _REASONING_EFFORT_ORDER.index(effort)
    except ValueError:
        # Unrecognized tier string: hand back the family's first (lowest) accepted tier.
        return vocab[0]
    for candidate in _REASONING_EFFORT_ORDER[idx:]:
        if candidate in vocab:
            return candidate
    return vocab[-1]


def _unsupported_params(profile: str, lowered_model: str) -> list[str]:
    unsupported: list[str] = []
    if profile == BYTE_GENERATIVE:
        unsupported.extend(["response_format", "prediction"])
    if profile == BYTE_MESSAGES:
        unsupported.extend(["response_format", "prediction", "stream_options"])
        if "4.7" in lowered_model:
            unsupported.extend(["temperature", "top_p"])
    if profile == BYTE_REASONING:
        unsupported.extend(["prompt_cache_key", "prompt_cache_retention"])
    return sorted(set(unsupported))


# Highest sampling temperature each provider family's API will accept. The
# Anthropic Messages API validates temperature in [0, 1] and 4xxes above 1.0;
# the OpenAI-compatible Chat Completions API, Google's generative API, and the
# reasoning family accept up to 2.0. Used as the hard emission ceiling for
# adaptive_temperature so an in-repo intent band (e.g. the creative/brainstorm
# 1.4) can never be sent out of range — the P0 never-worse fix.
_ANTHROPIC_MESSAGES_TEMPERATURE_MAX = 1.0
_OPENAI_COMPATIBLE_TEMPERATURE_MAX = 2.0


def provider_temperature_max(capability: dict[str, Any]) -> float:
    """Return the maximum sampling temperature the target provider accepts, from
    a ``model_capability_profile`` dict. 1.0 for the Anthropic Messages family
    (its API rejects temperature > 1.0); 2.0 for the OpenAI-compatible /
    generative / reasoning families. Defaults to the permissive 2.0 for an
    unrecognized/missing profile so this never narrows behaviour beyond the
    known-restrictive Anthropic case."""
    profile = str((capability or {}).get("adapter_profile") or "")
    if profile == BYTE_MESSAGES:
        return _ANTHROPIC_MESSAGES_TEMPERATURE_MAX
    return _OPENAI_COMPATIBLE_TEMPERATURE_MAX


def compile_prompt_module(
    messages: list[dict[str, Any]],
    *,
    adapter_profile: str | None,
    model_ref: str,
    metadata: dict[str, Any] | None = None,
) -> PromptModuleResult:
    metadata = metadata or {}
    preset = str(metadata.get("preset") or "balanced")
    context_kind = str(metadata.get("context_kind") or "")
    intent_class = str(metadata.get("intent_class") or "")
    query_text = str(metadata.get("query_text") or _latest_user_text(messages))
    original_tokens = sum(approx_tokens(_message_text(item)) for item in messages)
    compiled_items = _compile_prompt_items(messages, query_text=query_text, preset=preset, context_kind=context_kind, intent_class=intent_class)
    system_items = list(compiled_items["system_items"])
    body_items = list(compiled_items["body_items"])
    body_metrics = dict(compiled_items["metrics"])
    compiled = [*system_items, *body_items]
    compiled_tokens = sum(approx_tokens(_message_text(item)) for item in compiled)
    profile = model_capability_profile(adapter_profile, model_ref)
    # Real per-model prompt-cache floor (plan C / A4, B-L5): Opus 2048, else 1024 — the single
    # authoritative floor from the prefix engine, shared with plan_breakpoints so the two can never
    # disagree. 0 when the model has no prefix-cache surface (today's behaviour for those models).
    _has_cache_surface = profile.get("supports_implicit_prefix_cache") or profile.get("supports_prompt_cache_key") or profile.get("supports_prompt_cache_control")
    cache_floor = model_prefix_cache_floor(model_ref) if _has_cache_surface else 0
    stable_prefix = "\n\n".join(_message_text(item) for item in system_items if _message_text(item).strip())
    stable_source = "system"
    stable_tokens = approx_tokens(stable_prefix)
    if _needs_compiled_prefix(cache_floor, stable_tokens, compiled_tokens):
        stable_prefix = _compiled_prefix_for_cache(compiled, cache_floor)
        stable_tokens = approx_tokens(stable_prefix)
        stable_source = "compiled_prefix"
    dynamic_tokens = max(0, compiled_tokens - stable_tokens)
    cache_key_seed = (
        str(metadata.get("byte_dense_prefix_hash") or "")
        or stable_prefix
        or str(metadata.get("workspace_id") or metadata.get("session_id") or model_ref)
    )
    cacheable = stable_tokens >= cache_floor if cache_floor else False
    status = "cache_aligned" if cacheable else "aligned_below_cache_floor" if cache_floor else "compiled"
    deduped_lines = int(body_metrics.get("deduped_lines") or 0)
    if deduped_lines or compiled_tokens < original_tokens:
        status = "deduped_cache_aligned" if cacheable else "deduped"
    # Unify the stable-prefix boundary on the prefix engine's single authoritative resolver (plan C /
    # A3), ending the governor-vs-engine split. The resolver returns the index of the last stable
    # message; for a system-only stable region this equals len(system_items)-1 (the historical value),
    # so this is never-worse for the common case while staying correct for tools + stable-history. Never
    # raises (degrades to the system-block boundary).
    try:
        _boundary = resolve_prefix_boundary(compiled, capability=profile)
        stable_prefix_boundary = int(_boundary.get("boundary", -1))
        if stable_prefix_boundary < 0:
            stable_prefix_boundary = len(system_items) - 1 if system_items else -1
    except Exception:
        stable_prefix_boundary = len(system_items) - 1 if system_items else -1
    hints = {
        "cache_key": "byte_" + prompt_hash(cache_key_seed, length=24),
        "cacheable": cacheable,
        "cache_floor_tokens": cache_floor,
        "stable_prefix_hash": hashlib.sha256(cache_key_seed.encode("utf-8")).hexdigest()[:24],
        "stable_prefix_boundary": stable_prefix_boundary,
    }
    return PromptModuleResult(
        messages=compiled,
        metrics={
            "status": status,
            "original_tokens": original_tokens,
            "compiled_tokens": compiled_tokens,
            "tokens_saved": max(0, original_tokens - compiled_tokens),
            "stable_prefix_tokens": stable_tokens,
            "dynamic_tokens": dynamic_tokens,
            "cacheable_prefix_tokens": stable_tokens if cacheable else 0,
            "deduped_lines": int(body_metrics.get("deduped_lines") or 0),
            "cache_floor_tokens": cache_floor,
            "local_splitter_status": str(body_metrics.get("local_splitter_status") or "skipped"),
            "local_splitter_tokens_saved": int(body_metrics.get("local_splitter_tokens_saved") or 0),
            "adaptive_shots_status": str(body_metrics.get("adaptive_shots_status") or "skipped"),
            "adaptive_shots_before": int(body_metrics.get("adaptive_shots_before") or 0),
            "adaptive_shots_after": int(body_metrics.get("adaptive_shots_after") or 0),
            "adaptive_shots_tokens_saved": int(body_metrics.get("adaptive_shots_tokens_saved") or 0),
            "prompt_distill_status": str(body_metrics.get("prompt_distill_status") or "skipped"),
            "prompt_distill_method": str(body_metrics.get("prompt_distill_method") or ""),
            "prompt_distill_tokens_saved": int(body_metrics.get("prompt_distill_tokens_saved") or 0),
            "dictionary_distill_status": str(body_metrics.get("dictionary_distill_status") or "skipped"),
            "dictionary_distill_entries": int(body_metrics.get("dictionary_distill_entries") or 0),
            "dictionary_distill_tokens_saved": int(body_metrics.get("dictionary_distill_tokens_saved") or 0),
            "cacheable_prefix_source": stable_source if cacheable else "",
            # Only the methods that actually ran -- empty placeholder strings used to
            # leak into UI arrays ("Byte Prompt Cache Alignment", "", "", "").
            "byte_method_stack": [
                name
                for name, ran in (
                    ("Byte Prompt Cache Alignment", True),
                    ("Byte Local Splitter", body_metrics.get("local_splitter_status") == "optimized"),
                    ("Byte Adaptive Shots", body_metrics.get("adaptive_shots_status") == "optimized"),
                    ("Byte Prompt Distill", body_metrics.get("prompt_distill_status") == "optimized"),
                )
                if ran
            ],
        },
        hints=hints,
    )


def apply_prompt_hints(payload: dict[str, Any], capability: dict[str, Any], prompt_metrics: dict[str, Any], hints: dict[str, Any], metadata: dict[str, Any] | None = None, *, provider_cache_signals: bool = True) -> dict[str, Any]:
    metadata = metadata or {}
    next_payload = dict(payload)
    cacheable_tokens = int(prompt_metrics.get("cacheable_prefix_tokens") or 0)
    if not provider_cache_signals:
        # Org opt-out (D4): with provider_cache_signals off this writer emits NO provider cache
        # directive (no prompt_cache_key / retention / enabled / boundary). Everything else the
        # hint applier does (the explicit cached-content passthrough below, which forwards the
        # CALLER's own pinned content rather than emitting a gateway directive) is unaffected.
        prompt_metrics["provider_cache_hint"] = "disabled"
    elif cacheable_tokens and capability.get("supports_prompt_cache_key"):
        next_payload["prompt_cache_key"] = str(hints.get("cache_key") or "")
        if capability.get("supports_extended_prompt_cache") and str(metadata.get("cache_retention") or "24h").lower() in {"24h", "extended"}:
            next_payload["prompt_cache_retention"] = "24h"
        prompt_metrics["provider_cache_hint"] = "prompt_cache_key"
    elif cacheable_tokens and capability.get("supports_prompt_cache_control"):
        next_payload["prompt_cache_enabled"] = True
        # Explicit None handling (D1): a stable-prefix boundary of 0 (ONE system message -- the
        # textbook prompt-cache shape) is falsy, and ``int(value or -1)`` collapsed it to the -1
        # sentinel, so the downstream adapter never marked the system block and provider prompt
        # caching silently never engaged. Only a genuinely missing boundary maps to -1.
        _boundary = hints.get("stable_prefix_boundary")
        next_payload["prompt_cache_boundary"] = -1 if _boundary is None else int(_boundary)
        prompt_metrics["provider_cache_hint"] = "cache_control"
    elif capability.get("supports_implicit_prefix_cache"):
        prompt_metrics["provider_cache_hint"] = "implicit_prefix"
    else:
        prompt_metrics["provider_cache_hint"] = "none"
    cached_content = str(metadata.get("cached_content_name") or metadata.get("cachedContent") or "").strip()
    if cached_content and capability.get("family") == "generative":
        next_payload["cached_content_name"] = cached_content
        prompt_metrics["provider_cache_hint"] = "explicit_cached_content"
    return next_payload


def govern_reasoning_payload(
    payload: dict[str, Any],
    *,
    capability: dict[str, Any],
    messages: list[dict[str, Any]],
    intent_class: str,
    preset: str,
    effort_override: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    score = _difficulty_score(messages, intent_class)
    level = _difficulty_level_from_score(score)
    if effort_override is not None:
        # A trained, promotion-gated learned reasoning policy refines the heuristic effort tier. The
        # caller passes None for a cold-start / untrained org (and whenever the phase is off or shadow),
        # so the heuristic level is untouched there -- never-worse. Clamp into the governor's band.
        level = max(1, min(10, int(effort_override)))
    # P2-5 (D8): a MULTI-PART ask (two+ questions, conjoined tasks) needs at least a
    # medium budget. Scored on the LATEST user message only - scanning the whole
    # conversation flooring level 6 made the savings tiers unreachable in any long chat.
    user_text = next(
        (str(item.get("content") or "") for item in reversed(messages) if str(item.get("role") or "user") == "user"),
        "",
    )
    multi_part = user_text.count("?") >= 2 or bool(
        re.search(r"\b(?:and (?:also|then)|then also|additionally|as well as)\b|;\s*(?:then|also)\b", user_text, re.IGNORECASE)
    )
    if multi_part:
        level = max(level, 6)
    difficulty = "simple" if level <= 3 else "hard" if level >= 8 else "normal"
    next_payload = dict(payload)
    applied = "none"
    budget_tokens = 0
    if capability.get("supports_reasoning_effort"):
        effort_map = {1: "minimal", 2: "minimal", 3: "low", 4: "low", 5: "low",
                      6: "medium", 7: "medium", 8: "medium", 9: "high", 10: "high"}
        if preset in {"max_savings", "lowest_latency", "maximum"}:
            effort_map.update({3: "minimal", 4: "minimal", 5: "low", 6: "low", 7: "medium"})
        effort = effort_map.get(level, "medium")
        # P2-5 (D8): the effort never drops below the provider default ("medium")
        # unless the prompt is CONFIDENTLY simple — savings presets used to push a
        # normal-difficulty prompt to minimal/low and starve the answer.
        if difficulty != "simple" and effort in {"minimal", "low"}:
            effort = "medium"
        # Clamp the globally-chosen tier into the target family's accepted reasoning_effort
        # vocabulary: gpt-5* never emits "minimal" (its API 4xxes on it), the o-series keeps the
        # full set, and an unknown reasoning model drops to low|medium|high. The clamp only ever
        # rounds an unaccepted tier UP to the nearest accepted one, so it is never-worse on quality.
        effort = _clamp_reasoning_effort_to_family(effort, str(capability.get("model_ref") or ""))
        next_payload["reasoning_effort"] = effort
        applied = f"reasoning_effort:{effort}"
    elif capability.get("supports_thinking_budget"):
        budget_map = {
            1: 0, 2: 128, 3: 256, 4: 512, 5: 1024,
            6: 2048, 7: 4096, 8: 8192, 9: -1, 10: -1,
        }
        if preset in {"max_savings", "lowest_latency", "maximum"}:
            budget_map.update({2: 0, 3: 128, 4: 256, 5: 512, 6: 1024, 7: 2048, 8: 4096})
        budget_tokens = budget_map.get(level, 1024)
        next_payload["thinking_budget"] = budget_tokens
        applied = f"thinking_budget:{budget_tokens}"
    elif capability.get("supports_thinking_level"):
        level_map = {1: "minimal", 2: "minimal", 3: "low", 4: "low", 5: "low",
                     6: "medium", 7: "medium", 8: "high", 9: "high", 10: "high"}
        thinking_level = level_map.get(level, "medium")
        next_payload["thinking_level"] = thinking_level
        applied = f"thinking_level:{thinking_level}"
    elif capability.get("supports_adaptive_effort"):
        effort_map = {1: "low", 2: "low", 3: "low", 4: "low", 5: "medium",
                      6: "medium", 7: "medium", 8: "high", 9: "high", 10: "high"}
        effort = effort_map.get(level, "medium")
        next_payload["adaptive_effort"] = effort
        applied = f"adaptive_effort:{effort}"
    return next_payload, {
        "status": "applied" if applied != "none" else "observed",
        "difficulty": difficulty,
        "difficulty_score": round(score, 4),
        "difficulty_level": level,
        "applied": applied,
        "budget_tokens": budget_tokens,
        "effort_override": effort_override,
    }


# D5: when Byte itself introduces a ceiling on a reasoning model, the hidden
# reasoning pass spends from the same budget as the visible answer — the ceiling
# carries headroom so the answer is never starved by its own thinking.
_REASONING_CAP_HEADROOM = 4


def govern_output_payload(
    payload: dict[str, Any],
    *,
    prompt: str,
    intent_class: str,
    preset: str,
    output_bound_enabled: bool,
    compiler_enabled: bool,
    has_response_format: bool,
    capability: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not compiler_enabled:
        return dict(payload), {"status": "disabled", "tokens_saved": 0}
    if not output_bound_enabled:
        return dict(payload), {"status": "skipped", "tokens_saved": 0}
    if _protected_generation(prompt, intent_class):
        return dict(payload), {"status": "preserved_artifact", "tokens_saved": 0}
    cap = _output_cap(intent_class, preset, has_response_format)
    if cap <= 0:
        return dict(payload), {"status": "skipped", "tokens_saved": 0}
    next_payload = dict(payload)
    current = next_payload.get("max_tokens")
    if current is None:
        # P2-2 (D5): a CAP-LESS request is never given an arbitrary ceiling on a
        # plain model — the old injected cap truncated full answers (the resume-
        # thinness mechanism). Only a reasoning-capable model gets a ceiling, with
        # headroom for the hidden reasoning pass, and the injection is stamped
        # ``cap_injected`` so the request card shows Byte introduced it.
        profile = capability or {}
        supports_reasoning = bool(
            profile.get("supports_reasoning_effort")
            or profile.get("supports_thinking_budget")
            or profile.get("supports_thinking_level")
            or profile.get("supports_adaptive_effort")
        )
        if supports_reasoning and preset in {"balanced", "max_savings", "lowest_latency", "maximum"}:
            reasoning_cap = cap * _REASONING_CAP_HEADROOM
            next_payload["max_tokens"] = reasoning_cap
            return next_payload, {"status": "bounded", "cap": reasoning_cap, "tokens_saved": 0, "cap_injected": True}
        return dict(payload), {"status": "uncapped_passthrough", "tokens_saved": 0, "cap_injected": False}
    try:
        numeric = int(current)
    except (TypeError, ValueError):
        return dict(payload), {"status": "skipped", "tokens_saved": 0}
    if numeric <= cap:
        return dict(payload), {"status": "already_bounded", "cap": numeric, "tokens_saved": 0, "cap_injected": False}
    next_payload["max_tokens"] = cap
    return next_payload, {"status": "bounded", "cap": cap, "tokens_saved": max(0, numeric - cap), "cap_injected": False}


# Written by byte_rag.reranker on each chunk; when present we order by the reranker's final
# (post-MMR) order instead of re-deriving relevance from query-term overlap here.
_RERANK_SCORE_KEY = "_byte_rerank_score"


def build_evidence_sketch(chunks: list[dict[str, str]], query_text: str, *, max_chunks: int, max_tokens: int) -> tuple[list[dict[str, str]], dict[str, Any], str]:
    before_tokens = sum(approx_tokens(item.get("text", "")) for item in chunks)
    if not chunks:
        return [], {"status": "skipped", "coverage": 0.0, "tokens_saved": 0}, ""
    query_terms = set(semantic_terms(query_text, limit=96))
    per_chunk_budget = max(80, max_tokens // max(1, min(max_chunks, len(chunks))))
    scored: list[tuple[int, float, int, dict[str, str]]] = []
    for index, chunk in enumerate(chunks):
        text = f"{chunk.get('source', '')} {chunk.get('text', '')}"
        terms = set(semantic_terms(text, limit=128))
        overlap = len(query_terms & terms)
        # Order by the reranker's carried score when it ran; otherwise by query-term overlap.
        rank = float(chunk[_RERANK_SCORE_KEY]) if _RERANK_SCORE_KEY in chunk else float(overlap)
        scored.append((overlap, rank, index, chunk))
    best_score = max((overlap for overlap, _rank, _index, _chunk in scored), default=0)
    coverage = 0.0 if not query_terms else min(1.0, best_score / max(1, min(len(query_terms), 12)))
    selected: list[dict[str, str]] = []
    used = 0
    for overlap, _rank, _index, chunk in sorted(scored, key=lambda item: (-item[1], item[2])):
        # In legacy (non-reranked) mode keep skipping zero-overlap chunks once something is
        # selected; in reranked mode the reranker already ordered by relevance, so trust it.
        if overlap <= 0 and selected and _RERANK_SCORE_KEY not in chunk:
            continue
        sketch = _chunk_sketch(chunk, query_terms, max_tokens=per_chunk_budget)
        tokens = approx_tokens(sketch["text"])
        if len(selected) >= max_chunks or used + tokens > max_tokens:
            continue
        selected.append(sketch)
        used += tokens
    if not selected:
        selected = [_chunk_sketch(chunk, query_terms, max_tokens=per_chunk_budget) for chunk in chunks[: max(1, min(max_chunks, len(chunks)))]]
        used = sum(approx_tokens(item["text"]) for item in selected)
    text = "\n".join(f"[{index + 1}] id={item['id']} source={item['source']}\n{item['text']}" for index, item in enumerate(selected))
    return selected, {
        "status": "sketched" if coverage >= 0.18 else "guarded",
        "coverage": round(coverage, 4),
        "chunks_before": len(chunks),
        "chunks_after": len(selected),
        "tokens_before": before_tokens,
        "tokens_after": used,
        "tokens_saved": max(0, before_tokens - used),
    }, text


def verifier_receipts_v3(prompt: str, content: str, *, intent_class: str, required_terms_preserved: bool, base_receipts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    receipts = [dict(item) for item in base_receipts]
    lowered = prompt.lower()
    finish_complete = bool(content.strip()) and not content.rstrip().endswith(("...", "[truncated]"))
    receipts.append({"type": "completion", "passed": finish_complete, "score": 0.95 if finish_complete else 0.25, "reason": "complete output" if finish_complete else "output appears incomplete"})
    if any(term in lowered for term in ("cite", "citation", "source", "reference")):
        has_citation = bool(re.search(r"\[[0-9]+\]|\[source:|\(source:|https?://", content, re.I))
        receipts.append({"type": "citation_shape", "passed": has_citation, "score": 0.9 if has_citation else 0.25, "reason": "citation markers present" if has_citation else "citation markers missing"})
    if intent_class in {"code_example", "code_edit"}:
        balanced = content.count("```") % 2 == 0
        receipts.append({"type": "code_fence_balance", "passed": balanced, "score": 0.9 if balanced else 0.2, "reason": "code fences balanced" if balanced else "code fences unbalanced"})
    if not required_terms_preserved:
        receipts.append({"type": "protected_terms", "passed": False, "score": 0.2, "reason": "required terms missing"})
    return receipts


def _message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(item.get("text") or "") for item in content if isinstance(item, dict))
    return str(content or "")


def _latest_user_text(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if str(message.get("role") or "user") == "user":
            text = _message_text(message)
            if text.strip():
                return text
    return "\n".join(_message_text(item) for item in messages if _message_text(item).strip())


def _canonical_text(text: str) -> str:
    # Shared canonical key (byte-identical to the old local body, hashes unchanged).
    return canonical_text(text)


def _compact_instruction_text(text: str) -> str:
    lines = [line.strip() for line in text.splitlines()]
    compacted = [line for line in lines if line]
    return "\n".join(compacted) if compacted else text.strip()


def _compact_user_repetition(text: str) -> tuple[str, int]:
    if "```" in text or len(text) < 400:
        return text, 0
    lines = text.splitlines()
    counts: dict[str, int] = {}
    for line in lines:
        key = _canonical_text(line)
        if key:
            counts[key] = counts.get(key, 0) + 1
    removed = 0
    next_lines: list[str] = []
    seen: dict[str, int] = {}
    for line in lines:
        key = _canonical_text(line)
        if not key or counts.get(key, 0) <= 2:
            next_lines.append(line)
            continue
        seen[key] = seen.get(key, 0) + 1
        if seen[key] == 1:
            next_lines.append(f"{line} (repeated {counts[key]}x)")
        else:
            removed += 1
    return "\n".join(next_lines), removed


def _compile_prompt_items(
    messages: list[dict[str, Any]],
    *,
    query_text: str,
    preset: str,
    context_kind: str,
    intent_class: str,
) -> dict[str, Any]:
    system_items: list[dict[str, Any]] = []
    body_items: list[dict[str, Any]] = []
    metrics = _empty_body_metrics()
    seen_system: set[str] = set()
    # P2-3 (D12): the FINAL user message is the live question — the repetition
    # rewrite, splitter, shot selector, and prompt distill never touch it.
    last_user_index = -1
    for index, message in enumerate(messages):
        if str(message.get("role") or "user") == "user" and _message_text(dict(message)).strip():
            last_user_index = index
    for index, message in enumerate(messages):
        item = dict(message)
        text = _message_text(item)
        if str(message.get("role") or "user") == "system":
            system_item = _compile_system_item(item, text, seen_system)
            if system_item is not None:
                system_items.append(system_item)
            continue
        if index == last_user_index:
            body_items.append(item)
            continue
        body_item, body_metrics = _compile_body_item(item, text, query_text=query_text, preset=preset, context_kind=context_kind, intent_class=intent_class)
        body_items.append(body_item)
        _merge_body_metrics(metrics, body_metrics)
    return {"system_items": system_items, "body_items": body_items, "metrics": metrics}


def _empty_body_metrics() -> dict[str, Any]:
    return {
        "deduped_lines": 0,
        "local_splitter_tokens_saved": 0,
        "local_splitter_status": "skipped",
        "adaptive_shots_tokens_saved": 0,
        "adaptive_shots_before": 0,
        "adaptive_shots_after": 0,
        "adaptive_shots_status": "skipped",
        "prompt_distill_tokens_saved": 0,
        "prompt_distill_status": "skipped",
        "prompt_distill_method": "",
        "dictionary_distill_tokens_saved": 0,
        "dictionary_distill_entries": 0,
        "dictionary_distill_status": "skipped",
    }


def _compile_system_item(item: dict[str, Any], text: str, seen_system: set[str]) -> dict[str, Any] | None:
    key = _canonical_text(text)
    if key and key in seen_system:
        return None
    if key:
        seen_system.add(key)
    item["content"] = _compact_instruction_text(text)
    return item


def _compile_body_item(
    item: dict[str, Any],
    text: str,
    *,
    query_text: str,
    preset: str,
    context_kind: str,
    intent_class: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    compacted, removed = _compact_user_repetition(text)
    compacted, shot_metrics = _adaptive_many_shot_select(compacted, query_text=query_text, preset=preset)
    compacted, split_metrics = _byte_local_splitter(compacted, query_text=query_text, preset=preset, context_kind=context_kind, intent_class=intent_class)
    compacted, distill_metrics = _byte_prompt_distill(compacted, query_text=query_text, preset=preset, context_kind=context_kind, intent_class=intent_class)
    if compacted != text:
        item["content"] = compacted
    return item, {"removed": removed, "split": split_metrics, "shots": shot_metrics, "distill": distill_metrics}


def _merge_body_metrics(total: dict[str, Any], item: dict[str, Any]) -> None:
    split_metrics = dict(item.get("split") or {})
    shot_metrics = dict(item.get("shots") or {})
    distill_metrics = dict(item.get("distill") or {})
    total["deduped_lines"] = _metric_int(total, "deduped_lines") + _metric_int(item, "removed")
    total["local_splitter_tokens_saved"] = _metric_int(total, "local_splitter_tokens_saved") + _metric_int(split_metrics, "tokens_saved")
    total["local_splitter_status"] = _rollup_status(_metric_str(total, "local_splitter_status", "skipped"), _metric_str(split_metrics, "status", ""))
    total["adaptive_shots_tokens_saved"] = _metric_int(total, "adaptive_shots_tokens_saved") + _metric_int(shot_metrics, "tokens_saved")
    total["adaptive_shots_before"] = _metric_int(total, "adaptive_shots_before") + _metric_int(shot_metrics, "shots_before")
    total["adaptive_shots_after"] = _metric_int(total, "adaptive_shots_after") + _metric_int(shot_metrics, "shots_after")
    total["adaptive_shots_status"] = _rollup_status(_metric_str(total, "adaptive_shots_status", "skipped"), _metric_str(shot_metrics, "status", ""))
    total["prompt_distill_tokens_saved"] = _metric_int(total, "prompt_distill_tokens_saved") + _metric_int(distill_metrics, "tokens_saved")
    total["prompt_distill_status"] = _rollup_status(_metric_str(total, "prompt_distill_status", "skipped"), _metric_str(distill_metrics, "status", ""))
    total["prompt_distill_method"] = _metric_str(distill_metrics, "method", _metric_str(total, "prompt_distill_method", ""))
    total["dictionary_distill_tokens_saved"] = _metric_int(total, "dictionary_distill_tokens_saved") + _metric_int(distill_metrics, "dictionary_tokens_saved")
    total["dictionary_distill_entries"] = _metric_int(total, "dictionary_distill_entries") + _metric_int(distill_metrics, "dictionary_entries")
    total["dictionary_distill_status"] = _rollup_status(_metric_str(total, "dictionary_distill_status", "skipped"), _metric_str(distill_metrics, "dictionary_status", ""))


def _metric_int(source: dict[str, Any], key: str) -> int:
    value = source.get(key)
    return int(value) if value else 0


def _metric_str(source: dict[str, Any], key: str, default: str) -> str:
    value = source.get(key)
    return str(value) if value else default


def _rollup_status(current: str, next_status: str) -> str:
    if not next_status:
        return current
    if next_status == "optimized" or current == "optimized":
        return "optimized"
    return next_status if current == "skipped" else current


def _byte_local_splitter(
    text: str,
    *,
    query_text: str,
    preset: str,
    context_kind: str,
    intent_class: str,
) -> tuple[str, dict[str, Any]]:
    before = approx_tokens(text)
    if _local_splitter_disabled(before, preset):
        return text, {"status": "skipped", "tokens_saved": 0}
    if _protected_generation(text, intent_class):
        return text, {"status": "preserved_artifact", "tokens_saved": 0}
    lowered = text.lower()
    code_like = context_kind == "code" or any(term in lowered for term in ("```", "traceback", "diff --git", "@@", "def ", "class ", "export "))
    if not code_like and before < 1600:
        return text, {"status": "skipped", "tokens_saved": 0}

    query_terms = set(semantic_terms(query_text, limit=72))
    lines = text.splitlines()
    if len(lines) < 80:
        return text, {"status": "skipped", "tokens_saved": 0}
    max_lines = 80 if preset in {"max_savings", "lowest_latency", "maximum"} else 140 if preset == "balanced" else 220
    keep: set[int] = set()
    structural_re = re.compile(
        r"^\s*(?:from\s+\S+\s+import|import\s+\S+|class\s+\w+|def\s+\w+|async\s+def\s+\w+|"
        r"export\s+(?:function|const|class)|function\s+\w+|interface\s+\w+|type\s+\w+|"
        r"@@|diff\s+--git|[+\-]{3}\s+\S+|File\s+\".+\"|Traceback|FAILED|ERROR|TO" r"DO|FIX" r"ME)"
    )
    for index, line in enumerate(lines):
        stripped = line.strip()
        if index < 24 or index >= len(lines) - 16:
            keep.add(index)
            continue
        if structural_re.search(line):
            keep.update(range(max(0, index - 1), min(len(lines), index + 3)))
            continue
        terms = set(semantic_terms(stripped, limit=32))
        if query_terms and terms & query_terms:
            keep.update(range(max(0, index - 1), min(len(lines), index + 2)))

    if len(keep) > max_lines:
        selected_indexes = sorted(
            keep,
            key=lambda index: (
                0 if index < 24 or index >= len(lines) - 16 else 1,
                -len(set(semantic_terms(lines[index], limit=32)) & query_terms),
                index,
            ),
        )[:max_lines]
        keep = set(selected_indexes)
    if len(keep) >= len(lines) * 0.82:
        return text, {"status": "within_budget", "tokens_saved": 0}
    selected = [lines[index] for index in sorted(keep)]
    omitted = len(lines) - len(selected)
    compacted = "\n".join(
        [
            f"Byte Local Splitter retained {len(selected)} of {len(lines)} lines; {omitted} low-signal lines omitted.",
            *selected,
        ]
    )
    after = approx_tokens(compacted)
    saved = max(0, before - after)
    if saved < 120:
        return text, {"status": "skipped", "tokens_saved": 0}
    return compacted, {"status": "optimized", "tokens_saved": saved, "lines_before": len(lines), "lines_after": len(selected)}


def _local_splitter_disabled(tokens: int, preset: str) -> bool:
    return tokens < 900 or preset == "reliability_first"


def _adaptive_many_shot_select(text: str, *, query_text: str, preset: str) -> tuple[str, dict[str, Any]]:
    if preset == "reliability_first":
        return text, {"status": "skipped", "tokens_saved": 0, "shots_before": 0, "shots_after": 0}
    markers = list(re.finditer(r"(?im)^(?:#{1,6}\s*)?(?:example|case|sample)\s*[\w.-]*\s*[:\-].*$", text))
    if len(markers) < 6:
        return text, {"status": "skipped", "tokens_saved": 0, "shots_before": len(markers), "shots_after": len(markers)}
    query_terms = set(semantic_terms(query_text, limit=96))
    tail_markers = [match.start() for match in re.finditer(r"(?im)^(?:task|question|request|now|user request)\s*[:\-]", text)]
    tail_start = next((pos for pos in tail_markers if pos > markers[0].start()), len(text))
    example_markers = [marker for marker in markers if marker.start() < tail_start]
    if len(example_markers) < 6:
        return text, {"status": "skipped", "tokens_saved": 0, "shots_before": len(example_markers), "shots_after": len(example_markers)}
    prefix = text[: example_markers[0].start()].rstrip()
    suffix = text[tail_start:].lstrip() if tail_start < len(text) else ""
    segments: list[tuple[int, int, str]] = []
    for index, marker in enumerate(example_markers):
        start = marker.start()
        end = example_markers[index + 1].start() if index + 1 < len(example_markers) else tail_start
        block = text[start:end].strip()
        terms = set(semantic_terms(block, limit=96))
        score = len(terms & query_terms)
        segments.append((score, index, block))
    cap = 3 if preset in {"max_savings", "maximum"} else 4 if preset == "lowest_latency" else 6
    selected_indexes = sorted(index for _score, index, _block in sorted(segments, key=lambda item: (-item[0], item[1]))[:cap])
    if len(selected_indexes) >= len(segments):
        return text, {"status": "within_budget", "tokens_saved": 0, "shots_before": len(segments), "shots_after": len(segments)}
    selected_blocks = [segments[index][2] for index in selected_indexes]
    compacted_parts = [part for part in [prefix, f"Byte Adaptive Shots retained {len(selected_blocks)} of {len(segments)} examples.", "\n\n".join(selected_blocks), suffix] if part]
    compacted = "\n\n".join(compacted_parts)
    saved = max(0, approx_tokens(text) - approx_tokens(compacted))
    if saved < 80:
        return text, {"status": "skipped", "tokens_saved": 0, "shots_before": len(segments), "shots_after": len(segments)}
    return compacted, {
        "status": "optimized",
        "tokens_saved": saved,
        "shots_before": len(segments),
        "shots_after": len(selected_blocks),
    }


def _byte_prompt_distill(
    text: str,
    *,
    query_text: str,
    preset: str,
    context_kind: str,
    intent_class: str,
) -> tuple[str, dict[str, Any]]:
    before = approx_tokens(text)
    metrics = {"status": "skipped", "tokens_saved": 0, "dictionary_status": "skipped", "dictionary_tokens_saved": 0}
    floor = 560 if preset in {"max_savings", "maximum"} else 720 if preset == "lowest_latency" else 1100
    if preset == "reliability_first" or before < floor or _protected_generation(text, intent_class):
        return text, metrics
    encoded, dictionary = _byte_dictionary_distill(text)
    if dictionary["status"] == "optimized":
        return encoded, {**metrics, **dictionary, "method": "dictionary_encoding", "dictionary_status": "optimized", "dictionary_tokens_saved": dictionary["tokens_saved"]}
    if context_kind == "code" or _looks_like_code_or_patch(text):
        return text, {**metrics, "dictionary_status": dictionary["status"]}
    distilled, salience = _byte_salience_distill(text, query_text=query_text, preset=preset)
    if salience["status"] == "optimized":
        return distilled, {**metrics, **salience, "method": "salience_chunks", "dictionary_status": dictionary["status"]}
    return text, {**metrics, "status": salience["status"], "dictionary_status": dictionary["status"]}


def _byte_dictionary_distill(text: str) -> tuple[str, dict[str, Any]]:
    lines = text.splitlines()
    if len(lines) < 18:
        return text, {"status": "skipped", "tokens_saved": 0}
    counts: dict[str, int] = {}
    originals: dict[str, str] = {}
    for line in lines:
        normalized = _canonical_text(line)
        if len(normalized) < 28:
            continue
        counts[normalized] = counts.get(normalized, 0) + 1
        originals.setdefault(normalized, line.strip())
    repeated = [key for key, count in counts.items() if count >= 3]
    if not repeated:
        return text, {"status": "skipped", "tokens_saved": 0}
    dictionary = {
        f"BD{index}": originals[key]
        for index, key in enumerate(sorted(repeated, key=lambda item: (-counts[item], item))[:20], start=1)
    }
    reverse = {_canonical_text(value): key for key, value in dictionary.items()}
    seen: set[str] = set()
    next_lines: list[str] = []
    for line in lines:
        normalized = _canonical_text(line)
        code = reverse.get(normalized)
        if not code:
            next_lines.append(line)
        elif normalized in seen:
            next_lines.append(code)
        else:
            seen.add(normalized)
            next_lines.append(line)
    header = ["Byte dictionary: read each code as the exact text below."]
    header.extend(f"{code}: {value}" for code, value in dictionary.items())
    encoded = "\n".join([*header, "", *next_lines]).strip()
    saved = max(0, approx_tokens(text) - approx_tokens(encoded))
    if saved < max(80, int(approx_tokens(text) * 0.12)):
        return text, {"status": "break_even_skipped", "tokens_saved": 0, "dictionary_entries": len(dictionary)}
    return encoded, {"status": "optimized", "tokens_saved": saved, "dictionary_entries": len(dictionary)}


def _byte_salience_distill(text: str, *, query_text: str, preset: str) -> tuple[str, dict[str, Any]]:
    units = _distill_units(text)
    if len(units) < 14:
        return text, {"status": "skipped", "tokens_saved": 0}
    before = approx_tokens(text)
    budget_ratio = 0.42 if preset in {"max_savings", "maximum"} else 0.5 if preset == "lowest_latency" else 0.62
    budget = max(320, int(before * budget_ratio))
    query_terms = set(semantic_terms(query_text, limit=96))
    selected = _select_distill_units(units, query_terms, budget)
    if len(selected) >= len(units):
        return text, {"status": "within_budget", "tokens_saved": 0}
    body = "\n".join(unit for _index, unit in selected)
    distilled = f"Byte prompt distillation retained source order, numbers, constraints, and query-relevant evidence.\n{body}".strip()
    after = approx_tokens(distilled)
    saved = max(0, before - after)
    if saved < max(128, int(before * 0.18)):
        return text, {"status": "break_even_skipped", "tokens_saved": 0}
    return distilled, {"status": "optimized", "tokens_saved": saved, "units_seen": len(units), "units_retained": len(selected)}


def _select_distill_units(units: list[str], query_terms: set[str], budget: int) -> list[tuple[int, str]]:
    scored = [(_distill_unit_score(unit, index, len(units), query_terms), index, unit) for index, unit in enumerate(units)]
    keep_indexes: set[int] = {index for score, index, _unit in scored if score >= 8}
    used = sum(approx_tokens(units[index]) for index in keep_indexes)
    for score, index, unit in sorted(scored, key=lambda item: (-item[0], item[1])):
        tokens = approx_tokens(unit)
        if index in keep_indexes or used + tokens > budget:
            continue
        if score <= 2 and keep_indexes:
            continue
        keep_indexes.add(index)
        used += tokens
    return [(index, units[index]) for index in sorted(keep_indexes)]


def _distill_unit_score(unit: str, index: int, total: int, query_terms: set[str]) -> int:
    lowered = unit.lower()
    terms = set(semantic_terms(unit, limit=80))
    score = min(12, len(terms & query_terms) * 3)
    if index < 4 or index >= max(0, total - 4):
        score += 6
    if re.search(r"(^|\n)\s*(#{1,6}|[A-Z][A-Za-z0-9 _/-]{2,}:)\s*", unit):
        score += 4
    if re.search(r"\b(must|required|constraint|error|failed|total|price|latency|cost|accuracy|source|id)\b", lowered):
        score += 5
    if re.search(r"\b\d+(?:[.,:/-]\d+)*%?\b", unit):
        score += 3
    return score


def _distill_units(text: str) -> list[str]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) >= 14:
        return lines
    parts = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]
    return parts if len(parts) >= len(lines) else lines


def _looks_like_code_or_patch(text: str) -> bool:
    return bool(re.search(r"```|diff --git|@@|Traceback|^\s*(def|class|import|export|function|const|interface)\s", text, re.M))


def _compiled_prefix_for_cache(messages: list[dict[str, Any]], floor_tokens: int) -> str:
    parts = [f"{item.get('role', 'user')}:{_message_text(item)}" for item in messages if _message_text(item).strip()]
    prefix = "\n\n".join(parts)
    target_chars = max(4096, floor_tokens * 4)
    if len(prefix) <= target_chars:
        return prefix
    cut = prefix.rfind("\n", 0, target_chars)
    return prefix[: cut if cut > target_chars // 2 else target_chars]


def _needs_compiled_prefix(cache_floor: int, stable_tokens: int, compiled_tokens: int) -> bool:
    return bool(cache_floor and stable_tokens < cache_floor and compiled_tokens >= cache_floor)


def _difficulty(prompt: str, intent_class: str) -> str:
    score = _difficulty_score_from_prompt(prompt, intent_class)
    level = _difficulty_level_from_score(score)
    return "simple" if level <= 3 else "hard" if level >= 8 else "normal"


def _difficulty_score(messages: list[dict[str, Any]], intent_class: str) -> float:
    # Delegate to the single canonical Byte difficulty estimator (byte_reasoning.engine),
    # preserving the long-standing governor behaviour of scoring only the non-system turns.
    body = [
        {"role": str(item.get("role") or "user"), "content": _message_text(item)}
        for item in messages
        if str(item.get("role") or "user") != "system"
    ]
    score, _features = byte_reasoning_difficulty(body, intent_class)
    return score


def _difficulty_level_from_score(score: float) -> int:
    return max(1, min(10, int(score * 10) + 1))


def _difficulty_score_from_prompt(prompt: str, intent_class: str) -> float:
    # Thin wrapper over the canonical estimator so every difficulty consumer (the reasoning
    # governor here and the reasoning budget in byte_reasoning.engine) shares one scorer.
    # Same return contract (a single float in [0, 1]) — govern_reasoning_payload is unchanged.
    score, _features = byte_reasoning_difficulty([{"role": "user", "content": prompt}], intent_class)
    return score


def conciseness_system_prompt(messages: list[dict[str, Any]], intent_class: str, preset: str) -> str | None:
    # Conciseness instructions never help when the output is already schema-bounded
    # (structured/JSON) — they only add prompt cost. Skipping keeps the no-opportunity
    # dominance guarantee (Byte never makes a request more expensive than going direct).
    if intent_class in {"full_generation", "creative", "structured_output"} or preset not in {"max_savings", "balanced", "lowest_latency", "maximum"}:
        return None
    prompt = "\n".join(_message_text(item) for item in messages if str(item.get("role") or "user") != "system")
    return "Be concise. Answer directly without preamble, caveats, or unnecessary elaboration." if _difficulty(prompt, intent_class) == "simple" else None


def _protected_generation(prompt: str, intent_class: str) -> bool:
    lowered = prompt.lower()
    return intent_class == "full_generation" or any(term in lowered for term in ("complete file", "full code", "entire code", "do not shorten", "verbatim"))


def _output_cap(intent_class: str, preset: str, has_response_format: bool) -> int:
    if has_response_format or intent_class == "structured_output":
        if preset in {"max_savings", "maximum"}:
            return 384
        if preset == "lowest_latency":
            return 320
        if preset == "reliability_first":
            return 768
        return 512
    if intent_class == "short_answer":
        return 160 if preset in {"max_savings", "maximum"} else 192 if preset == "lowest_latency" else 320 if preset == "reliability_first" else 256
    if intent_class == "code_example":
        return 1024
    if intent_class == "code_edit":
        return 1536
    if preset in {"max_savings", "maximum"}:
        return 640
    if preset == "lowest_latency":
        return 512
    if preset == "reliability_first":
        return 1280
    return 1024

_SALIENCE_RE = re.compile(r"\d+\.?\d*|https?://|[A-Z][a-z]+[A-Z]|`[^`]+`|\$\w+|[A-Z]{2,}")

def _chunk_sketch(chunk: dict[str, str], query_terms: set[str], *, max_tokens: int = 0) -> dict[str, str]:
    source, chunk_id, text = str(chunk.get("source") or "")[:160], str(chunk.get("id") or "")[:80], str(chunk.get("text") or "")
    sentences = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n{2,}", text) if p.strip()]
    if not sentences:
        return {"id": chunk_id, "source": source, "text": text[:600].strip()}
    q_len = max(1, min(len(query_terms), 12)) if query_terms else 1
    scored = sorted(
        ((min(1.0, (len(query_terms & set(semantic_terms(s, limit=48))) / q_len if query_terms else 0.0) + min(0.4, 0.08 * len(_SALIENCE_RE.findall(s))) + (0.05 if i == 0 else 0.0)), i, s) for i, s in enumerate(sentences)),
        key=lambda item: (-item[0], item[1]),
    )
    budget, selected, used = max_tokens or 300, [], 0
    for _sc, idx, s in scored:
        t = approx_tokens(s)
        if used + t > budget and selected:
            break
        selected.append((idx, s))
        used += t
    selected = sorted(selected or [(0, sentences[0])])
    compact = " ".join(s for _, s in selected)
    return {"id": chunk_id, "source": source, "text": (compact[:1200].rsplit(" ", 1)[0] if len(compact) > 1200 else compact).strip()}
