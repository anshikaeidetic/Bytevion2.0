from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

from .byte_utils import approx_tokens, prompt_hash, semantic_terms
from .native_adapters import BYTE_COMPATIBLE, BYTE_GENERATIVE, BYTE_MESSAGES, BYTE_PRIVATE, BYTE_REASONING, normalize_adapter_profile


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
        "supports_stream_usage": compatible_family or reasoning_family or messages_family,
        "unsupported_params": _unsupported_params(profile, lowered),
    }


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
    system_items: list[dict[str, Any]] = []
    body_items: list[dict[str, Any]] = []
    seen_system: set[str] = set()
    deduped_lines = 0
    local_splitter_tokens_saved = 0
    local_splitter_status = "skipped"
    adaptive_shots_tokens_saved = 0
    adaptive_shots_before = 0
    adaptive_shots_after = 0
    adaptive_shots_status = "skipped"
    for message in messages:
        role = str(message.get("role") or "user")
        item = dict(message)
        text = _message_text(item)
        if role == "system":
            key = _canonical_text(text)
            if key and key in seen_system:
                continue
            if key:
                seen_system.add(key)
            item["content"] = _compact_instruction_text(text)
            system_items.append(item)
        else:
            compacted, removed = _compact_user_repetition(text)
            compacted, shot_metrics = _adaptive_many_shot_select(compacted, query_text=query_text, preset=preset)
            compacted, split_metrics = _byte_local_splitter(
                compacted,
                query_text=query_text,
                preset=preset,
                context_kind=context_kind,
                intent_class=intent_class,
            )
            if removed:
                deduped_lines += removed
            local_splitter_tokens_saved += int(split_metrics.get("tokens_saved") or 0)
            if split_metrics.get("status") == "optimized":
                local_splitter_status = "optimized"
            elif local_splitter_status == "skipped" and split_metrics.get("status"):
                local_splitter_status = str(split_metrics.get("status"))
            adaptive_shots_tokens_saved += int(shot_metrics.get("tokens_saved") or 0)
            adaptive_shots_before += int(shot_metrics.get("shots_before") or 0)
            adaptive_shots_after += int(shot_metrics.get("shots_after") or 0)
            if shot_metrics.get("status") == "optimized":
                adaptive_shots_status = "optimized"
            elif adaptive_shots_status == "skipped" and shot_metrics.get("status"):
                adaptive_shots_status = str(shot_metrics.get("status"))
            if compacted != text:
                item["content"] = compacted
            body_items.append(item)
    compiled = [*system_items, *body_items]
    compiled_tokens = sum(approx_tokens(_message_text(item)) for item in compiled)
    stable_prefix = "\n\n".join(_message_text(item) for item in system_items if _message_text(item).strip())
    stable_tokens = approx_tokens(stable_prefix)
    dynamic_tokens = max(0, compiled_tokens - stable_tokens)
    profile = model_capability_profile(adapter_profile, model_ref)
    cache_floor = 1024 if profile.get("supports_implicit_prefix_cache") or profile.get("supports_prompt_cache_key") or profile.get("supports_prompt_cache_control") else 0
    cache_key_seed = stable_prefix or str(metadata.get("workspace_id") or metadata.get("session_id") or model_ref)
    cacheable = stable_tokens >= cache_floor if cache_floor else False
    status = "cache_aligned" if cacheable else "aligned_below_cache_floor" if cache_floor else "compiled"
    if deduped_lines or compiled_tokens < original_tokens:
        status = "deduped_cache_aligned" if cacheable else "deduped"
    hints = {
        "cache_key": "byte_" + prompt_hash(cache_key_seed, length=24),
        "cacheable": cacheable,
        "cache_floor_tokens": cache_floor,
        "stable_prefix_hash": hashlib.sha256(cache_key_seed.encode("utf-8")).hexdigest()[:24],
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
            "deduped_lines": deduped_lines,
            "cache_floor_tokens": cache_floor,
            "local_splitter_status": local_splitter_status,
            "local_splitter_tokens_saved": local_splitter_tokens_saved,
            "adaptive_shots_status": adaptive_shots_status,
            "adaptive_shots_before": adaptive_shots_before,
            "adaptive_shots_after": adaptive_shots_after,
            "adaptive_shots_tokens_saved": adaptive_shots_tokens_saved,
            "byte_method_stack": [
                "Byte Prompt Cache Alignment",
                "Byte Local Splitter" if local_splitter_status == "optimized" else "",
                "Byte Adaptive Shots" if adaptive_shots_status == "optimized" else "",
            ],
        },
        hints=hints,
    )


def apply_prompt_hints(payload: dict[str, Any], capability: dict[str, Any], prompt_metrics: dict[str, Any], hints: dict[str, Any], metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    metadata = metadata or {}
    next_payload = dict(payload)
    cacheable_tokens = int(prompt_metrics.get("cacheable_prefix_tokens") or 0)
    if cacheable_tokens and capability.get("supports_prompt_cache_key"):
        next_payload["prompt_cache_key"] = str(hints.get("cache_key") or "")
        if capability.get("supports_extended_prompt_cache") and str(metadata.get("cache_retention") or "24h").lower() in {"24h", "extended"}:
            next_payload["prompt_cache_retention"] = "24h"
        prompt_metrics["provider_cache_hint"] = "prompt_cache_key"
    elif cacheable_tokens and capability.get("supports_prompt_cache_control"):
        next_payload["prompt_cache_enabled"] = True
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
) -> tuple[dict[str, Any], dict[str, Any]]:
    prompt = "\n".join(_message_text(item) for item in messages if str(item.get("role") or "user") != "system")
    difficulty = _difficulty(prompt, intent_class)
    next_payload = dict(payload)
    applied = "none"
    budget_tokens = 0
    if capability.get("supports_reasoning_effort"):
        effort = "minimal" if difficulty == "simple" and preset in {"max_savings", "lowest_latency", "balanced"} else "low" if difficulty != "hard" else "medium"
        next_payload["reasoning_effort"] = effort
        applied = f"reasoning_effort:{effort}"
    elif capability.get("supports_thinking_budget"):
        if difficulty == "simple":
            budget_tokens = 0
        elif difficulty == "hard":
            budget_tokens = -1
        else:
            budget_tokens = 512 if preset in {"max_savings", "lowest_latency"} else 1024
        next_payload["thinking_budget"] = budget_tokens
        applied = f"thinking_budget:{budget_tokens}"
    elif capability.get("supports_thinking_level"):
        level = "minimal" if difficulty == "simple" else "high" if difficulty == "hard" else "low"
        next_payload["thinking_level"] = level
        applied = f"thinking_level:{level}"
    elif capability.get("supports_adaptive_effort") and difficulty in {"simple", "normal", "hard"}:
        effort = "low" if difficulty == "simple" else "medium" if difficulty == "normal" else "high"
        next_payload["adaptive_effort"] = effort
        applied = f"adaptive_effort:{effort}"
    return next_payload, {
        "status": "applied" if applied != "none" else "observed",
        "difficulty": difficulty,
        "applied": applied,
        "budget_tokens": budget_tokens,
    }


def govern_output_payload(
    payload: dict[str, Any],
    *,
    prompt: str,
    intent_class: str,
    preset: str,
    output_bound_enabled: bool,
    compiler_enabled: bool,
    has_response_format: bool,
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
        if preset in {"balanced", "max_savings", "lowest_latency"}:
            next_payload["max_tokens"] = cap
            return next_payload, {"status": "bounded", "cap": cap, "tokens_saved": 0}
        return payload, {"status": "skipped", "tokens_saved": 0}
    try:
        numeric = int(current)
    except (TypeError, ValueError):
        return dict(payload), {"status": "skipped", "tokens_saved": 0}
    if numeric <= cap:
        return dict(payload), {"status": "already_bounded", "cap": numeric, "tokens_saved": 0}
    next_payload["max_tokens"] = cap
    return next_payload, {"status": "bounded", "cap": cap, "tokens_saved": max(0, numeric - cap)}


def build_evidence_sketch(chunks: list[dict[str, str]], query_text: str, *, max_chunks: int, max_tokens: int) -> tuple[list[dict[str, str]], dict[str, Any], str]:
    before_tokens = sum(approx_tokens(item.get("text", "")) for item in chunks)
    if not chunks:
        return [], {"status": "skipped", "coverage": 0.0, "tokens_saved": 0}, ""
    query_terms = set(semantic_terms(query_text, limit=96))
    scored: list[tuple[int, int, dict[str, str]]] = []
    for index, chunk in enumerate(chunks):
        text = f"{chunk.get('source', '')} {chunk.get('text', '')}"
        terms = set(semantic_terms(text, limit=128))
        scored.append((len(query_terms & terms), index, chunk))
    best_score = max((score for score, _index, _chunk in scored), default=0)
    coverage = 0.0 if not query_terms else min(1.0, best_score / max(1, min(len(query_terms), 12)))
    selected: list[dict[str, str]] = []
    used = 0
    for score, _index, chunk in sorted(scored, key=lambda item: (-item[0], item[1])):
        if score <= 0 and selected:
            continue
        sketch = _chunk_sketch(chunk, query_terms)
        tokens = approx_tokens(sketch["text"])
        if len(selected) >= max_chunks or used + tokens > max_tokens:
            continue
        selected.append(sketch)
        used += tokens
    if not selected:
        selected = [_chunk_sketch(chunk, query_terms) for chunk in chunks[: max(1, min(max_chunks, len(chunks)))]]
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
    return re.sub(r"\s+", " ", text.strip().lower())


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


def _byte_local_splitter(
    text: str,
    *,
    query_text: str,
    preset: str,
    context_kind: str,
    intent_class: str,
) -> tuple[str, dict[str, Any]]:
    before = approx_tokens(text)
    if before < 900 or preset == "reliability_first":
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
    max_lines = 80 if preset in {"max_savings", "lowest_latency"} else 140 if preset == "balanced" else 220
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
        ranked = sorted(
            keep,
            key=lambda index: (
                0 if index < 24 or index >= len(lines) - 16 else 1,
                -len(set(semantic_terms(lines[index], limit=32)) & query_terms),
                index,
            ),
        )[:max_lines]
        keep = set(ranked)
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
    cap = 3 if preset == "max_savings" else 4 if preset == "lowest_latency" else 6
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


def _difficulty(prompt: str, intent_class: str) -> str:
    lowered = prompt.lower()
    tokens = approx_tokens(prompt)
    hard_terms = ("proof", "derive", "architecture", "security", "migration", "debug", "fix", "tradeoff", "edge case", "math", "equation")
    simple_terms = ("summarize", "rewrite", "classify", "extract", "format", "list")
    if intent_class in {"code_edit", "full_generation"} or tokens > 1600 or any(term in lowered for term in hard_terms):
        return "hard"
    if tokens < 220 and any(term in lowered for term in simple_terms):
        return "simple"
    return "normal"


def _protected_generation(prompt: str, intent_class: str) -> bool:
    lowered = prompt.lower()
    return intent_class == "full_generation" or any(term in lowered for term in ("complete file", "full code", "entire code", "do not shorten", "verbatim"))


def _output_cap(intent_class: str, preset: str, has_response_format: bool) -> int:
    if has_response_format or intent_class == "structured_output":
        if preset == "max_savings":
            return 384
        if preset == "lowest_latency":
            return 320
        if preset == "reliability_first":
            return 768
        return 512
    if intent_class == "short_answer":
        return 160 if preset == "max_savings" else 192 if preset == "lowest_latency" else 320 if preset == "reliability_first" else 256
    if intent_class == "code_example":
        return 1024
    if intent_class == "code_edit":
        return 1536
    if preset == "max_savings":
        return 640
    if preset == "lowest_latency":
        return 512
    if preset == "reliability_first":
        return 1280
    return 1024


def _chunk_sketch(chunk: dict[str, str], query_terms: set[str]) -> dict[str, str]:
    source = str(chunk.get("source") or "")[:160]
    chunk_id = str(chunk.get("id") or "")[:80]
    text = str(chunk.get("text") or "")
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]
    selected: list[str] = []
    for sentence in sentences:
        terms = set(semantic_terms(sentence, limit=48))
        if query_terms & terms:
            selected.append(sentence)
        if len(selected) >= 4:
            break
    if not selected:
        selected = sentences[:2] if sentences else [text[:600]]
    compact = " ".join(selected)
    if len(compact) > 1200:
        compact = compact[:1200].rsplit(" ", 1)[0]
    return {"id": chunk_id, "source": source, "text": compact.strip()}
