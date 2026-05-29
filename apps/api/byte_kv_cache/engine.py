from __future__ import annotations

import hashlib
import math
import re
from dataclasses import asdict, dataclass
from typing import Any

from byte_api.byte_utils import (
    approx_tokens,
    prompt_hash,
    semantic_terms,
    term_similarity,
)

BYTE_KV_TIERS = ("hot_context", "warm_context", "archive_context", "provider_cache")


@dataclass(frozen=True)
class ByteKVCacheConfig:
    policy_slug: str = "default"
    enabled: bool = True
    cache_mode: str = "hybrid"
    chunk_tokens: int = 256
    hot_context_tokens: int = 4096
    warm_context_tokens: int = 32768
    archive_context_tokens: int = 262144
    provider_cache_tokens: int = 0
    admission_min_tokens: int = 16
    ttl_seconds: int = 3600
    semantic_threshold: float = 0.62
    semantic_max_candidates: int = 12
    compression_mode: str = "turboquant"
    kv_quant_bits: float = 3.5
    recent_window_tokens: int = 128
    sink_tokens: int = 64


@dataclass(frozen=True)
class ByteKVCachePlan:
    policy_slug: str
    alias: str
    cache_mode: str
    prompt_hash: str
    chunk_count: int
    hit_chunks: int
    miss_chunks: int
    total_tokens: int
    hit_tokens: int
    exact_hit_tokens: int
    semantic_hit_tokens: int
    semantic_similarity: float
    miss_tokens: int
    hit_rate: float
    ttft_saved_ms: int
    transfer_ms: int
    kv_footprint_mb: float
    compressed_kv_footprint_mb: float
    kv_compression_ratio: float
    kv_compression_method: str
    kv_quality_floor: str
    provider_cache_tokens: int
    placement: list[dict[str, Any]]

    def model_dump(self) -> dict[str, Any]:
        return asdict(self)


def _clamp_int(value: int, low: int, high: int) -> int:
    return max(low, min(high, int(value)))


def normalize_config(config: ByteKVCacheConfig) -> ByteKVCacheConfig:
    cache_mode = str(config.cache_mode or "hybrid").strip().lower()
    if cache_mode not in {"normal", "semantic", "hybrid"}:
        cache_mode = "hybrid"
    return ByteKVCacheConfig(
        policy_slug=config.policy_slug or "default",
        enabled=bool(config.enabled),
        cache_mode=cache_mode,
        chunk_tokens=_clamp_int(config.chunk_tokens, 32, 4096),
        hot_context_tokens=max(0, int(config.hot_context_tokens)),
        warm_context_tokens=max(0, int(config.warm_context_tokens)),
        archive_context_tokens=max(0, int(config.archive_context_tokens)),
        provider_cache_tokens=max(0, int(config.provider_cache_tokens)),
        admission_min_tokens=_clamp_int(config.admission_min_tokens, 1, 4096),
        ttl_seconds=_clamp_int(config.ttl_seconds, 60, 2_592_000),
        semantic_threshold=max(0.25, min(0.95, float(config.semantic_threshold or 0.62))),
        semantic_max_candidates=_clamp_int(config.semantic_max_candidates, 1, 64),
        compression_mode=str(config.compression_mode or "turboquant").strip().lower(),
        kv_quant_bits=max(2.0, min(8.0, float(config.kv_quant_bits or 3.5))),
        recent_window_tokens=_clamp_int(config.recent_window_tokens, 0, 8192),
        sink_tokens=_clamp_int(config.sink_tokens, 0, 1024),
    )


def cache_chunk_signature(text: str) -> dict[str, Any]:
    terms = semantic_terms(text)
    digest = hashlib.sha256(" ".join(terms).encode("utf-8")).hexdigest()[:24] if terms else ""
    return {"fingerprint": digest, "terms": terms}


def _chunk_key(alias: str, text: str) -> str:
    payload = f"{alias}\0{re.sub(r'\s+', ' ', text.strip()).lower()}".encode()
    return hashlib.sha256(payload).hexdigest()


def _message_text(messages: list[dict]) -> str:
    parts: list[str] = []
    for message in messages:
        role = str(message.get("role") or "user").strip()
        content_raw = message.get("content")
        if isinstance(content_raw, str):
            content = content_raw.strip()
        elif isinstance(content_raw, list):
            content = "\n".join(
                str(item.get("text") or item.get("content") or "") for item in content_raw if isinstance(item, dict)
            ).strip()
        else:
            content = str(content_raw or "").strip()
        if content:
            parts.append(f"{role}: {content}")
    return "\n".join(parts).strip()


def _window_text(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    windows: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        if end < len(text):
            split = max(text.rfind(". ", start, end), text.rfind("\n", start, end), text.rfind(" ", start, end))
            if split > start + max_chars // 2:
                end = split + 1
        windows.append(text[start:end].strip())
        start = end
    return [item for item in windows if item]


def _chunks(text: str, chunk_tokens: int) -> list[str]:
    max_chars = max(128, chunk_tokens * 4)
    raw_segments = [segment.strip() for segment in re.split(r"\n{2,}", text) if segment.strip()]
    if not raw_segments:
        raw_segments = [text.strip()] if text.strip() else []
    segments: list[str] = []
    for segment in raw_segments:
        segments.extend(_window_text(segment, max_chars))
    merged: list[str] = []
    current = ""
    for segment in segments:
        candidate = f"{current}\n{segment}".strip() if current else segment
        if current and len(candidate) > max_chars:
            merged.append(current)
            current = segment
        else:
            current = candidate
    if current:
        merged.append(current)
    return merged


def _footprint_mb(tokens: int) -> float:
    return round((tokens * 16 * 1024) / (1024 * 1024), 5)


def _compressed_footprint_mb(tokens: int, config: ByteKVCacheConfig) -> float:
    if str(config.compression_mode) not in {"turboquant", "quantized"} or tokens <= 0:
        return _footprint_mb(tokens)
    protected = min(tokens, max(0, config.recent_window_tokens + config.sink_tokens))
    compressed = max(0, tokens - protected)
    base_bytes = 16 * 1024
    compressed_bytes = (protected * base_bytes) + (compressed * base_bytes * (config.kv_quant_bits / 16.0))
    return round(compressed_bytes / (1024 * 1024), 5)


def _compression_quality(config: ByteKVCacheConfig) -> str:
    if str(config.compression_mode) not in {"turboquant", "quantized"}:
        return "full_precision"
    if config.kv_quant_bits >= 3.5 and config.recent_window_tokens >= 64:
        return "near_lossless"
    if config.kv_quant_bits >= 2.5:
        return "guarded"
    return "aggressive"


def _compression_method(config: ByteKVCacheConfig) -> str:
    if str(config.compression_mode) not in {"turboquant", "quantized"}:
        return "full_precision"
    return f"byte_turboquant_{str(config.kv_quant_bits).rstrip('0').rstrip('.')}bit_recent_sink"


def _transfer_tokens(tokens: int, config: ByteKVCacheConfig) -> int:
    if str(config.compression_mode) not in {"turboquant", "quantized"}:
        return tokens
    protected = min(tokens, max(0, config.recent_window_tokens + config.sink_tokens))
    compressed = max(0, tokens - protected)
    return max(1, int(math.ceil(protected + compressed * (config.kv_quant_bits / 16.0))))


def _prefix_similarity(left: list[str], right: list[str]) -> float:
    if not left or not right:
        return 0.0
    common = 0
    for left_term, right_term in zip(left, right, strict=False):
        if left_term != right_term:
            break
        common += 1
    return common / max(1, min(len(left), len(right), 24))


def _tier_for_miss(tokens: int, config: ByteKVCacheConfig) -> str:
    if tokens < config.admission_min_tokens:
        return "warm_context" if config.warm_context_tokens else "archive_context"
    if config.provider_cache_tokens and tokens <= config.provider_cache_tokens:
        return "provider_cache"
    if config.hot_context_tokens and tokens <= config.hot_context_tokens:
        return "hot_context"
    if config.warm_context_tokens and tokens <= config.warm_context_tokens:
        return "warm_context"
    return "archive_context"


def _transfer_ms(tier: str, tokens: int) -> float:
    if tier == "provider_cache":
        return 0.2 + tokens * 0.002
    if tier == "hot_context":
        return 0.9 + tokens * 0.018
    if tier == "warm_context":
        return 4.0 + tokens * 0.055
    return 11.0 + tokens * 0.095


def build_cache_plan(
    *,
    alias: str,
    messages: list[dict[str, str]],
    config: ByteKVCacheConfig,
    existing_tiers: dict[str, str] | None = None,
    semantic_candidates: list[dict[str, Any]] | None = None,
) -> ByteKVCachePlan:
    config = normalize_config(config)
    text = _message_text(messages)
    _hash = prompt_hash(text, length=16)
    existing_tiers = existing_tiers or {}
    semantic_candidates = semantic_candidates or []
    if not config.enabled:
        return ByteKVCachePlan(
            policy_slug=config.policy_slug,
            alias=alias,
            cache_mode=config.cache_mode,
            prompt_hash=_hash,
            chunk_count=0,
            hit_chunks=0,
            miss_chunks=0,
            total_tokens=0,
            hit_tokens=0,
            exact_hit_tokens=0,
            semantic_hit_tokens=0,
            semantic_similarity=0.0,
            miss_tokens=0,
            hit_rate=0.0,
            ttft_saved_ms=0,
            transfer_ms=0,
            kv_footprint_mb=0.0,
            compressed_kv_footprint_mb=0.0,
            kv_compression_ratio=1.0,
            kv_compression_method=_compression_method(config),
            kv_quality_floor=_compression_quality(config),
            provider_cache_tokens=0,
            placement=[],
        )
    placement: list[dict[str, Any]] = []
    allow_semantic = config.cache_mode in {"semantic", "hybrid"}
    for index, chunk in enumerate(_chunks(text, config.chunk_tokens)):
        tokens = approx_tokens(chunk)
        key = _chunk_key(alias, chunk)
        hit = key in existing_tiers
        match_kind = "exact" if hit else "miss"
        matched_chunk_key = ""
        semantic_similarity = 0.0
        tier = existing_tiers[key] if hit else _tier_for_miss(tokens, config)
        signature = cache_chunk_signature(chunk)
        if not hit and allow_semantic:
            best: dict[str, Any] | None = None
            for candidate in semantic_candidates[: config.semantic_max_candidates]:
                candidate_key = str(candidate.get("chunk_key") or "")
                if not candidate_key or candidate_key == key:
                    continue
                candidate_terms = candidate.get("terms") or []
                if isinstance(candidate_terms, str):
                    candidate_terms = [item for item in candidate_terms.split() if item]
                sparse_score = term_similarity(signature["terms"], list(candidate_terms))
                score = max(sparse_score, (sparse_score * 0.65) + (_prefix_similarity(signature["terms"], list(candidate_terms)) * 0.35))
                if score >= config.semantic_threshold and (best is None or score > float(best.get("score") or 0.0)):
                    best = {**candidate, "score": score}
            if best is not None:
                hit = True
                match_kind = "semantic"
                matched_chunk_key = str(best.get("chunk_key") or "")
                tier = _native_tier_or_default(str(best.get("tier") or tier))
                semantic_similarity = float(best.get("score") or 0.0)
        admitted = hit or tokens >= config.admission_min_tokens
        placement.append(
            {
                "index": index,
                "chunk_key": key,
                "tier": tier if tier in BYTE_KV_TIERS else "warm_context",
                "hit": hit,
                "match_kind": match_kind,
                "matched_chunk_key": matched_chunk_key,
                "semantic_similarity": semantic_similarity,
                "semantic_fingerprint": signature["fingerprint"],
                "semantic_terms": signature["terms"],
                "admitted": admitted,
                "tokens": tokens,
                "byte_count": len(chunk.encode("utf-8")),
                "compressed_tokens_equiv": _transfer_tokens(tokens, config),
                "transfer_ms": round(_transfer_ms(tier, _transfer_tokens(tokens, config)), 3) if hit else 0.0,
            }
        )
    total_tokens = sum(int(item["tokens"]) for item in placement)
    hit_tokens = sum(int(item["tokens"]) for item in placement if item["hit"])
    exact_hit_tokens = sum(int(item["tokens"]) for item in placement if item["match_kind"] == "exact")
    semantic_hit_tokens = sum(int(item["tokens"]) for item in placement if item["match_kind"] == "semantic")
    semantic_scores = [float(item["semantic_similarity"]) for item in placement if item["match_kind"] == "semantic"]
    miss_tokens = max(0, total_tokens - hit_tokens)
    hit_chunks = sum(1 for item in placement if item["hit"])
    transfer_ms = int(math.ceil(sum(float(item["transfer_ms"]) for item in placement)))
    saved_ms = int(max(0, math.ceil(hit_tokens * 2.6 - transfer_ms)))
    full_footprint = _footprint_mb(total_tokens)
    compressed_footprint = _compressed_footprint_mb(total_tokens, config)
    return ByteKVCachePlan(
        policy_slug=config.policy_slug,
        alias=alias,
        cache_mode=config.cache_mode,
        prompt_hash=_hash,
        chunk_count=len(placement),
        hit_chunks=hit_chunks,
        miss_chunks=max(0, len(placement) - hit_chunks),
        total_tokens=total_tokens,
        hit_tokens=hit_tokens,
        exact_hit_tokens=exact_hit_tokens,
        semantic_hit_tokens=semantic_hit_tokens,
        semantic_similarity=round(sum(semantic_scores) / len(semantic_scores), 5) if semantic_scores else 0.0,
        miss_tokens=miss_tokens,
        hit_rate=round(hit_tokens / total_tokens, 5) if total_tokens else 0.0,
        ttft_saved_ms=saved_ms,
        transfer_ms=transfer_ms,
        kv_footprint_mb=full_footprint,
        compressed_kv_footprint_mb=compressed_footprint,
        kv_compression_ratio=round(full_footprint / compressed_footprint, 5) if compressed_footprint else 1.0,
        kv_compression_method=_compression_method(config),
        kv_quality_floor=_compression_quality(config),
        provider_cache_tokens=sum(int(item["tokens"]) for item in placement if item["tier"] == "provider_cache"),
        placement=placement,
    )


def _native_tier_or_default(tier: str) -> str:
    return tier if tier in BYTE_KV_TIERS else "warm_context"


def cache_dossier() -> dict[str, Any]:
    return {
        "title": "Byte KV Cache Dossier",
        "sections": [
            {
                "title": "Byte KV Segmentation",
                "summary": "Canonical prompt material is split into reusable chunks so repeated context can be recognized across native model calls.",
                "signals": ["chunk key", "prompt hash", "token span", "alias boundary"],
            },
            {
                "title": "Byte Context Placement",
                "summary": "Each chunk is planned into hot, warm, archive, or provider-cache context according to policy budgets and admission rules.",
                "signals": ["context tier", "token budget", "footprint", "admission tokens"],
            },
            {
                "title": "Byte Native Plan",
                "summary": "Byte emits a deterministic context plan before calling the selected native model provider.",
                "signals": ["hit chunks", "miss chunks", "planning cost", "saved TTFT"],
            },
            {
                "title": "Byte Adaptive Promotion",
                "summary": "Repeatedly reused chunks are promoted toward faster tiers while cold chunks remain in durable tiers.",
                "signals": ["reuse count", "last hit", "promotion tier", "ttl"],
            },
            {
                "title": "Byte Cache Governance",
                "summary": "The public surface exposes policy and metrics only; private prompt material is reduced to fingerprints and encrypted request state.",
                "signals": ["fingerprint", "audit event", "policy slug", "brand scan"],
            },
        ],
    }


def cache_workflows() -> list[dict[str, Any]]:
    return [
        {"key": "byte_kv_policy", "label": "Byte KV Policy", "state": "ready", "summary": "Define chunking, context budgets, admission, and retention."},
        {"key": "byte_kv_lookup", "label": "Byte KV Lookup", "state": "ready", "summary": "Match reusable prompt chunks before execution."},
        {"key": "byte_kv_place", "label": "Byte KV Placement", "state": "ready", "summary": "Assign misses to context tiers and hits to native request planning."},
        {"key": "byte_kv_promote", "label": "Byte KV Promotion", "state": "ready", "summary": "Move frequently reused chunks toward hot context."},
        {"key": "byte_kv_trace", "label": "Byte KV Trace", "state": "ready", "summary": "Persist hit rate, TTFT savings, planning cost, and context footprint."},
    ]
