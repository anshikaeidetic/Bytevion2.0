from __future__ import annotations

from byte_kv_cache import ByteKVCacheConfig, build_cache_plan


def test_cache_plan_reuses_exact_prompt_chunks() -> None:
    messages = [{"role": "user", "content": "Byte runtime context " * 80}]
    cold = build_cache_plan(alias="byte-default", messages=messages, config=ByteKVCacheConfig(chunk_tokens=64), existing_tiers={})
    assert cold.chunk_count >= 1
    assert cold.hit_tokens == 0
    tiers = {str(item["chunk_key"]): "warm_context" for item in cold.placement}
    warm = build_cache_plan(alias="byte-default", messages=messages, config=ByteKVCacheConfig(chunk_tokens=64), existing_tiers=tiers)
    assert warm.hit_chunks == cold.chunk_count
    assert warm.hit_tokens == cold.total_tokens
    assert warm.exact_hit_tokens == cold.total_tokens
    assert warm.semantic_hit_tokens == 0
    assert warm.hit_rate == 1.0
    assert warm.ttft_saved_ms > 0


def test_cache_plan_keeps_alias_boundaries() -> None:
    messages = [{"role": "user", "content": "Reusable Byte policy context."}]
    first = build_cache_plan(alias="byte-a", messages=messages, config=ByteKVCacheConfig(), existing_tiers={})
    tiers = {str(item["chunk_key"]): "warm_context" for item in first.placement}
    second = build_cache_plan(alias="byte-b", messages=messages, config=ByteKVCacheConfig(), existing_tiers=tiers)
    assert second.hit_chunks == 0


def test_semantic_cache_hits_near_duplicate_chunks_without_exact_match() -> None:
    original = [{"role": "user", "content": "Summarize Byte invoices for April usage, provider cache reuse, and prompt token savings."}]
    near = [{"role": "user", "content": "Please summarize April Byte invoice usage with provider cache reuse and prompt token savings."}]
    cold = build_cache_plan(alias="byte-default", messages=original, config=ByteKVCacheConfig(chunk_tokens=64, cache_mode="semantic"), existing_tiers={})
    candidates = [
        {
            "chunk_key": item["chunk_key"],
            "tier": item["tier"],
            "terms": item["semantic_terms"],
        }
        for item in cold.placement
    ]
    warm = build_cache_plan(alias="byte-default", messages=near, config=ByteKVCacheConfig(chunk_tokens=64, cache_mode="semantic", semantic_threshold=0.45), existing_tiers={}, semantic_candidates=candidates)
    assert warm.hit_tokens > 0
    assert warm.exact_hit_tokens == 0
    assert warm.semantic_hit_tokens == warm.hit_tokens
    assert warm.semantic_similarity >= 0.45


def test_normal_cache_does_not_hit_semantic_candidates() -> None:
    original = [{"role": "user", "content": "Optimize unique onboarding prompt with Byte cache policy evidence."}]
    near = [{"role": "user", "content": "Optimize an onboarding prompt and show Byte cache policy proof."}]
    cold = build_cache_plan(alias="byte-default", messages=original, config=ByteKVCacheConfig(chunk_tokens=64), existing_tiers={})
    candidates = [{"chunk_key": item["chunk_key"], "tier": item["tier"], "terms": item["semantic_terms"]} for item in cold.placement]
    normal = build_cache_plan(alias="byte-default", messages=near, config=ByteKVCacheConfig(chunk_tokens=64, cache_mode="normal"), existing_tiers={}, semantic_candidates=candidates)
    assert normal.hit_tokens == 0
    assert normal.semantic_hit_tokens == 0


def test_turboquant_kv_plan_reduces_transfer_footprint_while_preserving_recent_tokens() -> None:
    messages = [{"role": "user", "content": "Byte runtime cache invoice latency accuracy policy " * 240}]
    cold = build_cache_plan(alias="byte-default", messages=messages, config=ByteKVCacheConfig(chunk_tokens=128, provider_cache_tokens=512), existing_tiers={})
    tiers = {str(item["chunk_key"]): "provider_cache" for item in cold.placement}
    warm = build_cache_plan(alias="byte-default", messages=messages, config=ByteKVCacheConfig(chunk_tokens=128, provider_cache_tokens=512), existing_tiers=tiers)

    assert warm.hit_tokens == warm.total_tokens
    assert warm.provider_cache_tokens == warm.total_tokens
    assert warm.kv_compression_method.startswith("byte_turboquant_")
    assert warm.kv_quality_floor == "near_lossless"
    assert warm.compressed_kv_footprint_mb < warm.kv_footprint_mb
    assert warm.kv_compression_ratio > 1.0
    assert all(int(item["compressed_tokens_equiv"]) <= int(item["tokens"]) for item in warm.placement)
