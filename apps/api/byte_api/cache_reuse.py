from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from .byte_utils import normalize_quality_gate_state
from .crypto import decrypt_text
from .models import ByteCacheEntry

CACHE_PASS_STATES = {"quality_held", "quality_improved", "passed_basic", "passed_verification"}


def response_cache_entry_reusable(row: ByteCacheEntry | None, now: datetime) -> bool:
    if row is None:
        return False
    expires_at = row.expires_at
    if expires_at is not None and expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=UTC)
    return (expires_at is None or expires_at > now) and normalize_quality_gate_state(row.quality_guard_state) in CACHE_PASS_STATES


def exact_response_hit_tokens(kind: str, provider_call_skipped: bool, original_tokens: int, existing_tokens: int) -> int:
    return max(existing_tokens, original_tokens if provider_call_skipped and kind in {"exact", "route_exact", "session_exact", "single_exact"} else 0)


def deterministic_prework_status(metrics: dict[str, Any]) -> str:
    active = (
        int(metrics.get("deduped_lines") or 0) > 0
        or str(metrics.get("local_splitter_status") or "") == "optimized"
        or str(metrics.get("adaptive_shots_status") or "") == "optimized"
        or str(metrics.get("prompt_distill_status") or "") == "optimized"
    )
    return "applied" if active else "observed"


def same_model_savings_value(
    baseline_alias: str,
    byte_alias: str,
    routed: bool,
    savings_usd: float,
    compression_savings_usd: float = 0.0,
    cache_savings_usd: float = 0.0,
) -> float:
    if baseline_alias == byte_alias and not routed:
        return float(savings_usd)
    return float(compression_savings_usd) + float(cache_savings_usd)


async def lookup_route_response_cache(
    session: AsyncSession,
    *,
    org_id: int,
    prompt_hash: str,
    current_alias: str,
    requested_model: str = "",
    routing_status: str = "",
    multi_model: bool = False,
    default: dict[str, Any] | None = None,
) -> dict[str, Any]:
    fallback = default or {}
    router_model = requested_model in {"auto", "byte-router/auto"} or requested_model.startswith("byte-router/") or requested_model.startswith("router:")
    if not prompt_hash or not multi_model or (routing_status != "active" and not router_model):
        return fallback
    now = datetime.now(UTC)
    result = await session.execute(
        select(ByteCacheEntry)
        .where(ByteCacheEntry.org_id == org_id)
        .where(ByteCacheEntry.prompt_hash == prompt_hash)
        # Speculative pre-generations never blind-serve on any lane; they reach a response only
        # through the salvage verification path.
        .where(ByteCacheEntry.speculative.is_(False))
        .where(ByteCacheEntry.quality_guard_state.in_(list(CACHE_PASS_STATES)))
        .order_by(ByteCacheEntry.reuse_count.desc(), ByteCacheEntry.id.desc())
        .limit(24)
    )
    for row in result.scalars():
        if row.alias == current_alias:
            continue
        expires_at = row.expires_at
        if expires_at is not None and expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=UTC)
        if expires_at is not None and expires_at <= now:
            continue
        if normalize_quality_gate_state(row.quality_guard_state) not in CACHE_PASS_STATES:
            continue
        row.reuse_count = int(row.reuse_count or 0) + 1
        row.last_hit_at = now
        await session.commit()
        return {
            **fallback,
            "status": "hit",
            "kind": "route_exact",
            "reason": "route-scoped response reuse",
            "content": decrypt_text(row.answer_cipher),
            "prompt_tokens": int(row.prompt_tokens or 0),
            "completion_tokens": int(row.completion_tokens or 0),
            "similarity": 1.0,
            "source_alias": row.alias,
            "reuse_count": int(row.reuse_count or 0),
        }
    return fallback


async def lookup_single_model_response_cache(
    session: AsyncSession,
    *,
    org_id: int,
    prompt_hash: str,
    alias: str,
    default: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Same-alias single-model response reuse (no multi_model/routing requirement) so a single-model
    harness turn can still hit a verbatim prior answer. Same expiry + quality guards as the route lane."""
    fallback = default or {}
    if not prompt_hash or not alias:
        return fallback
    now = datetime.now(UTC)
    result = await session.execute(
        select(ByteCacheEntry)
        .where(ByteCacheEntry.org_id == org_id)
        .where(ByteCacheEntry.prompt_hash == prompt_hash)
        .where(ByteCacheEntry.alias == alias)
        .where(ByteCacheEntry.speculative.is_(False))
        .where(ByteCacheEntry.quality_guard_state.in_(list(CACHE_PASS_STATES)))
        .order_by(ByteCacheEntry.reuse_count.desc(), ByteCacheEntry.id.desc())
        .limit(24)
    )
    for row in result.scalars():
        expires_at = row.expires_at
        if expires_at is not None and expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=UTC)
        if expires_at is not None and expires_at <= now:
            continue
        if normalize_quality_gate_state(row.quality_guard_state) not in CACHE_PASS_STATES:
            continue
        row.reuse_count = int(row.reuse_count or 0) + 1
        row.last_hit_at = now
        await session.commit()
        return {
            **fallback,
            "status": "hit",
            "kind": "single_exact",
            "reason": "single-model response reuse",
            "content": decrypt_text(row.answer_cipher),
            "prompt_tokens": int(row.prompt_tokens or 0),
            "completion_tokens": int(row.completion_tokens or 0),
            "similarity": 1.0,
            "source_alias": row.alias,
            "reuse_count": int(row.reuse_count or 0),
        }
    return fallback
