from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from byte_api import cache_reuse as cr
from byte_api.crypto import encrypt_text
from byte_api.db import SessionLocal, engine, init_db
from byte_api.models import Base, ByteCacheEntry, Organization


# ---------------------------------------------------------------------------
# DB bootstrap + seeding helpers.
# ---------------------------------------------------------------------------
async def _ensure_schema() -> None:
    await init_db()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def _new_org() -> int:
    async with SessionLocal() as session:
        org = Organization(name=f"t-{uuid4().hex[:8]}", slug=f"t-{uuid4().hex[:8]}")
        session.add(org)
        await session.commit()
        await session.refresh(org)
        return int(org.id)


async def _add_entry(
    *,
    org_id: int,
    alias: str,
    prompt_hash: str,
    answer: str = "cached answer",
    quality_guard_state: str = "quality_held",
    reuse_count: int = 0,
    expires_at: datetime | None = None,
    prompt_tokens: int = 11,
    completion_tokens: int = 22,
) -> int:
    async with SessionLocal() as session:
        entry = ByteCacheEntry(
            org_id=org_id,
            cache_key=uuid4().hex,
            alias=alias,
            answer_cipher=encrypt_text(answer),
            prompt_hash=prompt_hash,
            quality_guard_state=quality_guard_state,
            reuse_count=reuse_count,
            expires_at=expires_at,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
        session.add(entry)
        await session.commit()
        await session.refresh(entry)
        return int(entry.id)


async def _get_entry(entry_id: int) -> ByteCacheEntry:
    async with SessionLocal() as session:
        row = await session.get(ByteCacheEntry, entry_id)
        assert row is not None
        return row


# ---------------------------------------------------------------------------
# response_cache_entry_reusable
# ---------------------------------------------------------------------------
def test_reusable_none_row() -> None:
    assert cr.response_cache_entry_reusable(None, datetime.now(UTC)) is False


def test_reusable_passing_state_no_expiry() -> None:
    row = ByteCacheEntry(org_id=1, cache_key="k", alias="a", answer_cipher="x", quality_guard_state="quality_held", expires_at=None)
    assert cr.response_cache_entry_reusable(row, datetime.now(UTC)) is True


def test_reusable_naive_expiry_is_treated_as_utc_future() -> None:
    now = datetime.now(UTC)
    naive_future = (now + timedelta(hours=1)).replace(tzinfo=None)
    row = ByteCacheEntry(org_id=1, cache_key="k", alias="a", answer_cipher="x", quality_guard_state="passed_basic", expires_at=naive_future)
    assert cr.response_cache_entry_reusable(row, now) is True


def test_reusable_expired() -> None:
    now = datetime.now(UTC)
    row = ByteCacheEntry(org_id=1, cache_key="k", alias="a", answer_cipher="x", quality_guard_state="quality_held", expires_at=now - timedelta(seconds=1))
    assert cr.response_cache_entry_reusable(row, now) is False


def test_reusable_failing_quality_state() -> None:
    row = ByteCacheEntry(org_id=1, cache_key="k", alias="a", answer_cipher="x", quality_guard_state="failed_guard", expires_at=None)
    assert cr.response_cache_entry_reusable(row, datetime.now(UTC)) is False


# ---------------------------------------------------------------------------
# exact_response_hit_tokens
# ---------------------------------------------------------------------------
def test_exact_hit_tokens_skipped_exact_uses_original() -> None:
    assert cr.exact_response_hit_tokens("exact", True, 100, 40) == 100
    assert cr.exact_response_hit_tokens("route_exact", True, 100, 40) == 100
    assert cr.exact_response_hit_tokens("session_exact", True, 100, 40) == 100


def test_exact_hit_tokens_not_skipped_uses_existing() -> None:
    assert cr.exact_response_hit_tokens("exact", False, 100, 40) == 40


def test_exact_hit_tokens_wrong_kind_uses_existing() -> None:
    assert cr.exact_response_hit_tokens("semantic", True, 100, 40) == 40


def test_exact_hit_tokens_existing_larger_wins() -> None:
    assert cr.exact_response_hit_tokens("exact", True, 30, 80) == 80


# ---------------------------------------------------------------------------
# deterministic_prework_status
# ---------------------------------------------------------------------------
def test_prework_status_observed_when_inactive() -> None:
    assert cr.deterministic_prework_status({}) == "observed"
    assert cr.deterministic_prework_status({"deduped_lines": 0}) == "observed"


def test_prework_status_applied_for_deduped_lines() -> None:
    assert cr.deterministic_prework_status({"deduped_lines": 3}) == "applied"


def test_prework_status_applied_for_optimized_flags() -> None:
    assert cr.deterministic_prework_status({"local_splitter_status": "optimized"}) == "applied"
    assert cr.deterministic_prework_status({"adaptive_shots_status": "optimized"}) == "applied"
    assert cr.deterministic_prework_status({"prompt_distill_status": "optimized"}) == "applied"


# ---------------------------------------------------------------------------
# same_model_savings_value
# ---------------------------------------------------------------------------
def test_same_model_savings_same_alias_not_routed() -> None:
    assert cr.same_model_savings_value("a", "a", False, 1.25) == 1.25


def test_same_model_savings_routed_uses_compression_plus_cache() -> None:
    assert cr.same_model_savings_value("a", "a", True, 1.25, compression_savings_usd=0.5, cache_savings_usd=0.25) == 0.75


def test_same_model_savings_different_alias_uses_components() -> None:
    assert cr.same_model_savings_value("a", "b", False, 1.25, compression_savings_usd=0.25, cache_savings_usd=0.5) == 0.75


# ---------------------------------------------------------------------------
# lookup_route_response_cache (async, DB)
# ---------------------------------------------------------------------------
def test_route_cache_guard_returns_default_when_disabled() -> None:
    async def _run() -> dict[str, object]:
        await _ensure_schema()
        async with SessionLocal() as session:
            # multi_model False -> guard short-circuits.
            return await cr.lookup_route_response_cache(
                session, org_id=1, prompt_hash="ph", current_alias="a", multi_model=False, default={"status": "miss"}
            )

    assert asyncio.run(_run()) == {"status": "miss"}


def test_route_cache_empty_prompt_hash_returns_default() -> None:
    async def _run() -> dict[str, object]:
        await _ensure_schema()
        async with SessionLocal() as session:
            return await cr.lookup_route_response_cache(
                session, org_id=1, prompt_hash="", current_alias="a", multi_model=True, routing_status="active"
            )

    # default is None -> {}
    assert asyncio.run(_run()) == {}


def test_route_cache_routing_inactive_and_not_router_model() -> None:
    async def _run() -> dict[str, object]:
        await _ensure_schema()
        async with SessionLocal() as session:
            return await cr.lookup_route_response_cache(
                session,
                org_id=1,
                prompt_hash="ph",
                current_alias="a",
                requested_model="gpt-4",
                routing_status="inactive",
                multi_model=True,
                default={"status": "miss"},
            )

    assert asyncio.run(_run()) == {"status": "miss"}


def test_route_cache_hit_via_router_model_prefix() -> None:
    async def _run() -> dict[str, object]:
        await _ensure_schema()
        org_id = await _new_org()
        ph = uuid4().hex[:16]
        entry_id = await _add_entry(org_id=org_id, alias="provider-b", prompt_hash=ph, answer="reuse me")
        async with SessionLocal() as session:
            result = await cr.lookup_route_response_cache(
                session,
                org_id=org_id,
                prompt_hash=ph,
                current_alias="provider-a",  # different from row alias -> eligible
                requested_model="byte-router/auto",  # router model -> passes guard even if routing inactive
                routing_status="inactive",
                multi_model=True,
                default={"base": 1},
            )
        row = await _get_entry(entry_id)
        return {"result": result, "reuse_count": row.reuse_count}

    out = asyncio.run(_run())
    result = out["result"]
    assert result["status"] == "hit"
    assert result["kind"] == "route_exact"
    assert result["content"] == "reuse me"
    assert result["source_alias"] == "provider-b"
    assert result["similarity"] == 1.0
    assert result["base"] == 1  # fallback merged in
    assert result["prompt_tokens"] == 11
    assert result["completion_tokens"] == 22
    # reuse_count incremented and committed.
    assert out["reuse_count"] == 1


def test_route_cache_skips_same_alias_and_expired_then_hits() -> None:
    async def _run() -> dict[str, object]:
        await _ensure_schema()
        org_id = await _new_org()
        ph = uuid4().hex[:16]
        now = datetime.now(UTC)
        # Highest reuse_count is the current-alias row -> must be skipped (continue).
        await _add_entry(org_id=org_id, alias="alias-current", prompt_hash=ph, reuse_count=99)
        # Next: expired row -> skipped.
        await _add_entry(org_id=org_id, alias="alias-old", prompt_hash=ph, reuse_count=50, expires_at=now - timedelta(hours=1))
        # Finally: a valid different-alias row -> hit.
        await _add_entry(org_id=org_id, alias="alias-good", prompt_hash=ph, reuse_count=1, answer="good answer")
        async with SessionLocal() as session:
            return await cr.lookup_route_response_cache(
                session,
                org_id=org_id,
                prompt_hash=ph,
                current_alias="alias-current",
                routing_status="active",
                multi_model=True,
                default={},
            )

    result = asyncio.run(_run())
    assert result["status"] == "hit"
    assert result["source_alias"] == "alias-good"
    assert result["content"] == "good answer"


def test_route_cache_no_eligible_rows_returns_default() -> None:
    async def _run() -> dict[str, object]:
        await _ensure_schema()
        org_id = await _new_org()
        ph = uuid4().hex[:16]
        # Only a same-alias row exists -> always skipped -> default returned.
        await _add_entry(org_id=org_id, alias="alias-x", prompt_hash=ph, reuse_count=5)
        async with SessionLocal() as session:
            return await cr.lookup_route_response_cache(
                session,
                org_id=org_id,
                prompt_hash=ph,
                current_alias="alias-x",
                routing_status="active",
                multi_model=True,
                default={"fallback": True},
            )

    assert asyncio.run(_run()) == {"fallback": True}
