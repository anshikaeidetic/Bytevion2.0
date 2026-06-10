"""Verify that byte_media_cache.remember() + lookup() form a working round-trip.

The cache must:
- Return None on a miss (unknown fingerprint / qhash).
- Return a non-None MediaCacheHit after remember() is called with the same key.
- Scope hits to (org_id, fingerprint, qhash) — different org must miss.
- Return None for a different qhash on the same fingerprint.
"""

from __future__ import annotations

import asyncio

from byte_api.byte_media_cache import (
    MediaCacheHit,
    lookup,
    question_hash,
    remember,
)

_FINGERPRINT = "abc123def456ghi789"
_ORG = 42
_PAYLOAD = {"answer": "slide 3 says hello", "tier": 1}


def _qhash(text: str) -> str:
    return question_hash(text)


# ---------------------------------------------------------------------------
# Miss on empty cache
# ---------------------------------------------------------------------------

def test_lookup_miss_on_cold_cache() -> None:
    result = asyncio.run(lookup(org_id=_ORG, fingerprint=_FINGERPRINT, qhash=_qhash("what is shown")))
    assert result is None


# ---------------------------------------------------------------------------
# Round-trip: remember → lookup
# ---------------------------------------------------------------------------

def test_remember_then_lookup_returns_hit() -> None:
    fp = "roundtrip_fp_test_001"
    q = "what does the speaker say about testing"
    qh = _qhash(q)
    payload = {"answer": "unit tests are important", "tier": 1}

    asyncio.run(remember(org_id=_ORG, fingerprint=fp, qhash=qh, payload=payload))
    hit = asyncio.run(lookup(org_id=_ORG, fingerprint=fp, qhash=qh))

    assert hit is not None
    assert isinstance(hit, MediaCacheHit)
    assert hit.payload["answer"] == "unit tests are important"
    assert hit.payload["tier"] == 1
    assert hit.fingerprint == fp


# ---------------------------------------------------------------------------
# Different qhash on same fingerprint → miss
# ---------------------------------------------------------------------------

def test_lookup_misses_on_different_qhash() -> None:
    fp = "qhash_isolation_fp_002"
    asyncio.run(remember(
        org_id=_ORG, fingerprint=fp,
        qhash=_qhash("question alpha"),
        payload={"answer": "alpha answer"},
    ))
    # Same fingerprint, different question → must miss
    miss = asyncio.run(lookup(org_id=_ORG, fingerprint=fp, qhash=_qhash("question beta")))
    assert miss is None


# ---------------------------------------------------------------------------
# Different org_id on same fingerprint + qhash → miss (tenant isolation)
# ---------------------------------------------------------------------------

def test_lookup_isolated_by_org_id() -> None:
    fp = "org_isolation_fp_003"
    qh = _qhash("cross tenant question")

    asyncio.run(remember(org_id=100, fingerprint=fp, qhash=qh, payload={"answer": "org 100 answer"}))
    miss = asyncio.run(lookup(org_id=101, fingerprint=fp, qhash=qh))
    assert miss is None


# ---------------------------------------------------------------------------
# Payload round-trips arbitrary JSON-serializable data
# ---------------------------------------------------------------------------

def test_payload_roundtrip_preserves_types() -> None:
    fp = "payload_types_fp_004"
    qh = _qhash("complex payload question")
    payload = {
        "answer": "some text",
        "tier": 2,
        "confidence": 0.91,
        "tokens_used": 512,
        "tags": ["ocr", "slide"],
    }

    asyncio.run(remember(org_id=_ORG, fingerprint=fp, qhash=qh, payload=payload))
    hit = asyncio.run(lookup(org_id=_ORG, fingerprint=fp, qhash=qh))

    assert hit is not None
    assert hit.payload["confidence"] == 0.91
    assert hit.payload["tokens_used"] == 512
    assert hit.payload["tags"] == ["ocr", "slide"]


# ---------------------------------------------------------------------------
# remember() with un-serializable payload swallows silently (no exception)
# ---------------------------------------------------------------------------

def test_remember_with_bad_payload_does_not_raise() -> None:
    fp = "bad_payload_fp_005"
    qh = _qhash("bad payload test")
    payload_with_bytes = {"data": b"\xff\xfe"}  # bytes not JSON-serializable

    # Must not raise
    asyncio.run(remember(org_id=_ORG, fingerprint=fp, qhash=qh, payload=payload_with_bytes))  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# E2 guard: returned payload must not expose internal _qhash field
# ---------------------------------------------------------------------------

def test_returned_payload_excludes_internal_qhash_field() -> None:
    fp = "e2_guard_fp_006"
    q = "what does the presenter say in slide four"
    qh = _qhash(q)
    payload = {"answer": "slide 4 covers caching", "tier": 1}

    asyncio.run(remember(org_id=_ORG, fingerprint=fp, qhash=qh, payload=payload))
    hit = asyncio.run(lookup(org_id=_ORG, fingerprint=fp, qhash=qh))

    assert hit is not None
    assert "_qhash" not in hit.payload, "_qhash must be stripped before returning to caller"
    assert hit.payload == payload


# ---------------------------------------------------------------------------
# E2 guard: embedding-space bucket collision is rejected via exact qhash check
# ---------------------------------------------------------------------------

def test_exact_qhash_guard_rejects_spoofed_hit(monkeypatch) -> None:
    """Simulate a bucket collision: the semantic cache returns a stored entry
    whose embedded _qhash differs from the requested one. The guard must reject it."""
    import json

    import byte_api.byte_media_cache as _bmc
    from byte_semantic_cache.engine import SemanticCacheHit

    stored_qhash = _qhash("what is shown on the whiteboard")
    stored_payload = {"answer": "a diagram", "tier": 2}
    stored_content = json.dumps({"_qhash": stored_qhash, **stored_payload})

    # Monkeypatch to simulate a lookup that returns a DIFFERENT qhash entry.
    def fake_lookup(**kwargs):
        return SemanticCacheHit(
            content=stored_content,
            similarity=1.0,
            prompt_tokens=0,
            completion_tokens=0,
            matched_prompt_preview=stored_qhash[:40],
        )

    monkeypatch.setattr(_bmc, "lookup_semantic_response", fake_lookup)

    # Lookup with a DIFFERENT qhash than what was stored.
    different_qhash = _qhash("what is on the screen at the end")
    result = asyncio.run(_bmc.lookup(org_id=_ORG, fingerprint="collision_fp_007", qhash=different_qhash))
    assert result is None, "Guard must reject a hit whose stored _qhash doesn't match the requested qhash"


# ---------------------------------------------------------------------------
# Durability: a remembered answer survives an in-memory wipe (process restart)
# via the ByteCacheEntry row, and rehydrates the fast path on lookup.
# ---------------------------------------------------------------------------

def test_db_persistence_survives_inmemory_wipe() -> None:
    import byte_semantic_cache.engine as _eng
    from byte_api.db import SessionLocal, engine, init_db
    from byte_api.models import Base

    fp = "db_persist_fp_008"
    qh = _qhash("what survives a restart")
    payload = {"answer": "the DB-backed entry", "tier": 2}

    async def _run() -> None:
        await init_db()
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with SessionLocal() as session:
            await remember(org_id=_ORG, fingerprint=fp, qhash=qh, payload=payload, session=session)
            await session.commit()
        # Simulate a process restart: the in-memory layer is gone.
        _eng._BUCKETS.clear()
        # Without a session there is no DB to fall back to → miss after wipe.
        assert await lookup(org_id=_ORG, fingerprint=fp, qhash=qh) is None
        # With a session the durable row rehydrates the hit.
        async with SessionLocal() as session:
            hit = await lookup(org_id=_ORG, fingerprint=fp, qhash=qh, session=session)
        assert hit is not None
        assert hit.payload == payload

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Key-derivation helpers (relocated from the deleted AV-spine sweep)
# ---------------------------------------------------------------------------

def test_normalize_question_collapses_whitespace_and_lowercases() -> None:
    from byte_api.byte_media_cache import normalize_question

    assert normalize_question("  Hello   World  ") == "hello world"
    assert normalize_question("") == ""
    assert normalize_question("   ") == ""


def test_question_hash_is_deterministic_across_whitespace() -> None:
    a = question_hash("What did the speaker say?")
    b = question_hash("  what   did   the   speaker   say?  ")
    assert a == b


def test_composite_fingerprint_orders_inputs_and_skips_empty() -> None:
    from byte_api.byte_media_cache import composite_fingerprint

    a = composite_fingerprint("attachment-1", "question-2")
    b = composite_fingerprint("attachment-1", "", "question-2")
    c = composite_fingerprint("attachment-1", "question-3")
    assert a == b
    assert a != c
