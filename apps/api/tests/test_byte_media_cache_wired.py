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
