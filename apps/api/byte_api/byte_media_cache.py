"""Cross-modal cache lookup for the media pipeline.

Keyed on `(org_id, attachment_fingerprint, normalized_question)`. The in-memory
`byte_semantic_cache` layer is the fast path; a `ByteCacheEntry` row gives the
same answer durability the chat path already has, so a media question answered
once keeps paying off across process restarts and deploys (the in-memory layer
alone is wiped on every restart). On an in-memory miss the DB row rewarms the
fast path.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from byte_semantic_cache.engine import lookup_semantic_response, record_semantic_response
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from .crypto import decrypt_text, encrypt_text
from .models import ByteCacheEntry

# Media answers are tied to immutable content (a fingerprinted file) + an exact
# question hash, so they stay valid far longer than a chat turn.
_MEDIA_TTL = timedelta(days=30)


@dataclass(slots=True)
class MediaCacheHit:
    fingerprint: str
    payload: dict[str, Any]
    age_seconds: int


_WS = re.compile(r"\s+")


def normalize_question(text: str) -> str:
    return _WS.sub(" ", (text or "").strip().lower())


def question_hash(text: str) -> str:
    return hashlib.sha256(normalize_question(text).encode("utf-8")).hexdigest()


def composite_fingerprint(*parts: str) -> str:
    h = hashlib.sha256()
    for part in parts:
        if not part:
            continue
        h.update(part.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def _alias(fingerprint: str) -> str:
    return f"media:{fingerprint[:24]}"


def _completion_estimate(content: str) -> int:
    """A positive token estimate for the stored media answer (canonical chars/4 rounding).

    Media answers never carried provider token counts, so the historical rows said 0; the
    semantic engine now treats zero-completion entries as unservable non-answers, so the media
    writer supplies the honest floor instead."""
    return max(1, (len(content or "") + 3) // 4)


def _decode_inmem(content: str, qhash: str) -> dict[str, Any] | None:
    """Parse an in-memory entry and confirm its embedded guard matches qhash."""
    try:
        decoded = json.loads(content)
    except (ValueError, TypeError):
        return None
    if decoded.get("_qhash") != qhash:
        return None
    return {k: v for k, v in decoded.items() if k != "_qhash"}


async def lookup(*, org_id: int, fingerprint: str, qhash: str, session: AsyncSession | None = None) -> MediaCacheHit | None:
    """Return a cached payload for (org_id, fingerprint, qhash).

    Checks the in-memory layer first; on a miss, falls back to the durable
    `ByteCacheEntry` row (when a session is supplied) and rewarms the fast path.
    The qhash is a SHA-256 hex string used as an exact key — different questions
    never collide. An embedded `_qhash` guard confirms the in-memory entry.
    """
    alias = _alias(fingerprint)
    hit = lookup_semantic_response(org_id=org_id, alias=alias, prompt=qhash, threshold=0.99)
    if hit is not None:
        payload = _decode_inmem(hit.content, qhash)
        if payload is not None:
            return MediaCacheHit(fingerprint=fingerprint, payload=payload, age_seconds=0)
    if session is None:
        return None
    row = (
        await session.execute(
            select(ByteCacheEntry)
            .where(ByteCacheEntry.org_id == org_id)
            .where(ByteCacheEntry.alias == alias)
            .where(ByteCacheEntry.cache_key == qhash)
            .order_by(ByteCacheEntry.id.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
    if row is None:
        return None
    now = datetime.now(UTC)
    expires_at = row.expires_at
    if expires_at is not None and expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=UTC)
    if expires_at is not None and expires_at <= now:
        return None
    try:
        payload = json.loads(decrypt_text(row.answer_cipher))
    except (ValueError, TypeError):
        return None
    # Rewarm the in-memory fast path so sibling requests skip the DB. The stored payload IS the
    # answer, so it carries an honest positive completion estimate — the semantic engine refuses
    # zero-completion entries (they read as non-answers and are never served).
    content = json.dumps({"_qhash": qhash, **payload}, separators=(",", ":"))
    record_semantic_response(
        org_id=org_id,
        alias=alias,
        prompt=qhash,
        content=content,
        prompt_tokens=0,
        completion_tokens=_completion_estimate(content),
    )
    return MediaCacheHit(fingerprint=fingerprint, payload=payload, age_seconds=0)


async def remember(*, org_id: int, fingerprint: str, qhash: str, payload: dict[str, Any], session: AsyncSession | None = None) -> None:
    alias = _alias(fingerprint)
    try:
        content = json.dumps({"_qhash": qhash, **payload}, separators=(",", ":"))
    except (ValueError, TypeError):
        return
    record_semantic_response(org_id=org_id, alias=alias, prompt=qhash, content=content, prompt_tokens=0, completion_tokens=_completion_estimate(content))
    if session is None:
        return
    try:
        answer_cipher = encrypt_text(json.dumps(payload, separators=(",", ":")))
    except (ValueError, TypeError):
        return
    now = datetime.now(UTC)
    existing = (
        await session.execute(
            select(ByteCacheEntry)
            .where(ByteCacheEntry.org_id == org_id)
            .where(ByteCacheEntry.alias == alias)
            .where(ByteCacheEntry.cache_key == qhash)
            .order_by(ByteCacheEntry.id.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
    if existing is None:
        session.add(
            ByteCacheEntry(
                org_id=org_id,
                cache_key=qhash,
                alias=alias,
                answer_cipher=answer_cipher,
                prompt_hash=qhash,
                semantic_terms_json="[]",
                prompt_tokens=0,
                completion_tokens=0,
                quality_guard_state="media_cached",
                expires_at=now + _MEDIA_TTL,
            )
        )
    else:
        existing.answer_cipher = answer_cipher
        existing.expires_at = now + _MEDIA_TTL
    await session.flush()
