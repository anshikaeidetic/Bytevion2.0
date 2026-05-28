"""Cross-modal cache lookup for the media pipeline.

Keyed on `(org_id, attachment_fingerprint, normalized_question)`. Sits on top
of `byte_semantic_cache` for the question-side similarity and on top of the
attachment SHA256 + acoustic / frame fingerprints for the content side.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

from byte_semantic_cache.engine import lookup_semantic_response, record_semantic_response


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


async def lookup(*, org_id: int, fingerprint: str, qhash: str) -> MediaCacheHit | None:
    """Return a cached payload when (org_id, fingerprint, qhash) is found.

    Uses the per-attachment in-memory bucket from `byte_semantic_cache`.
    The qhash is a SHA-256 hex string so cosine similarity with threshold=0.99
    acts as exact-match — different questions never collide.
    """
    alias = f"media:{fingerprint[:24]}"
    hit = lookup_semantic_response(org_id=org_id, alias=alias, prompt=qhash, threshold=0.99)
    if hit is None:
        return None
    try:
        decoded = json.loads(hit.content)
    except (ValueError, TypeError):
        return None
    return MediaCacheHit(fingerprint=fingerprint, payload=decoded, age_seconds=0)


async def remember(*, org_id: int, fingerprint: str, qhash: str, payload: dict[str, Any]) -> None:
    alias = f"media:{fingerprint[:24]}"
    try:
        content = json.dumps(payload, separators=(",", ":"))
    except (ValueError, TypeError):
        return
    record_semantic_response(org_id=org_id, alias=alias, prompt=qhash, content=content, prompt_tokens=0, completion_tokens=0)
