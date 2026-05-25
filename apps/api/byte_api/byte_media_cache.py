"""Cross-modal cache lookup for the media pipeline.

Keyed on `(org_id, attachment_fingerprint, normalized_question)`. Sits on top
of `byte_semantic_cache` for the question-side similarity and on top of the
attachment SHA256 + acoustic / frame fingerprints for the content side.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any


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
    # Phase 1 stub — real lookup wires into `byte_semantic_cache` in Phase 2.
    _ = (org_id, fingerprint, qhash)
    return None


async def remember(*, org_id: int, fingerprint: str, qhash: str, payload: dict[str, Any]) -> None:
    # Phase 1 stub.
    _ = (org_id, fingerprint, qhash, payload)
    return None
