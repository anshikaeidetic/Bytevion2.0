"""Multi-modal request coalescing key.

When a single user asks several questions about the same uploaded document
(PDF, image, audio transcript), each question today triggers an independent
provider call that re-prefills the attachment context. If the questions
arrive close together, they can ride the same provider turn -- one prefill
+ N completions -- via the existing coalescing infrastructure.

This module exposes the coalescing KEY logic: given a request, return a
stable key derived from (org, session, attachment-bundle-digest). Two
requests with the same key are candidates to share a single provider call.
The actual coalescing happens in `services._STREAM_INFLIGHT` / `_SLO_INFLIGHT`;
this just decides "should they coalesce."
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True, frozen=True)
class AttachmentBundleKey:
    org_id: int
    session_id: str
    bundle_digest: str  # sha1 of sorted attachment ids/digests
    alias_name: str
    surface: str

    def to_string(self) -> str:
        return "|".join(
            (
                str(self.org_id),
                self.session_id,
                self.bundle_digest,
                self.alias_name,
                self.surface,
            )
        )


def _attachment_ids(metadata: dict[str, Any]) -> list[str]:
    """Pull the deterministic attachment-id list from request metadata.
    Bytevion accepts several legacy field names, normalize them here."""
    ids: list[str] = []
    for key in ("byte_attachment_bundle", "attachment_ids", "byte_vision_images"):
        value = metadata.get(key)
        if isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    val = item.get("id") or item.get("attachment_id") or item.get("digest")
                elif isinstance(item, str):
                    val = item
                else:
                    val = None
                if val:
                    ids.append(str(val))
    return sorted(set(ids))


def attachment_bundle_key(
    *,
    org_id: int,
    metadata: dict[str, Any],
    alias_name: str,
    surface: str,
) -> AttachmentBundleKey | None:
    """Return a coalescing key for this request, or None when coalescing is
    not safe / not beneficial (no attachments, no session, single attachment
    that's unlikely to be reused)."""
    ids = _attachment_ids(metadata or {})
    if len(ids) == 0:
        return None
    session_id = str(metadata.get("session_id") or metadata.get("byte_session_id") or "")
    if not session_id:
        # Without a session anchor, coalescing across users is unsafe.
        return None
    query_str = str(metadata.get("query") or metadata.get("question") or "")
    query_prefix = hashlib.sha1(query_str.encode("utf-8")).hexdigest()[:8]
    digest = hashlib.sha1((query_prefix + "\n" + "\n".join(ids)).encode("utf-8")).hexdigest()[:24]
    return AttachmentBundleKey(
        org_id=int(org_id),
        session_id=session_id,
        bundle_digest=digest,
        alias_name=alias_name,
        surface=surface,
    )


def should_coalesce_attachments(
    *,
    intent_class: str,
    metadata: dict[str, Any],
) -> bool:
    """Predicate guarding whether multi-modal coalescing should run. Some
    intents (creative, code_edit) are sensitive to context order and
    shouldn't share a turn even when keys match."""
    if intent_class in {"creative", "brainstorm", "code_edit"}:
        return False
    if not metadata or not metadata.get("session_id"):
        return False
    ids = _attachment_ids(metadata)
    return len(ids) >= 2


__all__ = [
    "AttachmentBundleKey",
    "attachment_bundle_key",
    "should_coalesce_attachments",
]
