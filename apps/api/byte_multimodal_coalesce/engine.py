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

import base64
import hashlib
from dataclasses import dataclass, field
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


def _list_item_id(item: Any) -> str | None:
    """Stable id for one list entry across the shapes metadata carries:
    a bare id string, a legacy {id/attachment_id/digest} dict, or a staged
    vision tile {b64,...} whose identity is the sha1 of its decoded bytes."""
    if isinstance(item, str):
        return item or None
    if isinstance(item, dict):
        explicit = item.get("id") or item.get("attachment_id") or item.get("digest")
        if explicit:
            return str(explicit)
        b64 = item.get("b64")
        if isinstance(b64, str) and b64:
            return hashlib.sha1(b64.encode("utf-8")).hexdigest()
    return None


def _attachment_ids(metadata: dict[str, Any]) -> list[str]:
    """Pull the deterministic attachment-id set from request metadata.

    Bytevion stages attachments under several field names and shapes:
    `byte_attachment_bundle` is the content-digest DICT produced by
    `attachment_context_bundle` (keyed on doc_sha256); `attachment_ids` is a
    list of ids; `byte_vision_images` is a list of {b64} tiles with no id, so
    each tile's identity is derived from its bytes. Normalize them all here."""
    ids: list[str] = []
    for key in ("byte_attachment_bundle", "attachment_ids", "byte_vision_images"):
        value = metadata.get(key)
        if isinstance(value, dict):
            digest = value.get("doc_sha256") or value.get("digest")
            if digest:
                ids.append(str(digest))
        elif isinstance(value, list):
            for item in value:
                val = _list_item_id(item)
                if val:
                    ids.append(val)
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
    # Key the bundle on the attachment set only — NOT the question. Different
    # questions about the same docs share one prefill; the downstream coalescer
    # fans the distinct completions out.
    digest = hashlib.sha1("\n".join(ids).encode("utf-8")).hexdigest()[:24]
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


# --- within-request media coalescing (image / video-frame dedup) ----------------------
#
# A single multimodal turn frequently carries the SAME tile more than once: a
# user pastes a screenshot twice, or a video's keyframe sampler emits two frames
# of one static shot. Each redundant tile is re-prefilled by the provider at a
# flat per-tile cost. This pass removes provably-redundant tiles BEFORE the turn
# is built, so the provider sees fewer tiles for an identical answer.
#
# Two passes, both order-stable and conservative:
#   (a) EXACT: group by sha256 of the decoded bytes, keep the earliest, drop
#       the rest. Lossless, since byte-identical tiles carry zero new signal.
#   (b) NEAR: decode to RGB, fingerprint (phash + dhash), and drop a tile ONLY
#       when it is near a kept survivor on BOTH hashes. Requiring both is
#       deliberately strict: a single-hash match (e.g. two solid colors share an
#       all-zero dhash) must never collapse distinct content.
#
# Invariants: inputs are never mutated; every modality keeps at least `min_keep`
# tile (so a turn is never stripped below a usable floor); an undecodable tile is
# passed through untouched (a dedup pass must never break a request); video frames
# are processed in timestamp order so only temporally-adjacent near-duplicates
# collapse, and survivors keep that order.

# Flat per-tile prefill cost used across the vision path (the low-detail vision
# tile heuristic of ~85 tokens). Each dropped tile saves roughly this much
# prompt budget.
_TILE_TOKENS_EST = 85

# Intents whose context is order/composition sensitive: never coalesce media for
# them. Mirrors `should_coalesce_attachments`.
_MEDIA_COALESCE_EXCLUDED_INTENTS = frozenset({"creative", "brainstorm", "code_edit"})


@dataclass(slots=True, frozen=True)
class CoalesceResult:
    """Outcome of a within-request media-dedup pass.

    `images` / `video_frames` are NEW lists of the surviving dicts (the original
    dict objects are reused by reference but never mutated). `metrics` reports the
    in/out counts and the estimated token saving so the integrator can surface a
    shadow-vs-active comparison.
    """

    images: list[dict[str, Any]]
    video_frames: list[dict[str, Any]]
    metrics: dict[str, Any] = field(default_factory=dict)


def _sha256_of_b64(b64: str) -> str | None:
    """sha256 hex of the bytes a base64 string decodes to, or None if it cannot
    be decoded. Two tiles with the same decoded bytes are byte-identical even when
    their base64 text differs (padding, whitespace), so we key on the bytes."""

    if not b64:
        return None
    try:
        raw = base64.b64decode(b64, validate=False)
    except Exception:
        return None
    if not raw:
        return None
    return hashlib.sha256(raw).hexdigest()


def _decode_rgb(b64: str):
    """Decode a base64 tile to an HxWx3 uint8 RGB array via the same Pillow path
    `byte_image.preflight` uses, or return None when the bytes are unreadable.

    The numpy/Pillow import is deferred so importing this module stays cheap for
    callers that only need the coalescing-key logic above.
    """

    if not b64:
        return None
    try:
        import numpy as np
        from byte_image.preflight import _open_image

        raw = base64.b64decode(b64, validate=False)
        if not raw:
            return None
        return np.asarray(_open_image(raw), dtype=np.uint8)
    except Exception:
        return None


def _fingerprint_item(item: dict[str, Any], *, reuse_staged: bool) -> tuple[str, str] | None:
    """Return (phash_hex, dhash_hex) for a tile, or None when it cannot be decoded.

    When `reuse_staged` is set (video frames) and the staged dict already carries
    valid hex `phash`/`dhash`, reuse them rather than re-decoding, since the
    keyframe sampler already computed them. Falls back to decoding the b64.
    """

    if reuse_staged:
        staged_p = item.get("phash")
        staged_d = item.get("dhash")
        if _is_hex_hash(staged_p) and _is_hex_hash(staged_d):
            return str(staged_p), str(staged_d)
    rgb = _decode_rgb(str(item.get("b64") or ""))
    if rgb is None:
        return None
    from byte_image.fingerprint import fingerprint_pair

    return fingerprint_pair(rgb)


def _is_hex_hash(value: Any) -> bool:
    if not isinstance(value, str) or not value:
        return False
    try:
        bytes.fromhex(value)
    except ValueError:
        return False
    return True


def _exact_dedup(items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[bool], int]:
    """First pass: drop byte-identical tiles, keeping the earliest of each group.

    Returns (survivors, kept_mask, exact_drops) where `kept_mask[i]` says whether
    input item i survived (so the caller can keep index bookkeeping aligned). A
    tile whose bytes cannot be decoded has no stable identity, so it is always
    kept here and only ever passed through.
    """

    seen: set[str] = set()
    survivors: list[dict[str, Any]] = []
    kept_mask: list[bool] = []
    exact_drops = 0
    for item in items:
        digest = _sha256_of_b64(str(item.get("b64") or ""))
        if digest is not None and digest in seen:
            kept_mask.append(False)
            exact_drops += 1
            continue
        if digest is not None:
            seen.add(digest)
        survivors.append(item)
        kept_mask.append(True)
    return survivors, kept_mask, exact_drops


def _hashes_near(
    left: tuple[str, str],
    right: tuple[str, str],
    *,
    phash_k: int,
    dhash_k: int,
) -> bool:
    """True iff two (phash, dhash) pairs are near-duplicates on BOTH hashes.

    Requiring both is the conservative guard: two tiles that merely share one hash
    (e.g. two flat colors both have an all-zero dhash) are NOT treated as dups.
    Mismatched hash lengths are treated as not-near rather than raising.
    """

    from byte_video.frame_fingerprint import hamming_hex

    left_p, left_d = left
    right_p, right_d = right
    if not left_p or not left_d or not right_p or not right_d:
        return False
    if len(left_p) != len(right_p) or len(left_d) != len(right_d):
        return False
    return hamming_hex(left_p, right_p) <= phash_k and hamming_hex(left_d, right_d) <= dhash_k


def _near_dedup(
    items: list[dict[str, Any]],
    *,
    phash_k: int,
    dhash_k: int,
    reuse_staged: bool,
    floor: int,
    adjacent_only: bool,
) -> tuple[list[dict[str, Any]], int]:
    """Second pass: drop tiles that are perceptual near-duplicates of a survivor.

    A tile is dropped ONLY when it is near a kept survivor on BOTH phash AND dhash
    (Hamming <= the respective k). For `adjacent_only` (video, after timestamp
    sort) a tile is compared only against the most recent fingerprinted survivor,
    so only temporally-adjacent near-duplicates collapse and a distinct scene
    always survives even if a later frame revisits an earlier shot. Otherwise
    (images, unordered) a tile is compared against every kept survivor. Undecodable
    tiles (no fingerprint) are always kept; the floor is never breached.
    """

    survivors: list[dict[str, Any]] = []
    survivor_prints: list[tuple[str, str]] = []
    last_print: tuple[str, str] | None = None  # most recent fingerprinted survivor
    near_drops = 0
    for item in items:
        prints = _fingerprint_item(item, reuse_staged=reuse_staged)
        if prints is None:
            # Cannot fingerprint -> cannot prove redundancy -> keep untouched.
            survivors.append(item)
            survivor_prints.append(("", ""))
            continue
        # Only consider dropping once the keep floor is already satisfied, so a
        # modality is never reduced below `floor` even when every tile is a dup.
        is_dup = False
        if len(survivors) >= floor:
            if adjacent_only:
                is_dup = last_print is not None and _hashes_near(
                    last_print, prints, phash_k=phash_k, dhash_k=dhash_k
                )
            else:
                is_dup = any(
                    _hashes_near(kept, prints, phash_k=phash_k, dhash_k=dhash_k)
                    for kept in survivor_prints
                )
        if is_dup:
            near_drops += 1
            continue
        survivors.append(item)
        survivor_prints.append(prints)
        last_print = prints
    return survivors, near_drops


def coalesce_media(
    images: list[dict[str, Any]],
    video_frames: list[dict[str, Any]],
    *,
    intent_class: str,
    phash_k: int = 4,
    dhash_k: int = 4,
    min_keep: int = 1,
) -> CoalesceResult:
    """Remove provably-redundant image/frame tiles from a single multimodal turn.

    Pure and never-worse: inputs are never mutated, order (or timestamp order for
    frames) is preserved among survivors, each non-empty modality keeps at least
    `min_keep` tile, and any tile that cannot be decoded is passed through. Returns
    a `CoalesceResult` whose `metrics` reports counts and the estimated token
    saving (`_TILE_TOKENS_EST` per dropped tile).
    """

    src_images = list(images or [])
    src_frames = list(video_frames or [])
    items_in = len(src_images) + len(src_frames)

    # Defense in depth: even if a caller skips `should_coalesce_media`, an
    # order/composition-sensitive intent is passed through untouched.
    if intent_class in _MEDIA_COALESCE_EXCLUDED_INTENTS:
        return CoalesceResult(
            images=src_images,
            video_frames=src_frames,
            metrics={
                "items_in": items_in,
                "items_out": items_in,
                "items_dropped": 0,
                "exact_drops": 0,
                "near_drops": 0,
                "tokens_saved_est": 0,
                "status": "skipped_intent",
            },
        )

    keep_floor = max(0, int(min_keep))

    kept_images, img_exact, img_near = _dedup_modality(
        src_images,
        phash_k=phash_k,
        dhash_k=dhash_k,
        reuse_staged=False,
        order_key=None,
        min_keep=keep_floor,
        # Exactly two images is the compare-question shape ("what differs between
        # these?"): near-duplicates ARE the question, so only byte-identical
        # tiles (zero signal even for a compare) may collapse.
        exact_only=len(src_images) == 2,
    )
    kept_frames, frame_exact, frame_near = _dedup_modality(
        src_frames,
        phash_k=phash_k,
        dhash_k=dhash_k,
        reuse_staged=True,
        order_key=_frame_timestamp,
        min_keep=keep_floor,
    )

    items_out = len(kept_images) + len(kept_frames)
    items_dropped = items_in - items_out
    exact_drops = img_exact + frame_exact
    near_drops = img_near + frame_near
    tokens_saved_est = items_dropped * _TILE_TOKENS_EST
    status = "coalesced" if items_dropped > 0 else "no_change"

    return CoalesceResult(
        images=kept_images,
        video_frames=kept_frames,
        metrics={
            "items_in": items_in,
            "items_out": items_out,
            "items_dropped": items_dropped,
            "exact_drops": exact_drops,
            "near_drops": near_drops,
            "tokens_saved_est": tokens_saved_est,
            "status": status,
        },
    )


def _frame_timestamp(item: dict[str, Any]) -> int:
    try:
        return int(item.get("timestamp_ms") or 0)
    except (TypeError, ValueError):
        return 0


def _dedup_modality(
    items: list[dict[str, Any]],
    *,
    phash_k: int,
    dhash_k: int,
    reuse_staged: bool,
    order_key: Any,
    min_keep: int,
    exact_only: bool = False,
) -> tuple[list[dict[str, Any]], int, int]:
    """Run exact then near dedup for one modality, honoring the keep floor.

    `order_key` (when given) sorts the items first using a STABLE sort, so video
    frames collapse only across temporally-adjacent near-duplicates and survivors
    come back in timestamp order. `exact_only` skips the lossy near pass entirely.
    Returns (survivors, exact_drops, near_drops).
    """

    if not items:
        return [], 0, 0

    ordered = list(items)
    if order_key is not None:
        ordered = sorted(ordered, key=order_key)

    # A non-empty modality must never be reduced below the floor.
    effective_floor = min(max(min_keep, 1), len(ordered)) if ordered else 0

    after_exact, _mask, exact_drops = _exact_dedup(ordered)
    # If the lossless pass already met the floor exactly, do not run the (lossy-
    # adjacent) near pass: there is nothing left to safely drop.
    if exact_only or len(after_exact) <= effective_floor:
        return after_exact, exact_drops, 0

    after_near, near_drops = _near_dedup(
        after_exact,
        phash_k=phash_k,
        dhash_k=dhash_k,
        reuse_staged=reuse_staged,
        floor=effective_floor,
        adjacent_only=order_key is not None,
    )
    return after_near, exact_drops, near_drops


def should_coalesce_media(
    *,
    intent_class: str,
    images: list[dict[str, Any]] | None,
    video_frames: list[dict[str, Any]] | None,
) -> bool:
    """Predicate guarding whether within-request media coalescing should run.

    Mirrors `should_coalesce_attachments`: skip order/composition-sensitive
    intents, and only run when there are at least two media tiles total (a single
    tile can never be deduped, so there is nothing to gain)."""

    if intent_class in _MEDIA_COALESCE_EXCLUDED_INTENTS:
        return False
    total = len(images or []) + len(video_frames or [])
    return total >= 2


__all__ = [
    "AttachmentBundleKey",
    "CoalesceResult",
    "attachment_bundle_key",
    "coalesce_media",
    "should_coalesce_attachments",
    "should_coalesce_media",
]
