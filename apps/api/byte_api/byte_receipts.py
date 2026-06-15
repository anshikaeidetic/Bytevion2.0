"""Byte savings receipts (F-receipts): a tamper-evident per-org hash chain over
the real economic record, sealed by a signed checkpoint.

WHAT THIS PROVES (read this before trusting a number): a receipt proves the
INTEGRITY and internal CONSISTENCY of Byte's OWN record - that the sequence of
per-request economic snapshots was not inserted into, deleted from, reordered, or
edited after it was sealed, and that the checkpoint totals are exactly the sum of
the sealed entries. It is NOT provider-countersigned ground truth: each
raw/byte/savings number is Byte's own measurement, not a figure a third party
(the model provider) signed. A skeptic can verify the chain links and the
checkpoint signature OFFLINE with only the per-org key and no Byte server; that
is the strength of the artifact and also its honest limit.

The chain
---------
Each finalized ``ByteRequest`` contributes one ``ByteReceiptEntry`` carrying a
frozen snapshot of its economic fields. The entries form an append-only chain::

    entry_hash[0] = sha256_hex(GENESIS   + canonical_json(fields_0))
    entry_hash[n] = sha256_hex(prev_hash + canonical_json(fields_n))   # n > 0
    prev_hash[n]  = entry_hash[n-1]      (prev_hash[0] == GENESIS)

``GENESIS`` is the canonical "no previous link" sentinel: 64 zero hex chars (a
sha256-width value, NOT the empty string), matching the offline CLI verifier so a
real backend chain verifies there byte-for-byte. ``fields_n`` is the per-version
hashed body (a fixed WHITELIST of keys, never "all present keys"): v1 commits to
the original 10-key economic body BYTE-IDENTICALLY; v2 is a new SEGMENT on the
same chain that ALSO folds the BCU snapshot + ``schema_version`` into the body.
``canonical_json`` is the SAME sorted-keys / no-whitespace encoding ``byte_attest``
uses, so the backend and the offline CLI verifier hash byte-identical bytes.
Tampering with any sealed entry breaks that entry's hash and every hash after it,
and ``verify_chain`` reports the FIRST ``seq`` that fails.

The checkpoint
--------------
``seal_checkpoint`` aggregates the sealed window (head hash, count, the raw/byte/
savings totals, the regressed-verdict count) into a payload and signs it with
``byte_attest.sign_for_org`` under the same per-org key, yielding a portable,
offline-verifiable envelope. The checkpoint binds the chain head, so verifying
the envelope plus walking the chain to that head is sufficient to trust the whole
receipt without contacting Byte.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from . import byte_attest, money
from .models import ByteReceiptCheckpoint, ByteReceiptEntry, ByteRequest

# Schema versions are part of the on-the-wire contract the CLI verifier keys off.
# Bump / branch (never repurpose) on an incompatible shape change so old receipts
# keep verifying. v1 is the original economic body; v2 is the BCU-snapshot SEGMENT.
RECEIPT_SCHEMA_VERSION = "byte.receipt.v1"
RECEIPT_SCHEMA_VERSION_V2 = "byte.receipt.v2"
CHECKPOINT_SCHEMA_VERSION = "byte.receipt.checkpoint.v1"

# The canonical genesis predecessor for seq 0: 64 zero hex chars (a sha256-width
# sentinel), NOT the empty string. The backend AND the offline CLI verifier both
# chain seq 0 onto this exact value, so "no previous link" is one fixed, verifiable
# value on both sides (a prior latent mismatch had the backend use "" while the CLI
# used 64 zeros, so a real backend chain failed CLI verification - this is the fix).
GENESIS_PREV_HASH = "0" * 64

# The ordered economic fields copied from a ByteRequest into a chain entry. The
# order here does not affect the hash (canonical JSON sorts keys) but keeps the
# snapshot construction explicit and auditable.
_SNAPSHOT_FIELDS = (
    "raw_cost_usd",
    "byte_cost_usd",
    "savings_usd",
    "dominance_status",
    "price_snapshot_id",
    "usage_source",
)

# The HASHED-BODY whitelist PER schema version. The chain hash commits to EXACTLY
# these keys for an entry of the given version (never "all present keys"), so the
# backend and the CLI agree to the byte and a v1 entry's hash is unchanged by the
# v2 columns existing. ``schema_version`` is itself part of the v2 body (binding
# the version so a v2 entry cannot be re-verified as v1) but is NOT in the v1 body
# (v1 must stay byte-identical to the pre-v2 chain).
_V1_HASH_FIELDS: tuple[str, ...] = (
    "seq",
    "request_id",
    "prev_hash",
    "raw_cost_usd",
    "byte_cost_usd",
    "savings_usd",
    "dominance_status",
    "price_snapshot_id",
    "usage_source",
    "created_at",
)
_V2_EXTRA_FIELDS: tuple[str, ...] = (
    "schema_version",
    "bcu_fee_usd",
    "customer_bill_usd",
    "byte_supplier_cost_usd",
    "confidence_score",
    "baseline_policy_version",
)
_V2_HASH_FIELDS: tuple[str, ...] = _V1_HASH_FIELDS + _V2_EXTRA_FIELDS


def _hash_fields_for_version(schema_version: str | None) -> tuple[str, ...]:
    """The hashed-body key whitelist for an entry's ``schema_version`` (default v1)."""
    return _V2_HASH_FIELDS if str(schema_version or "") == RECEIPT_SCHEMA_VERSION_V2 else _V1_HASH_FIELDS

# Dominance verdicts that count as a regression in the checkpoint summary. Mirrors
# the never-worse oracle's loser label; anything else (improved/neutral/etc.) is
# not counted as regressed.
_REGRESSED_STATUSES = frozenset({"regressed"})


def _iso(value: datetime | None) -> str | None:
    """ISO-8601 string for a datetime, or None. Pure (never reads the clock)."""
    if value is None:
        return None
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def _usd_from_micro(value: Any) -> float:
    """Integer micro-USD column -> a USD float for the receipt body (exact at micro
    resolution via the money module, then a plain float for canonical JSON)."""
    return float(money.from_micro_usd(int(value or 0)))


def _snapshot_from_request(row: ByteRequest) -> dict[str, Any]:
    """Freeze the economic fields of a ByteRequest into a plain snapshot dict.

    Costs are coerced to float and statuses/ids to str so the snapshot is built
    from the same JSON value space the CLI receives (no SQLAlchemy types leak in).
    ``raw_cost_usd`` / ``byte_cost_usd`` fall back to ``cost_usd`` when the split
    columns were never populated, mirroring the request-detail endpoint. The v2
    BCU snapshot (``bcu_fee_usd`` / ``customer_bill_usd`` / ``byte_supplier_cost_usd``
    in USD floats, plus the confidence + baseline-policy labels) is included too so
    a v2 entry can freeze it; a v1 entry simply never reads those keys.
    """
    cost_usd = float(row.cost_usd or 0.0)
    raw_cost = float(row.raw_cost_usd if row.raw_cost_usd is not None else cost_usd)
    byte_cost = float(row.byte_cost_usd if row.byte_cost_usd is not None else cost_usd)
    # savings_usd is the canonical signed total (includes same-model channels); trust it when present.
    # The raw-byte form only fills in for a row that never populated it, and raw may carry provider-cache
    # premiums the signed total already nets, so a stored savings_usd is never recomputed from raw-byte.
    savings = float(row.savings_usd if row.savings_usd is not None else (raw_cost - byte_cost))
    return {
        "raw_cost_usd": raw_cost,
        "byte_cost_usd": byte_cost,
        "savings_usd": savings,
        "dominance_status": str(row.dominance_status or "neutral"),
        "price_snapshot_id": str(row.price_snapshot_id or ""),
        "usage_source": str(row.usage_source or "estimated"),
        # v2-only economic snapshot (USD floats derived from the integer micro-USD columns).
        "bcu_fee_usd": _usd_from_micro(getattr(row, "bcu_fee_micro_usd", 0)),
        "customer_bill_usd": _usd_from_micro(getattr(row, "customer_bill_micro_usd", 0)),
        "byte_supplier_cost_usd": _usd_from_micro(getattr(row, "byte_supplier_cost_micro_usd", 0)),
        "confidence_score": float(getattr(row, "confidence_score", 0.0) or 0.0),
        "baseline_policy_version": int(getattr(row, "baseline_policy_version", 0) or 0),
    }


def build_entry_fields(
    *,
    seq: int,
    request_id: int,
    prev_hash: str,
    snapshot: Mapping[str, Any],
    created_at: str,
    schema_version: str = RECEIPT_SCHEMA_VERSION,
) -> dict[str, Any]:
    """Assemble the HASHED BODY of a chain entry (the entry minus ``entry_hash``).

    VERSION-AWARE: for v1 this is the original 10-key body (sequence/id/link
    metadata + the economic snapshot + ``created_at``), byte-identical to the
    pre-v2 chain. For v2 it ADDS ``schema_version`` + the BCU snapshot
    (``bcu_fee_usd`` / ``customer_bill_usd`` / ``byte_supplier_cost_usd`` /
    ``confidence_score`` / ``baseline_policy_version``). Exactly the per-version
    whitelist is emitted, never extra keys. ``compute_entry_hash`` consumes this to
    produce ``entry_hash``; the receipt entry the CLI sees is this body plus that
    hash (and, for a v1 entry, ``schema_version`` is attached as metadata by
    ``entry_to_receipt_dict`` without entering the v1 hash).
    """
    body: dict[str, Any] = {
        "seq": int(seq),
        "request_id": int(request_id),
        "prev_hash": str(prev_hash),
        "raw_cost_usd": float(snapshot["raw_cost_usd"]),
        "byte_cost_usd": float(snapshot["byte_cost_usd"]),
        "savings_usd": float(snapshot["savings_usd"]),
        "dominance_status": str(snapshot["dominance_status"]),
        "price_snapshot_id": str(snapshot["price_snapshot_id"]),
        "usage_source": str(snapshot["usage_source"]),
        "created_at": str(created_at),
    }
    if str(schema_version) == RECEIPT_SCHEMA_VERSION_V2:
        body["schema_version"] = RECEIPT_SCHEMA_VERSION_V2
        body["bcu_fee_usd"] = float(snapshot.get("bcu_fee_usd", 0.0))
        body["customer_bill_usd"] = float(snapshot.get("customer_bill_usd", 0.0))
        body["byte_supplier_cost_usd"] = float(snapshot.get("byte_supplier_cost_usd", 0.0))
        body["confidence_score"] = float(snapshot.get("confidence_score", 0.0))
        body["baseline_policy_version"] = int(snapshot.get("baseline_policy_version", 0))
    return body


def compute_entry_hash(prev_hash: str, entry_fields: Mapping[str, Any]) -> str:
    """``sha256_hex(prev_hash + canonical_json(entry_fields))``.

    ``entry_fields`` is the per-version hashed body (it still contains
    ``prev_hash``); ``prev_hash`` is also prepended as a raw string so the link to
    the previous entry is bound outside the JSON too. Uses
    ``byte_attest.canonical_json`` verbatim so the CLI verifier hashes identical
    bytes. The version-awareness lives in WHICH keys ``entry_fields`` carries (the
    whitelist), not here - this stays a pure hash over the dict it is given.
    """
    material = str(prev_hash) + byte_attest.canonical_json(dict(entry_fields))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def entry_to_receipt_dict(entry: ByteReceiptEntry) -> dict[str, Any]:
    """Render a persisted ``ByteReceiptEntry`` as the receipt-JSON entry the CLI
    verifies (the per-version body + ``schema_version`` metadata + ``entry_hash``).

    ``schema_version`` is ALWAYS present so the verifier can branch on it. For a v1
    entry it is metadata that the v1 hash does NOT commit to (so the v1 link hash is
    byte-identical to the pre-v2 chain); for a v2 entry it is part of the hashed
    body and the 5 BCU-snapshot keys are emitted alongside.
    """
    version = str(entry.schema_version or RECEIPT_SCHEMA_VERSION)
    out: dict[str, Any] = {
        "seq": int(entry.seq),
        "request_id": int(entry.request_id),
        "prev_hash": str(entry.prev_hash or ""),
        "entry_hash": str(entry.entry_hash or ""),
        "schema_version": version,
        "raw_cost_usd": float(entry.raw_cost_usd or 0.0),
        "byte_cost_usd": float(entry.byte_cost_usd or 0.0),
        "savings_usd": float(entry.savings_usd or 0.0),
        "dominance_status": str(entry.dominance_status or "neutral"),
        "price_snapshot_id": str(entry.price_snapshot_id or ""),
        "usage_source": str(entry.usage_source or "estimated"),
        "created_at": _iso(entry.created_at) or "",
    }
    if version == RECEIPT_SCHEMA_VERSION_V2:
        out["bcu_fee_usd"] = _usd_from_micro(entry.bcu_fee_micro_usd)
        out["customer_bill_usd"] = _usd_from_micro(entry.customer_bill_micro_usd)
        out["byte_supplier_cost_usd"] = _usd_from_micro(entry.byte_supplier_cost_micro_usd)
        out["confidence_score"] = float(entry.confidence_score or 0.0)
        out["baseline_policy_version"] = int(entry.baseline_policy_version or 0)
    return out


async def _current_head(session: AsyncSession, org_id: int) -> tuple[int, str]:
    """Return ``(max_seq, head_hash)`` for an org's existing chain.

    ``(-1, GENESIS_PREV_HASH)`` when the org has no entries yet, so the first
    appended entry gets ``seq == 0`` and ``prev_hash == GENESIS_PREV_HASH`` (the 64
    zero hex chars the CLI verifier also uses). The head is read from the row with
    the greatest ``seq`` so appends extend the real tail even if rows were inserted
    out of order in some odd path.
    """
    result = await session.execute(
        select(ByteReceiptEntry)
        .where(ByteReceiptEntry.org_id == org_id)
        .order_by(ByteReceiptEntry.seq.desc())
        .limit(1)
    )
    tail = result.scalars().first()
    if tail is None:
        return -1, GENESIS_PREV_HASH
    return int(tail.seq), str(tail.entry_hash or "")


async def _already_chained_request_ids(session: AsyncSession, org_id: int) -> set[int]:
    """The set of ``request_id``s already sealed into the org's chain.

    Lets ``append_entries_for_window`` be idempotent: re-running over an
    overlapping window never double-seals a request (which would corrupt the
    one-request-one-link invariant and inflate the totals).
    """
    result = await session.execute(
        select(ByteReceiptEntry.request_id).where(ByteReceiptEntry.org_id == org_id)
    )
    return {int(value) for value in result.scalars()}


async def append_entries_for_window(
    session: AsyncSession,
    org_id: int,
    *,
    window_start: datetime | None = None,
    window_end: datetime | None = None,
    limit: int | None = None,
    schema_version: str = RECEIPT_SCHEMA_VERSION_V2,
) -> list[ByteReceiptEntry]:
    """Extend ``org_id``'s receipt chain with any not-yet-sealed ``ByteRequest``
    rows in ``[window_start, window_end]``, in deterministic order.

    Selection: the org's own finalized requests, ordered by ``(created_at, id)``
    so the chain order is reproducible. Requests already in the chain are skipped
    (idempotent re-runs), so an already-sealed v1 entry is NEVER re-hashed and the
    historical v1 segment stays byte-identical. NEW entries are sealed at
    ``schema_version`` (v2 by default, the live segment that carries the BCU
    snapshot), so a chain naturally becomes "v1 prefix + v2 suffix" once the meter
    is live. Each new entry links to the running head via ``prev_hash`` and seals
    its version-appropriate body with ``compute_entry_hash``. The rows are added to
    the session (not committed) so the caller controls the transaction. Returns the
    entries appended in this call (possibly empty).
    """
    stmt = select(ByteRequest).where(ByteRequest.org_id == org_id)
    if window_start is not None:
        stmt = stmt.where(ByteRequest.created_at >= window_start)
    if window_end is not None:
        stmt = stmt.where(ByteRequest.created_at <= window_end)
    stmt = stmt.order_by(ByteRequest.created_at.asc(), ByteRequest.id.asc())
    if limit is not None and limit > 0:
        stmt = stmt.limit(int(limit))

    result = await session.execute(stmt)
    requests = list(result.scalars())

    is_v2 = str(schema_version) == RECEIPT_SCHEMA_VERSION_V2
    sealed_ids = await _already_chained_request_ids(session, org_id)
    seq, head_hash = await _current_head(session, org_id)

    appended: list[ByteReceiptEntry] = []
    for row in requests:
        if int(row.id) in sealed_ids:
            continue
        seq += 1
        prev_hash = head_hash
        snapshot = _snapshot_from_request(row)
        created_at_iso = _iso(row.created_at) or ""
        fields = build_entry_fields(
            seq=seq,
            request_id=int(row.id),
            prev_hash=prev_hash,
            snapshot=snapshot,
            created_at=created_at_iso,
            schema_version=schema_version,
        )
        entry_hash = compute_entry_hash(prev_hash, fields)
        entry = ByteReceiptEntry(
            org_id=org_id,
            seq=seq,
            request_id=int(row.id),
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            schema_version=str(schema_version),
            raw_cost_usd=snapshot["raw_cost_usd"],
            byte_cost_usd=snapshot["byte_cost_usd"],
            savings_usd=snapshot["savings_usd"],
            dominance_status=snapshot["dominance_status"],
            price_snapshot_id=snapshot["price_snapshot_id"],
            usage_source=snapshot["usage_source"],
            bcu_fee_micro_usd=(int(getattr(row, "bcu_fee_micro_usd", 0) or 0) if is_v2 else 0),
            customer_bill_micro_usd=(int(getattr(row, "customer_bill_micro_usd", 0) or 0) if is_v2 else 0),
            byte_supplier_cost_micro_usd=(int(getattr(row, "byte_supplier_cost_micro_usd", 0) or 0) if is_v2 else 0),
            confidence_score=(float(getattr(row, "confidence_score", 0.0) or 0.0) if is_v2 else 0.0),
            baseline_policy_version=(int(getattr(row, "baseline_policy_version", 0) or 0) if is_v2 else 0),
            created_at=row.created_at,
        )
        session.add(entry)
        appended.append(entry)
        sealed_ids.add(int(row.id))
        head_hash = entry_hash
    if appended:
        # Flush so freshly-added entries are queryable (e.g. for sealing the
        # checkpoint in the same transaction) without committing.
        await session.flush()
    return appended


async def _chain_entries(session: AsyncSession, org_id: int) -> list[ByteReceiptEntry]:
    """The org's full chain ordered by ``seq`` ascending."""
    result = await session.execute(
        select(ByteReceiptEntry)
        .where(ByteReceiptEntry.org_id == org_id)
        .order_by(ByteReceiptEntry.seq.asc())
    )
    return list(result.scalars())


def _aggregate(entries: Sequence[ByteReceiptEntry]) -> dict[str, Any]:
    """Sum the economic totals + the regressed count over a sequence of entries.

    The v1 totals (raw/byte/savings + regressed) are over EVERY entry. The v2 BCU
    totals are integer micro-USD sums over the whole chain too; a v1 entry's BCU
    columns are 0, so a mixed chain rolls up exactly its v2 segment. ``has_v2`` is
    True when any entry is a v2 entry (used to decide whether the SIGNED checkpoint
    payload carries the v2 totals, so a pure-v1 checkpoint stays byte-identical).
    """
    total_raw = 0.0
    total_byte = 0.0
    total_savings = 0.0
    regressed = 0
    total_bcu_fee_micro = 0
    total_customer_bill_micro = 0
    total_supplier_micro = 0
    has_v2 = False
    for entry in entries:
        total_raw += float(entry.raw_cost_usd or 0.0)
        total_byte += float(entry.byte_cost_usd or 0.0)
        total_savings += float(entry.savings_usd or 0.0)
        if str(entry.dominance_status or "") in _REGRESSED_STATUSES:
            regressed += 1
        if str(getattr(entry, "schema_version", "") or "") == RECEIPT_SCHEMA_VERSION_V2:
            has_v2 = True
        total_bcu_fee_micro += int(getattr(entry, "bcu_fee_micro_usd", 0) or 0)
        total_customer_bill_micro += int(getattr(entry, "customer_bill_micro_usd", 0) or 0)
        total_supplier_micro += int(getattr(entry, "byte_supplier_cost_micro_usd", 0) or 0)
    return {
        "total_raw_usd": total_raw,
        "total_byte_usd": total_byte,
        "total_savings_usd": total_savings,
        "regressed_count": regressed,
        "total_bcu_fee_micro_usd": total_bcu_fee_micro,
        "total_customer_bill_micro_usd": total_customer_bill_micro,
        "total_supplier_cost_micro_usd": total_supplier_micro,
        "has_v2": has_v2,
    }


def build_checkpoint_payload(
    *,
    head_hash: str,
    count: int,
    window_start: datetime | None,
    window_end: datetime | None,
    totals: Mapping[str, Any],
) -> dict[str, Any]:
    """The checkpoint payload signed by ``byte_attest.sign_for_org``.

    Binds the chain head + count + window + aggregated totals. Kept to the exact
    keys the CLI re-derives so the signed envelope verifies byte-for-byte. The v2
    BCU totals (USD floats) are appended ONLY when the chain contains a v2 entry, so
    a pure-v1 chain's signed payload is byte-identical to the pre-v2 checkpoint.
    """
    payload: dict[str, Any] = {
        "head_hash": str(head_hash),
        "count": int(count),
        "window_start": _iso(window_start),
        "window_end": _iso(window_end),
        "total_raw_usd": float(totals["total_raw_usd"]),
        "total_byte_usd": float(totals["total_byte_usd"]),
        "total_savings_usd": float(totals["total_savings_usd"]),
        "regressed_count": int(totals["regressed_count"]),
    }
    if bool(totals.get("has_v2")):
        payload["total_bcu_fee_usd"] = _usd_from_micro(totals.get("total_bcu_fee_micro_usd", 0))
        payload["total_customer_bill_usd"] = _usd_from_micro(totals.get("total_customer_bill_micro_usd", 0))
        payload["total_supplier_cost_usd"] = _usd_from_micro(totals.get("total_supplier_cost_micro_usd", 0))
    return payload


async def seal_checkpoint(
    session: AsyncSession,
    org_id: int,
    *,
    signed_at: str,
    window_start: datetime | None = None,
    window_end: datetime | None = None,
) -> tuple[ByteReceiptCheckpoint, dict[str, Any]]:
    """Seal the current chain head into a signed checkpoint and persist it.

    Aggregates the WHOLE persisted chain for the org (the chain is the canonical
    record; the window is recorded for provenance, not re-applied here so the
    signed head always matches the stored tail). ``signed_at`` is supplied by the
    caller so signing stays deterministic. Returns the persisted checkpoint row
    plus the signed ``byte_attest`` envelope. The row is added to the session (not
    committed); the caller owns the transaction.
    """
    entries = await _chain_entries(session, org_id)
    head_hash = str(entries[-1].entry_hash) if entries else GENESIS_PREV_HASH
    count = len(entries)
    totals = _aggregate(entries)
    payload = build_checkpoint_payload(
        head_hash=head_hash,
        count=count,
        window_start=window_start,
        window_end=window_end,
        totals=totals,
    )
    envelope = byte_attest.sign_for_org(
        org_id,
        payload,
        schema_version=CHECKPOINT_SCHEMA_VERSION,
        signed_at=signed_at,
    )
    checkpoint = ByteReceiptCheckpoint(
        org_id=org_id,
        head_hash=head_hash,
        count=count,
        window_start=window_start,
        window_end=window_end,
        total_raw_usd=totals["total_raw_usd"],
        total_byte_usd=totals["total_byte_usd"],
        total_savings_usd=totals["total_savings_usd"],
        regressed_count=totals["regressed_count"],
        total_bcu_fee_micro_usd=int(totals["total_bcu_fee_micro_usd"]),
        total_customer_bill_micro_usd=int(totals["total_customer_bill_micro_usd"]),
        total_supplier_cost_micro_usd=int(totals["total_supplier_cost_micro_usd"]),
        schema_version=CHECKPOINT_SCHEMA_VERSION,
        signature=str(envelope["signature"]),
    )
    session.add(checkpoint)
    await session.flush()
    return checkpoint, envelope


def verify_chain(entries: Sequence[Mapping[str, Any] | ByteReceiptEntry]) -> tuple[bool, int, str]:
    """Verify a receipt chain link by link. Returns ``(ok, failed_seq, reason)``.

    Accepts either persisted ``ByteReceiptEntry`` rows or already-rendered
    receipt-JSON entry dicts (so the same routine checks the DB chain and a
    re-imported receipt). VERSION-AWARE: each entry's hashed body is the per-version
    WHITELIST keyed off its ``schema_version`` (default v1), NOT "all present keys",
    so the ``schema_version`` metadata on a v1 entry never enters the v1 hash and a
    v2 entry commits to its BCU snapshot. For each entry it recomputes
    ``entry_hash`` from ``prev_hash`` + the canonical whitelisted body and confirms
    (a) the recomputed hash equals the stored ``entry_hash`` and (b) ``prev_hash``
    equals the previous entry's ``entry_hash`` (``GENESIS_PREV_HASH`` for the first).
    On the first mismatch it returns ``ok=False`` with the offending ``seq`` and a
    stable reason code; on success ``(True, -1, "ok")``.
    """
    expected_prev = GENESIS_PREV_HASH
    for index, raw in enumerate(entries):
        entry = entry_to_receipt_dict(raw) if isinstance(raw, ByteReceiptEntry) else dict(raw)
        seq = int(entry.get("seq", index))
        stored_hash = str(entry.get("entry_hash") or "")
        prev_hash = str(entry.get("prev_hash") or "")
        if prev_hash != expected_prev:
            return False, seq, "BYTE_RECEIPT_BROKEN_LINK"
        whitelist = _hash_fields_for_version(entry.get("schema_version"))
        fields = {key: entry[key] for key in whitelist if key in entry}
        recomputed = compute_entry_hash(prev_hash, fields)
        if recomputed != stored_hash:
            return False, seq, "BYTE_RECEIPT_ENTRY_TAMPERED"
        expected_prev = stored_hash
    return True, -1, "ok"


async def build_signed_receipt(
    session: AsyncSession,
    org_id: int,
    *,
    signed_at: str,
    window_start: datetime | None = None,
    window_end: datetime | None = None,
) -> dict[str, Any]:
    """Assemble the full signed receipt document for an org.

    Appends any unsealed requests in the window to the chain, seals a fresh signed
    checkpoint over the chain head, and returns the receipt JSON the CLI verifies::

        {schema_version, org_fingerprint, checkpoint: <envelope>, entries: [...]}

    The caller owns the transaction (this adds rows + flushes but does not commit).
    """
    await append_entries_for_window(
        session,
        org_id,
        window_start=window_start,
        window_end=window_end,
    )
    checkpoint, envelope = await seal_checkpoint(
        session,
        org_id,
        signed_at=signed_at,
        window_start=window_start,
        window_end=window_end,
    )
    entries = await _chain_entries(session, org_id)
    return {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "org_fingerprint": byte_attest.key_fingerprint_for_org(org_id),
        "checkpoint": envelope,
        "entries": [entry_to_receipt_dict(entry) for entry in entries],
    }


async def latest_checkpoint(session: AsyncSession, org_id: int) -> ByteReceiptCheckpoint | None:
    """The org's most recently sealed checkpoint, or None."""
    result = await session.execute(
        select(ByteReceiptCheckpoint)
        .where(ByteReceiptCheckpoint.org_id == org_id)
        .order_by(ByteReceiptCheckpoint.id.desc())
        .limit(1)
    )
    return result.scalars().first()


async def chain_length(session: AsyncSession, org_id: int) -> int:
    """Number of entries currently sealed in the org's chain."""
    result = await session.execute(
        select(func.count()).select_from(ByteReceiptEntry).where(ByteReceiptEntry.org_id == org_id)
    )
    return int(result.scalar_one() or 0)
