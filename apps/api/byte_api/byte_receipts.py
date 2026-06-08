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

    entry_hash[0] = sha256_hex(""        + canonical_json(fields_0))
    entry_hash[n] = sha256_hex(prev_hash + canonical_json(fields_n))   # n > 0
    prev_hash[n]  = entry_hash[n-1]      (prev_hash[0] == "")

``fields_n`` is the entry object with EVERY field except ``entry_hash`` (so it
still contains ``prev_hash``); ``canonical_json`` is the SAME sorted-keys /
no-whitespace encoding ``byte_attest`` uses, so the backend and the offline CLI
verifier hash byte-identical bytes. Tampering with any sealed entry breaks that
entry's hash and every hash after it, and ``verify_chain`` reports the FIRST
``seq`` that fails.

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

from . import byte_attest
from .models import ByteReceiptCheckpoint, ByteReceiptEntry, ByteRequest

# Schema versions are part of the on-the-wire contract the CLI verifier keys off.
# Bump these (and branch the verifier) only on an incompatible shape change so old
# receipts keep verifying.
RECEIPT_SCHEMA_VERSION = "byte.receipt.v1"
CHECKPOINT_SCHEMA_VERSION = "byte.receipt.checkpoint.v1"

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

# Dominance verdicts that count as a regression in the checkpoint summary. Mirrors
# the never-worse oracle's loser label; anything else (improved/neutral/etc.) is
# not counted as regressed.
_REGRESSED_STATUSES = frozenset({"regressed"})


def _iso(value: datetime | None) -> str | None:
    """ISO-8601 string for a datetime, or None. Pure (never reads the clock)."""
    if value is None:
        return None
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def _snapshot_from_request(row: ByteRequest) -> dict[str, Any]:
    """Freeze the economic fields of a ByteRequest into a plain snapshot dict.

    Costs are coerced to float and statuses/ids to str so the snapshot is built
    from the same JSON value space the CLI receives (no SQLAlchemy types leak in).
    ``raw_cost_usd`` / ``byte_cost_usd`` fall back to ``cost_usd`` when the split
    columns were never populated, mirroring the request-detail endpoint.
    """
    cost_usd = float(row.cost_usd or 0.0)
    raw_cost = float(row.raw_cost_usd if row.raw_cost_usd is not None else cost_usd)
    byte_cost = float(row.byte_cost_usd if row.byte_cost_usd is not None else cost_usd)
    savings = float(row.savings_usd if row.savings_usd is not None else (raw_cost - byte_cost))
    return {
        "raw_cost_usd": raw_cost,
        "byte_cost_usd": byte_cost,
        "savings_usd": savings,
        "dominance_status": str(row.dominance_status or "neutral"),
        "price_snapshot_id": str(row.price_snapshot_id or ""),
        "usage_source": str(row.usage_source or "estimated"),
    }


def build_entry_fields(
    *,
    seq: int,
    request_id: int,
    prev_hash: str,
    snapshot: Mapping[str, Any],
    created_at: str,
) -> dict[str, Any]:
    """Assemble the entry object the chain hashes over (EXCLUDING ``entry_hash``).

    This is exactly the receipt-JSON entry shape minus ``entry_hash``: the
    sequence/id/link metadata, the frozen economic snapshot, and the created-at
    timestamp. ``compute_entry_hash`` consumes this to produce ``entry_hash``; the
    full entry the CLI sees is this dict plus that hash.
    """
    return {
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


def compute_entry_hash(prev_hash: str, entry_fields: Mapping[str, Any]) -> str:
    """``sha256_hex(prev_hash + canonical_json(entry_fields))``.

    ``entry_fields`` is the entry object with every field EXCEPT ``entry_hash``
    (it still contains ``prev_hash``); ``prev_hash`` is also prepended as a raw
    string so the link to the previous entry is bound outside the JSON too. Uses
    ``byte_attest.canonical_json`` verbatim so the CLI verifier hashes identical
    bytes.
    """
    material = str(prev_hash) + byte_attest.canonical_json(dict(entry_fields))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def entry_to_receipt_dict(entry: ByteReceiptEntry) -> dict[str, Any]:
    """Render a persisted ``ByteReceiptEntry`` as the receipt-JSON entry the CLI
    verifies (all fields, including ``entry_hash``)."""
    return {
        "seq": int(entry.seq),
        "request_id": int(entry.request_id),
        "prev_hash": str(entry.prev_hash or ""),
        "entry_hash": str(entry.entry_hash or ""),
        "raw_cost_usd": float(entry.raw_cost_usd or 0.0),
        "byte_cost_usd": float(entry.byte_cost_usd or 0.0),
        "savings_usd": float(entry.savings_usd or 0.0),
        "dominance_status": str(entry.dominance_status or "neutral"),
        "price_snapshot_id": str(entry.price_snapshot_id or ""),
        "usage_source": str(entry.usage_source or "estimated"),
        "created_at": _iso(entry.created_at) or "",
    }


async def _current_head(session: AsyncSession, org_id: int) -> tuple[int, str]:
    """Return ``(max_seq, head_hash)`` for an org's existing chain.

    ``(-1, "")`` when the org has no entries yet, so the first appended entry gets
    ``seq == 0`` and ``prev_hash == ""``. The head is read from the row with the
    greatest ``seq`` so appends extend the real tail even if rows were inserted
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
        return -1, ""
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
) -> list[ByteReceiptEntry]:
    """Extend ``org_id``'s receipt chain with any not-yet-sealed ``ByteRequest``
    rows in ``[window_start, window_end]``, in deterministic order.

    Selection: the org's own finalized requests, ordered by ``(created_at, id)``
    so the chain order is reproducible. Requests already in the chain are skipped
    (idempotent re-runs). Each new entry links to the running head via
    ``prev_hash`` and seals its economic snapshot with ``compute_entry_hash``. The
    rows are added to the session (not committed) so the caller controls the
    transaction. Returns the entries appended in this call (possibly empty).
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
        )
        entry_hash = compute_entry_hash(prev_hash, fields)
        entry = ByteReceiptEntry(
            org_id=org_id,
            seq=seq,
            request_id=int(row.id),
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            raw_cost_usd=snapshot["raw_cost_usd"],
            byte_cost_usd=snapshot["byte_cost_usd"],
            savings_usd=snapshot["savings_usd"],
            dominance_status=snapshot["dominance_status"],
            price_snapshot_id=snapshot["price_snapshot_id"],
            usage_source=snapshot["usage_source"],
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
    """Sum the economic totals + the regressed count over a sequence of entries."""
    total_raw = 0.0
    total_byte = 0.0
    total_savings = 0.0
    regressed = 0
    for entry in entries:
        total_raw += float(entry.raw_cost_usd or 0.0)
        total_byte += float(entry.byte_cost_usd or 0.0)
        total_savings += float(entry.savings_usd or 0.0)
        if str(entry.dominance_status or "") in _REGRESSED_STATUSES:
            regressed += 1
    return {
        "total_raw_usd": total_raw,
        "total_byte_usd": total_byte,
        "total_savings_usd": total_savings,
        "regressed_count": regressed,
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
    keys the CLI re-derives so the signed envelope verifies byte-for-byte.
    """
    return {
        "head_hash": str(head_hash),
        "count": int(count),
        "window_start": _iso(window_start),
        "window_end": _iso(window_end),
        "total_raw_usd": float(totals["total_raw_usd"]),
        "total_byte_usd": float(totals["total_byte_usd"]),
        "total_savings_usd": float(totals["total_savings_usd"]),
        "regressed_count": int(totals["regressed_count"]),
    }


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
    head_hash = str(entries[-1].entry_hash) if entries else ""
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
    re-imported receipt). For each entry it recomputes ``entry_hash`` from
    ``prev_hash`` + the canonical entry fields and confirms (a) the recomputed
    hash equals the stored ``entry_hash`` and (b) ``prev_hash`` equals the
    previous entry's ``entry_hash`` (empty for the first). On the first mismatch
    it returns ``ok=False`` with the offending ``seq`` and a stable reason code;
    on success ``(True, -1, "ok")``.
    """
    expected_prev = ""
    for index, raw in enumerate(entries):
        entry = entry_to_receipt_dict(raw) if isinstance(raw, ByteReceiptEntry) else dict(raw)
        seq = int(entry.get("seq", index))
        stored_hash = str(entry.get("entry_hash") or "")
        prev_hash = str(entry.get("prev_hash") or "")
        if prev_hash != expected_prev:
            return False, seq, "BYTE_RECEIPT_BROKEN_LINK"
        fields = {key: value for key, value in entry.items() if key != "entry_hash"}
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
