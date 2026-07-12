"""Tamper-evident receipts for trusted exact-endpoint measurements."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from . import byte_attest, money
from .models import ByteReceiptCheckpoint, ByteReceiptEntry, ByteRequest

RECEIPT_SCHEMA_VERSION = "byte.exact.receipt.v1"
CHECKPOINT_SCHEMA_VERSION = "byte.exact.receipt.checkpoint.v1"
GENESIS_PREV_HASH = "0" * 64
CURRENT_MEASUREMENT_BASES = frozenset(
    {
        "provider_counted_counterfactual",
        "provider_usage_delta",
        "cache_skipped",
        "paired_certified",
        "external_billing_reconciled",
    }
)
LEGACY_MEASUREMENT_BASES = frozenset({"provider_reported", "paired_measured"})
TRUSTED_MEASUREMENT_BASES = CURRENT_MEASUREMENT_BASES | LEGACY_MEASUREMENT_BASES
TRUSTED_USAGE_STATES = frozenset({"provider_reported", "cache_skipped"})

_HASH_FIELDS = (
    "schema_version",
    "seq",
    "request_id",
    "prev_hash",
    "raw_cost_usd",
    "byte_cost_usd",
    "savings_usd",
    "measurement_basis",
    "usage_state",
    "opportunity_state",
    "no_opportunity_reason",
    "endpoint_identity",
    "endpoint_identity_match",
    "quality_result",
    "method_ids",
    "physical_input_tokens_removed",
    "cache_skipped_input_tokens",
    "provider_cached_input_tokens",
    "provider_cache_write_input_tokens",
    "price_snapshot_id",
    "bcu_fee_usd",
    "customer_bill_usd",
    "byte_supplier_cost_usd",
    "created_at",
)


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _usd_from_micro(value: Any) -> float:
    return float(money.from_micro_usd(int(value or 0)))


def _method_ids(value: str | None) -> list[str]:
    try:
        parsed = json.loads(value or "[]")
    except (TypeError, ValueError, json.JSONDecodeError):
        return []
    if not isinstance(parsed, list):
        return []
    return sorted({str(item) for item in parsed if str(item)})


def _snapshot_from_request(row: ByteRequest) -> dict[str, Any]:
    return {
        "raw_cost_usd": float(row.raw_cost_usd or 0.0),
        "byte_cost_usd": float(row.byte_cost_usd or 0.0),
        "savings_usd": float(row.savings_usd or 0.0),
        "measurement_basis": str(row.measurement_basis or "none"),
        "usage_state": str(row.usage_source or "usage_untrusted"),
        "opportunity_state": str(row.opportunity_state or "no_safe_opportunity"),
        "no_opportunity_reason": str(row.no_opportunity_reason or ""),
        "endpoint_identity": str(row.endpoint_identity or ""),
        "endpoint_identity_match": bool(row.endpoint_identity_match),
        "quality_result": str(row.quality_result or "not_measured"),
        "method_ids": _method_ids(row.method_ids_json),
        "physical_input_tokens_removed": max(0, int(row.physical_input_tokens_removed or 0)),
        "cache_skipped_input_tokens": max(0, int(row.cache_skipped_input_tokens or 0)),
        "provider_cached_input_tokens": max(0, int(row.provider_cached_input_tokens or 0)),
        "provider_cache_write_input_tokens": max(
            0,
            int(row.provider_cache_write_input_tokens or 0),
        ),
        "price_snapshot_id": str(row.price_snapshot_id or ""),
        "bcu_fee_usd": _usd_from_micro(row.bcu_fee_micro_usd),
        "customer_bill_usd": _usd_from_micro(row.customer_bill_micro_usd),
        "byte_supplier_cost_usd": _usd_from_micro(row.byte_supplier_cost_micro_usd),
    }


def build_entry_fields(
    *,
    seq: int,
    request_id: int,
    prev_hash: str,
    snapshot: Mapping[str, Any],
    created_at: str,
) -> dict[str, Any]:
    return {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "seq": int(seq),
        "request_id": int(request_id),
        "prev_hash": str(prev_hash),
        "raw_cost_usd": float(snapshot["raw_cost_usd"]),
        "byte_cost_usd": float(snapshot["byte_cost_usd"]),
        "savings_usd": float(snapshot["savings_usd"]),
        "measurement_basis": str(snapshot["measurement_basis"]),
        "usage_state": str(snapshot["usage_state"]),
        "opportunity_state": str(snapshot["opportunity_state"]),
        "no_opportunity_reason": str(snapshot["no_opportunity_reason"]),
        "endpoint_identity": str(snapshot["endpoint_identity"]),
        "endpoint_identity_match": bool(snapshot["endpoint_identity_match"]),
        "quality_result": str(snapshot["quality_result"]),
        "method_ids": sorted(str(item) for item in snapshot.get("method_ids", []) if str(item)),
        "physical_input_tokens_removed": max(0, int(snapshot["physical_input_tokens_removed"])),
        "cache_skipped_input_tokens": max(0, int(snapshot["cache_skipped_input_tokens"])),
        "provider_cached_input_tokens": max(0, int(snapshot["provider_cached_input_tokens"])),
        "provider_cache_write_input_tokens": max(
            0,
            int(snapshot["provider_cache_write_input_tokens"]),
        ),
        "price_snapshot_id": str(snapshot["price_snapshot_id"]),
        "bcu_fee_usd": float(snapshot["bcu_fee_usd"]),
        "customer_bill_usd": float(snapshot["customer_bill_usd"]),
        "byte_supplier_cost_usd": float(snapshot["byte_supplier_cost_usd"]),
        "created_at": str(created_at),
    }


def compute_entry_hash(prev_hash: str, entry_fields: Mapping[str, Any]) -> str:
    canonical = byte_attest.canonical_json(dict(entry_fields))
    return hashlib.sha256(f"{prev_hash}{canonical}".encode()).hexdigest()


def entry_to_receipt_dict(entry: ByteReceiptEntry) -> dict[str, Any]:
    snapshot = {
        "raw_cost_usd": entry.raw_cost_usd,
        "byte_cost_usd": entry.byte_cost_usd,
        "savings_usd": entry.savings_usd,
        "measurement_basis": entry.measurement_basis,
        "usage_state": entry.usage_state,
        "opportunity_state": entry.opportunity_state,
        "no_opportunity_reason": entry.no_opportunity_reason,
        "endpoint_identity": entry.endpoint_identity,
        "endpoint_identity_match": entry.endpoint_identity_match,
        "quality_result": entry.quality_result,
        "method_ids": _method_ids(entry.method_ids_json),
        "physical_input_tokens_removed": entry.physical_input_tokens_removed,
        "cache_skipped_input_tokens": entry.cache_skipped_input_tokens,
        "provider_cached_input_tokens": entry.provider_cached_input_tokens,
        "provider_cache_write_input_tokens": entry.provider_cache_write_input_tokens,
        "price_snapshot_id": entry.price_snapshot_id,
        "bcu_fee_usd": _usd_from_micro(entry.bcu_fee_micro_usd),
        "customer_bill_usd": _usd_from_micro(entry.customer_bill_micro_usd),
        "byte_supplier_cost_usd": _usd_from_micro(entry.byte_supplier_cost_micro_usd),
    }
    fields = build_entry_fields(
        seq=entry.seq,
        request_id=entry.request_id,
        prev_hash=entry.prev_hash,
        snapshot=snapshot,
        created_at=_iso(entry.created_at) or "",
    )
    return {**fields, "entry_hash": entry.entry_hash}


async def _current_head(session: AsyncSession, org_id: int) -> tuple[int, str]:
    result = await session.execute(
        select(ByteReceiptEntry)
        .where(ByteReceiptEntry.org_id == org_id)
        .order_by(ByteReceiptEntry.seq.desc())
        .limit(1)
    )
    row = result.scalar_one_or_none()
    return (-1, GENESIS_PREV_HASH) if row is None else (int(row.seq), str(row.entry_hash))


async def _already_chained_request_ids(session: AsyncSession, org_id: int) -> set[int]:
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
    stmt = select(ByteRequest).where(
        ByteRequest.org_id == org_id,
        ByteRequest.status == "ok",
        ByteRequest.endpoint_identity_match.is_(True),
        ByteRequest.quality_result == "passed",
        ByteRequest.measurement_basis.in_(TRUSTED_MEASUREMENT_BASES),
        ByteRequest.usage_source.in_(TRUSTED_USAGE_STATES),
    )
    if window_start is not None:
        stmt = stmt.where(ByteRequest.created_at >= window_start)
    if window_end is not None:
        stmt = stmt.where(ByteRequest.created_at <= window_end)
    stmt = stmt.order_by(ByteRequest.created_at.asc(), ByteRequest.id.asc())
    if limit is not None and limit > 0:
        stmt = stmt.limit(int(limit))

    rows = list((await session.execute(stmt)).scalars())
    sealed_ids = await _already_chained_request_ids(session, org_id)
    seq, head_hash = await _current_head(session, org_id)
    appended: list[ByteReceiptEntry] = []
    for row in rows:
        if int(row.id) in sealed_ids:
            continue
        seq += 1
        snapshot = _snapshot_from_request(row)
        fields = build_entry_fields(
            seq=seq,
            request_id=int(row.id),
            prev_hash=head_hash,
            snapshot=snapshot,
            created_at=_iso(row.created_at) or "",
        )
        entry_hash = compute_entry_hash(head_hash, fields)
        entry = ByteReceiptEntry(
            org_id=org_id,
            seq=seq,
            request_id=int(row.id),
            prev_hash=head_hash,
            entry_hash=entry_hash,
            schema_version=RECEIPT_SCHEMA_VERSION,
            raw_cost_usd=snapshot["raw_cost_usd"],
            byte_cost_usd=snapshot["byte_cost_usd"],
            savings_usd=snapshot["savings_usd"],
            measurement_basis=snapshot["measurement_basis"],
            usage_state=snapshot["usage_state"],
            opportunity_state=snapshot["opportunity_state"],
            no_opportunity_reason=snapshot["no_opportunity_reason"],
            endpoint_identity=snapshot["endpoint_identity"],
            endpoint_identity_match=snapshot["endpoint_identity_match"],
            quality_result=snapshot["quality_result"],
            method_ids_json=json.dumps(snapshot["method_ids"], sort_keys=True),
            physical_input_tokens_removed=snapshot["physical_input_tokens_removed"],
            cache_skipped_input_tokens=snapshot["cache_skipped_input_tokens"],
            provider_cached_input_tokens=snapshot["provider_cached_input_tokens"],
            provider_cache_write_input_tokens=snapshot[
                "provider_cache_write_input_tokens"
            ],
            price_snapshot_id=snapshot["price_snapshot_id"],
            bcu_fee_micro_usd=int(row.bcu_fee_micro_usd or 0),
            customer_bill_micro_usd=int(row.customer_bill_micro_usd or 0),
            byte_supplier_cost_micro_usd=int(row.byte_supplier_cost_micro_usd or 0),
            created_at=row.created_at,
        )
        session.add(entry)
        appended.append(entry)
        sealed_ids.add(int(row.id))
        head_hash = entry_hash
    if appended:
        await session.flush()
    return appended


async def _chain_entries(session: AsyncSession, org_id: int) -> list[ByteReceiptEntry]:
    result = await session.execute(
        select(ByteReceiptEntry)
        .where(ByteReceiptEntry.org_id == org_id)
        .order_by(ByteReceiptEntry.seq.asc())
    )
    return list(result.scalars())


def _aggregate(entries: Sequence[ByteReceiptEntry]) -> dict[str, Any]:
    return {
        "total_raw_usd": sum(float(entry.raw_cost_usd or 0.0) for entry in entries),
        "total_byte_usd": sum(float(entry.byte_cost_usd or 0.0) for entry in entries),
        "total_savings_usd": sum(float(entry.savings_usd or 0.0) for entry in entries),
        "eligible_count": sum(1 for entry in entries if entry.opportunity_state == "optimized"),
        "no_opportunity_count": sum(1 for entry in entries if entry.opportunity_state == "no_safe_opportunity"),
        "quality_failure_count": sum(1 for entry in entries if entry.quality_result != "passed"),
        "endpoint_mismatch_count": sum(1 for entry in entries if not entry.endpoint_identity_match),
        "total_physical_input_tokens_removed": sum(int(entry.physical_input_tokens_removed or 0) for entry in entries),
        "total_cache_skipped_input_tokens": sum(int(entry.cache_skipped_input_tokens or 0) for entry in entries),
        "total_provider_cached_input_tokens": sum(int(entry.provider_cached_input_tokens or 0) for entry in entries),
        "total_provider_cache_write_input_tokens": sum(
            int(entry.provider_cache_write_input_tokens or 0) for entry in entries
        ),
        "total_bcu_fee_micro_usd": sum(int(entry.bcu_fee_micro_usd or 0) for entry in entries),
        "total_customer_bill_micro_usd": sum(int(entry.customer_bill_micro_usd or 0) for entry in entries),
        "total_supplier_cost_micro_usd": sum(int(entry.byte_supplier_cost_micro_usd or 0) for entry in entries),
    }


def build_checkpoint_payload(
    *,
    head_hash: str,
    count: int,
    window_start: datetime | None,
    window_end: datetime | None,
    totals: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "head_hash": str(head_hash),
        "count": int(count),
        "window_start": _iso(window_start),
        "window_end": _iso(window_end),
        "total_raw_usd": float(totals["total_raw_usd"]),
        "total_byte_usd": float(totals["total_byte_usd"]),
        "total_savings_usd": float(totals["total_savings_usd"]),
        "eligible_count": int(totals["eligible_count"]),
        "no_opportunity_count": int(totals["no_opportunity_count"]),
        "quality_failure_count": int(totals["quality_failure_count"]),
        "endpoint_mismatch_count": int(totals["endpoint_mismatch_count"]),
        "total_physical_input_tokens_removed": int(totals["total_physical_input_tokens_removed"]),
        "total_cache_skipped_input_tokens": int(totals["total_cache_skipped_input_tokens"]),
        "total_provider_cached_input_tokens": int(totals["total_provider_cached_input_tokens"]),
        "total_provider_cache_write_input_tokens": int(
            totals["total_provider_cache_write_input_tokens"]
        ),
        "total_bcu_fee_usd": _usd_from_micro(totals["total_bcu_fee_micro_usd"]),
        "total_customer_bill_usd": _usd_from_micro(totals["total_customer_bill_micro_usd"]),
        "total_supplier_cost_usd": _usd_from_micro(totals["total_supplier_cost_micro_usd"]),
    }


async def seal_checkpoint(
    session: AsyncSession,
    org_id: int,
    *,
    signed_at: str,
    window_start: datetime | None = None,
    window_end: datetime | None = None,
) -> tuple[ByteReceiptCheckpoint, dict[str, Any]]:
    entries = await _chain_entries(session, org_id)
    head_hash = str(entries[-1].entry_hash) if entries else GENESIS_PREV_HASH
    totals = _aggregate(entries)
    payload = build_checkpoint_payload(
        head_hash=head_hash,
        count=len(entries),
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
        count=len(entries),
        window_start=window_start,
        window_end=window_end,
        total_raw_usd=totals["total_raw_usd"],
        total_byte_usd=totals["total_byte_usd"],
        total_savings_usd=totals["total_savings_usd"],
        eligible_count=totals["eligible_count"],
        no_opportunity_count=totals["no_opportunity_count"],
        quality_failure_count=totals["quality_failure_count"],
        endpoint_mismatch_count=totals["endpoint_mismatch_count"],
        total_physical_input_tokens_removed=totals["total_physical_input_tokens_removed"],
        total_cache_skipped_input_tokens=totals["total_cache_skipped_input_tokens"],
        total_provider_cached_input_tokens=totals["total_provider_cached_input_tokens"],
        total_provider_cache_write_input_tokens=totals[
            "total_provider_cache_write_input_tokens"
        ],
        total_bcu_fee_micro_usd=totals["total_bcu_fee_micro_usd"],
        total_customer_bill_micro_usd=totals["total_customer_bill_micro_usd"],
        total_supplier_cost_micro_usd=totals["total_supplier_cost_micro_usd"],
        schema_version=CHECKPOINT_SCHEMA_VERSION,
        signature=str(envelope["signature"]),
    )
    session.add(checkpoint)
    await session.flush()
    return checkpoint, envelope


def verify_chain(entries: Sequence[Mapping[str, Any] | ByteReceiptEntry]) -> tuple[bool, int, str]:
    expected_prev = GENESIS_PREV_HASH
    for index, raw in enumerate(entries):
        entry = entry_to_receipt_dict(raw) if isinstance(raw, ByteReceiptEntry) else dict(raw)
        seq = int(entry.get("seq", index))
        if entry.get("schema_version") != RECEIPT_SCHEMA_VERSION:
            return False, seq, "BYTE_RECEIPT_SCHEMA_MISMATCH"
        if str(entry.get("prev_hash") or "") != expected_prev:
            return False, seq, "BYTE_RECEIPT_BROKEN_LINK"
        if any(field not in entry for field in _HASH_FIELDS):
            return False, seq, "BYTE_RECEIPT_MALFORMED"
        fields = {field: entry[field] for field in _HASH_FIELDS}
        expected_hash = compute_entry_hash(expected_prev, fields)
        if expected_hash != str(entry.get("entry_hash") or ""):
            return False, seq, "BYTE_RECEIPT_ENTRY_TAMPERED"
        expected_prev = expected_hash
    return True, -1, "ok"


async def build_signed_receipt(
    session: AsyncSession,
    org_id: int,
    *,
    signed_at: str,
    window_start: datetime | None = None,
    window_end: datetime | None = None,
) -> dict[str, Any]:
    await append_entries_for_window(
        session,
        org_id,
        window_start=window_start,
        window_end=window_end,
    )
    _, envelope = await seal_checkpoint(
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
    result = await session.execute(
        select(ByteReceiptCheckpoint)
        .where(ByteReceiptCheckpoint.org_id == org_id)
        .order_by(ByteReceiptCheckpoint.id.desc())
        .limit(1)
    )
    return result.scalar_one_or_none()


async def chain_length(session: AsyncSession, org_id: int) -> int:
    result = await session.execute(
        select(func.count()).select_from(ByteReceiptEntry).where(ByteReceiptEntry.org_id == org_id)
    )
    return int(result.scalar_one() or 0)
