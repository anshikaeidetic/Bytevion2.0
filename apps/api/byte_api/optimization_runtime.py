from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from byte_provider_arbitrage.engine import detect_provider_channel
from byte_provider_arbitrage.viability import ChannelHealth
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from . import byte_bcu, money
from .arbitrage_health import channel_health_snapshot
from .models import ByteAlias, ByteUsageMeter
from .native_adapters import headroom_for_host


def merge_channel_health_snapshots(*snapshots: dict[str, Any]) -> dict[str, Any]:
    merged = dict.fromkeys(
        ("avg_latency_ms", "ewma_latency_ms", "ewma_ttft_ms", "error_rate", "request_count", "consecutive_failures"),
        0,
    )
    for snap in snapshots:
        if not isinstance(snap, dict):
            continue
        for key in ("avg_latency_ms", "ewma_latency_ms", "ewma_ttft_ms", "error_rate"):
            merged[key] = max(float(merged[key]), float(snap.get(key) or 0.0))
        for key in ("request_count", "consecutive_failures"):
            merged[key] = max(int(merged[key]), int(snap.get(key) or 0))
    return merged


def candidate_channel_health(candidate: dict[str, Any], canonical: str, *, raw_canonical: str | None = None, scope_id: int = 0) -> ChannelHealth:
    channel = detect_provider_channel(str(candidate.get("endpoint_url") or ""), str(candidate.get("adapter_profile") or ""))
    snap = channel_health_snapshot(canonical, channel, scope_id=scope_id)
    raw = str(raw_canonical or "").strip()
    if raw and raw != canonical:
        snap = merge_channel_health_snapshots(snap, channel_health_snapshot(raw, channel, scope_id=scope_id))
    persisted_error = float(candidate.get("error_rate")) if candidate.get("error_rate") is not None else 0.0
    return ChannelHealth(
        avg_latency_ms=float(candidate.get("avg_latency_ms") or snap.get("avg_latency_ms") or 0.0),
        ewma_latency_ms=float(snap.get("ewma_latency_ms") or 0.0) or float(candidate.get("avg_latency_ms") or 0.0),
        error_rate=max(persisted_error, float(snap.get("error_rate") or 0.0)),
        verifier_pass_rate=float(candidate.get("verifier_pass_rate")) if candidate.get("verifier_pass_rate") is not None else 1.0,
        request_count=max(int(candidate.get("request_count") or 0), int(snap.get("request_count") or 0)),
        headroom=headroom_for_host(str(candidate.get("endpoint_url") or "")),
        consecutive_failures=int(snap.get("consecutive_failures") or 0),
        quality_drift=float(candidate.get("quality_drift") or 0.0),
    )


def compute_value_share_micro(
    *,
    direct_counterfactual_micro_usd: int,
    customer_bill_micro_usd: int,
    qualifies: bool,
    monthly_accrued_micro_usd: int,
    value_share_rate: Any,
    monthly_cap_usd: Any,
    signed_savings_micro_usd: int | None = None,
    byte_supplier_cost_micro_usd: int = 0,
    provider_mode: str = byte_bcu.PROVIDER_MODE_BYOK,
) -> int:
    if not qualifies or (signed_savings_micro_usd is not None and int(signed_savings_micro_usd) <= 0):
        return 0
    mode = byte_bcu.normalize_provider_mode(provider_mode)
    unbilled_supplier_micro = max(0, int(byte_supplier_cost_micro_usd)) if mode == byte_bcu.PROVIDER_MODE_BYOK else 0
    qualified = max(0, int(direct_counterfactual_micro_usd) - int(customer_bill_micro_usd) - unbilled_supplier_micro)
    if qualified <= 0:
        return 0
    share = money.micro_usd_mul(qualified, Decimal(str(value_share_rate)))
    cap_usd = float(monthly_cap_usd or 0.0)
    if cap_usd > 0:
        remaining = max(0, money.to_micro_usd(Decimal(str(cap_usd))) - max(0, int(monthly_accrued_micro_usd)))
        share = min(share, remaining)
    return max(0, int(share))


def provider_fallback_alias_snapshot(alias: ByteAlias) -> dict[str, Any]:
    return {
        "id": int(alias.id or 0),
        "org_id": int(alias.org_id or 0),
        "endpoint_id": int(alias.endpoint_id or 0),
        "alias": str(alias.alias or ""),
        "model_cipher": str(alias.model_cipher or ""),
        "input_price_per_million": float(alias.input_price_per_million or 0.0),
        "output_price_per_million": float(alias.output_price_per_million or 0.0),
    }


def provider_fallback_alias_from_snapshot(snapshot: Any, org_id: int, alias_name: str) -> ByteAlias | None:
    if not isinstance(snapshot, dict):
        return None
    try:
        snapshot_alias = str(snapshot.get("alias") or alias_name)
        snapshot_org_id = int(snapshot.get("org_id") or org_id)
        endpoint_id = int(snapshot.get("endpoint_id") or 0)
        model_cipher = str(snapshot.get("model_cipher") or "")
        if snapshot_alias != alias_name or snapshot_org_id != int(org_id) or endpoint_id <= 0 or not model_cipher:
            return None
        return ByteAlias(
            id=int(snapshot.get("id") or 0),
            org_id=snapshot_org_id,
            endpoint_id=endpoint_id,
            alias=snapshot_alias,
            model_cipher=model_cipher,
            input_price_per_million=float(snapshot.get("input_price_per_million") or 0.0),
            output_price_per_million=float(snapshot.get("output_price_per_million") or 0.0),
            enabled=True,
        )
    except (TypeError, ValueError):
        return None


def fallback_accounting_payload(fallback: dict[str, Any]) -> dict[str, str]:
    return {
        "alias_attribution": str(fallback.get("alias_attribution") or ""),
        "unresolved_alias": str(fallback.get("unresolved_alias") or ""),
        "accounting_failure": str(fallback.get("accounting_failure") or ""),
    }


def fallback_metric_fields(fallback: dict[str, Any]) -> dict[str, str]:
    payload = fallback_accounting_payload(fallback)
    return {
        "fallback_alias_attribution": payload["alias_attribution"],
        "fallback_unresolved_alias": payload["unresolved_alias"],
        "fallback_accounting_failure": payload["accounting_failure"],
    }


async def accrue_usage_meter_atomic(
    session: AsyncSession,
    *,
    org_id: int,
    period_start: datetime,
    period_end: datetime,
    bcu_micro: int,
    customer_bill_micro: int,
) -> ByteUsageMeter:
    bcu_delta = max(0, int(bcu_micro))
    bill_delta = max(0, int(customer_bill_micro))

    async def increment_existing() -> int:
        result = await session.execute(
            update(ByteUsageMeter)
            .where(ByteUsageMeter.org_id == int(org_id), ByteUsageMeter.period_start == period_start)
            .values(
                metered_bcu_micro=ByteUsageMeter.metered_bcu_micro + bcu_delta,
                metered_customer_bill_micro_usd=ByteUsageMeter.metered_customer_bill_micro_usd + bill_delta,
                committed_bcu_micro=ByteUsageMeter.metered_bcu_micro + bcu_delta,
                updated_at=datetime.now(UTC),
            )
            .execution_options(synchronize_session=False)
        )
        return int(result.rowcount or 0)

    async def select_meter() -> ByteUsageMeter:
        return (
            await session.execute(
                select(ByteUsageMeter).where(ByteUsageMeter.org_id == int(org_id), ByteUsageMeter.period_start == period_start)
            )
        ).scalar_one()

    if await increment_existing():
        return await select_meter()
    try:
        async with session.begin_nested():
            meter = ByteUsageMeter(org_id=int(org_id), period_start=period_start, period_end=period_end)
            meter.metered_bcu_micro = bcu_delta
            meter.metered_customer_bill_micro_usd = bill_delta
            meter.committed_bcu_micro = bcu_delta
            session.add(meter)
            await session.flush()
        return meter
    except IntegrityError:
        if not await increment_existing():
            raise
        return await select_meter()
