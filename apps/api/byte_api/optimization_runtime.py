from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from .models import ByteUsageMeter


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
            .where(
                ByteUsageMeter.org_id == int(org_id),
                ByteUsageMeter.period_start == period_start,
            )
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
                select(ByteUsageMeter).where(
                    ByteUsageMeter.org_id == int(org_id),
                    ByteUsageMeter.period_start == period_start,
                )
            )
        ).scalar_one()

    if await increment_existing():
        return await select_meter()
    try:
        async with session.begin_nested():
            meter = ByteUsageMeter(
                org_id=int(org_id),
                period_start=period_start,
                period_end=period_end,
                metered_bcu_micro=bcu_delta,
                metered_customer_bill_micro_usd=bill_delta,
                committed_bcu_micro=bcu_delta,
            )
            session.add(meter)
            await session.flush()
        return meter
    except IntegrityError:
        if not await increment_existing():
            raise
        return await select_meter()
