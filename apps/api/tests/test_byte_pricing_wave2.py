"""Wave 2: money.py + the SKU-itemized BCU meter + rate-card + invoice-grade record.

These tests assert the Wave 2 guarantees, not just that the code runs:
  * MONEY IS INTEGER MINOR UNITS: micro-USD / micro-BCU round-trip is exact and the conversion is
    ROUND_HALF_UP; a float never reaches a stored money column (the helpers return ``int``);
  * the BCU meter reproduces the confidential memo's three example economics within tolerance
    (support-chat ~0.308 BCU, agentic-code ~0.930 BCU, cheap-passthrough 0.020 BCU gateway-only);
  * EVERY per-request type is metered correctly: normal, full-response reuse (a reuse/cache-read BCU, not
    a full per-token charge), cancelled/truncated (the partial tokens only), errored-no-tokens (0 BCU),
    free/dev/internal (billable=False, 0 BCU), is_comparison probe (0 BCU), embeddings (input-only BCU),
    media (duration/units BCU);
  * customer_bill reconciles EXACTLY to pass_through + bcu_fee (the Wave 2 split);
  * the per-BCU rate tier resolves by org plan (list/growth/enterprise);
  * the rate card + usage-ledger + ByteRequest invoice columns persist, and the shared helper writes a
    ledger row for a billable request but NOT for a probe.

DB-backed cases seed an org/alias directly through the in-memory sqlite SessionLocal; org/alias names are
unique per case (uuid) and neutral (brand scan).
"""

from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from typing import Any
from uuid import uuid4

import byte_api.services as svc
import pytest
from byte_api import byte_bcu, money
from byte_api.db import SessionLocal, engine, init_db
from byte_api.models import (
    ByteBcuRateCard,
    ByteRequest,
    ByteUsageLedger,
    Organization,
)


@pytest.fixture(scope="module", autouse=True)
def _ensure_schema() -> None:
    asyncio.run(init_db())


@pytest.fixture(autouse=True)
def _fresh_engine_pool() -> None:
    asyncio.run(engine.dispose())


async def _seed_org(session: Any, *, plan: str = "free") -> int:
    org = Organization(name=f"px-org-{uuid4().hex[:8]}", plan=plan)
    session.add(org)
    await session.commit()
    await session.refresh(org)
    return int(org.id)


# ===========================================================================
# money.py - integer minor units, exact round-trip, ROUND_HALF_UP
# ===========================================================================


def test_micro_usd_round_trip_is_exact_at_micro_resolution() -> None:
    for value in ["0", "0.000001", "1.234567", "1000000.999999", "0.5", "42"]:
        micro = money.to_micro_usd(Decimal(value))
        assert isinstance(micro, int)
        assert money.from_micro_usd(micro) == Decimal(value).quantize(Decimal("0.000001"))


def test_micro_bcu_round_trip_is_exact() -> None:
    for value in ["0", "0.000001", "0.020", "0.930", "12.5"]:
        micro = money.to_micro_bcu(Decimal(value))
        assert isinstance(micro, int)
        assert money.from_micro_bcu(micro) == Decimal(value).quantize(Decimal("0.000001"))


def test_to_micro_usd_rounds_half_up() -> None:
    # Exactly half a micro-USD rounds UP (ROUND_HALF_UP), never banker's-rounding to even.
    assert money.to_micro_usd(Decimal("0.0000005")) == 1
    assert money.to_micro_usd(Decimal("0.0000015")) == 2  # 1.5 -> 2 (not 2 by even-rounding coincidence)
    assert money.to_micro_usd(Decimal("0.0000025")) == 3  # 2.5 -> 3 (HALF_UP), banker's would give 2


def test_float_input_does_not_leak_binary_artefact() -> None:
    # 0.1 as a float must become exactly 100000 micro-USD, not 99999/100001 from the binary float.
    assert money.to_micro_usd(0.1) == 100_000
    assert money.to_micro_usd(0.07) == 70_000


def test_to_cents_at_invoice_boundary_per_currency() -> None:
    assert money.to_cents(1_500_000, "USD") == 150  # $1.50 -> 150 cents
    assert money.to_cents(1_500_000, "INR") == 150  # paise (2-decimal)
    assert money.to_cents(1_500_000, "JPY") == 2  # zero-decimal: 1.5 units -> 2 (HALF_UP)
    assert money.to_cents(1_500_000, "KWD") == 1500  # 3-decimal millimes
    assert money.to_cents(0, "INR") == 0


def test_helpers_return_int_never_float() -> None:
    # The whole point: a money column only ever sees an int.
    for fn, arg in [(money.to_micro_usd, Decimal("1.23")), (money.to_micro_bcu, Decimal("4.56"))]:
        assert type(fn(arg)) is int
    assert type(money.to_cents(1_000_000, "INR")) is int
    assert type(money.micro_usd_mul(1_000_000, Decimal("0.01"))) is int


# ===========================================================================
# byte_bcu - the memo example economics + the SKU table
# ===========================================================================

# The documented per-example realised signals (the memo's examples), fed to the PURE meter.
_MEMO_SUPPORT_CHAT = dict(route_class="quality", optimized_input_tokens=2000, output_tokens=500, cache_write_tokens=2000)
_MEMO_AGENTIC_CODE = dict(route_class="quality", optimized_input_tokens=16000, output_tokens=2000, cache_read_tokens=4000)
_MEMO_CHEAP_PASSTHROUGH = dict(route_class="none")


def test_memo_support_chat_reproduces_premium_route_bcu() -> None:
    result = byte_bcu.meter_request(plan="free", **_MEMO_SUPPORT_CHAT)
    bcu = float(money.from_micro_bcu(result.bcu_total_micro))
    assert bcu == pytest.approx(0.308, abs=0.02)
    assert "route_quality" in result.breakdown


def test_memo_agentic_code_reproduces_large_context_bcu() -> None:
    result = byte_bcu.meter_request(plan="free", **_MEMO_AGENTIC_CODE)
    bcu = float(money.from_micro_bcu(result.bcu_total_micro))
    assert bcu == pytest.approx(0.930, abs=0.02)
    # The reusable context shows up as a cache-read SKU, not a fresh optimization-input.
    assert "cache_read" in result.breakdown


def test_memo_cheap_passthrough_is_gateway_only() -> None:
    result = byte_bcu.meter_request(plan="free", **_MEMO_CHEAP_PASSTHROUGH)
    assert result.bcu_total_micro == byte_bcu.SKU_GATEWAY_MICRO_BCU
    assert float(money.from_micro_bcu(result.bcu_total_micro)) == pytest.approx(0.020)
    assert set(result.breakdown.keys()) == {"gateway"}


def test_route_class_is_exclusive_one_band_only() -> None:
    for route in ("simple", "quality", "multi"):
        result = byte_bcu.meter_request(plan="free", route_class=route)
        route_keys = [k for k in result.breakdown if k.startswith("route_")]
        assert route_keys == [f"route_{route}"], route_keys


def test_sku_rates_are_per_1k_linear() -> None:
    # optimization-input at 0.040/1K: 1000 -> 0.040 BCU, 500 -> 0.020 BCU.
    r1k = byte_bcu.meter_request(plan="free", route_class="none", optimized_input_tokens=1000)
    r500 = byte_bcu.meter_request(plan="free", route_class="none", optimized_input_tokens=500)
    assert r1k.breakdown["optimization_input"] == 40_000
    assert r500.breakdown["optimization_input"] == 20_000


def test_resolve_route_class_passthrough_when_not_routed() -> None:
    assert byte_bcu.resolve_route_class(routed=False, optimized=False) == "none"
    assert byte_bcu.resolve_route_class(routed=True, multi_candidate=True) == "multi"
    assert byte_bcu.resolve_route_class(routed=True, quality_constrained=True) == "quality"
    assert byte_bcu.resolve_route_class(routed=True) == "simple"


# ===========================================================================
# Per-request-type metering (every type explicit)
# ===========================================================================


def test_full_response_reuse_bills_cache_read_not_full_generation() -> None:
    # A full-response reuse: gateway + a cache-read on the reused tokens, NO route premium, NO opt-output.
    result = byte_bcu.meter_request(plan="free", route_class="none", request_type="reuse", reuse_tokens=800)
    assert result.request_type == "reuse"
    assert "cache_read" in result.breakdown
    assert "optimization_output" not in result.breakdown
    assert all(not k.startswith("route_") for k in result.breakdown)
    # Cheaper than a full per-token charge would have been (0.010/1K vs 0.060/1K output).
    assert result.bcu_total_micro < byte_bcu.SKU_GATEWAY_MICRO_BCU + 800 // 1000 * byte_bcu.SKU_OPT_OUTPUT_MICRO_BCU_PER_1K + 100_000


def test_cancelled_stream_bills_only_partial_tokens() -> None:
    # A cancelled stream that generated 100 of an intended 2000 tokens bills the 100 only.
    result = byte_bcu.meter_request(plan="free", route_class="simple", optimized_input_tokens=1000, output_tokens=100, request_type="cancelled")
    full = byte_bcu.meter_request(plan="free", route_class="simple", optimized_input_tokens=1000, output_tokens=2000)
    assert result.request_type == "cancelled"
    assert result.breakdown["optimization_output"] == 6_000  # 100 tokens * 0.060/1K
    assert result.bcu_total_micro < full.bcu_total_micro


def test_errored_no_provider_tokens_is_zero_bcu() -> None:
    result = byte_bcu.meter_request(plan="free", route_class="simple", request_type="error", has_provider_tokens=False)
    assert result.bcu_total_micro == 0
    assert result.bcu_fee_micro_usd == 0
    assert result.customer_bill_micro_usd == 0
    assert result.breakdown == {}


def test_free_dev_internal_is_not_billable_zero_bcu() -> None:
    result = byte_bcu.meter_request(plan="free", route_class="quality", optimized_input_tokens=5000, output_tokens=1000, billable=False)
    assert result.billable is False
    assert result.bcu_total_micro == 0
    assert result.customer_bill_micro_usd == 0


def test_comparison_probe_is_zero_bcu_both_sides() -> None:
    # A probe (either side) is metered non-billable -> 0 BCU, 0 customer_bill.
    result = byte_bcu.meter_request(plan="free", route_class="multi", optimized_input_tokens=4000, output_tokens=900, billable=False)
    assert result.billable is False
    assert result.bcu_total_micro == 0


def test_embedding_bcu_input_only_output_zero() -> None:
    result = byte_bcu.meter_embedding(plan="free", input_tokens=3000)
    assert result.request_type == "embedding"
    assert "optimization_output" not in result.breakdown
    assert result.breakdown["optimization_input"] == 120_000  # 3000 * 0.040/1K
    assert "route_simple" in result.breakdown


def test_embedding_empty_input_is_gateway_only() -> None:
    result = byte_bcu.meter_embedding(plan="free", input_tokens=0)
    # No input tokens -> the no-work suppression yields a gateway-only (or 0) result, never a full charge.
    assert result.bcu_total_micro in {0, byte_bcu.SKU_GATEWAY_MICRO_BCU}


def test_media_bcu_on_duration_and_frames() -> None:
    audio = byte_bcu.meter_media(plan="free", modality="audio", duration_ms=10_000)
    assert audio.request_type == "media"
    assert audio.breakdown["optimization_input"] > 0  # processed units charged at the opt-input SKU
    video = byte_bcu.meter_media(plan="free", modality="video", frames=12)
    assert video.breakdown["optimization_input"] == byte_bcu._per_1k(byte_bcu.SKU_OPT_INPUT_MICRO_BCU_PER_1K, 12 * byte_bcu.MEDIA_UNITS_PER_FRAME)


def test_media_empty_is_gateway_only() -> None:
    result = byte_bcu.meter_media(plan="free", modality="audio", duration_ms=0, frames=0)
    assert result.bcu_total_micro in {0, byte_bcu.SKU_GATEWAY_MICRO_BCU}


# ===========================================================================
# customer_bill reconciliation + the per-BCU rate tiers
# ===========================================================================


def test_customer_bill_equals_pass_through_plus_bcu_fee_exactly() -> None:
    supplier_micro = money.to_micro_usd(Decimal("0.0123"))
    # Wave 3 made the pass-through MODE-AWARE: pass_through is billed only in MANAGED mode (BYOK never bills
    # the provider cost). With NO managed premium (margin_pct 0 here) customer_bill == pass_through + bcu_fee
    # EXACTLY, the Wave 2 composition this test guards.
    result = byte_bcu.meter_request(
        plan="free", route_class="quality", optimized_input_tokens=8000, output_tokens=1200,
        provider_supplier_cost_micro_usd=supplier_micro, provider_mode="managed", margin_pct=0,
    )
    assert result.premium_micro_usd == 0
    assert result.value_share_micro_usd == 0
    assert result.pass_through_micro_usd == supplier_micro
    assert result.customer_bill_micro_usd == result.pass_through_micro_usd + result.bcu_fee_micro_usd
    # And the BYOK default never bills the provider cost: customer_bill == bcu_fee only.
    byok = byte_bcu.meter_request(
        plan="free", route_class="quality", optimized_input_tokens=8000, output_tokens=1200,
        provider_supplier_cost_micro_usd=supplier_micro,
    )
    assert byok.pass_through_micro_usd == 0
    assert byok.customer_bill_micro_usd == byok.bcu_fee_micro_usd


def test_bcu_fee_uses_integer_path_no_float() -> None:
    result = byte_bcu.meter_request(plan="free", route_class="simple", optimized_input_tokens=1000)
    assert type(result.bcu_fee_micro_usd) is int
    assert type(result.customer_bill_micro_usd) is int
    # list tier $0.010/BCU; fee = bcu_total_micro * 0.010 (micro-BCU and micro-USD share the 1e6 scale).
    expected = money.micro_usd_mul(result.bcu_total_micro, Decimal("0.010"))
    assert result.bcu_fee_micro_usd == expected


def test_per_bcu_rate_tiers_resolve_by_plan() -> None:
    assert byte_bcu.per_bcu_rate_usd_for_plan("free") == Decimal("0.010")
    assert byte_bcu.per_bcu_rate_usd_for_plan("growth") == Decimal("0.008")
    assert byte_bcu.per_bcu_rate_usd_for_plan("enterprise") == Decimal("0.006")
    # Unknown plan never undercharges -> falls back to list.
    assert byte_bcu.per_bcu_rate_usd_for_plan("mystery") == Decimal("0.010")


def test_growth_tier_fee_is_cheaper_than_list_for_same_bcu() -> None:
    sig = dict(route_class="quality", optimized_input_tokens=10000, output_tokens=2000)
    list_fee = byte_bcu.meter_request(plan="free", **sig).bcu_fee_micro_usd
    growth_fee = byte_bcu.meter_request(plan="growth", **sig).bcu_fee_micro_usd
    assert growth_fee < list_fee


# ===========================================================================
# Rate card + usage ledger + ByteRequest invoice columns persist (DB-backed)
# ===========================================================================


def test_resolve_rate_card_uses_pinned_snapshot_when_present() -> None:
    async def go() -> None:
        async with SessionLocal() as session:
            org_id = await _seed_org(session, plan="free")
            card = ByteBcuRateCard(
                id=uuid4().hex, org_id=org_id, tier="list", per_bcu_micro_usd=9_000,  # a custom carded rate
                status="active",
            )
            session.add(card)
            await session.commit()
            resolved = await svc._resolve_bcu_rate_card(session, org_id, "free")
            assert resolved["snapshot_id"] == card.id
            assert resolved["rate_usd"] == money.from_micro_usd(9_000)

    asyncio.run(go())


def test_resolve_rate_card_falls_back_to_plan_default() -> None:
    async def go() -> None:
        async with SessionLocal() as session:
            org_id = await _seed_org(session, plan="growth")
            resolved = await svc._resolve_bcu_rate_card(session, org_id, "growth")
            assert resolved["snapshot_id"] == ""
            assert resolved["rate_usd"] == Decimal("0.008")

    asyncio.run(go())


def test_build_record_fields_are_integer_micro_units() -> None:
    async def go() -> None:
        async with SessionLocal() as session:
            org_id = await _seed_org(session, plan="free")
            rate_card = await svc._resolve_bcu_rate_card(session, org_id, "free")
            fields = svc.build_byte_request_record(
                rate_card=rate_card, plan="free", route_class="quality",
                optimized_input_tokens=2000, output_tokens=500, cache_write_tokens=2000,
                byte_supplier_cost_usd=0.0123,
            )
            for key in ("bcu_total_micro", "bcu_fee_micro_usd", "customer_bill_micro_usd", "pass_through_micro_usd", "byte_supplier_cost_micro_usd"):
                assert type(fields[key]) is int, key
            # The breakdown is JSON; the invoice currency defaults to INR.
            json.loads(fields["bcu_breakdown_json"])
            assert fields["invoice_currency"] == "INR"
            # customer_bill reconciles.
            assert fields["customer_bill_micro_usd"] == fields["pass_through_micro_usd"] + fields["bcu_fee_micro_usd"]

    asyncio.run(go())


def test_construction_site_persists_invoice_columns_and_writes_ledger() -> None:
    """A billable ByteRequest written with the shared helper persists the invoice columns AND a ledger row."""

    async def go() -> None:
        async with SessionLocal() as session:
            org_id = await _seed_org(session, plan="free")
            rate_card = await svc._resolve_bcu_rate_card(session, org_id, "free")
            fields = svc.build_byte_request_record(
                rate_card=rate_card, plan="free", route_class="quality",
                optimized_input_tokens=2000, output_tokens=500, byte_supplier_cost_usd=0.01,
            )
            record = ByteRequest(
                org_id=org_id, surface="byte", alias="px-chat", status="ok",
                tokens_in=2000, tokens_out=500, cost_usd=0.01, byte_cost_usd=0.01,
                **svc._record_fields_for_columns(fields),
            )
            session.add(record)
            await session.flush()
            await svc.record_usage_ledger(session, org_id=org_id, request_id=record.id, surface="byte", record_fields=fields)
            await session.commit()

            stored = await session.get(ByteRequest, record.id)
            assert stored.billable is True
            assert stored.bcu_total_micro > 0
            assert stored.customer_bill_micro_usd == stored.pass_through_micro_usd + stored.bcu_fee_micro_usd
            assert stored.invoice_currency == "INR"
            ledger = (await session.execute(
                ByteUsageLedger.__table__.select().where(ByteUsageLedger.request_id == record.id)
            )).fetchall()
            assert len(ledger) == 1
            assert int(ledger[0].bcu_total_micro) == stored.bcu_total_micro

    asyncio.run(go())


def test_non_billable_probe_writes_no_ledger_row() -> None:
    """A non-billable (probe/free) request writes NO usage-ledger row - the ledger is the billable set."""

    async def go() -> None:
        async with SessionLocal() as session:
            org_id = await _seed_org(session, plan="free")
            rate_card = await svc._resolve_bcu_rate_card(session, org_id, "free")
            fields = svc.build_byte_request_record(
                rate_card=rate_card, plan="free", route_class="none",
                byte_supplier_cost_usd=0.02, request_type="comparison_probe", billable=False,
            )
            record = ByteRequest(
                org_id=org_id, surface="byte_compare_direct", alias="px-probe", status="ok",
                is_comparison=True, compare_side="direct",
                **svc._record_fields_for_columns(fields),
            )
            session.add(record)
            await session.flush()
            await svc.record_usage_ledger(session, org_id=org_id, request_id=record.id, surface="byte_compare_direct", record_fields=fields)
            await session.commit()

            stored = await session.get(ByteRequest, record.id)
            assert stored.billable is False
            assert stored.bcu_total_micro == 0
            assert stored.customer_bill_micro_usd == 0
            # byte_supplier_cost is STILL recorded (the probe cost provider tokens to measure).
            assert stored.byte_supplier_cost_micro_usd == money.to_micro_usd(Decimal("0.02"))
            ledger = (await session.execute(
                ByteUsageLedger.__table__.select().where(ByteUsageLedger.request_id == record.id)
            )).fetchall()
            assert ledger == []

    asyncio.run(go())


def test_request_is_billable_excludes_internal_and_probe_surfaces() -> None:
    class _Req:
        metadata: dict[str, Any] = {}

    req = _Req()
    assert svc._request_is_billable(req, "byte") is True
    assert svc._request_is_billable(req, "byte_compare") is False
    assert svc._request_is_billable(req, "byte_compare_direct") is False
    assert svc._request_is_billable(req, "byte_sandbox") is False
    # Metadata billable=False flag.
    flagged = _Req()
    flagged.metadata = {"billable": False}
    assert svc._request_is_billable(flagged, "byte") is False


def test_usage_ledger_reconciles_to_request_customer_bill_sum() -> None:
    """sum(ledger.customer_bill) == sum(byte_requests.customer_bill) for the billable rows of an org."""

    async def go() -> None:
        async with SessionLocal() as session:
            org_id = await _seed_org(session, plan="free")
            rate_card = await svc._resolve_bcu_rate_card(session, org_id, "free")
            total = 0
            for i in range(3):
                fields = svc.build_byte_request_record(
                    rate_card=rate_card, plan="free", route_class="simple",
                    optimized_input_tokens=1000 * (i + 1), output_tokens=200 * (i + 1),
                    byte_supplier_cost_usd=0.001 * (i + 1),
                )
                record = ByteRequest(org_id=org_id, surface="byte", alias=f"px-{i}", status="ok", **svc._record_fields_for_columns(fields))
                session.add(record)
                await session.flush()
                await svc.record_usage_ledger(session, org_id=org_id, request_id=record.id, surface="byte", record_fields=fields)
                total += int(fields["customer_bill_micro_usd"])
            await session.commit()

            req_sum = sum(
                int(r.customer_bill_micro_usd)
                for r in (await session.execute(ByteRequest.__table__.select().where(ByteRequest.org_id == org_id))).fetchall()
            )
            ledger_sum = sum(
                int(r.customer_bill_micro_usd)
                for r in (await session.execute(ByteUsageLedger.__table__.select().where(ByteUsageLedger.org_id == org_id))).fetchall()
            )
            assert req_sum == total
            assert ledger_sum == total

    asyncio.run(go())
