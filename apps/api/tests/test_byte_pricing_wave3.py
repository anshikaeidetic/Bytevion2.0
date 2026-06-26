"""Wave 3: provider mode + plans/seats/overage + four ledgers + Razorpay invoicing (GATED INERT).

These tests assert the Wave 3 guarantees, not just that the code runs:
  * PROVIDER MODE: BYOK customer_bill == bcu_fee only (pass_through = premium = 0); MANAGED customer_bill ==
    pass_through + premium + bcu_fee, with premium = round(supplier * margin_pct) (the wired-in spread);
  * FOUR-LEDGER RECONCILIATION: the revenue rollup reconciles to the micro-cent - gross == sum(components),
    net == gross - pass_through, and customer_bill == pass_through + bcu + premium + value_share;
  * VALUE-SHARE RIDER: qualifies only above the confidence floor + savings-eligible; honours the SOFT monthly
    cap; a negative signed saving is excluded-but-preserved (the savings_usd family is never clamped);
  * MULTI-TENANT: the finalizer derives the billable org from the authenticated principal and ERRORS on an
    unresolved org - it NEVER falls back to org #1; no cross-org rows enter a rollup;
  * RAZORPAY INERT: with the flag off the client is None and NO network call is made; the calc/record/proof
    stays always-on; a FAKE razorpay client (monkeypatched) exercises the enabled path with no live calls;
  * WEBHOOK: X-Razorpay-Signature HMAC-SHA256 verification + event-id de-dup (a replayed duplicate is ignored);
  * DURABLE IDEMPOTENCY: the money-path durable store replays on a same-key+same-fingerprint and conflicts on
    a different fingerprint, surviving where the in-memory store would evict.

DB-backed cases seed an org through the in-memory sqlite SessionLocal with a unique uuid name (brand scan
neutral). Settings-dependent cases mutate the cached Settings singleton inside a fixture and restore it; no
test ever makes a live network call.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any
from uuid import uuid4

import byte_api.services as svc
import pytest
from byte_api import byte_bcu, money
from byte_api.byte_billing import (
    billing_enabled,
    deterministic_idempotency_key,
    get_razorpay_client,
    verify_webhook_signature,
)
from byte_api.config import get_settings
from byte_api.db import SessionLocal, engine, init_db
from byte_api.models import (
    BytePlan,
    ByteRequest,
    ByteUsageLedger,
    ByteWebhookEvent,
    Organization,
)


@pytest.fixture(scope="module", autouse=True)
def _ensure_schema() -> None:
    asyncio.run(init_db())


@pytest.fixture(autouse=True)
def _fresh_engine_pool() -> None:
    asyncio.run(engine.dispose())


@pytest.fixture
def _settings_guard():
    """Snapshot + restore the cached Settings attributes a test mutates, so settings cases are isolated."""
    settings = get_settings()
    saved = {
        key: getattr(settings, key)
        for key in (
            "billing_enabled",
            "razorpay_key_id",
            "razorpay_key_secret",
            "razorpay_webhook_secret",
            "managed_margin_pct",
            "value_share_rate",
            "value_share_monthly_cap_usd",
            "value_share_confidence_floor",
        )
    }
    yield settings
    for key, value in saved.items():
        setattr(settings, key, value)


async def _seed_org(session: Any, *, plan: str = "free", provider_mode: str = "byok") -> int:
    org = Organization(name=f"px-org-{uuid4().hex[:8]}", plan=plan, provider_mode=provider_mode)
    session.add(org)
    await session.commit()
    await session.refresh(org)
    return int(org.id)


# ===========================================================================
# Provider mode: BYOK vs MANAGED customer_bill split
# ===========================================================================


def test_byok_customer_bill_is_bcu_fee_only() -> None:
    meter = byte_bcu.meter_request(
        plan="free", route_class="simple", optimized_input_tokens=2000, output_tokens=500,
        provider_supplier_cost_micro_usd=7_000, provider_mode="byok",
    )
    assert meter.pass_through_micro_usd == 0
    assert meter.premium_micro_usd == 0
    assert meter.value_share_micro_usd == 0
    assert meter.customer_bill_micro_usd == meter.bcu_fee_micro_usd
    assert meter.bcu_fee_micro_usd > 0


def test_managed_customer_bill_is_passthrough_plus_premium_plus_bcu() -> None:
    supplier = 7_000
    margin = Decimal("0.20")
    meter = byte_bcu.meter_request(
        plan="free", route_class="simple", optimized_input_tokens=2000, output_tokens=500,
        provider_supplier_cost_micro_usd=supplier, provider_mode="managed", margin_pct=margin,
    )
    assert meter.pass_through_micro_usd == supplier
    assert meter.premium_micro_usd == money.micro_usd_mul(supplier, margin)
    assert meter.premium_micro_usd == 1_400  # 7000 * 0.20
    assert meter.customer_bill_micro_usd == meter.pass_through_micro_usd + meter.premium_micro_usd + meter.bcu_fee_micro_usd


def test_managed_premium_uses_integer_path_no_float() -> None:
    # An odd supplier + an odd margin must round HALF_UP via the money path, never a float artefact.
    meter = byte_bcu.meter_request(
        plan="free", route_class="none", provider_supplier_cost_micro_usd=3_333, provider_mode="managed",
        margin_pct=Decimal("0.205"), has_provider_tokens=True, output_tokens=1,
    )
    assert isinstance(meter.premium_micro_usd, int)
    assert meter.premium_micro_usd == money.micro_usd_mul(3_333, Decimal("0.205"))


def test_unknown_provider_mode_defaults_to_byok_never_bills_provider() -> None:
    meter = byte_bcu.meter_request(
        plan="free", route_class="simple", optimized_input_tokens=100,
        provider_supplier_cost_micro_usd=9_999, provider_mode="weird-mode",
    )
    # Unknown mode must NEVER bill the provider cost (the safe, never-charge-more default).
    assert meter.pass_through_micro_usd == 0
    assert meter.premium_micro_usd == 0
    assert meter.provider_mode == byte_bcu.PROVIDER_MODE_BYOK


def test_build_record_respects_org_provider_mode() -> None:
    async def go() -> None:
        async with SessionLocal() as session:
            rate_card = await svc._resolve_bcu_rate_card(session, await _seed_org(session, provider_mode="managed"), "free")
            byok = svc.build_byte_request_record(
                rate_card=rate_card, plan="free", route_class="simple",
                optimized_input_tokens=1000, output_tokens=200, byte_supplier_cost_usd=0.005, provider_mode="byok",
            )
            managed = svc.build_byte_request_record(
                rate_card=rate_card, plan="free", route_class="simple",
                optimized_input_tokens=1000, output_tokens=200, byte_supplier_cost_usd=0.005, provider_mode="managed",
            )
            assert byok["pass_through_micro_usd"] == 0
            assert byok["customer_bill_micro_usd"] == byok["bcu_fee_micro_usd"]
            assert managed["pass_through_micro_usd"] == money.to_micro_usd(Decimal("0.005"))
            assert managed["premium_micro_usd"] > 0
            assert managed["customer_bill_micro_usd"] == (
                managed["pass_through_micro_usd"] + managed["premium_micro_usd"] + managed["bcu_fee_micro_usd"]
            )
            # byte_supplier_cost is recorded in BOTH modes (BYOK keeps it informational on the proof ledger).
            assert byok["byte_supplier_cost_micro_usd"] == managed["byte_supplier_cost_micro_usd"] == money.to_micro_usd(Decimal("0.005"))

    asyncio.run(go())


async def _write_ledger_row(
    session: Any, org_id: int, *, plan: str = "free", provider_mode: str = "byok",
    supplier_usd: float = 0.0, opt_in: int = 1000, opt_out: int = 200, value_share_micro: int = 0,
) -> dict[str, Any]:
    rate_card = await svc._resolve_bcu_rate_card(session, org_id, plan)
    fields = svc.build_byte_request_record(
        rate_card=rate_card, plan=plan, route_class="simple",
        optimized_input_tokens=opt_in, output_tokens=opt_out, byte_supplier_cost_usd=supplier_usd,
        provider_mode=provider_mode,
    )
    if value_share_micro:
        # Layer a value-share onto the record (as the finalizer does) so the ledger row carries it.
        from dataclasses import replace as _replace

        fields["_meter"] = _replace(
            fields["_meter"],
            value_share_micro_usd=int(value_share_micro),
            customer_bill_micro_usd=int(fields["_meter"].customer_bill_micro_usd) + int(value_share_micro),
        )
        fields["value_share_micro_usd"] = int(value_share_micro)
        fields["customer_bill_micro_usd"] = int(fields["_meter"].customer_bill_micro_usd)
    record = ByteRequest(org_id=org_id, surface="byte", alias=f"px-{uuid4().hex[:6]}", status="ok", **svc._record_fields_for_columns(fields))
    session.add(record)
    await session.flush()
    await svc.record_usage_ledger(session, org_id=org_id, request_id=record.id, surface="byte", record_fields=fields)
    await session.commit()
    return fields


# ===========================================================================
# Four-ledger reconciliation: gross vs net
# ===========================================================================


def test_four_ledger_rollup_reconciles_gross_and_net() -> None:
    async def go() -> None:
        async with SessionLocal() as session:
            org_id = await _seed_org(session, provider_mode="managed")
            for i in range(4):
                await _write_ledger_row(session, org_id, provider_mode="managed", supplier_usd=0.002 * (i + 1), opt_in=1000 * (i + 1))
            rollup = await svc.revenue_rollup(session, org_id=org_id)
            # The rollup itself asserts reconciliation internally; assert the public invariants here too.
            assert rollup["gross_billings_micro_usd"] == (
                rollup["pass_through_micro_usd"] + rollup["platform_micro_usd"] + rollup["bcu_micro_usd"]
                + rollup["premium_micro_usd"] + rollup["value_share_micro_usd"]
            )
            assert rollup["net_revenue_micro_usd"] == rollup["gross_billings_micro_usd"] - rollup["pass_through_micro_usd"]
            assert rollup["customer_bill_micro_usd"] == (
                rollup["pass_through_micro_usd"] + rollup["bcu_micro_usd"] + rollup["premium_micro_usd"] + rollup["value_share_micro_usd"]
            )
            # Managed mode -> pass_through is positive, so net < gross.
            assert rollup["pass_through_micro_usd"] > 0
            assert rollup["net_revenue_micro_usd"] < rollup["gross_billings_micro_usd"]

    asyncio.run(go())


def test_byok_rollup_has_zero_pass_through_net_equals_gross() -> None:
    async def go() -> None:
        async with SessionLocal() as session:
            org_id = await _seed_org(session, provider_mode="byok")
            for i in range(3):
                await _write_ledger_row(session, org_id, provider_mode="byok", supplier_usd=0.01 * (i + 1))
            rollup = await svc.revenue_rollup(session, org_id=org_id)
            assert rollup["pass_through_micro_usd"] == 0
            assert rollup["premium_micro_usd"] == 0
            # With no pass_through, net == gross, and customer_bill == bcu (only).
            assert rollup["net_revenue_micro_usd"] == rollup["gross_billings_micro_usd"]
            assert rollup["customer_bill_micro_usd"] == rollup["bcu_micro_usd"]

    asyncio.run(go())


def test_platform_fee_enters_gross_but_not_customer_bill() -> None:
    async def go() -> None:
        async with SessionLocal() as session:
            org_id = await _seed_org(session)
            await svc.upsert_plan(session, slug=f"plan-{uuid4().hex[:6]}", platform_fee_micro_usd=5_000_000, included_bcu_micro=0)
            plan_slug = (await session.execute(BytePlan.__table__.select())).fetchall()[-1].slug
            await svc.subscribe_org(session, org_id=org_id, plan_slug=plan_slug)
            await session.commit()
            await _write_ledger_row(session, org_id, provider_mode="byok", supplier_usd=0.001)
            rollup = await svc.revenue_rollup(session, org_id=org_id)
            assert rollup["platform_micro_usd"] == 5_000_000
            # Gross includes the platform fee; customer_bill (the per-request sum) does NOT.
            assert rollup["gross_billings_micro_usd"] == rollup["customer_bill_micro_usd"] + rollup["platform_micro_usd"]

    asyncio.run(go())


# ===========================================================================
# Value-share rider: floors + cap + excluded-but-preserved negative
# ===========================================================================


def test_value_share_qualifies_only_above_confidence_floor(_settings_guard) -> None:
    _settings_guard.value_share_rate = 0.10
    _settings_guard.value_share_monthly_cap_usd = 0.0
    _settings_guard.value_share_confidence_floor = "sampled"
    # Direct counterfactual 1.0 USD, customer_bill 0.4 USD -> qualified 0.6 USD; 10% -> 0.06 USD.
    direct = money.to_micro_usd(Decimal("1.0"))
    bill = money.to_micro_usd(Decimal("0.4"))
    # Above the floor (sampled / verified) and eligible -> qualifies.
    for status in ("sampled", "verified"):
        vs = svc.compute_value_share_micro(
            direct_counterfactual_micro_usd=direct, customer_bill_micro_usd=bill,
            savings_status=status, savings_eligible=True, monthly_accrued_micro_usd=0,
        )
        assert vs == money.to_micro_usd(Decimal("0.06"))
    # Below the floor (estimated / unverified / no_baseline) -> 0.
    for status in ("estimated", "unverified", "no_baseline"):
        assert svc.compute_value_share_micro(
            direct_counterfactual_micro_usd=direct, customer_bill_micro_usd=bill,
            savings_status=status, savings_eligible=True, monthly_accrued_micro_usd=0,
        ) == 0
    # Not savings-eligible -> 0 even when verified.
    assert svc.compute_value_share_micro(
        direct_counterfactual_micro_usd=direct, customer_bill_micro_usd=bill,
        savings_status="verified", savings_eligible=False, monthly_accrued_micro_usd=0,
    ) == 0


def test_value_share_verified_floor_excludes_sampled(_settings_guard) -> None:
    _settings_guard.value_share_rate = 0.10
    _settings_guard.value_share_monthly_cap_usd = 0.0
    _settings_guard.value_share_confidence_floor = "verified"
    direct = money.to_micro_usd(Decimal("1.0"))
    bill = money.to_micro_usd(Decimal("0.4"))
    assert svc.compute_value_share_micro(direct_counterfactual_micro_usd=direct, customer_bill_micro_usd=bill, savings_status="verified", savings_eligible=True, monthly_accrued_micro_usd=0) > 0
    # With a verified-only floor, a merely-sampled saving does NOT qualify.
    assert svc.compute_value_share_micro(direct_counterfactual_micro_usd=direct, customer_bill_micro_usd=bill, savings_status="sampled", savings_eligible=True, monthly_accrued_micro_usd=0) == 0


def test_value_share_respects_soft_monthly_cap(_settings_guard) -> None:
    _settings_guard.value_share_rate = 0.50  # 50% so the raw share is large
    _settings_guard.value_share_monthly_cap_usd = 0.10  # cap at 0.10 USD/month
    _settings_guard.value_share_confidence_floor = "sampled"
    direct = money.to_micro_usd(Decimal("1.0"))
    bill = money.to_micro_usd(Decimal("0.0"))  # qualified == 1.0 USD, raw share 0.5 USD
    # Nothing accrued yet -> capped at the remaining 0.10 USD.
    vs = svc.compute_value_share_micro(direct_counterfactual_micro_usd=direct, customer_bill_micro_usd=bill, savings_status="verified", savings_eligible=True, monthly_accrued_micro_usd=0)
    assert vs == money.to_micro_usd(Decimal("0.10"))
    # Already at the cap -> 0 remaining.
    vs2 = svc.compute_value_share_micro(direct_counterfactual_micro_usd=direct, customer_bill_micro_usd=bill, savings_status="verified", savings_eligible=True, monthly_accrued_micro_usd=money.to_micro_usd(Decimal("0.10")))
    assert vs2 == 0


def test_value_share_zero_when_customer_bill_exceeds_counterfactual(_settings_guard) -> None:
    _settings_guard.value_share_rate = 0.10
    _settings_guard.value_share_monthly_cap_usd = 0.0
    _settings_guard.value_share_confidence_floor = "sampled"
    # customer_bill > direct counterfactual (the customer is NOT ahead) -> qualified 0 -> no rider.
    assert svc.compute_value_share_micro(
        direct_counterfactual_micro_usd=money.to_micro_usd(Decimal("0.20")),
        customer_bill_micro_usd=money.to_micro_usd(Decimal("0.50")),
        savings_status="verified", savings_eligible=True, monthly_accrued_micro_usd=0,
    ) == 0


def test_value_share_zero_when_byok_supplier_exceeds_raw_baseline(_settings_guard) -> None:
    _settings_guard.value_share_rate = 0.10
    _settings_guard.value_share_monthly_cap_usd = 0.0
    _settings_guard.value_share_confidence_floor = "sampled"
    direct = money.to_micro_usd(Decimal("0.0001"))
    bill = money.to_micro_usd(Decimal("0.00001"))
    supplier = money.to_micro_usd(Decimal("0.0002"))

    assert svc.compute_value_share_micro(
        direct_counterfactual_micro_usd=direct,
        customer_bill_micro_usd=bill,
        savings_status="verified",
        savings_eligible=True,
        monthly_accrued_micro_usd=0,
        signed_savings_micro_usd=direct - supplier,
        byte_supplier_cost_micro_usd=supplier,
        provider_mode="byok",
    ) == 0

    assert svc.compute_value_share_micro(
        direct_counterfactual_micro_usd=money.to_micro_usd(Decimal("1.0")),
        customer_bill_micro_usd=money.to_micro_usd(Decimal("0.4")),
        savings_status="verified",
        savings_eligible=True,
        monthly_accrued_micro_usd=0,
        signed_savings_micro_usd=money.to_micro_usd(Decimal("0.6")),
        byte_supplier_cost_micro_usd=money.to_micro_usd(Decimal("0.2")),
        provider_mode="managed",
    ) == money.to_micro_usd(Decimal("0.06"))


def test_negative_savings_excluded_but_preserved_value_share_zero(_settings_guard) -> None:
    """A negative signed saving (cheap-passthrough -32% case): the savings_usd family is NEVER clamped, and
    the value-share rider does not fire (qualified is 0 when the bill exceeds the counterfactual)."""
    _settings_guard.value_share_rate = 0.10
    _settings_guard.value_share_monthly_cap_usd = 0.0
    _settings_guard.value_share_confidence_floor = "sampled"

    async def go() -> None:
        async with SessionLocal() as session:
            org_id = await _seed_org(session, provider_mode="byok")
            rate_card = await svc._resolve_bcu_rate_card(session, org_id, "free")
            fields = svc.build_byte_request_record(
                rate_card=rate_card, plan="free", route_class="none",
                output_tokens=10, byte_supplier_cost_usd=0.0002, provider_mode="byok",
            )
            # A negative signed saving is recorded unclamped on the proof ledger.
            record = ByteRequest(
                org_id=org_id, surface="byte", alias="px-neg", status="ok",
                raw_cost_usd=0.0001, byte_cost_usd=0.0002, savings_usd=-0.0001,
                routing_savings_usd=-0.0001, **svc._record_fields_for_columns(fields),
            )
            session.add(record)
            await session.flush()
            stored = await session.get(ByteRequest, record.id)
            # Excluded-but-preserved: the negative savings stays negative (no max(0,...) clamp).
            assert stored.savings_usd == pytest.approx(-0.0001)
            # The value-share rider would be 0 here (bill >= counterfactual).
            vs = svc.compute_value_share_micro(
                direct_counterfactual_micro_usd=money.to_micro_usd(Decimal("0.0001")),
                customer_bill_micro_usd=int(fields["customer_bill_micro_usd"]),
                savings_status="verified", savings_eligible=True, monthly_accrued_micro_usd=0,
            )
            assert vs == 0

    asyncio.run(go())


# ===========================================================================
# Multi-tenant: unresolved org errors, NEVER bills org #1; no cross-org rows
# ===========================================================================


def test_finalizer_errors_on_unresolved_billable_org() -> None:
    """The finalizer must derive the billable org from the principal (org_id / alias.org_id) and ERROR when
    neither resolves - it must NEVER fall back to org #1 (ensure_org)."""

    class _Alias:
        org_id = None  # an alias with no org (the unresolvable case)
        alias = "px"

    async def go() -> None:
        async with SessionLocal() as session:
            with pytest.raises(ValueError, match="BYTE_BILLABLE_ORG_UNRESOLVED"):
                await svc._record_chat_metrics(
                    session,
                    request=type("R", (), {"messages": [], "model": "px", "metadata": {}})(),
                    requested_model="px",
                    alias=_Alias(),
                    decision=None,
                    surface="byte",
                    latency_ms=1,
                    tokens_out=0,
                    status="ok",
                    error_code="",
                    compression={},
                    kv_cache={},
                    usage={"prompt_tokens": 1, "completion_tokens": 1},
                    org_id=None,
                )

    asyncio.run(go())


def test_rollup_is_org_scoped_no_cross_org_rows() -> None:
    async def go() -> None:
        async with SessionLocal() as session:
            org_a = await _seed_org(session, provider_mode="byok")
            org_b = await _seed_org(session, provider_mode="byok")
            await _write_ledger_row(session, org_a, provider_mode="byok", opt_in=2000)
            await _write_ledger_row(session, org_b, provider_mode="byok", opt_in=5000)
            roll_a = await svc.revenue_rollup(session, org_id=org_a)
            roll_b = await svc.revenue_rollup(session, org_id=org_b)
            # Each org's rollup reflects ONLY its own ledger rows (no co-mingling).
            sum_a = int((await session.execute(
                ByteUsageLedger.__table__.select().where(ByteUsageLedger.org_id == org_a)
            )).fetchall()[0].customer_bill_micro_usd)
            assert roll_a["customer_bill_micro_usd"] == sum_a
            assert roll_a["bcu_micro_usd"] != roll_b["bcu_micro_usd"]

    asyncio.run(go())


# ===========================================================================
# Razorpay inert when the flag is off (NO live network)
# ===========================================================================


def test_billing_inert_by_default_no_client() -> None:
    # Default config: billing disabled -> no client, no network ever.
    assert billing_enabled() is False
    assert get_razorpay_client() is None


def test_billing_inert_even_with_keys_when_flag_off(_settings_guard) -> None:
    _settings_guard.billing_enabled = False
    _settings_guard.razorpay_key_id = "rzp_test_x"
    _settings_guard.razorpay_key_secret = "secret"
    assert billing_enabled() is False
    assert get_razorpay_client() is None


def test_billing_inert_when_flag_on_but_keys_absent(_settings_guard) -> None:
    _settings_guard.billing_enabled = True
    _settings_guard.razorpay_key_id = ""
    _settings_guard.razorpay_key_secret = ""
    assert billing_enabled() is False
    assert get_razorpay_client() is None


def test_collect_invoice_inert_returns_accrued_no_network(_settings_guard) -> None:
    _settings_guard.billing_enabled = False

    async def go() -> None:
        async with SessionLocal() as session:
            org_id = await _seed_org(session, provider_mode="byok")
            await _write_ledger_row(session, org_id, provider_mode="byok", supplier_usd=0.0, opt_in=3000)
            invoice = await svc.assemble_monthly_invoice(session, org_id=org_id)
            result = await svc.collect_invoice_via_razorpay(session, org_id=org_id, invoice=invoice)
            assert result["collected"] is False
            assert result["status"] == "accrued"
            # The invoice was assembled (calc always-on) but NOT sealed/collected (charging inert).
            assert invoice.sealed is False

    asyncio.run(go())


def test_collect_invoice_with_fake_client_seals_no_live_call(monkeypatch, _settings_guard) -> None:
    """A FAKE razorpay client (monkeypatched) drives the enabled collection path with NO live network."""
    _settings_guard.billing_enabled = True
    _settings_guard.razorpay_key_id = "rzp_test_x"
    _settings_guard.razorpay_key_secret = "secret"

    calls: list[dict[str, Any]] = []

    class _FakeClient:
        def create_invoice(self, **kwargs: Any) -> dict[str, Any]:
            calls.append(kwargs)
            return {"id": "inv_fake_123"}

    monkeypatch.setattr(svc, "get_razorpay_client", lambda: _FakeClient(), raising=False)
    # collect_invoice_via_razorpay imports get_razorpay_client from byte_billing; patch there too.
    import byte_api.byte_billing as bb

    monkeypatch.setattr(bb, "get_razorpay_client", lambda: _FakeClient())

    async def go() -> None:
        async with SessionLocal() as session:
            org_id = await _seed_org(session, provider_mode="byok")
            await _write_ledger_row(session, org_id, provider_mode="byok", supplier_usd=0.0, opt_in=4000)
            invoice = await svc.assemble_monthly_invoice(session, org_id=org_id)
            result = await svc.collect_invoice_via_razorpay(session, org_id=org_id, invoice=invoice)
            assert result["collected"] is True
            assert result["razorpay_invoice_id"] == "inv_fake_123"
            assert invoice.sealed is True
            assert invoice.status == "finalized"
            assert len(calls) == 1
            # The amount handed to Razorpay is exactly our assembled minor-unit total (ledger source of truth).
            assert calls[0]["amount_minor"] == int(invoice.total_minor_units)

    asyncio.run(go())


# ===========================================================================
# Webhook: X-Razorpay-Signature verify + event de-dup
# ===========================================================================


def test_verify_webhook_signature_pure() -> None:
    body = b'{"id":"evt_1","event":"payment.captured"}'
    secret = "whsec_test"
    good = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    assert verify_webhook_signature(body, good, secret) is True
    assert verify_webhook_signature(body, "deadbeef", secret) is False
    assert verify_webhook_signature(body, good, "") is False  # no secret
    assert verify_webhook_signature(body, "", secret) is False  # no signature
    # A single-byte change to the body invalidates the signature (the RAW bytes are what is signed).
    assert verify_webhook_signature(body + b" ", good, secret) is False


def test_webhook_rejects_bad_signature(_settings_guard) -> None:
    _settings_guard.razorpay_webhook_secret = "whsec_test"

    async def go() -> None:
        async with SessionLocal() as session:
            with pytest.raises(ValueError, match="BYTE_WEBHOOK_SIGNATURE_INVALID"):
                await svc.handle_razorpay_webhook(session, raw_body=b'{"id":"evt_x"}', signature="wrong")

    asyncio.run(go())


def test_webhook_verifies_and_dedups_event(_settings_guard) -> None:
    _settings_guard.razorpay_webhook_secret = "whsec_test"

    async def go() -> None:
        async with SessionLocal() as session:
            org_id = await _seed_org(session)
            await svc.upsert_plan(session, slug=f"plan-{uuid4().hex[:6]}", platform_fee_micro_usd=1_000_000)
            plan_slug = (await session.execute(BytePlan.__table__.select())).fetchall()[-1].slug
            sub = await svc.subscribe_org(session, org_id=org_id, plan_slug=plan_slug)
            sub.razorpay_subscription_id = "sub_rzp_1"
            await session.commit()

            event_id = f"evt_{uuid4().hex[:10]}"
            body = json.dumps({
                "id": event_id,
                "event": "subscription.charged",
                "payload": {"subscription": {"entity": {"id": "sub_rzp_1", "customer_id": "cust_1"}}},
            }).encode()
            sig = hmac.new(b"whsec_test", body, hashlib.sha256).hexdigest()
            first = await svc.handle_razorpay_webhook(session, raw_body=body, signature=sig)
            await session.commit()
            assert first["status"] == "ok"
            assert first["event_type"] == "subscription.charged"
            # The LOCAL subscription FSM advanced to active (local state only; usage ledger untouched).
            refreshed = await svc.get_subscription(session, org_id)
            assert refreshed.status == "active"

            # Replaying the SAME event id is de-duped (ignored), and no second webhook-event row is written.
            second = await svc.handle_razorpay_webhook(session, raw_body=body, signature=sig)
            await session.commit()
            assert second["status"] == "duplicate"
            rows = (await session.execute(
                ByteWebhookEvent.__table__.select().where(ByteWebhookEvent.event_id == event_id)
            )).fetchall()
            assert len(rows) == 1

    asyncio.run(go())


def test_webhook_never_reactivates_canceled_subscription(_settings_guard) -> None:
    _settings_guard.razorpay_webhook_secret = "whsec_test"

    async def go() -> None:
        async with SessionLocal() as session:
            org_id = await _seed_org(session)
            await svc.upsert_plan(session, slug=f"plan-{uuid4().hex[:6]}", platform_fee_micro_usd=1_000_000)
            plan_slug = (await session.execute(BytePlan.__table__.select())).fetchall()[-1].slug
            sub = await svc.subscribe_org(session, org_id=org_id, plan_slug=plan_slug)
            sub.razorpay_subscription_id = "sub_rzp_2"
            sub.status = "canceled"  # terminal
            await session.commit()

            body = json.dumps({
                "id": f"evt_{uuid4().hex[:10]}",
                "event": "subscription.charged",
                "payload": {"subscription": {"entity": {"id": "sub_rzp_2"}}},
            }).encode()
            sig = hmac.new(b"whsec_test", body, hashlib.sha256).hexdigest()
            await svc.handle_razorpay_webhook(session, raw_body=body, signature=sig)
            await session.commit()
            refreshed = await svc.get_subscription(session, org_id)
            # A late event must NOT silently reactivate a terminally canceled subscription.
            assert refreshed.status == "canceled"

    asyncio.run(go())


# ===========================================================================
# Durable money-path idempotency
# ===========================================================================


def test_durable_idempotency_replay_and_conflict() -> None:
    async def go() -> None:
        async with SessionLocal() as session:
            org_id = await _seed_org(session)
            key = "k-" + uuid4().hex[:8]
            # No row yet -> None (proceed).
            assert await svc.durable_idempotency_lookup(session, scope="razorpay_invoice", org_id=org_id, key=key, fingerprint="fp1") is None
            await svc.durable_idempotency_record(session, scope="razorpay_invoice", org_id=org_id, key=key, fingerprint="fp1", response={"razorpay_invoice_id": "inv_1"}, status="completed")
            await session.commit()
            # Same key + same fingerprint -> replay the stored response.
            replay = await svc.durable_idempotency_lookup(session, scope="razorpay_invoice", org_id=org_id, key=key, fingerprint="fp1")
            assert replay["status"] == "replay"
            assert replay["response"]["razorpay_invoice_id"] == "inv_1"
            # Same key + DIFFERENT fingerprint -> conflict.
            conflict = await svc.durable_idempotency_lookup(session, scope="razorpay_invoice", org_id=org_id, key=key, fingerprint="fp2")
            assert conflict["status"] == "conflict"

    asyncio.run(go())


def test_durable_idempotency_pending_then_completed() -> None:
    async def go() -> None:
        async with SessionLocal() as session:
            org_id = await _seed_org(session)
            key = "k-" + uuid4().hex[:8]
            await svc.durable_idempotency_record(session, scope="s", org_id=org_id, key=key, fingerprint="fp", response={}, status="pending")
            await session.commit()
            pending = await svc.durable_idempotency_lookup(session, scope="s", org_id=org_id, key=key, fingerprint="fp")
            assert pending["status"] == "pending"
            await svc.durable_idempotency_record(session, scope="s", org_id=org_id, key=key, fingerprint="fp", response={"ok": True}, status="completed")
            await session.commit()
            done = await svc.durable_idempotency_lookup(session, scope="s", org_id=org_id, key=key, fingerprint="fp")
            assert done["status"] == "replay"

    asyncio.run(go())


def test_deterministic_idempotency_key_is_stable() -> None:
    a = deterministic_idempotency_key("invoice", 7, "2026-06-01", 42)
    b = deterministic_idempotency_key("invoice", 7, "2026-06-01", 42)
    c = deterministic_idempotency_key("invoice", 7, "2026-06-01", 43)
    assert a == b
    assert a != c
    assert a.startswith("byte_invoice_7_")


# ===========================================================================
# Plans / subscriptions / seats / overage
# ===========================================================================


def test_subscribe_sets_org_mode_and_plan_and_currency() -> None:
    async def go() -> None:
        async with SessionLocal() as session:
            org_id = await _seed_org(session, provider_mode="byok")
            slug = f"mgd-{uuid4().hex[:6]}"
            await svc.upsert_plan(session, slug=slug, provider_mode="managed", bcu_tier="growth", platform_fee_micro_usd=2_000_000, seats=5)
            sub = await svc.subscribe_org(session, org_id=org_id, plan_slug=slug, invoice_currency="INR", fx_rate="83.2")
            await session.commit()
            assert sub.status == "trialing"
            assert sub.invoice_currency == "INR"
            assert sub.fx_usd_to_currency_micro == money.fx_micro_from_rate("83.2")
            org = await session.get(Organization, org_id)
            # Subscribing aligns the org's provider_mode + plan to the plan.
            assert org.provider_mode == "managed"
            assert org.plan == slug

    asyncio.run(go())


def test_subscribe_unknown_plan_errors() -> None:
    async def go() -> None:
        async with SessionLocal() as session:
            org_id = await _seed_org(session)
            with pytest.raises(ValueError, match="BYTE_PLAN_NOT_FOUND"):
                await svc.subscribe_org(session, org_id=org_id, plan_slug="does-not-exist")

    asyncio.run(go())


def test_seat_quota_gate_429_on_breach() -> None:
    async def go() -> None:
        async with SessionLocal() as session:
            org_id = await _seed_org(session)
            slug = f"seats-{uuid4().hex[:6]}"
            await svc.upsert_plan(session, slug=slug, seats=2)
            await svc.subscribe_org(session, org_id=org_id, plan_slug=slug, seats_purchased=2)
            await session.commit()
            await svc.assign_seat(session, org_id=org_id, principal_id="u1")
            await svc.assign_seat(session, org_id=org_id, principal_id="u2")
            await session.commit()
            # The 3rd seat breaches the quota of 2 -> error (the route maps this to 429).
            with pytest.raises(ValueError, match="BYTE_SEAT_QUOTA_EXCEEDED"):
                await svc.assign_seat(session, org_id=org_id, principal_id="u3")
            # Re-assigning an EXISTING principal is idempotent (no double count, no breach).
            again = await svc.assign_seat(session, org_id=org_id, principal_id="u1")
            assert again.principal_id == "u1"
            assert await svc.current_seat_count(session, org_id) == 2

    asyncio.run(go())


def test_overage_only_charges_above_included_allowance() -> None:
    # 5 BCU metered, 3 BCU included, rate 0.010 USD/BCU -> overage 2 BCU -> 0.020 USD == 20_000 micro-USD.
    charge = svc.overage_micro_usd(
        metered_bcu_micro=5_000_000, included_bcu_micro=3_000_000, overage_rate_micro_usd=10_000,
    )
    assert charge == 20_000
    # Under the allowance -> no overage.
    assert svc.overage_micro_usd(metered_bcu_micro=2_000_000, included_bcu_micro=3_000_000, overage_rate_micro_usd=10_000) == 0


def test_usage_meter_accrues_cumulative_and_committed_high_water() -> None:
    async def go() -> None:
        async with SessionLocal() as session:
            org_id = await _seed_org(session, provider_mode="byok")
            f1 = await _write_ledger_row(session, org_id, provider_mode="byok", opt_in=1000)
            f2 = await _write_ledger_row(session, org_id, provider_mode="byok", opt_in=2000)
            from byte_api.models import ByteUsageMeter

            meter = (await session.execute(ByteUsageMeter.__table__.select().where(ByteUsageMeter.org_id == org_id))).fetchall()[0]
            # The period meter is the integer-cumulative sum of the per-request BCU.
            assert int(meter.metered_bcu_micro) == int(f1["bcu_total_micro"]) + int(f2["bcu_total_micro"])
            # committed == max(committed, metered) (the high-water mark).
            assert int(meter.committed_bcu_micro) == int(meter.metered_bcu_micro)

    asyncio.run(go())


def test_usage_meter_insert_conflict_retries_additive_update(monkeypatch) -> None:
    async def go() -> None:
        async with SessionLocal() as session:
            org_id = await _seed_org(session, provider_mode="byok")
            from byte_api.models import ByteUsageMeter

            real_execute = session.execute
            state = {"raced": False}

            class _NoRows:
                rowcount = 0

            async def execute_with_first_period_race(statement, *args, **kwargs):
                if (
                    not state["raced"]
                    and bool(getattr(statement, "is_update", False))
                    and getattr(getattr(statement, "table", None), "name", "") == ByteUsageMeter.__tablename__
                ):
                    state["raced"] = True
                    period_start = datetime.now(UTC).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
                    await real_execute(
                        ByteUsageMeter.__table__.insert().values(
                            org_id=org_id,
                            period_start=period_start,
                            period_end=svc.billing_period_end(period_start),
                            metered_bcu_micro=100,
                            metered_customer_bill_micro_usd=200,
                            committed_bcu_micro=100,
                            invoice_currency="INR",
                            updated_at=datetime.now(UTC),
                        )
                    )
                    return _NoRows()
                return await real_execute(statement, *args, **kwargs)

            monkeypatch.setattr(session, "execute", execute_with_first_period_race)
            meter = await svc.accrue_usage_meter(session, org_id=org_id, bcu_micro=7, customer_bill_micro=11)
            await session.commit()

            assert state["raced"] is True
            assert int(meter.metered_bcu_micro) == 107
            assert int(meter.metered_customer_bill_micro_usd) == 211
            assert int(meter.committed_bcu_micro) == 107

    asyncio.run(go())


def test_enforce_usage_quota_hard_cap_no_overage(_settings_guard) -> None:
    async def go() -> None:
        async with SessionLocal() as session:
            org_id = await _seed_org(session, provider_mode="byok")
            slug = f"cap-{uuid4().hex[:6]}"
            # A hard-cap plan: included 1 micro-BCU, NO overage allowance.
            await svc.upsert_plan(session, slug=slug, included_bcu_micro=1, overage_rate_micro_usd=0)
            await svc.subscribe_org(session, org_id=org_id, plan_slug=slug)
            await session.commit()
            # Accrue past the tiny allowance.
            await _write_ledger_row(session, org_id, provider_mode="byok", opt_in=5000)
            with pytest.raises(ValueError, match="BYTE_USAGE_QUOTA_EXCEEDED"):
                await svc.enforce_usage_quota(session, org_id)

    asyncio.run(go())


def test_no_subscription_org_is_ungated() -> None:
    async def go() -> None:
        async with SessionLocal() as session:
            org_id = await _seed_org(session)
            # No subscription -> the usage gate is a no-op (billing not provisioned), never raises.
            await svc.enforce_usage_quota(session, org_id)
            # And a seat can be assigned without a quota check.
            seat = await svc.assign_seat(session, org_id=org_id, principal_id="solo")
            assert seat.status == "active"

    asyncio.run(go())


# ===========================================================================
# Invoice assembly: reconciles to the ledger + seal boundary
# ===========================================================================


def test_invoice_reconciles_to_usage_ledger() -> None:
    async def go() -> None:
        async with SessionLocal() as session:
            org_id = await _seed_org(session, provider_mode="managed")
            total_customer = 0
            for i in range(3):
                f = await _write_ledger_row(session, org_id, provider_mode="managed", supplier_usd=0.003 * (i + 1), opt_in=1500 * (i + 1))
                total_customer += int(f["customer_bill_micro_usd"])
            invoice = await svc.assemble_monthly_invoice(session, org_id=org_id)
            # The invoice's customer_bill equals the sum over the org's ledger rows (reconciled to the cent).
            assert int(invoice.customer_bill_micro_usd) == total_customer
            assert int(invoice.customer_bill_micro_usd) == (
                int(invoice.pass_through_micro_usd) + int(invoice.bcu_micro_usd)
                + int(invoice.premium_micro_usd) + int(invoice.value_share_micro_usd)
            )

    asyncio.run(go())


def test_sealed_invoice_is_never_reopened() -> None:
    async def go() -> None:
        async with SessionLocal() as session:
            org_id = await _seed_org(session, provider_mode="byok")
            await _write_ledger_row(session, org_id, provider_mode="byok", opt_in=2000)
            invoice = await svc.assemble_monthly_invoice(session, org_id=org_id)
            invoice.sealed = True
            invoice.status = "finalized"
            sealed_total = int(invoice.customer_bill_micro_usd)
            await session.commit()
            # A LATE request after the seal must NOT reopen / change the sealed invoice.
            await _write_ledger_row(session, org_id, provider_mode="byok", opt_in=9999)
            reassembled = await svc.assemble_monthly_invoice(session, org_id=org_id)
            assert reassembled.id == invoice.id
            assert reassembled.sealed is True
            assert int(reassembled.customer_bill_micro_usd) == sealed_total  # unchanged

    asyncio.run(go())
