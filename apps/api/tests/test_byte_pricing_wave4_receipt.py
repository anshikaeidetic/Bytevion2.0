"""Wave 4: receipt v1->v2 SEGMENT + the canonical-genesis fix + the billing surfacing endpoints.

These assert the Wave 4 guarantees, not just that the code runs:
  * V1 BYTE-IDENTITY (regression vs today): a v1 entry hashes the ORIGINAL 10-key body to a PINNED hex, and
    a v1 chain verifies - the v2 columns/keys must NEVER leak into a v1 preimage or every sealed hash breaks.
  * V2 CHAIN: a v2 entry folds the BCU snapshot (bcu_fee/customer_bill/byte_supplier_cost/confidence_score/
    baseline_policy_version) + schema_version into the hashed body, and a v2 chain verifies; tampering a v2-only
    field breaks it at that seq (so the new fields are really committed, not cosmetic).
  * MIXED v1-then-v2 under ONE checkpoint (the real migration case): a chain that is a v1 prefix + a v2 suffix
    verifies end to end, the checkpoint head pins the v2 tail, and the v2 totals roll up only the v2 segment.
  * GENESIS FIX: the backend genesis is the canonical 64-zero sentinel (NOT ""), matching the CLI; seq 0's
    prev_hash is exactly that, and a chain built on "" is rejected as a broken link.
  * THE 3 ENDPOINTS: /billing/rate-card publishes the SKU rates + per-BCU tier; /billing/bill is honest
    "accrued" (not an invoice) while Razorpay is inert and reconciles to the ledger USD; /billing/certificate
    returns a per-org-signed savings certificate (sample size + CI95 + quality floor + excluded traffic) that
    verifies under byte_attest and excludes unverified/no_baseline/non-billable traffic from the proof sample.

DB-backed cases seed an org through the in-memory sqlite SessionLocal with a unique uuid name (brand neutral);
no test makes a network call.
"""

from __future__ import annotations

import asyncio
import hashlib
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pytest
from byte_api import byte_attest, byte_receipts
from byte_api.app import create_app
from byte_api.db import SessionLocal, engine, init_db
from byte_api.models import ByteReceiptEntry, ByteRequest, ByteUsageLedger, Organization
from fastapi.testclient import TestClient
from sqlalchemy import select

# canonical_json is byte_attest's verbatim, so a hand recompute lands on the same hex the backend stores.
_CANON = byte_attest.canonical_json
_GENESIS = "0" * 64
_SIGNED_AT = "2026-06-09T00:00:00+00:00"

# A v1 entry's PINNED hash for a fixed body + the 64-zero genesis. If the v1 hash recipe or its field set ever
# drifts (e.g. a v2 key sneaks into the v1 body, or the genesis reverts to ""), this exact hex changes and the
# test fails - the byte-identity regression guard the whole proof chain rests on.
_V1_PINNED_SNAPSHOT = {
    "raw_cost_usd": 0.06,
    "byte_cost_usd": 0.01,
    "savings_usd": 0.05,
    "dominance_status": "improved",
    "price_snapshot_id": "snap-7",
    "usage_source": "verified",
}
_V1_PINNED_HASH = "6226fbe113af706e571137eb529b2587e7a75d5209731f5920658e8a472f12f5"


@pytest.fixture(scope="module", autouse=True)
def _ensure_schema() -> None:
    asyncio.run(init_db())


@pytest.fixture(autouse=True)
def _fresh_engine_pool() -> None:
    asyncio.run(engine.dispose())


# --------------------------------------------------------------------------------------
# The genesis fix + v1 byte-identity (pure chain math, no DB).
# --------------------------------------------------------------------------------------

def test_canonical_genesis_is_64_zeros_on_both_sides() -> None:
    # The backend genesis sentinel is the 64-zero hex value (the CLI's GENESIS_PREV_HASH), NOT the empty
    # string. This is the latent-mismatch fix: a real backend chain now verifies in the offline CLI verifier.
    assert byte_receipts.GENESIS_PREV_HASH == _GENESIS


def test_v1_entry_hash_is_byte_identical_to_pinned_reference() -> None:
    # A v1 entry hashes the ORIGINAL 10 keys over the 64-zero genesis to the PINNED hex. The v2 columns do not
    # exist in this body, so their addition elsewhere can never change a v1 hash.
    fields = byte_receipts.build_entry_fields(
        seq=0,
        request_id=7,
        prev_hash=_GENESIS,
        snapshot=_V1_PINNED_SNAPSHOT,
        created_at="2026-06-08T00:00:00+00:00",
    )
    # The v1 body carries EXACTLY the 10 whitelist keys (no schema_version, no BCU keys).
    assert set(fields) == set(byte_receipts._V1_HASH_FIELDS)
    assert byte_receipts.compute_entry_hash(_GENESIS, fields) == _V1_PINNED_HASH
    # And a hand recompute over canonical JSON matches too.
    assert hashlib.sha256((_GENESIS + _CANON(fields)).encode("utf-8")).hexdigest() == _V1_PINNED_HASH


def _v1_chain(n: int) -> list[dict[str, Any]]:
    chain: list[dict[str, Any]] = []
    prev = _GENESIS
    for seq in range(n):
        fields = byte_receipts.build_entry_fields(
            seq=seq,
            request_id=100 + seq,
            prev_hash=prev,
            snapshot={
                "raw_cost_usd": 0.05 * (seq + 1) + 0.01,
                "byte_cost_usd": 0.01,
                "savings_usd": 0.05 * (seq + 1),
                "dominance_status": "improved",
                "price_snapshot_id": f"snap-{seq}",
                "usage_source": "verified",
            },
            created_at=f"2026-06-08T00:00:0{seq}+00:00",
        )
        entry = {**fields, "entry_hash": byte_receipts.compute_entry_hash(prev, fields)}
        chain.append(entry)
        prev = entry["entry_hash"]
    return chain


def _v2_entry(seq: int, prev: str, *, bcu_fee: float, customer_bill: float, supplier: float, confidence: float, policy: int) -> dict[str, Any]:
    snapshot = {
        "raw_cost_usd": 0.20,
        "byte_cost_usd": 0.05,
        "savings_usd": 0.15,
        "dominance_status": "improved",
        "price_snapshot_id": f"snap-v2-{seq}",
        "usage_source": "verified",
        "bcu_fee_usd": bcu_fee,
        "customer_bill_usd": customer_bill,
        "byte_supplier_cost_usd": supplier,
        "confidence_score": confidence,
        "baseline_policy_version": policy,
    }
    fields = byte_receipts.build_entry_fields(
        seq=seq,
        request_id=200 + seq,
        prev_hash=prev,
        snapshot=snapshot,
        created_at=f"2026-06-09T00:00:0{seq}+00:00",
        schema_version=byte_receipts.RECEIPT_SCHEMA_VERSION_V2,
    )
    return {**fields, "entry_hash": byte_receipts.compute_entry_hash(prev, fields)}


def test_v1_chain_verifies_and_rejects_empty_string_genesis() -> None:
    chain = _v1_chain(4)
    assert chain[0]["prev_hash"] == _GENESIS
    ok, failed_seq, reason = byte_receipts.verify_chain(chain)
    assert ok is True, (failed_seq, reason)

    # A chain whose seq-0 still uses the OLD empty-string genesis is now a broken link at seq 0.
    bad = _v1_chain(2)
    bad[0]["prev_hash"] = ""
    ok_bad, failed_bad, reason_bad = byte_receipts.verify_chain(bad)
    assert ok_bad is False
    assert failed_bad == 0
    assert reason_bad == "BYTE_RECEIPT_BROKEN_LINK"


def test_v2_chain_verifies_and_commits_the_bcu_snapshot() -> None:
    prev = _GENESIS
    e0 = _v2_entry(0, prev, bcu_fee=0.02, customer_bill=0.07, supplier=0.04, confidence=0.8, policy=3)
    e1 = _v2_entry(1, e0["entry_hash"], bcu_fee=0.03, customer_bill=0.09, supplier=0.05, confidence=0.9, policy=3)
    chain = [e0, e1]
    # The v2 body carries the 10 v1 keys + schema_version + the 5 BCU/proof keys.
    assert set(byte_receipts._V2_HASH_FIELDS) <= set(e0)
    assert e0["schema_version"] == byte_receipts.RECEIPT_SCHEMA_VERSION_V2
    ok, failed_seq, reason = byte_receipts.verify_chain(chain)
    assert ok is True, (failed_seq, reason)

    # Tamper a v2-ONLY field (customer_bill_usd) but keep the stored hash: it must break AT that seq, proving
    # the v2 fields are really committed to the hash (not cosmetic).
    chain[1]["customer_bill_usd"] = 999.0
    ok_t, failed_t, reason_t = byte_receipts.verify_chain(chain)
    assert ok_t is False
    assert failed_t == 1
    assert reason_t == "BYTE_RECEIPT_ENTRY_TAMPERED"


def test_v2_confidence_and_policy_are_committed() -> None:
    # Independent of customer_bill: editing confidence_score OR baseline_policy_version also breaks the chain.
    e0 = _v2_entry(0, _GENESIS, bcu_fee=0.02, customer_bill=0.07, supplier=0.04, confidence=0.8, policy=3)
    tampered_conf = {**e0, "confidence_score": 0.0}
    ok_c, _, reason_c = byte_receipts.verify_chain([tampered_conf])
    assert ok_c is False and reason_c == "BYTE_RECEIPT_ENTRY_TAMPERED"
    tampered_policy = {**e0, "baseline_policy_version": 999}
    ok_p, _, reason_p = byte_receipts.verify_chain([tampered_policy])
    assert ok_p is False and reason_p == "BYTE_RECEIPT_ENTRY_TAMPERED"


def test_mixed_v1_then_v2_chain_verifies_under_one_chain() -> None:
    # The REAL migration case: an org sealed v1 entries before the meter, then v2 entries after. Both segments
    # live in ONE chain; the v2 suffix links onto the v1 prefix's tail and the whole thing verifies.
    v1 = _v1_chain(2)
    prev = v1[-1]["entry_hash"]
    e2 = _v2_entry(2, prev, bcu_fee=0.02, customer_bill=0.07, supplier=0.04, confidence=0.8, policy=3)
    e3 = _v2_entry(3, e2["entry_hash"], bcu_fee=0.03, customer_bill=0.09, supplier=0.05, confidence=0.9, policy=3)
    mixed = [*v1, e2, e3]
    ok, failed_seq, reason = byte_receipts.verify_chain(mixed)
    assert ok is True, (failed_seq, reason)
    # The v1 entries carry no schema_version key (=> verified as v1); the v2 entries carry v2.
    assert "schema_version" not in mixed[0]
    assert mixed[2]["schema_version"] == byte_receipts.RECEIPT_SCHEMA_VERSION_V2


# --------------------------------------------------------------------------------------
# DB-backed: seal a MIXED chain (v1 prefix already sealed, v2 suffix appended) + a v2 checkpoint.
# --------------------------------------------------------------------------------------

async def _seed_request(session: Any, org_id: int, *, second: int, raw: float, byte_cost: float, status: str, billable: bool = True, savings_status: str = "verified", bcu_fee_micro: int = 0, customer_bill_micro: int = 0, supplier_micro: int = 0, confidence: float = 0.0, policy: int = 0, created_at: datetime | None = None) -> ByteRequest:
    row = ByteRequest(
        org_id=org_id,
        surface="byte",
        alias="byte-default",
        status="ok",
        tokens_in=1000,
        tokens_out=500,
        raw_cost_usd=raw,
        byte_cost_usd=byte_cost,
        savings_usd=raw - byte_cost,
        cost_usd=byte_cost,
        dominance_status=status,
        price_snapshot_id=f"snap-{second}",
        usage_source="verified",
        pricing_status="verified",
        savings_status=savings_status,
        billable=billable,
        bcu_fee_micro_usd=bcu_fee_micro,
        customer_bill_micro_usd=customer_bill_micro,
        byte_supplier_cost_micro_usd=supplier_micro,
        confidence_score=confidence,
        baseline_policy_version=policy,
        created_at=created_at or datetime(2026, 6, 9, 12, 0, second, tzinfo=UTC),
    )
    session.add(row)
    await session.flush()
    return row


async def _run_mixed_db_seal() -> None:
    await init_db()
    async with SessionLocal() as session:
        org = Organization(name=f"W4-Receipts {uuid4().hex[:8]}")
        session.add(org)
        await session.flush()
        org_id = org.id

        # Two requests sealed as v1 FIRST (the historical segment).
        await _seed_request(session, org_id, second=0, raw=0.10, byte_cost=0.04, status="improved")
        await _seed_request(session, org_id, second=1, raw=0.20, byte_cost=0.05, status="improved")
        v1_appended = await byte_receipts.append_entries_for_window(
            session, org_id, schema_version=byte_receipts.RECEIPT_SCHEMA_VERSION
        )
        assert [e.schema_version for e in v1_appended] == [byte_receipts.RECEIPT_SCHEMA_VERSION] * 2

        # Two MORE requests appended as v2 (the live segment) onto the same chain.
        await _seed_request(session, org_id, second=2, raw=0.30, byte_cost=0.07, status="improved", bcu_fee_micro=20_000, customer_bill_micro=70_000, supplier_micro=40_000, confidence=0.8, policy=3)
        await _seed_request(session, org_id, second=3, raw=0.40, byte_cost=0.08, status="improved", bcu_fee_micro=30_000, customer_bill_micro=90_000, supplier_micro=50_000, confidence=0.9, policy=3)
        v2_appended = await byte_receipts.append_entries_for_window(session, org_id)  # default v2
        assert [e.schema_version for e in v2_appended] == [byte_receipts.RECEIPT_SCHEMA_VERSION_V2] * 2

        # Re-appending must NOT re-seal any existing entry (the v1 prefix stays byte-identical).
        assert await byte_receipts.append_entries_for_window(session, org_id) == []

        # Seal a checkpoint over the WHOLE mixed chain and verify it end to end.
        receipt = await byte_receipts.build_signed_receipt(session, org_id, signed_at=_SIGNED_AT)
        assert len(receipt["entries"]) == 4
        ok, failed_seq, reason = byte_receipts.verify_chain(receipt["entries"])
        assert ok is True, (failed_seq, reason)

        # The persisted-row chain verifies via the same routine.
        rows = (
            await session.execute(
                select(ByteReceiptEntry).where(ByteReceiptEntry.org_id == org_id).order_by(ByteReceiptEntry.seq.asc())
            )
        ).scalars().all()
        assert [r.schema_version for r in rows] == [
            byte_receipts.RECEIPT_SCHEMA_VERSION,
            byte_receipts.RECEIPT_SCHEMA_VERSION,
            byte_receipts.RECEIPT_SCHEMA_VERSION_V2,
            byte_receipts.RECEIPT_SCHEMA_VERSION_V2,
        ]
        ok_rows, _, _ = byte_receipts.verify_chain(rows)
        assert ok_rows is True

        # seq 0 chains onto the canonical 64-zero genesis (not "").
        assert rows[0].prev_hash == _GENESIS

        # The checkpoint envelope verifies for the org and carries the v2 totals (only the v2 segment).
        envelope = receipt["checkpoint"]
        ok_env, env_reason = byte_attest.verify_for_org(org_id, envelope)
        assert ok_env is True, env_reason
        payload = envelope["payload"]
        assert payload["head_hash"] == receipt["entries"][-1]["entry_hash"]
        assert payload["count"] == 4
        # v2 totals: only the 2 v2 entries contribute (20000+30000 micro = 0.05 USD fee, 70000+90000 = 0.16).
        assert abs(payload["total_bcu_fee_usd"] - 0.05) < 1e-9
        assert abs(payload["total_customer_bill_usd"] - 0.16) < 1e-9
        assert abs(payload["total_supplier_cost_usd"] - 0.09) < 1e-9

        # The v1 entries in the rendered receipt do NOT carry the BCU keys; the v2 entries do.
        assert "bcu_fee_usd" not in receipt["entries"][0]
        assert receipt["entries"][2]["bcu_fee_usd"] == 0.02
        # The persisted checkpoint row mirrors the v2 totals (integer micro-USD).
        ckpt = await byte_receipts.latest_checkpoint(session, org_id)
        assert int(ckpt.total_bcu_fee_micro_usd) == 50_000
        assert int(ckpt.total_customer_bill_micro_usd) == 160_000


def test_mixed_db_seal_v1_prefix_then_v2_suffix_verifies() -> None:
    asyncio.run(_run_mixed_db_seal())


def test_pure_v1_checkpoint_payload_has_no_v2_totals() -> None:
    # A pure-v1 chain's SIGNED checkpoint payload stays byte-identical to the pre-v2 shape (no v2 total keys),
    # so an old v1 receipt's checkpoint signature is unchanged.
    async def _run() -> None:
        await init_db()
        async with SessionLocal() as session:
            org = Organization(name=f"W4-V1only {uuid4().hex[:8]}")
            session.add(org)
            await session.flush()
            await _seed_request(session, org.id, second=0, raw=0.10, byte_cost=0.04, status="improved")
            await byte_receipts.append_entries_for_window(session, org.id, schema_version=byte_receipts.RECEIPT_SCHEMA_VERSION)
            _, envelope = await byte_receipts.seal_checkpoint(session, org.id, signed_at=_SIGNED_AT)
            payload = envelope["payload"]
            assert "total_bcu_fee_usd" not in payload
            assert "total_customer_bill_usd" not in payload
            assert set(payload) == {
                "head_hash", "count", "window_start", "window_end",
                "total_raw_usd", "total_byte_usd", "total_savings_usd", "regressed_count",
            }

    asyncio.run(_run())


# --------------------------------------------------------------------------------------
# The 3 billing surfacing endpoints (HTTP, owner principal => billing-capable).
# --------------------------------------------------------------------------------------

def _signup(client: TestClient) -> tuple[dict[str, str], int]:
    suffix = uuid4().hex[:8]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"w4-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Byte W4 {suffix}"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    return {"Authorization": f"Bearer {body['access_token']}"}, int(body.get("org_id") or body.get("org", {}).get("id") or 0)


def test_rate_card_endpoint_publishes_skus_and_tier() -> None:
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        resp = client.get("/api/v1/billing/rate-card", headers=headers)
        assert resp.status_code == 200, resp.text
        body = resp.json()
        # The per-BCU tier resolves (a fresh org has no plan -> the list tier, the never-undercharge default).
        assert body["tier"] == "list"
        assert abs(float(body["per_bcu_usd"]) - 0.010) < 1e-9
        assert body["per_bcu_usd_by_tier"] == {"list": 0.010, "growth": 0.008, "enterprise": 0.006}
        # The SKU rates are published as whole BCUs AND raw micro-BCU, matching byte_bcu.
        assert abs(body["skus_bcu"]["gateway"] - 0.020) < 1e-9
        assert abs(body["skus_bcu"]["route_multi"] - 0.300) < 1e-9
        assert body["skus_micro_bcu"]["gateway"] == 20_000
        assert body["currency"] == "USD"


def test_bill_endpoint_is_honestly_accrued_when_razorpay_inert() -> None:
    with TestClient(create_app()) as client:
        headers, org_id = _signup(client)

        async def _seed_ledger() -> None:
            async with SessionLocal() as session:
                # A billable usage-ledger row in the CURRENT period: pass_through 0.01, bcu_fee 0.02, premium 0,
                # value_share 0 -> customer_bill 0.03 USD (BYOK).
                session.add(
                    ByteUsageLedger(
                        org_id=int(org_id),
                        request_id=1,
                        surface="byte",
                        bcu_total_micro=50_000,
                        bcu_fee_micro_usd=20_000,
                        pass_through_micro_usd=10_000,
                        premium_micro_usd=0,
                        value_share_micro_usd=0,
                        customer_bill_micro_usd=30_000,
                        byte_supplier_cost_micro_usd=10_000,
                        invoice_currency="INR",
                        created_at=datetime.now(UTC),
                    )
                )
                await session.commit()

        asyncio.run(_seed_ledger())

        resp = client.get("/api/v1/billing/bill", headers=headers)
        assert resp.status_code == 200, resp.text
        body = resp.json()
        # HONEST: with Razorpay inert (no keys / flag off in tests), the bill is accrued, never an invoice.
        assert body["status"] == "accrued"
        assert body["is_invoice"] is False
        assert body["billing_enabled"] is False
        assert "razorpay_invoice_id" not in body
        # Reconciles to the seeded ledger in USD.
        assert abs(body["bcu_fee_usd"] - 0.02) < 1e-9
        assert abs(body["pass_through_usd"] - 0.01) < 1e-9
        assert abs(body["customer_bill_usd"] - 0.03) < 1e-9
        assert body["currency"] in {"INR", "USD"}


def test_certificate_endpoint_signs_and_excludes_unverified_traffic() -> None:
    with TestClient(create_app()) as client:
        headers, org_id = _signup(client)

        async def _seed_proof_rows() -> None:
            async with SessionLocal() as session:
                certificate_time = datetime.now(UTC).replace(day=1, hour=12, minute=0, microsecond=0)
                # 3 verified/sampled rows (the proof sample) + excluded rows of each kind.
                await _seed_request(session, int(org_id), second=0, raw=0.10, byte_cost=0.04, status="improved", savings_status="verified", created_at=certificate_time.replace(second=0))
                await _seed_request(session, int(org_id), second=1, raw=0.20, byte_cost=0.06, status="improved", savings_status="sampled", created_at=certificate_time.replace(second=1))
                await _seed_request(session, int(org_id), second=2, raw=0.15, byte_cost=0.05, status="improved", savings_status="verified", created_at=certificate_time.replace(second=2))
                await _seed_request(session, int(org_id), second=3, raw=0.10, byte_cost=0.09, status="neutral", savings_status="unverified", created_at=certificate_time.replace(second=3))
                await _seed_request(session, int(org_id), second=4, raw=0.10, byte_cost=0.10, status="neutral", savings_status="no_baseline", created_at=certificate_time.replace(second=4))
                await _seed_request(session, int(org_id), second=5, raw=0.10, byte_cost=0.04, status="improved", savings_status="verified", billable=False, created_at=certificate_time.replace(second=5))
                await session.commit()

        asyncio.run(_seed_proof_rows())

        resp = client.get("/api/v1/billing/certificate", headers=headers)
        assert resp.status_code == 200, resp.text
        body = resp.json()
        # The proof sample is the 3 verified/sampled BILLABLE rows; the rest are excluded-but-reported.
        assert body["sample_size"] == 3
        assert body["excluded_traffic"]["unverified"] == 1
        assert body["excluded_traffic"]["no_baseline"] == 1
        assert body["excluded_traffic"]["non_billable"] == 1
        # n=3 (>=2) gives a finite CI half-width; the quality floor is surfaced.
        assert body["savings_ci95"]["half_width_usd"] is not None
        assert body["quality_floor"] in {"sampled", "verified"}
        # The certificate is per-org SIGNED and verifies OFFLINE under byte_attest; a wrong org fails.
        envelope = body["signed_envelope"]
        ok_env, _ = byte_attest.verify_for_org(int(org_id), envelope)
        assert ok_env is True
        ok_wrong, _ = byte_attest.verify_for_org(int(org_id) + 99991, envelope)
        assert ok_wrong is False
        # The signed payload's sample_size matches the headline (no double-accounting).
        assert envelope["payload"]["sample_size"] == 3


def test_billing_endpoints_require_billing_role() -> None:
    # A dev/no-auth caller must not read the billing surface. The endpoints are gated on the billing role; with
    # auth disabled the dev principal is a viewer-tier and is rejected (403), proving the gate is wired.
    with TestClient(create_app()) as client:
        for path in ("/api/v1/billing/rate-card", "/api/v1/billing/bill", "/api/v1/billing/certificate"):
            resp = client.get(path)
            assert resp.status_code in {401, 403}, (path, resp.status_code)
