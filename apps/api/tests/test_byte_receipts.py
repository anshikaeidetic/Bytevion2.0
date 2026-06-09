from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import byte_api.services as services
from byte_api import byte_attest, byte_receipts
from byte_api.app import create_app
from byte_api.db import SessionLocal, init_db
from byte_api.models import ByteReceiptEntry, ByteRequest, Organization
from byte_api.native_adapters import ByteNativeResult
from fastapi.testclient import TestClient
from sqlalchemy import select

_SIGNED_AT = "2026-06-08T00:00:00+00:00"


# --------------------------------------------------------------------------------------
# Pure chain math (no DB): the hash-chain contract the CLI verifier mirrors.
# --------------------------------------------------------------------------------------

def _entry_dict(seq: int, prev_hash: str, request_id: int, savings: float, status: str = "improved") -> dict[str, Any]:
    fields = byte_receipts.build_entry_fields(
        seq=seq,
        request_id=request_id,
        prev_hash=prev_hash,
        snapshot={
            "raw_cost_usd": savings + 0.01,
            "byte_cost_usd": 0.01,
            "savings_usd": savings,
            "dominance_status": status,
            "price_snapshot_id": f"snap-{request_id}",
            "usage_source": "verified",
        },
        created_at=f"2026-06-08T00:00:0{seq}+00:00",
    )
    entry_hash = byte_receipts.compute_entry_hash(prev_hash, fields)
    return {**fields, "entry_hash": entry_hash}


def _build_chain(n: int) -> list[dict[str, Any]]:
    chain: list[dict[str, Any]] = []
    prev = byte_receipts.GENESIS_PREV_HASH
    for seq in range(n):
        entry = _entry_dict(seq=seq, prev_hash=prev, request_id=100 + seq, savings=0.05 * (seq + 1))
        chain.append(entry)
        prev = entry["entry_hash"]
    return chain


def test_entry_hash_matches_attest_canonical_json() -> None:
    # entry_hash = sha256-hex(prev_hash + canonical_json(fields excluding entry_hash)),
    # and canonical_json is byte_attest's verbatim, so a hand recompute lands on the same hex.
    import hashlib

    fields = byte_receipts.build_entry_fields(
        seq=0,
        request_id=7,
        prev_hash="",
        snapshot={
            "raw_cost_usd": 0.06,
            "byte_cost_usd": 0.01,
            "savings_usd": 0.05,
            "dominance_status": "improved",
            "price_snapshot_id": "snap-7",
            "usage_source": "verified",
        },
        created_at="2026-06-08T00:00:00+00:00",
    )
    expected = hashlib.sha256(("" + byte_attest.canonical_json(fields)).encode("utf-8")).hexdigest()
    assert byte_receipts.compute_entry_hash("", fields) == expected


def test_verify_chain_ok_for_well_formed_chain() -> None:
    chain = _build_chain(5)
    ok, failed_seq, reason = byte_receipts.verify_chain(chain)
    assert ok is True
    assert failed_seq == -1
    assert reason == "ok"


def test_verify_chain_fails_at_tampered_middle_entry() -> None:
    chain = _build_chain(5)
    # Tamper a MIDDLE entry's economic value but leave its stored entry_hash intact.
    # verify_chain recomputes the hash and must reject AT that seq.
    chain[2]["savings_usd"] = 9.99
    ok, failed_seq, reason = byte_receipts.verify_chain(chain)
    assert ok is False
    assert failed_seq == 2
    assert reason == "BYTE_RECEIPT_ENTRY_TAMPERED"


def test_verify_chain_fails_on_broken_link() -> None:
    chain = _build_chain(4)
    # Splice the link: entry[2].prev_hash no longer equals entry[1].entry_hash. Because we
    # also rehash with the wrong prev, the first failure reported is the broken link.
    chain[2]["prev_hash"] = "deadbeef" * 8
    ok, failed_seq, reason = byte_receipts.verify_chain(chain)
    assert ok is False
    assert failed_seq == 2
    assert reason == "BYTE_RECEIPT_BROKEN_LINK"


def test_verify_chain_detects_reorder() -> None:
    chain = _build_chain(4)
    # Swapping two entries breaks the prev_hash linkage at the first moved row.
    chain[1], chain[2] = chain[2], chain[1]
    ok, failed_seq, _reason = byte_receipts.verify_chain(chain)
    assert ok is False
    assert failed_seq in {1, 2}


# --------------------------------------------------------------------------------------
# DB-backed seal + verify against a seeded org (no HTTP).
# --------------------------------------------------------------------------------------

async def _seed_requests(session: Any, org_id: int, specs: list[tuple[float, float, str]]) -> None:
    base = datetime(2026, 6, 8, 12, 0, 0, tzinfo=UTC)
    for index, (raw, byte_cost, status) in enumerate(specs):
        session.add(
            ByteRequest(
                org_id=org_id,
                surface="byte",
                alias="byte-default",
                status="ok",
                raw_cost_usd=raw,
                byte_cost_usd=byte_cost,
                savings_usd=raw - byte_cost,
                cost_usd=byte_cost,
                dominance_status=status,
                price_snapshot_id=f"snap-{index}",
                usage_source="verified",
                pricing_status="verified",
                created_at=base.replace(second=index),
            )
        )
    await session.flush()


async def _run_seal_and_verify() -> None:
    await init_db()
    async with SessionLocal() as session:
        org = Organization(name=f"Receipts {uuid4().hex[:8]}")
        session.add(org)
        await session.flush()
        org_id = org.id

        await _seed_requests(
            session,
            org_id,
            [
                (0.10, 0.04, "improved"),
                (0.20, 0.05, "improved"),
                (0.05, 0.06, "regressed"),
            ],
        )

        receipt = await byte_receipts.build_signed_receipt(session, org_id, signed_at=_SIGNED_AT)

        # Shape.
        assert receipt["schema_version"] == byte_receipts.RECEIPT_SCHEMA_VERSION
        assert receipt["org_fingerprint"] == byte_attest.key_fingerprint_for_org(org_id)
        assert len(receipt["entries"]) == 3

        # The chain verifies, and so does the persisted-row chain via the same routine.
        ok, failed_seq, reason = byte_receipts.verify_chain(receipt["entries"])
        assert ok is True, (failed_seq, reason)

        rows = (
            await session.execute(
                select(ByteReceiptEntry)
                .where(ByteReceiptEntry.org_id == org_id)
                .order_by(ByteReceiptEntry.seq.asc())
            )
        ).scalars().all()
        ok_rows, _, _ = byte_receipts.verify_chain(rows)
        assert ok_rows is True

        # The checkpoint envelope verifies under byte_attest for the right org and fails for another.
        envelope = receipt["checkpoint"]
        ok_env, env_reason = byte_attest.verify_for_org(org_id, envelope)
        assert ok_env is True, env_reason
        ok_wrong, _ = byte_attest.verify_for_org(org_id + 99991, envelope)
        assert ok_wrong is False

        # Totals match the entries exactly.
        payload = envelope["payload"]
        assert payload["head_hash"] == receipt["entries"][-1]["entry_hash"]
        assert payload["count"] == 3
        assert abs(payload["total_raw_usd"] - (0.10 + 0.20 + 0.05)) < 1e-9
        assert abs(payload["total_byte_usd"] - (0.04 + 0.05 + 0.06)) < 1e-9
        assert abs(payload["total_savings_usd"] - ((0.10 - 0.04) + (0.20 - 0.05) + (0.05 - 0.06))) < 1e-9
        assert payload["regressed_count"] == 1

        # The signed checkpoint payload totals equal a fresh aggregate over the receipt entries.
        sum_raw = sum(e["raw_cost_usd"] for e in receipt["entries"])
        sum_savings = sum(e["savings_usd"] for e in receipt["entries"])
        assert abs(payload["total_raw_usd"] - sum_raw) < 1e-9
        assert abs(payload["total_savings_usd"] - sum_savings) < 1e-9

        # Tampering a persisted entry then re-verifying the rendered chain fails at that seq.
        rows[1].savings_usd = 42.0
        tampered = [byte_receipts.entry_to_receipt_dict(r) for r in rows]
        ok_t, failed_t, reason_t = byte_receipts.verify_chain(tampered)
        assert ok_t is False
        assert failed_t == rows[1].seq
        assert reason_t == "BYTE_RECEIPT_ENTRY_TAMPERED"


def test_seal_checkpoint_and_verify_against_seeded_org() -> None:
    import asyncio

    asyncio.run(_run_seal_and_verify())


async def _run_append_idempotent() -> None:
    await init_db()
    async with SessionLocal() as session:
        org = Organization(name=f"Receipts-Idem {uuid4().hex[:8]}")
        session.add(org)
        await session.flush()
        org_id = org.id
        await _seed_requests(session, org_id, [(0.10, 0.04, "improved"), (0.20, 0.05, "improved")])

        first = await byte_receipts.append_entries_for_window(session, org_id)
        assert len(first) == 2
        # Re-running over the same window must not double-seal any request.
        second = await byte_receipts.append_entries_for_window(session, org_id)
        assert second == []
        assert await byte_receipts.chain_length(session, org_id) == 2

        # A new request extends (not rewrites) the chain.
        await _seed_requests(session, org_id, [(0.30, 0.07, "improved")])
        # _seed_requests uses index-based seconds; just append whatever is unsealed.
        third = await byte_receipts.append_entries_for_window(session, org_id)
        assert len(third) == 1
        rows = (
            await session.execute(
                select(ByteReceiptEntry).where(ByteReceiptEntry.org_id == org_id).order_by(ByteReceiptEntry.seq.asc())
            )
        ).scalars().all()
        ok, _, _ = byte_receipts.verify_chain(rows)
        assert ok is True
        # seqs are contiguous from 0 and each prev links to the prior hash.
        assert [r.seq for r in rows] == [0, 1, 2]


def test_append_entries_is_idempotent_and_extends() -> None:
    import asyncio

    asyncio.run(_run_append_idempotent())


# --------------------------------------------------------------------------------------
# Export endpoint: a well-formed signed receipt for a seeded org over real ByteRequest rows.
# --------------------------------------------------------------------------------------

def _signup(client: TestClient) -> dict[str, str]:
    suffix = uuid4().hex[:8]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"receipts-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Byte Receipts {suffix}"},
    )
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def _create_alias(client: TestClient, headers: dict[str, str], alias_name: str) -> None:
    endpoint = client.post(
        "/api/v1/endpoints",
        headers=headers,
        json={"label": f"endpoint-{alias_name}", "endpoint_url": "https://provider.byte.test/v1", "secret_key": "secret", "adapter_profile": "byte_compatible"},
    )
    assert endpoint.status_code == 200
    alias = client.post(
        "/api/v1/aliases",
        headers=headers,
        json={"endpoint_id": endpoint.json()["id"], "alias": alias_name, "model_ref": "private-model", "input_price_per_million": 0.2, "output_price_per_million": 0.6},
    )
    assert alias.status_code == 200


def test_receipts_export_endpoint_returns_signed_receipt(monkeypatch: Any) -> None:
    async def fake_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        messages = payload.get("messages") or []
        prompt_tokens = max(8, sum(len(str(item.get("content") or "").split()) for item in messages))
        return ByteNativeResult(
            content="Byte savings receipt seals an append-only chain over the real economic record.",
            usage={"prompt_tokens": prompt_tokens, "completion_tokens": 9},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", fake_complete)
    with TestClient(create_app()) as client:
        headers = _signup(client)
        alias_name = f"byte-receipts-{uuid4().hex[:8]}"
        _create_alias(client, headers, alias_name)
        key = client.post("/api/v1/keys", headers=headers, json={"name": "receipts"}).json()["key"]

        # Drive two real finalized requests so the chain has real economic rows.
        for prompt in ("First receipt request for the chain.", "Second receipt request for the chain."):
            resp = client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={"model": alias_name, "messages": [{"role": "user", "content": prompt}]},
            )
            assert resp.status_code == 200

        export = client.get("/api/v1/receipts/export", headers=headers)
        assert export.status_code == 200
        receipt = export.json()

        # Well-formed shape with the exact contract keys.
        assert set(receipt) == {"schema_version", "org_fingerprint", "checkpoint", "entries"}
        assert receipt["schema_version"] == byte_receipts.RECEIPT_SCHEMA_VERSION
        assert isinstance(receipt["org_fingerprint"], str) and len(receipt["org_fingerprint"]) == 16
        assert len(receipt["entries"]) >= 2

        checkpoint = receipt["checkpoint"]
        for field in ("schema_version", "payload", "payload_sha256", "signed_at", "key_fingerprint", "signature"):
            assert field in checkpoint, f"missing checkpoint field {field}"
        payload = checkpoint["payload"]
        for field in (
            "head_hash",
            "count",
            "window_start",
            "window_end",
            "total_raw_usd",
            "total_byte_usd",
            "total_savings_usd",
            "regressed_count",
        ):
            assert field in payload, f"missing payload field {field}"

        # Each entry carries the full contract shape. Live requests seal as v2 (the BCU-snapshot
        # segment), so an entry is the original 10-key body + entry_hash + schema_version, and a v2
        # entry ADDS the five BCU/proof keys. Assert exactly the per-version key set.
        v1_keys = {
            "seq",
            "request_id",
            "prev_hash",
            "entry_hash",
            "schema_version",
            "raw_cost_usd",
            "byte_cost_usd",
            "savings_usd",
            "dominance_status",
            "price_snapshot_id",
            "usage_source",
            "created_at",
        }
        v2_keys = v1_keys | {
            "bcu_fee_usd",
            "customer_bill_usd",
            "byte_supplier_cost_usd",
            "confidence_score",
            "baseline_policy_version",
        }
        for entry in receipt["entries"]:
            expected = v2_keys if str(entry.get("schema_version")) == byte_receipts.RECEIPT_SCHEMA_VERSION_V2 else v1_keys
            assert set(entry) == expected

        # The chain verifies and the head + count are internally consistent.
        ok, failed_seq, reason = byte_receipts.verify_chain(receipt["entries"])
        assert ok is True, (failed_seq, reason)
        assert payload["head_hash"] == receipt["entries"][-1]["entry_hash"]
        assert payload["count"] == len(receipt["entries"])

        # Re-exporting is idempotent on the chain length (no double-seal) and the head is stable.
        again = client.get("/api/v1/receipts/export", headers=headers).json()
        assert len(again["entries"]) == len(receipt["entries"])
        assert again["checkpoint"]["payload"]["head_hash"] == payload["head_hash"]

        # A malformed window is a 400, not a silent unfiltered receipt.
        bad = client.get("/api/v1/receipts/export", headers=headers, params={"window_start": "not-a-date"})
        assert bad.status_code == 400
