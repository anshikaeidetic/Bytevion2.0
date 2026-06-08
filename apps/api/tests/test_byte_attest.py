from __future__ import annotations

import copy
import hashlib
import json
from typing import Any

from byte_api.byte_attest import (
    canonical_json,
    key_fingerprint_for_org,
    payload_digest,
    sign_for_org,
    verify_for_org,
)

_SIGNED_AT = "2026-06-08T00:00:00Z"
_PAYLOAD: dict[str, Any] = {
    "plan_hash": "abc123",
    "nodes": [{"id": "n1", "alias": "byte-fast"}, {"id": "n2", "alias": "byte-strong"}],
    "projected_cost_usd": 0.0123,
    "dominance_status": "improved",
}


def test_round_trip_verify_ok() -> None:
    envelope = sign_for_org(7, _PAYLOAD, schema_version="byte.plan.v1", signed_at=_SIGNED_AT)
    assert envelope["schema_version"] == "byte.plan.v1"
    assert envelope["signed_at"] == _SIGNED_AT
    assert envelope["payload"] == _PAYLOAD
    assert envelope["key_fingerprint"] == key_fingerprint_for_org(7)
    ok, reason = verify_for_org(7, envelope)
    assert ok is True
    assert reason == "ok"


def test_tampered_payload_fails() -> None:
    envelope = sign_for_org(7, _PAYLOAD, schema_version="byte.plan.v1", signed_at=_SIGNED_AT)
    tampered = copy.deepcopy(envelope)
    # Mutate the payload but keep the original digest + signature: verify must recompute and reject.
    tampered["payload"]["projected_cost_usd"] = 0.0001
    ok, reason = verify_for_org(7, tampered)
    assert ok is False
    assert reason == "BYTE_ATTEST_PAYLOAD_TAMPERED"


def test_tampered_signature_fails() -> None:
    envelope = sign_for_org(7, _PAYLOAD, schema_version="byte.plan.v1", signed_at=_SIGNED_AT)
    tampered = dict(envelope)
    tampered["signature"] = "0" * len(envelope["signature"])
    ok, reason = verify_for_org(7, tampered)
    assert ok is False
    assert reason == "BYTE_ATTEST_SIGNATURE_MISMATCH"


def test_wrong_org_fails() -> None:
    envelope = sign_for_org(7, _PAYLOAD, schema_version="byte.plan.v1", signed_at=_SIGNED_AT)
    # A different org holds a different per-org key, so neither the fingerprint nor the
    # signature lines up. Verification must reject regardless of which check trips first.
    ok, reason = verify_for_org(8, envelope)
    assert ok is False
    assert reason in {"BYTE_ATTEST_KEY_MISMATCH", "BYTE_ATTEST_SIGNATURE_MISMATCH"}

    # Even if an attacker strips the fingerprint, the org-keyed signature still fails.
    stripped = {k: v for k, v in envelope.items() if k != "key_fingerprint"}
    ok2, reason2 = verify_for_org(8, stripped)
    assert ok2 is False
    assert reason2 == "BYTE_ATTEST_SIGNATURE_MISMATCH"


def test_deterministic_payload_sha256_for_fixed_payload() -> None:
    # Canonical JSON is sorted-keys / no-whitespace, so key order in the source dict
    # does not change the digest. This is the exact contract a JS canonicalizer matches.
    reordered = {
        "dominance_status": "improved",
        "projected_cost_usd": 0.0123,
        "nodes": [{"alias": "byte-fast", "id": "n1"}, {"alias": "byte-strong", "id": "n2"}],
        "plan_hash": "abc123",
    }
    digest_a = payload_digest(_PAYLOAD)
    digest_b = payload_digest(reordered)
    assert digest_a == digest_b
    # Matches a hand-computed sha256 over the canonical bytes.
    expected = hashlib.sha256(json.dumps(_PAYLOAD, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    assert digest_a == expected
    # The envelope embeds exactly that digest.
    envelope = sign_for_org(3, _PAYLOAD, schema_version="byte.plan.v1", signed_at=_SIGNED_AT)
    assert envelope["payload_sha256"] == expected


def test_canonical_json_has_no_whitespace_and_sorted_keys() -> None:
    rendered = canonical_json({"b": 1, "a": {"d": 2, "c": 3}})
    assert rendered == '{"a":{"c":3,"d":2},"b":1}'


def test_key_fingerprint_is_sixteen_hex_chars() -> None:
    fingerprint = key_fingerprint_for_org(42)
    assert len(fingerprint) == 16
    assert all(ch in "0123456789abcdef" for ch in fingerprint)
    # Stable across calls and distinct across orgs.
    assert fingerprint == key_fingerprint_for_org(42)
    assert fingerprint != key_fingerprint_for_org(43)


def test_malformed_envelope_fails_cleanly() -> None:
    ok, reason = verify_for_org(1, {"schema_version": "x"})
    assert ok is False
    assert reason == "BYTE_ATTEST_NO_PAYLOAD"
    ok2, reason2 = verify_for_org(1, {"payload": {"a": 1}})
    assert ok2 is False
    assert reason2 == "BYTE_ATTEST_MALFORMED"
