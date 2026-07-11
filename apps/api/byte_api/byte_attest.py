"""Byte attestation envelopes for internal proof artifacts."""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Mapping
from typing import Any

from .config import get_settings
from .crypto import secure_equal

ATTEST_ALG_HMAC_SHA256 = "hmac-sha256"
_FINGERPRINT_HEX_CHARS = 16


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def payload_digest(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode()).hexdigest()


def _hmac_key_for_org(org_id: int) -> bytes:
    return hmac.new(
        get_settings().secret.encode(),
        f"byte-attest-org-{int(org_id)}".encode(),
        hashlib.sha256,
    ).digest()


def key_fingerprint_for_org(org_id: int) -> str:
    return hashlib.sha256(_hmac_key_for_org(org_id)).hexdigest()[:_FINGERPRINT_HEX_CHARS]


def _sign_digest(org_id: int, digest_hex: str) -> str:
    return hmac.new(
        _hmac_key_for_org(org_id),
        digest_hex.encode(),
        hashlib.sha256,
    ).hexdigest()


def sign_for_org(
    org_id: int,
    payload: Any,
    schema_version: str,
    signed_at: str,
) -> dict[str, Any]:
    digest_hex = payload_digest(payload)
    return {
        "schema_version": str(schema_version),
        "payload": payload,
        "payload_sha256": digest_hex,
        "signed_at": str(signed_at),
        "key_fingerprint": key_fingerprint_for_org(org_id),
        "signature": _sign_digest(org_id, digest_hex),
    }


def verify_for_org(org_id: int, envelope: Mapping[str, Any]) -> tuple[bool, str]:
    if not isinstance(envelope, Mapping):
        return False, "BYTE_ATTEST_MALFORMED"
    if "payload" not in envelope:
        return False, "BYTE_ATTEST_NO_PAYLOAD"
    claimed_digest = envelope.get("payload_sha256")
    claimed_signature = envelope.get("signature")
    if not isinstance(claimed_digest, str) or not isinstance(claimed_signature, str):
        return False, "BYTE_ATTEST_MALFORMED"
    claimed_fingerprint = envelope.get("key_fingerprint")
    expected_fingerprint = key_fingerprint_for_org(org_id)
    if isinstance(claimed_fingerprint, str) and not secure_equal(
        claimed_fingerprint,
        expected_fingerprint,
    ):
        return False, "BYTE_ATTEST_KEY_MISMATCH"
    expected_digest = payload_digest(envelope["payload"])
    if not secure_equal(claimed_digest, expected_digest):
        return False, "BYTE_ATTEST_PAYLOAD_TAMPERED"
    if not secure_equal(claimed_signature, _sign_digest(org_id, expected_digest)):
        return False, "BYTE_ATTEST_SIGNATURE_MISMATCH"
    return True, "ok"
