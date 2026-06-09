"""Byte Attestation envelope (K1).

A small, dependency-light signing core that lets Byte stamp a portable, tamper-
evident envelope over an arbitrary payload (a plan, a receipt checkpoint, an
explain forensic). The envelope is verifiable OFFLINE by a CLI that derives the
same per-org key, with no server round-trip.

Envelope shape (the BACKEND producer and the CLI verifier MUST agree byte-for-byte)::

    {
        "schema_version": "<string>",
        "payload": <the dict/obj>,
        "payload_sha256": "<sha256-hex of canonical JSON of payload>",
        "signed_at": "<ISO-8601 string>",
        "key_fingerprint": "<first 16 hex chars of sha256(per-org key)>",
        "signature": "<HMAC-SHA256 hex over the payload_sha256 string>",
    }

Canonical JSON is ``json.dumps(payload, sort_keys=True, separators=(",", ":"))``
encoded as UTF-8. A JS canonicalizer that emits sorted keys with no whitespace
(``JSON.stringify`` over a recursively key-sorted object) produces the identical
bytes, so ``payload_sha256`` matches on both sides.

The signature covers the ``payload_sha256`` hex STRING (not the raw payload),
which keeps the signed message a fixed-size, canonical token and lets a verifier
re-derive it from the payload alone. Verification recomputes both the hash and
the signature and compares each in constant time.

Algorithm v1 is HMAC-SHA256 with a shared per-org key (the same key both sides
hold). The module is structured so an asymmetric variant (Ed25519 with a
published public key, the real third-party-verifiable moat) can be added as
``alg="ed25519"`` without changing the envelope shape or the canonicalization.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Mapping
from typing import Any

from .config import get_settings
from .crypto import secure_equal

# v1 signing algorithm. Bump / branch when an Ed25519 variant lands; the envelope
# shape and canonicalization stay identical so old envelopes keep verifying.
ATTEST_ALG_HMAC_SHA256 = "hmac-sha256"

# Number of hex chars of sha256(per-org key) surfaced as the public key fingerprint.
_FINGERPRINT_HEX_CHARS = 16


def canonical_json(payload: Any) -> str:
    """Canonical JSON string: sorted keys, no whitespace.

    Mirrors ``JSON.stringify`` over a recursively key-sorted object so the
    backend and a JS verifier hash identical bytes.
    """
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def payload_digest(payload: Any) -> str:
    """sha256 hex of the canonical JSON of ``payload`` (deterministic)."""
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _hmac_key_for_org(org_id: int) -> bytes:
    """Per-org HMAC key, isolated per tenant.

    Reuses the same derivation pattern as ``crypto._fernet_for_org`` (a domain-
    separated HMAC-SHA256 over ``BYTE_SECRET``) so one org's attestation key
    never spans tenants and cannot be confused with the at-rest Fernet key.
    """
    return hmac.new(
        get_settings().secret.encode("utf-8"),
        f"byte-attest-org-{int(org_id)}".encode(),
        hashlib.sha256,
    ).digest()


def key_fingerprint_for_org(org_id: int) -> str:
    """First 16 hex chars of sha256(per-org key) — a stable, non-secret key id."""
    return hashlib.sha256(_hmac_key_for_org(org_id)).hexdigest()[:_FINGERPRINT_HEX_CHARS]


def verify_key_material_for_org(org_id: int) -> dict[str, str]:
    """The per-org verify material an authenticated caller needs to verify Byte
    envelopes OFFLINE: the raw HMAC key (hex) plus its fingerprint.

    The signing/verify algorithm is symmetric HMAC-SHA256 (the verifier holds
    the same key the signer does), so the CLI's default verify path needs the
    actual per-org key -- not the gateway API key, which is unrelated and was
    the root cause of the "key fingerprint mismatch" on a fresh receipt/proof.
    The key is returned hex-encoded because the raw digest bytes are not valid
    UTF-8/JSON; a verifier hex-decodes it back to the exact bytes this module
    HMACs with, so the recomputed signature and fingerprint match byte-for-byte.

    This is per-org secret material: it is only ever returned over an
    authenticated, org-scoped request (never anonymously), and the gateway sets
    Cache-Control: no-store on it like every other /api/* response.
    """
    return {
        "key_hex": _hmac_key_for_org(org_id).hex(),
        "fingerprint": key_fingerprint_for_org(org_id),
        "alg": ATTEST_ALG_HMAC_SHA256,
    }


def _sign_digest(org_id: int, digest_hex: str) -> str:
    """HMAC-SHA256 hex over the ``payload_sha256`` hex string using the per-org key."""
    return hmac.new(_hmac_key_for_org(org_id), digest_hex.encode("utf-8"), hashlib.sha256).hexdigest()


def sign_for_org(org_id: int, payload: Any, schema_version: str, signed_at: str) -> dict[str, Any]:
    """Build a signed Byte Attestation envelope for ``payload`` under ``org_id``.

    ``signed_at`` is supplied by the caller (an ISO-8601 string); this module
    never calls ``now()`` so signing stays pure and reproducible in tests.
    """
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
    """Verify an envelope against ``org_id``. Returns ``(ok, reason)``.

    Recomputes ``payload_sha256`` from the embedded payload and the signature
    from that digest, then constant-time compares both against the envelope.
    ``reason`` is ``"ok"`` on success or a stable machine code on failure.
    """
    if not isinstance(envelope, Mapping):
        return False, "BYTE_ATTEST_MALFORMED"
    if "payload" not in envelope:
        return False, "BYTE_ATTEST_NO_PAYLOAD"

    claimed_digest = envelope.get("payload_sha256")
    claimed_signature = envelope.get("signature")
    if not isinstance(claimed_digest, str) or not isinstance(claimed_signature, str):
        return False, "BYTE_ATTEST_MALFORMED"

    expected_fingerprint = key_fingerprint_for_org(org_id)
    claimed_fingerprint = envelope.get("key_fingerprint")
    if isinstance(claimed_fingerprint, str) and not secure_equal(claimed_fingerprint, expected_fingerprint):
        # Wrong org / wrong key: fail fast without leaking which check tripped.
        return False, "BYTE_ATTEST_KEY_MISMATCH"

    expected_digest = payload_digest(envelope["payload"])
    if not secure_equal(claimed_digest, expected_digest):
        return False, "BYTE_ATTEST_PAYLOAD_TAMPERED"

    expected_signature = _sign_digest(org_id, expected_digest)
    if not secure_equal(claimed_signature, expected_signature):
        return False, "BYTE_ATTEST_SIGNATURE_MISMATCH"

    return True, "ok"
