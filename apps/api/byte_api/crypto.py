from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import secrets
import struct
import time
from urllib.parse import quote, urlencode

import jwt
from cryptography.fernet import Fernet, InvalidToken

from .config import get_settings

_JWT_ALGORITHM = "HS256"
_PBKDF2_ITERATIONS = 600_000
_PBKDF2_LEGACY_ITERATIONS = 240_000


def _fernet() -> Fernet:
    raw = hashlib.sha256(get_settings().secret.encode("utf-8")).digest()
    return Fernet(base64.urlsafe_b64encode(raw))


def encrypt_text(value: str) -> str:
    return _fernet().encrypt(value.encode("utf-8")).decode("utf-8")


def decrypt_text(value: str) -> str:
    try:
        return _fernet().decrypt(value.encode("utf-8")).decode("utf-8")
    except InvalidToken as exc:
        raise ValueError("BYTE_DECRYPTION_FAILED") from exc


def _fernet_for_org(org_id: int) -> Fernet:
    # Per-tenant key: HMAC-SHA256(BYTE_SECRET, "byte-org-<id>"). Isolates one org's
    # at-rest data (e.g. chat content / PHI) so a single derived key never spans tenants.
    raw = hmac.new(get_settings().secret.encode("utf-8"), f"byte-org-{int(org_id)}".encode(), hashlib.sha256).digest()
    return Fernet(base64.urlsafe_b64encode(raw))


def encrypt_text_for_org(value: str, org_id: int) -> str:
    return _fernet_for_org(org_id).encrypt(value.encode("utf-8")).decode("utf-8")


def decrypt_text_for_org(value: str, org_id: int) -> str:
    try:
        return _fernet_for_org(org_id).decrypt(value.encode("utf-8")).decode("utf-8")
    except InvalidToken as exc:
        raise ValueError("BYTE_DECRYPTION_FAILED") from exc


def new_client_key() -> str:
    return "byte_sk_live_" + secrets.token_urlsafe(32)


def hash_client_key(value: str) -> str:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    return digest


def hash_secret(value: str) -> str:
    return hash_client_key(value)


_USER_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def new_cli_token() -> str:
    return "byte_cli_" + secrets.token_urlsafe(32)


def new_device_code() -> str:
    return "byte_dc_" + secrets.token_urlsafe(32)


def new_user_code() -> str:
    raw = "".join(secrets.choice(_USER_CODE_ALPHABET) for _ in range(8))
    return f"{raw[:4]}-{raw[4:]}"


def secure_equal(left: str, right: str) -> bool:
    return hmac.compare_digest(left, right)


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), _PBKDF2_ITERATIONS).hex()
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt}${digest}"


def verify_password(password: str, encoded: str) -> bool:
    parts = encoded.split("$")
    if len(parts) == 4:
        scheme, iterations_raw, salt, digest = parts
        if scheme != "pbkdf2_sha256":
            return False
        try:
            iterations = int(iterations_raw)
        except ValueError:
            return False
    elif len(parts) == 3:
        scheme, salt, digest = parts
        if scheme != "pbkdf2_sha256":
            return False
        iterations = _PBKDF2_LEGACY_ITERATIONS
    else:
        return False
    candidate = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), iterations).hex()
    return secure_equal(candidate, digest)


_TIMING_EQUALIZER_HASH: str | None = None


def equalize_password_timing(password: str) -> None:
    """Burn the same PBKDF2 work as a real verification and discard the result.

    The missing-account login path must cost the same as a wrong-password one: skipping the
    hash made the 401 an order of magnitude faster for unknown emails, a timing oracle that
    revealed which addresses have accounts. The throwaway hash is computed once per process
    (same iteration count as live hashes) and verified against here, so both 401 paths do
    identical work and return the identical body."""
    global _TIMING_EQUALIZER_HASH
    if _TIMING_EQUALIZER_HASH is None:
        _TIMING_EQUALIZER_HASH = hash_password("byte-timing-equalizer")
    verify_password(password, _TIMING_EQUALIZER_HASH)


def password_needs_rehash(encoded: str) -> bool:
    parts = encoded.split("$")
    if len(parts) != 4 or parts[0] != "pbkdf2_sha256":
        return True
    try:
        return int(parts[1]) < _PBKDF2_ITERATIONS
    except ValueError:
        return True


def create_access_token(payload: dict[str, object], expires_in_seconds: int) -> str:
    claims = {**payload, "exp": int(time.time()) + expires_in_seconds}
    return jwt.encode(claims, get_settings().secret, algorithm=_JWT_ALGORITHM)


def decode_access_token(token: str) -> dict[str, object] | None:
    try:
        claims = jwt.decode(token, get_settings().secret, algorithms=[_JWT_ALGORITHM])
    except jwt.PyJWTError:
        return None
    return claims if isinstance(claims, dict) else None


# --- TOTP multi-factor (RFC 6238, SHA1/6-digit/30s) — implemented in-house so we add no
# third-party dependency and the secret never leaves Byte's process. ---
_TOTP_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567"
_TOTP_STEP_SECONDS = 30
_TOTP_DIGITS = 6


def new_totp_secret(length: int = 32) -> str:
    return "".join(secrets.choice(_TOTP_ALPHABET) for _ in range(length))


def _b32_key(secret: str) -> bytes:
    cleaned = (secret or "").strip().replace(" ", "").upper()
    cleaned += "=" * ((8 - len(cleaned) % 8) % 8)
    return base64.b32decode(cleaned)


def _hotp(key: bytes, counter: int) -> str:
    digest = hmac.new(key, struct.pack(">Q", counter), hashlib.sha1).digest()
    offset = digest[-1] & 0x0F
    binary = (
        ((digest[offset] & 0x7F) << 24)
        | (digest[offset + 1] << 16)
        | (digest[offset + 2] << 8)
        | digest[offset + 3]
    )
    return str(binary % (10**_TOTP_DIGITS)).zfill(_TOTP_DIGITS)


def totp_now(secret: str, *, timestamp: int | None = None) -> str:
    moment = int(timestamp if timestamp is not None else time.time())
    return _hotp(_b32_key(secret), moment // _TOTP_STEP_SECONDS)


def totp_verify(secret: str, code: str, *, timestamp: int | None = None, window: int = 1) -> bool:
    cleaned = "".join(ch for ch in (code or "") if ch.isdigit())
    if not secret or len(cleaned) != _TOTP_DIGITS:
        return False
    try:
        key = _b32_key(secret)
    except (ValueError, binascii.Error):
        return False
    base = int(timestamp if timestamp is not None else time.time()) // _TOTP_STEP_SECONDS
    return any(secure_equal(_hotp(key, base + drift), cleaned) for drift in range(-window, window + 1))


def totp_provisioning_uri(secret: str, *, account: str, issuer: str) -> str:
    label = quote(f"{issuer}:{account}", safe="")
    params = urlencode({"secret": secret, "issuer": issuer, "digits": _TOTP_DIGITS, "period": _TOTP_STEP_SECONDS, "algorithm": "SHA1"})
    return f"otpauth://totp/{label}?{params}"
