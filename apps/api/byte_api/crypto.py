from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time

from cryptography.fernet import Fernet, InvalidToken

from .config import get_settings

_JWT_ALGORITHM = "HS256"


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


def new_client_key() -> str:
    return "byte_sk_live_" + secrets.token_urlsafe(32)


def hash_client_key(value: str) -> str:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    return digest


def hash_secret(value: str) -> str:
    return hash_client_key(value)


def secure_equal(left: str, right: str) -> bool:
    return hmac.compare_digest(left, right)


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 240_000).hex()
    return f"pbkdf2_sha256${salt}${digest}"


def verify_password(password: str, encoded: str) -> bool:
    try:
        scheme, salt, digest = encoded.split("$", 2)
    except ValueError:
        return False
    if scheme != "pbkdf2_sha256":
        return False
    candidate = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 240_000).hex()
    return secure_equal(candidate, digest)


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _unb64url(value: str) -> bytes:
    padded = value + "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii"))


def create_access_token(payload: dict[str, object], expires_in_seconds: int) -> str:
    header = {"alg": _JWT_ALGORITHM, "typ": "JWT"}
    claims = {**payload, "exp": int(time.time()) + expires_in_seconds}
    signing_input = f"{_b64url(json.dumps(header, separators=(',', ':')).encode('utf-8'))}.{_b64url(json.dumps(claims, separators=(',', ':')).encode('utf-8'))}"
    signature = hmac.new(get_settings().secret.encode("utf-8"), signing_input.encode("ascii"), hashlib.sha256).digest()
    return f"{signing_input}.{_b64url(signature)}"


def decode_access_token(token: str) -> dict[str, object] | None:
    try:
        header_b64, claims_b64, signature_b64 = token.split(".", 2)
        header = json.loads(_unb64url(header_b64).decode("utf-8"))
        if not isinstance(header, dict) or header.get("alg") != _JWT_ALGORITHM:
            return None
        signing_input = f"{header_b64}.{claims_b64}"
        expected = hmac.new(get_settings().secret.encode("utf-8"), signing_input.encode("ascii"), hashlib.sha256).digest()
        if not secure_equal(_b64url(expected), signature_b64):
            return None
        claims = json.loads(_unb64url(claims_b64).decode("utf-8"))
        if int(claims.get("exp") or 0) < int(time.time()):
            return None
        return claims if isinstance(claims, dict) else None
    except Exception:
        return None
