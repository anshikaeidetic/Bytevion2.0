from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import time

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
