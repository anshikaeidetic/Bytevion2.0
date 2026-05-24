from __future__ import annotations

import hashlib

from byte_api.crypto import (
    create_access_token,
    decode_access_token,
    decrypt_text,
    encrypt_text,
    hash_password,
    hash_secret,
    new_client_key,
    password_needs_rehash,
    verify_password,
)


def test_hash_password_uses_versioned_4_part_format() -> None:
    encoded = hash_password("Byte-correct-horse")
    scheme, iterations, salt, digest = encoded.split("$")
    assert scheme == "pbkdf2_sha256"
    assert int(iterations) >= 600_000
    assert len(salt) == 32
    assert len(digest) == 64


def test_verify_password_accepts_current_hash() -> None:
    encoded = hash_password("Byte-correct-horse")
    assert verify_password("Byte-correct-horse", encoded) is True
    assert verify_password("wrong", encoded) is False


def test_verify_password_accepts_legacy_3_part_hash() -> None:
    salt = "0123456789abcdef0123456789abcdef"
    digest = hashlib.pbkdf2_hmac("sha256", b"Byte-correct-horse", salt.encode(), 240_000).hex()
    legacy = f"pbkdf2_sha256${salt}${digest}"
    assert verify_password("Byte-correct-horse", legacy) is True
    assert verify_password("wrong", legacy) is False


def test_verify_password_rejects_malformed_input() -> None:
    assert verify_password("anything", "") is False
    assert verify_password("anything", "single") is False
    assert verify_password("anything", "two$parts") is False
    assert verify_password("anything", "bcrypt$salt$digest") is False
    assert verify_password("anything", "pbkdf2_sha256$notanumber$salt$digest") is False
    assert verify_password("anything", "bcrypt$240000$salt$digest") is False


def test_password_needs_rehash_flags_legacy_and_keeps_current() -> None:
    current = hash_password("byte")
    assert password_needs_rehash(current) is False
    legacy_salt = "deadbeefdeadbeefdeadbeefdeadbeef"
    legacy_digest = hashlib.pbkdf2_hmac("sha256", b"byte", legacy_salt.encode(), 240_000).hex()
    assert password_needs_rehash(f"pbkdf2_sha256${legacy_salt}${legacy_digest}") is True
    assert password_needs_rehash("not-a-hash") is True
    assert password_needs_rehash("pbkdf2_sha256$notanumber$salt$digest") is True
    assert password_needs_rehash("scrypt$600000$salt$digest") is True


def test_access_token_round_trip_and_rejects_garbage() -> None:
    encoded = create_access_token({"sub": "user-1", "org_id": 7, "role": "owner"}, 60)
    claims = decode_access_token(encoded)
    assert claims is not None
    assert claims["sub"] == "user-1"
    assert claims["org_id"] == 7
    assert claims["role"] == "owner"
    assert isinstance(claims["exp"], int)
    assert decode_access_token("not.a.jwt") is None
    assert decode_access_token(encoded + "tampered") is None


def test_access_token_rejects_expired() -> None:
    expired = create_access_token({"sub": "user-1"}, -10)
    assert decode_access_token(expired) is None


def test_encrypt_round_trip_and_tampered_ciphertext() -> None:
    cipher = encrypt_text("private-byte-secret")
    assert cipher != "private-byte-secret"
    assert decrypt_text(cipher) == "private-byte-secret"
    # truncating breaks the fernet hmac irrespective of base64 leniency
    truncated = cipher[:-12]
    try:
        decrypt_text(truncated)
    except ValueError as exc:
        assert str(exc) == "BYTE_DECRYPTION_FAILED"
    else:
        raise AssertionError("BYTE_DECRYPTION_FAILED should have been raised")


def test_new_client_key_uses_expected_prefix() -> None:
    raw = new_client_key()
    assert raw.startswith("byte_sk_live_")
    assert len(raw) > len("byte_sk_live_") + 16


def test_hash_secret_is_sha256_hex() -> None:
    digest = hash_secret("byte-value")
    assert len(digest) == 64
    assert int(digest, 16) >= 0
