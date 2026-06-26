"""Focused coverage for byte_api.auth: device-authorization flow, CLI/refresh
tokens, the bearer/JWT auth dependencies, RBAC helpers, and the Google sign-in
helpers (httpx mocked). Login/signup/RBAC-route/MFA/google-reuse paths are
already covered by test_v32_auth_compliance.py and test_product_api.py and are
deliberately not duplicated here."""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import byte_api.auth as auth
from byte_api.config import get_settings
from byte_api.crypto import (
    create_access_token,
    hash_secret,
    new_cli_token,
    new_device_code,
)
from byte_api.db import SessionLocal, engine, init_db
from byte_api.models import (
    Base,
    ByteCliToken,
    ByteDeviceAuthorization,
    ByteRefreshToken,
    ByteUser,
    Organization,
)
from fastapi import HTTPException
from sqlalchemy import select

ROOT = Path(__file__).resolve().parents[3]


async def _init_schema() -> None:
    await init_db()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


# Create the sqlite schema once, at import time (after conftest has set the
# temp BYTE_DATABASE_URL). Pure-async tests below seed/query directly.
asyncio.run(_init_schema())


def _ensure_db() -> None:  # retained as a readable no-op marker at call sites
    return None


async def _seed_user(role: str = "owner") -> tuple[str, int]:
    async with SessionLocal() as session:
        org = Organization(name=f"cov-{uuid4().hex[:8]}", slug=f"cov-{uuid4().hex[:8]}")
        session.add(org)
        await session.flush()
        user = ByteUser(
            id=str(uuid4()),
            org_id=org.id,
            email=f"cov-{uuid4().hex[:8]}@byte.local",
            password_hash="x",
            role=role,
        )
        session.add(user)
        await session.commit()
        return user.id, int(org.id)


async def _get_user(user_id: str) -> ByteUser:
    async with SessionLocal() as session:
        user = await session.get(ByteUser, user_id)
        assert user is not None
        return user


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict[str, object]) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict[str, object]:
        return self._payload


class _FakeAsyncClient:
    """Drop-in for httpx.AsyncClient used as an async context manager."""

    scripted: _FakeResponse | None = None
    last_post: dict[str, object] | None = None
    last_get: dict[str, object] | None = None

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        pass

    async def __aenter__(self) -> _FakeAsyncClient:
        return self

    async def __aexit__(self, *_args: object) -> None:
        return None

    async def post(self, url: str, **kwargs: object) -> _FakeResponse:
        type(self).last_post = {"url": url, **kwargs}
        assert type(self).scripted is not None
        return type(self).scripted

    async def get(self, url: str, **kwargs: object) -> _FakeResponse:
        type(self).last_get = {"url": url, **kwargs}
        assert type(self).scripted is not None
        return type(self).scripted


# --- _normalize_user_code ----------------------------------------------------


def test_normalize_user_code_variants() -> None:
    assert auth._normalize_user_code("abcd1234") == "ABCD-1234"
    assert auth._normalize_user_code("ab-cd 12.34") == "ABCD-1234"
    assert auth._normalize_user_code("") == ""
    assert auth._normalize_user_code("ABC") == "ABC"
    assert auth._normalize_user_code(None) == ""  # type: ignore[arg-type]


# --- _request_meta -----------------------------------------------------------


def test_request_meta_none_and_headers() -> None:
    assert auth._request_meta(None) == ("", "")
    request = SimpleNamespace(
        client=SimpleNamespace(host="10.0.0.1"),
        headers={"user-agent": "Byte-CLI/1.0"},
    )
    ip, agent = auth._request_meta(request)
    assert ip == "10.0.0.1"
    assert agent == "Byte-CLI/1.0"


def test_request_meta_headers_attribute_error() -> None:
    # headers without a .get attribute -> AttributeError branch -> "".
    request = SimpleNamespace(client=SimpleNamespace(host="9.9.9.9"), headers=object())
    ip, agent = auth._request_meta(request)
    assert ip == "9.9.9.9"
    assert agent == ""


# --- issue_refresh_token / refresh_access_token / revoke_refresh_token -------


def test_refresh_token_lifecycle() -> None:
    user_id, _ = asyncio.run(_seed_user())

    async def _run() -> None:
        user = await _get_user(user_id)
        request = SimpleNamespace(
            client=SimpleNamespace(host="1.2.3.4"),
            headers={"user-agent": "agent"},
        )
        async with SessionLocal() as session:
            raw = await auth.issue_refresh_token(session, user, request=request, client_name="cli")
        assert raw.startswith("byte_rt_")
        async with SessionLocal() as session:
            refreshed = await auth.refresh_access_token(session, raw)
        assert refreshed.id == user_id
        async with SessionLocal() as session:
            await auth.revoke_refresh_token(session, raw)
        async with SessionLocal() as session:
            try:
                await auth.refresh_access_token(session, raw)
                raise AssertionError("revoked token must not refresh")
            except ValueError as exc:
                assert str(exc) == "BYTE_REFRESH_INVALID"

    asyncio.run(_run())


def test_refresh_access_token_missing_token() -> None:
    async def _run() -> None:
        async with SessionLocal() as session:
            try:
                await auth.refresh_access_token(session, None)
                raise AssertionError
            except ValueError as exc:
                assert str(exc) == "BYTE_REFRESH_REQUIRED"

    asyncio.run(_run())


def test_refresh_access_token_unknown_token() -> None:
    async def _run() -> None:
        async with SessionLocal() as session:
            try:
                await auth.refresh_access_token(session, "byte_rt_does_not_exist")
                raise AssertionError
            except ValueError as exc:
                assert str(exc) == "BYTE_REFRESH_INVALID"

    asyncio.run(_run())


def test_refresh_access_token_expired() -> None:
    user_id, org_id = asyncio.run(_seed_user())
    raw = f"byte_rt_{uuid4().hex}"

    async def _run() -> None:
        async with SessionLocal() as session:
            session.add(
                ByteRefreshToken(
                    id=str(uuid4()),
                    org_id=org_id,
                    user_id=user_id,
                    token_hash=hash_secret(raw),
                    expires_at=datetime.now(UTC) - timedelta(days=1),
                )
            )
            await session.commit()
        async with SessionLocal() as session:
            try:
                await auth.refresh_access_token(session, raw)
                raise AssertionError
            except ValueError as exc:
                assert str(exc) == "BYTE_REFRESH_INVALID"

    asyncio.run(_run())


def test_refresh_access_token_user_missing() -> None:
    org_id = asyncio.run(_seed_user())[1]
    raw = f"byte_rt_{uuid4().hex}"

    async def _run() -> None:
        async with SessionLocal() as session:
            session.add(
                ByteRefreshToken(
                    id=str(uuid4()),
                    org_id=org_id,
                    user_id="missing-user-id",
                    token_hash=hash_secret(raw),
                    expires_at=datetime.now(UTC) + timedelta(days=1),
                )
            )
            await session.commit()
        async with SessionLocal() as session:
            try:
                await auth.refresh_access_token(session, raw)
                raise AssertionError
            except ValueError as exc:
                assert str(exc) == "BYTE_USER_MISSING"

    asyncio.run(_run())


def test_revoke_refresh_token_noop_paths() -> None:
    async def _run() -> None:
        async with SessionLocal() as session:
            await auth.revoke_refresh_token(session, None)
            await auth.revoke_refresh_token(session, "byte_rt_not_present")

    asyncio.run(_run())


# --- issue_cli_token / cli_token_user ----------------------------------------


def test_issue_cli_token_and_lookup() -> None:
    user_id, _ = asyncio.run(_seed_user())

    async def _run() -> str:
        user = await _get_user(user_id)
        async with SessionLocal() as session:
            raw, record = await auth.issue_cli_token(session, user=user, client_name="abc")
        assert raw.startswith("byte_cli_")
        assert record.expires_at is not None
        async with SessionLocal() as session:
            current = await auth.cli_token_user(session, f"  {raw}  ")
        assert current is not None
        assert current.id == user_id
        return raw

    asyncio.run(_run())


def test_issue_cli_token_ci_scope_has_no_expiry() -> None:
    user_id, _ = asyncio.run(_seed_user())

    async def _run() -> None:
        user = await _get_user(user_id)
        async with SessionLocal() as session:
            _, record = await auth.issue_cli_token(session, user=user, scope="ci", name="")
        assert record.expires_at is None
        assert record.scope == "ci"
        assert record.name == "CLI"

    asyncio.run(_run())


def test_cli_token_user_unknown_returns_none() -> None:
    async def _run() -> None:
        async with SessionLocal() as session:
            assert await auth.cli_token_user(session, new_cli_token()) is None

    asyncio.run(_run())


def test_cli_token_user_expired_returns_none() -> None:
    user_id, org_id = asyncio.run(_seed_user())
    raw = new_cli_token()

    async def _run() -> None:
        async with SessionLocal() as session:
            session.add(
                ByteCliToken(
                    id=str(uuid4()),
                    org_id=org_id,
                    user_id=user_id,
                    token_hash=hash_secret(raw),
                    token_prefix=raw[:24],
                    expires_at=datetime.now(UTC) - timedelta(days=1),
                )
            )
            await session.commit()
        async with SessionLocal() as session:
            assert await auth.cli_token_user(session, raw) is None

    asyncio.run(_run())


def test_cli_token_user_orphaned_user_returns_none() -> None:
    org_id = asyncio.run(_seed_user())[1]
    raw = new_cli_token()

    async def _run() -> None:
        async with SessionLocal() as session:
            session.add(
                ByteCliToken(
                    id=str(uuid4()),
                    org_id=org_id,
                    user_id="ghost-user",
                    token_hash=hash_secret(raw),
                    token_prefix=raw[:24],
                    expires_at=None,
                )
            )
            await session.commit()
        async with SessionLocal() as session:
            assert await auth.cli_token_user(session, raw) is None

    asyncio.run(_run())


# --- device authorization: start / approve / poll / info ---------------------


def test_start_device_authorization_shape() -> None:
    _ensure_db()
    settings = get_settings()
    settings.web_app_url = "https://app.byte.test/"

    async def _run() -> auth.DeviceStart:
        async with SessionLocal() as session:
            return await auth.start_device_authorization(session, client_name="byte-cli")

    started = asyncio.run(_run())
    assert started.device_code.startswith("byte_dc_")
    assert started.interval == auth.DEVICE_POLL_INTERVAL_SECONDS
    assert started.expires_in == auth.DEVICE_CODE_TTL_MINUTES * 60
    assert started.verification_uri == "https://app.byte.test/onboarding"
    assert started.verification_uri_complete.endswith(f"?user_code={started.user_code}")


def test_poll_device_authorization_missing_and_unknown() -> None:
    _ensure_db()

    async def _run() -> None:
        async with SessionLocal() as session:
            status, payload = await auth.poll_device_authorization(session, None)
            assert status == "expired_token" and payload is None
            status, payload = await auth.poll_device_authorization(session, "byte_dc_unknown")
            assert status == "expired_token" and payload is None

    asyncio.run(_run())


def test_poll_device_authorization_pending_then_slow_down() -> None:
    _ensure_db()

    async def _run() -> None:
        device_code = new_device_code()
        async with SessionLocal() as session:
            session.add(
                ByteDeviceAuthorization(
                    id=str(uuid4()),
                    device_code_hash=hash_secret(device_code),
                    user_code="AAAA-1111",
                    status="pending",
                    interval_seconds=5,
                    expires_at=datetime.now(UTC) + timedelta(minutes=5),
                )
            )
            await session.commit()
        async with SessionLocal() as session:
            status, _ = await auth.poll_device_authorization(session, device_code)
            assert status == "authorization_pending"
        # Immediate re-poll is faster than the interval -> slow_down + interval bump.
        async with SessionLocal() as session:
            status, _ = await auth.poll_device_authorization(session, device_code)
            assert status == "slow_down"
        async with SessionLocal() as session:
            result = await session.execute(
                select(ByteDeviceAuthorization).where(
                    ByteDeviceAuthorization.device_code_hash == hash_secret(device_code)
                )
            )
            row = result.scalar_one()
            assert row.interval_seconds == 10

    asyncio.run(_run())


def test_poll_device_authorization_denied() -> None:
    _ensure_db()

    async def _run() -> None:
        device_code = new_device_code()
        async with SessionLocal() as session:
            session.add(
                ByteDeviceAuthorization(
                    id=str(uuid4()),
                    device_code_hash=hash_secret(device_code),
                    user_code="DENY-0000",
                    status="denied",
                    expires_at=datetime.now(UTC) + timedelta(minutes=5),
                )
            )
            await session.commit()
        async with SessionLocal() as session:
            status, payload = await auth.poll_device_authorization(session, device_code)
            assert status == "access_denied" and payload is None

    asyncio.run(_run())


def test_poll_device_authorization_expired_sets_status() -> None:
    _ensure_db()

    async def _run() -> None:
        device_code = new_device_code()
        async with SessionLocal() as session:
            session.add(
                ByteDeviceAuthorization(
                    id=str(uuid4()),
                    device_code_hash=hash_secret(device_code),
                    user_code="EXPR-0000",
                    status="pending",
                    expires_at=datetime.now(UTC) - timedelta(minutes=1),
                )
            )
            await session.commit()
        async with SessionLocal() as session:
            status, payload = await auth.poll_device_authorization(session, device_code)
            assert status == "expired_token" and payload is None
        async with SessionLocal() as session:
            result = await session.execute(
                select(ByteDeviceAuthorization).where(
                    ByteDeviceAuthorization.device_code_hash == hash_secret(device_code)
                )
            )
            assert result.scalar_one().status == "expired"

    asyncio.run(_run())


def test_poll_device_authorization_unexpected_status_returns_expired() -> None:
    _ensure_db()

    async def _run() -> None:
        device_code = new_device_code()
        async with SessionLocal() as session:
            session.add(
                ByteDeviceAuthorization(
                    id=str(uuid4()),
                    device_code_hash=hash_secret(device_code),
                    user_code="CONS-0000",
                    status="consumed",
                    expires_at=datetime.now(UTC) + timedelta(minutes=5),
                )
            )
            await session.commit()
        async with SessionLocal() as session:
            status, payload = await auth.poll_device_authorization(session, device_code)
            assert status == "expired_token" and payload is None

    asyncio.run(_run())


def test_poll_device_authorization_approved_orphan_expires() -> None:
    _ensure_db()

    async def _run() -> None:
        device_code = new_device_code()
        async with SessionLocal() as session:
            session.add(
                ByteDeviceAuthorization(
                    id=str(uuid4()),
                    device_code_hash=hash_secret(device_code),
                    user_code="ORPH-0000",
                    status="approved",
                    org_id=None,
                    user_id=None,
                    expires_at=datetime.now(UTC) + timedelta(minutes=5),
                )
            )
            await session.commit()
        async with SessionLocal() as session:
            status, payload = await auth.poll_device_authorization(session, device_code)
            assert status == "expired_token" and payload is None

    asyncio.run(_run())


def test_device_authorization_full_approve_and_consume() -> None:
    _ensure_db()
    user_id, org_id = asyncio.run(_seed_user())

    async def _run() -> None:
        async with SessionLocal() as session:
            started = await auth.start_device_authorization(session, client_name="device-cli")
        # info before approval reports pending.
        async with SessionLocal() as session:
            info = await auth.device_authorization_info(session, started.user_code)
            assert info is not None
            assert info["status"] == "pending"
            assert info["client_name"] == "device-cli"
        # approve via the (lower-cased, dash-stripped) user code path.
        async with SessionLocal() as session:
            current = auth.CurrentUser(id=user_id, org_id=org_id, email="x@byte.local", role="owner")
            messy = started.user_code.replace("-", "").lower()
            client_name = await auth.approve_device_authorization(session, user=current, user_code=messy)
            assert client_name == "device-cli"
        async with SessionLocal() as session:
            info = await auth.device_authorization_info(session, started.user_code)
            assert info is not None and info["status"] == "approved"
        # poll now yields an issued CLI token and marks the row consumed.
        async with SessionLocal() as session:
            status, payload = await auth.poll_device_authorization(session, started.device_code)
            assert status == "approved"
            assert payload is not None
            assert payload["access_token"].startswith("byte_cli_")
            assert payload["token_type"] == "bearer"
            assert payload["user"]["id"] == user_id
            assert payload["org"]["id"] == org_id
            first_token = payload["access_token"]
        # second poll within the replay window: the same CLI token is replayed
        # idempotently instead of reporting expired_token.
        async with SessionLocal() as session:
            status, payload = await auth.poll_device_authorization(session, started.device_code)
            assert status == "approved"
            assert payload is not None and payload["access_token"] == first_token

    asyncio.run(_run())


def test_approve_device_authorization_invalid_code() -> None:
    _ensure_db()
    user_id, org_id = asyncio.run(_seed_user())

    async def _run() -> None:
        current = auth.CurrentUser(id=user_id, org_id=org_id, email="x@byte.local", role="owner")
        async with SessionLocal() as session:
            try:
                await auth.approve_device_authorization(session, user=current, user_code="ZZZZ-9999")
                raise AssertionError
            except ValueError as exc:
                assert str(exc) == "BYTE_DEVICE_CODE_INVALID"

    asyncio.run(_run())


def test_approve_device_authorization_expired_and_used() -> None:
    _ensure_db()
    user_id, org_id = asyncio.run(_seed_user())

    async def _run() -> None:
        current = auth.CurrentUser(id=user_id, org_id=org_id, email="x@byte.local", role="owner")
        expired_code = "EXPD-1234"
        used_code = "USED-1234"
        async with SessionLocal() as session:
            session.add(
                ByteDeviceAuthorization(
                    id=str(uuid4()),
                    device_code_hash=hash_secret(new_device_code()),
                    user_code=expired_code,
                    status="pending",
                    expires_at=datetime.now(UTC) - timedelta(minutes=1),
                )
            )
            session.add(
                ByteDeviceAuthorization(
                    id=str(uuid4()),
                    device_code_hash=hash_secret(new_device_code()),
                    user_code=used_code,
                    status="approved",
                    expires_at=datetime.now(UTC) + timedelta(minutes=5),
                )
            )
            await session.commit()
        async with SessionLocal() as session:
            try:
                await auth.approve_device_authorization(session, user=current, user_code=expired_code)
                raise AssertionError
            except ValueError as exc:
                assert str(exc) == "BYTE_DEVICE_CODE_EXPIRED"
        async with SessionLocal() as session:
            try:
                await auth.approve_device_authorization(session, user=current, user_code=used_code)
                raise AssertionError
            except ValueError as exc:
                assert str(exc) == "BYTE_DEVICE_CODE_USED"

    asyncio.run(_run())


def test_device_authorization_info_unknown_and_expired() -> None:
    _ensure_db()

    async def _run() -> None:
        async with SessionLocal() as session:
            assert await auth.device_authorization_info(session, "NONE-0000") is None
        device_code = new_device_code()
        async with SessionLocal() as session:
            session.add(
                ByteDeviceAuthorization(
                    id=str(uuid4()),
                    device_code_hash=hash_secret(device_code),
                    user_code="INFO-9999",
                    status="pending",
                    expires_at=datetime.now(UTC) - timedelta(minutes=1),
                )
            )
            await session.commit()
        async with SessionLocal() as session:
            info = await auth.device_authorization_info(session, "INFO-9999")
            assert info is not None and info["status"] == "expired"

    asyncio.run(_run())


# --- require_user / optional_user / require_user_or_dev / from_authorization -


def test_require_user_missing_or_malformed_header() -> None:
    _ensure_db()

    async def _run() -> None:
        async with SessionLocal() as session:
            for header in (None, "Basic abc", "token-without-bearer"):
                try:
                    await auth.require_user(authorization=header, session=session)
                    raise AssertionError
                except HTTPException as exc:
                    assert exc.status_code == 401
                    assert exc.detail == "BYTE_AUTH_REQUIRED"

    asyncio.run(_run())


def test_require_user_with_valid_jwt() -> None:
    _ensure_db()
    user_id, _ = asyncio.run(_seed_user())

    async def _run() -> None:
        user = await _get_user(user_id)
        bearer = auth.access_token_for(user)
        async with SessionLocal() as session:
            current = await auth.require_user(authorization=f"Bearer {bearer}", session=session)
        assert current.id == user_id

    asyncio.run(_run())


def test_require_user_with_valid_cli_token() -> None:
    _ensure_db()
    user_id, _ = asyncio.run(_seed_user())

    async def _run() -> None:
        user = await _get_user(user_id)
        async with SessionLocal() as session:
            raw, _ = await auth.issue_cli_token(session, user=user)
        async with SessionLocal() as session:
            current = await auth.require_user(authorization=f"Bearer {raw}", session=session)
        assert current.id == user_id

    asyncio.run(_run())


def test_require_user_invalid_cli_token() -> None:
    _ensure_db()

    async def _run() -> None:
        async with SessionLocal() as session:
            try:
                await auth.require_user(authorization=f"Bearer {new_cli_token()}", session=session)
                raise AssertionError
            except HTTPException as exc:
                assert exc.status_code == 401 and exc.detail == "BYTE_AUTH_INVALID"

    asyncio.run(_run())


def test_require_user_invalid_jwt() -> None:
    _ensure_db()

    async def _run() -> None:
        async with SessionLocal() as session:
            try:
                await auth.require_user(authorization="Bearer not.a.jwt", session=session)
                raise AssertionError
            except HTTPException as exc:
                assert exc.status_code == 401 and exc.detail == "BYTE_AUTH_INVALID"

    asyncio.run(_run())


def test_require_user_jwt_user_missing() -> None:
    _ensure_db()

    async def _run() -> None:
        bearer = create_access_token(
            {"sub": "ghost", "org_id": 1, "email": "g@byte.local", "role": "owner"}, 600
        )
        async with SessionLocal() as session:
            try:
                await auth.require_user(authorization=f"Bearer {bearer}", session=session)
                raise AssertionError
            except HTTPException as exc:
                assert exc.status_code == 401 and exc.detail == "BYTE_USER_MISSING"

    asyncio.run(_run())


def test_current_user_from_authorization_paths() -> None:
    _ensure_db()
    user_id, _ = asyncio.run(_seed_user())

    async def _run() -> None:
        async with SessionLocal() as session:
            assert await auth.current_user_from_authorization(None, session) is None
            assert await auth.current_user_from_authorization("Basic xyz", session) is None
            assert await auth.current_user_from_authorization("Bearer bad.jwt", session) is None
            assert (
                await auth.current_user_from_authorization(f"Bearer {new_cli_token()}", session)
                is None
            )
            ghost = create_access_token({"sub": "ghost", "org_id": 1}, 600)
            assert await auth.current_user_from_authorization(f"Bearer {ghost}", session) is None
        user = await _get_user(user_id)
        bearer = auth.access_token_for(user)
        async with SessionLocal() as session:
            current = await auth.current_user_from_authorization(f"Bearer {bearer}", session)
            assert current is not None and current.id == user_id

    asyncio.run(_run())


def test_optional_user_returns_none_and_user() -> None:
    _ensure_db()
    user_id, _ = asyncio.run(_seed_user())

    async def _run() -> None:
        async with SessionLocal() as session:
            assert await auth.optional_user(authorization=None, session=session) is None
        user = await _get_user(user_id)
        bearer = auth.access_token_for(user)
        async with SessionLocal() as session:
            current = await auth.optional_user(authorization=f"Bearer {bearer}", session=session)
            assert current is not None and current.id == user_id

    asyncio.run(_run())


def test_require_user_or_dev_branches() -> None:
    _ensure_db()
    settings = get_settings()
    original = settings.require_auth

    async def _run() -> None:
        # No auth + require_auth off -> dev user.
        settings.require_auth = False
        async with SessionLocal() as session:
            current = await auth.require_user_or_dev(authorization=None, session=session)
            assert current.id == auth.DEV_USER_ID
        # No auth + require_auth on -> 401.
        settings.require_auth = True
        async with SessionLocal() as session:
            try:
                await auth.require_user_or_dev(authorization=None, session=session)
                raise AssertionError
            except HTTPException as exc:
                assert exc.status_code == 401 and exc.detail == "BYTE_AUTH_REQUIRED"

    try:
        asyncio.run(_run())
    finally:
        settings.require_auth = original


def test_require_user_or_dev_with_real_user() -> None:
    _ensure_db()
    user_id, _ = asyncio.run(_seed_user())

    async def _run() -> None:
        user = await _get_user(user_id)
        bearer = auth.access_token_for(user)
        async with SessionLocal() as session:
            current = await auth.require_user_or_dev(authorization=f"Bearer {bearer}", session=session)
            assert current.id == user_id

    asyncio.run(_run())


def test_cookie_refresh_token_passthrough() -> None:
    assert asyncio.run(auth.cookie_refresh_token(byte_refresh="tok")) == "tok"
    assert asyncio.run(auth.cookie_refresh_token(byte_refresh=None)) is None


# --- RBAC --------------------------------------------------------------------


def test_role_at_least() -> None:
    assert auth.role_at_least("owner", "admin") is True
    assert auth.role_at_least("admin", "admin") is True
    assert auth.role_at_least("member", "admin") is False
    assert auth.role_at_least("viewer", "member") is False
    assert auth.role_at_least("billing", "member") is True
    # Unknown minimum ranks high (99) so unknown roles are denied.
    assert auth.role_at_least("owner", "nonexistent") is False
    assert auth.role_at_least("unknown-role", "viewer") is True


def test_require_min_role_allows_and_denies() -> None:
    _ensure_db()
    dep = auth.require_min_role("admin")

    async def _run() -> None:
        owner = auth.CurrentUser(id="o", org_id=1, email="o@byte.local", role="owner")
        assert (await dep(current=owner)).id == "o"
        member = auth.CurrentUser(id="m", org_id=1, email="m@byte.local", role="member")
        try:
            await dep(current=member)
            raise AssertionError
        except HTTPException as exc:
            assert exc.status_code == 403 and exc.detail == "BYTE_FORBIDDEN"

    asyncio.run(_run())


# --- Google sign-in helpers --------------------------------------------------


def test_aws_cloudformation_uses_public_auth_origins() -> None:
    cfn = (ROOT / "deploy" / "aws" / "cloudformation.yml").read_text(encoding="utf-8")
    auth_env = cfn[cfn.index("            - Name: BYTE_API_URL"):cfn.index("            - Name: BYTE_GATEWAY_BIN")]
    assert "http://127.0.0.1:8010" not in auth_env
    assert "http://localhost:3000" not in auth_env
    assert "BYTE_WEB_APP_URL" in auth_env
    assert "UsePublicApiUrl" in auth_env
    assert "UsePublicWebOrigin" in auth_env
    assert "!Sub https://${AdminDomainName}" in auth_env
    assert "!Sub https://${LoadBalancer.DNSName}" not in auth_env
    public_url_parameters = cfn[cfn.index("  CustomDomainName:"):cfn.index("  RazorpayKeyId:")]
    assert "(?!localhost" in public_url_parameters
    assert "(?!127\\." in public_url_parameters
    rules = cfn[cfn.index("Rules:"):cfn.index("Conditions:")]
    assert "PublicApiUrl" in rules
    assert "PublicWebOrigin" in rules
    assert "CertificateArn" in rules
    assert "AdminDomainName" in rules
    assert "CustomDomainName" in rules
    assert "CertificateArn alone is not a public API hostname" in rules
    assert "public HTTPS origin" in rules
    conditions = cfn[cfn.index("Conditions:"):cfn.index("Resources:")]
    assert "UseSecurePublicUrls" in conditions
    assert "!Condition UsePublicApiUrl" in conditions
    assert "!Condition UsePublicWebOrigin" in conditions
    assert 'Value: !If [UseSecurePublicUrls, "1", "0"]' in cfn
    web_env = cfn[cfn.index("            - Name: BYTE_INTERNAL_API_URL"):cfn.index("          LogConfiguration:", cfn.index("            - Name: BYTE_INTERNAL_API_URL"))]
    assert "BYTE_PUBLIC_API_URL" in web_env
    assert "BYTE_PUBLIC_WEB_ORIGIN" in web_env


def test_web_runtime_public_api_config_is_not_build_time_only() -> None:
    api_ts = (ROOT / "apps" / "web" / "src" / "lib" / "api.ts").read_text(encoding="utf-8")
    layout_tsx = (ROOT / "apps" / "web" / "src" / "app" / "layout.tsx").read_text(encoding="utf-8")
    proxy_ts = (ROOT / "apps" / "web" / "src" / "proxy.ts").read_text(encoding="utf-8")
    assert "window.__BYTE_RUNTIME_CONFIG__?.apiBase" in api_ts
    assert "process.env.BYTE_PUBLIC_API_URL" in api_ts
    assert "window.__BYTE_RUNTIME_CONFIG__" in layout_tsx
    assert 'nonce={nonce}' in layout_tsx
    assert "process.env.BYTE_PUBLIC_API_URL" in proxy_ts
    assert "connect-src 'self'" in proxy_ts


def test_google_oauth_enabled_and_redirect_uri() -> None:
    settings = get_settings()
    cid = settings.google_client_id
    saved_secret = settings.google_client_secret
    redirect = settings.google_redirect_uri
    try:
        settings.google_client_id = ""
        settings.google_client_secret = ""
        assert auth.google_oauth_enabled() is False
        settings.google_client_id = "client-123"
        settings.google_client_secret = "secret-123"
        assert auth.google_oauth_enabled() is True
        # explicit redirect honoured.
        settings.google_redirect_uri = "https://app.byte.test/cb"
        assert auth.google_redirect_uri() == "https://app.byte.test/cb"
        # default derived from api_url.
        settings.google_redirect_uri = ""
        assert auth.google_redirect_uri() == f"{settings.api_url}/api/v1/auth/google/callback"
    finally:
        settings.google_client_id = cid
        settings.google_client_secret = saved_secret
        settings.google_redirect_uri = redirect


def test_google_state_roundtrip_and_invalid() -> None:
    state = auth.google_state_token("/dashboard")
    claims = auth.verify_google_state(state)
    assert claims is not None
    assert claims["redirect_to"] == "/dashboard"
    assert claims["purpose"] == auth._GOOGLE_STATE_PURPOSE
    # invalid / empty / wrong-purpose -> None.
    assert auth.verify_google_state(None) is None
    assert auth.verify_google_state("") is None
    assert auth.verify_google_state("garbage.token.value") is None
    wrong = create_access_token({"purpose": "other"}, 600)
    assert auth.verify_google_state(wrong) is None


def test_google_authorize_url_contains_params() -> None:
    settings = get_settings()
    cid = settings.google_client_id
    try:
        settings.google_client_id = "client-xyz"
        url = auth.google_authorize_url("state-abc")
        assert url.startswith(auth.GOOGLE_AUTH_ENDPOINT)
        assert "client_id=client-xyz" in url
        assert "state=state-abc" in url
        assert "response_type=code" in url
        assert "scope=openid+email+profile" in url
    finally:
        settings.google_client_id = cid


def test_google_exchange_code_success() -> None:
    _FakeAsyncClient.scripted = _FakeResponse(200, {"access_token": "ya29.token"})
    with patch.object(auth.httpx, "AsyncClient", _FakeAsyncClient):
        result = asyncio.run(auth.google_exchange_code("auth-code"))
    assert result == {"access_token": "ya29.token"}
    assert _FakeAsyncClient.last_post is not None
    assert _FakeAsyncClient.last_post["url"] == auth.GOOGLE_TOKEN_ENDPOINT
    assert _FakeAsyncClient.last_post["data"]["code"] == "auth-code"


def test_google_exchange_code_non_200_raises() -> None:
    _FakeAsyncClient.scripted = _FakeResponse(400, {"error": "invalid_grant"})
    with patch.object(auth.httpx, "AsyncClient", _FakeAsyncClient):
        try:
            asyncio.run(auth.google_exchange_code("bad-code"))
            raise AssertionError
        except ValueError as exc:
            assert str(exc) == "BYTE_GOOGLE_TOKEN_FAILED"


def test_google_fetch_userinfo_success() -> None:
    _FakeAsyncClient.scripted = _FakeResponse(200, {"sub": "g-1", "email": "g@byte.local"})
    with patch.object(auth.httpx, "AsyncClient", _FakeAsyncClient):
        result = asyncio.run(auth.google_fetch_userinfo("ya29.token"))
    assert result["sub"] == "g-1"
    assert _FakeAsyncClient.last_get is not None
    assert _FakeAsyncClient.last_get["url"] == auth.GOOGLE_USERINFO_ENDPOINT
    assert _FakeAsyncClient.last_get["headers"]["Authorization"] == "Bearer ya29.token"


def test_google_fetch_userinfo_non_200_raises() -> None:
    _FakeAsyncClient.scripted = _FakeResponse(401, {"error": "unauthorized"})
    with patch.object(auth.httpx, "AsyncClient", _FakeAsyncClient):
        try:
            asyncio.run(auth.google_fetch_userinfo("expired"))
            raise AssertionError
        except ValueError as exc:
            assert str(exc) == "BYTE_GOOGLE_USERINFO_FAILED"


# --- small pure helpers ------------------------------------------------------


def test_org_slug_variants() -> None:
    assert auth.org_slug("  Hello World  ") == "hello-world"
    assert auth.org_slug("@@@") == "byte-workspace"
    assert auth.org_slug("a" * 200) == "a" * 80


def test_public_user_and_org_shapes() -> None:
    user_id, org_id = asyncio.run(_seed_user())

    async def _run() -> None:
        async with SessionLocal() as session:
            user = await session.get(ByteUser, user_id)
            org = await session.get(Organization, org_id)
            assert user is not None and org is not None
            pub_user = auth.public_user(user)
            pub_org = auth.public_org(org)
        assert set(pub_user) == {"id", "email", "role", "org_id"}
        assert set(pub_org) == {"id", "name", "slug", "plan", "token_limit"}

    asyncio.run(_run())


def test_utc_datetime_naive_and_aware() -> None:
    naive = datetime(2024, 1, 1, 12, 0, 0)
    assert auth.utc_datetime(naive).tzinfo is UTC
    aware = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)
    assert auth.utc_datetime(aware) is aware
