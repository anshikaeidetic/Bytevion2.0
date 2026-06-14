"""Closed-workspace mode: BYTE_SIGNUP_DISABLED refuses every new-account path while
existing accounts keep signing in."""

from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest
from byte_api.app import create_app
from byte_api.config import get_settings
from fastapi.testclient import TestClient


@pytest.fixture
def locked_client(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("BYTE_SIGNUP_DISABLED", "1")
    get_settings.cache_clear()
    with TestClient(create_app()) as client:
        yield client
    get_settings.cache_clear()


def _account(suffix: str) -> dict[str, str]:
    return {"email": f"locked-{suffix}@byte.test", "password": "Byte-password-123", "org_name": f"Org {suffix}"}


def test_signup_refused_and_login_still_works(monkeypatch: pytest.MonkeyPatch) -> None:
    # Provision the account while the workspace is open, then lock it down.
    account = _account(uuid4().hex[:10])
    with TestClient(create_app()) as client:
        assert client.post("/api/v1/auth/signup", json=account).status_code == 200

    monkeypatch.setenv("BYTE_SIGNUP_DISABLED", "1")
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            refused = client.post("/api/v1/auth/signup", json=_account(uuid4().hex[:10]))
            assert refused.status_code == 403
            assert refused.json()["detail"] == "BYTE_SIGNUP_DISABLED"
            login = client.post("/api/v1/auth/login", json={"email": account["email"], "password": account["password"]})
            assert login.status_code == 200
            assert login.json()["access_token"]
    finally:
        get_settings.cache_clear()


def test_anonymous_health_reports_lockdown(locked_client: TestClient) -> None:
    body = locked_client.get("/api/v1/health").json()
    assert body["signup_disabled"] is True


def test_google_path_refuses_new_users_keeps_existing(locked_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from byte_api.auth import find_or_create_google_user, signup_user
    from byte_api.db import SessionLocal

    async def scenario() -> None:
        async with SessionLocal() as session:
            suffix = uuid4().hex[:10]
            user, _ = await signup_user(
                session, email=f"sso-{suffix}@byte.test", password="Byte-password-123", org_name=f"Org {suffix}"
            )
            # New Google identity: refused.
            with pytest.raises(ValueError, match="BYTE_SIGNUP_DISABLED"):
                await find_or_create_google_user(session, sub=f"sub-{uuid4().hex}", email=f"new-{suffix}@byte.test", email_verified=True)
            # Existing account linking its Google identity: allowed.
            linked, _ = await find_or_create_google_user(session, sub=f"sub-{uuid4().hex}", email=user.email, email_verified=True)
            assert linked.id == user.id

    asyncio.run(scenario())


def test_google_unverified_email_refused() -> None:
    # The email_verified gate must fire before any link/create (and before the signup
    # lockdown check): an unverified Google email can never bind to an account.
    from byte_api.auth import find_or_create_google_user
    from byte_api.db import SessionLocal

    async def scenario() -> None:
        async with SessionLocal() as session:
            with pytest.raises(ValueError, match="BYTE_GOOGLE_EMAIL_UNVERIFIED"):
                await find_or_create_google_user(
                    session, sub=f"sub-{uuid4().hex}", email=f"u-{uuid4().hex[:8]}@byte.test", email_verified=False
                )

    asyncio.run(scenario())
