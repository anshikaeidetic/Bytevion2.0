from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlencode
from uuid import uuid4

import httpx
from fastapi import Cookie, Depends, Header, HTTPException, Response
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from .config import get_settings
from .crypto import (
    create_access_token,
    decode_access_token,
    equalize_password_timing,
    hash_password,
    hash_secret,
    verify_password,
)
from .db import get_session
from .models import (
    ByteRefreshToken,
    ByteUser,
    Organization,
)

DEV_ORG_ID = 1
DEV_USER_ID = "byte-dev"


@dataclass(frozen=True)
class CurrentUser:
    id: str
    org_id: int
    email: str
    role: str


_DEV_USER = CurrentUser(id=DEV_USER_ID, org_id=DEV_ORG_ID, email="dev@byte.local", role="owner")


def org_slug(value: str) -> str:
    chars = [char.lower() if char.isalnum() else "-" for char in value.strip()]
    slug = "-".join(part for part in "".join(chars).split("-") if part)
    return slug[:80] or "byte-workspace"


def public_user(user: ByteUser) -> dict[str, object]:
    return {"id": user.id, "email": user.email, "role": user.role, "org_id": user.org_id}


def public_org(org: Organization) -> dict[str, object]:
    return {
        "id": org.id,
        "name": org.name,
        "slug": org.slug,
        "plan": org.plan,
        "token_limit": org.token_limit,
        "retention_days": org.retention_days,
        "raw_content_retention": org.raw_content_retention,
        "base_currency": org.base_currency,
    }


def access_token_for(user: ByteUser) -> str:
    settings = get_settings()
    return create_access_token(
        {"sub": user.id, "org_id": user.org_id, "email": user.email, "role": user.role},
        settings.access_token_expire_minutes * 60,
    )


def utc_datetime(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value


def _request_meta(request: Any) -> tuple[str, str]:
    if request is None:
        return "", ""
    client = getattr(request, "client", None)
    ip = (getattr(client, "host", "") or "")[:64]
    try:
        user_agent = (request.headers.get("user-agent") or "")[:320]
    except AttributeError:
        user_agent = ""
    return ip, user_agent


async def issue_refresh_token(session: AsyncSession, user: ByteUser, *, request: Any = None, client_name: str = "") -> str:
    settings = get_settings()
    raw = f"byte_rt_{uuid4().hex}{uuid4().hex}"
    ip, user_agent = _request_meta(request)
    item = ByteRefreshToken(
        id=str(uuid4()),
        org_id=user.org_id,
        user_id=user.id,
        token_hash=hash_secret(raw),
        expires_at=datetime.now(UTC) + timedelta(days=settings.refresh_token_expire_days),
        ip_address=ip,
        user_agent=user_agent,
        client_name=client_name[:160],
        last_used_at=datetime.now(UTC),
    )
    session.add(item)
    await session.commit()
    return raw


def set_refresh_cookie(response: Response, token: str) -> None:
    settings = get_settings()
    response.set_cookie(
        "byte_refresh",
        token,
        httponly=True,
        secure=settings.cookie_secure,
        samesite="lax",
        domain=settings.cookie_domain,
        max_age=settings.refresh_token_expire_days * 24 * 60 * 60,
        path="/",
    )


def clear_refresh_cookie(response: Response) -> None:
    response.delete_cookie("byte_refresh", path="/", domain=get_settings().cookie_domain)


async def signup_user(session: AsyncSession, *, email: str, password: str, org_name: str) -> tuple[ByteUser, Organization]:
    normalized_email = email.lower()
    existing = await session.execute(select(ByteUser).where(ByteUser.email == normalized_email))
    if existing.scalar_one_or_none():
        raise ValueError("BYTE_USER_EXISTS")
    org = Organization(name=org_name.strip() or "Byte Workspace", slug=org_slug(org_name or email.split("@")[0]))
    session.add(org)
    await session.flush()
    user = ByteUser(id=str(uuid4()), org_id=org.id, email=normalized_email, password_hash=hash_password(password), role="owner")
    session.add(user)
    try:
        await session.commit()
    except IntegrityError as exc:
        await session.rollback()
        raise ValueError("BYTE_USER_EXISTS") from exc
    await session.refresh(org)
    await session.refresh(user)
    return user, org


async def login_user(session: AsyncSession, *, email: str, password: str) -> tuple[ByteUser, Organization]:
    result = await session.execute(select(ByteUser).where(ByteUser.email == email.lower()))
    user = result.scalar_one_or_none()
    if not user:
        # Burn the same hashing work as a real verification so an unknown email and a wrong
        # password are indistinguishable by response time, not just by status and body.
        equalize_password_timing(password)
        raise ValueError("BYTE_LOGIN_INVALID")
    if not verify_password(password, user.password_hash):
        raise ValueError("BYTE_LOGIN_INVALID")
    org = await session.get(Organization, user.org_id)
    if org is None:
        raise ValueError("BYTE_ORG_MISSING")
    return user, org


async def refresh_access_token(session: AsyncSession, token: str | None) -> ByteUser:
    if not token:
        raise ValueError("BYTE_REFRESH_REQUIRED")
    digest = hash_secret(token)
    result = await session.execute(select(ByteRefreshToken).where(ByteRefreshToken.token_hash == digest, ByteRefreshToken.revoked.is_(False)))
    item = result.scalar_one_or_none()
    if not item or utc_datetime(item.expires_at) < datetime.now(UTC):
        raise ValueError("BYTE_REFRESH_INVALID")
    user = await session.get(ByteUser, item.user_id)
    if user is None:
        raise ValueError("BYTE_USER_MISSING")
    return user


async def revoke_refresh_token(session: AsyncSession, token: str | None) -> None:
    if not token:
        return
    digest = hash_secret(token)
    result = await session.execute(select(ByteRefreshToken).where(ByteRefreshToken.token_hash == digest))
    item = result.scalar_one_or_none()
    if item:
        item.revoked = True
        await session.commit()


async def require_user(
    authorization: str | None = Header(default=None),
    session: AsyncSession = Depends(get_session),
) -> CurrentUser:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="BYTE_AUTH_REQUIRED")
    raw = authorization.removeprefix("Bearer ").strip()
    claims = decode_access_token(raw)
    if not claims:
        raise HTTPException(status_code=401, detail="BYTE_AUTH_INVALID")
    user_id = str(claims.get("sub") or "")
    user = await session.get(ByteUser, user_id)
    if user is None:
        raise HTTPException(status_code=401, detail="BYTE_USER_MISSING")
    return CurrentUser(id=user.id, org_id=user.org_id, email=user.email, role=user.role)


async def current_user_from_authorization(authorization: str | None, session: AsyncSession) -> CurrentUser | None:
    if not authorization or not authorization.startswith("Bearer "):
        return None
    raw = authorization.removeprefix("Bearer ").strip()
    claims = decode_access_token(raw)
    if not claims:
        return None
    user_id = str(claims.get("sub") or "")
    user = await session.get(ByteUser, user_id)
    if user is None:
        return None
    return CurrentUser(id=user.id, org_id=user.org_id, email=user.email, role=user.role)


async def optional_user(
    authorization: str | None = Header(default=None),
    session: AsyncSession = Depends(get_session),
) -> CurrentUser | None:
    return await current_user_from_authorization(authorization, session)


async def require_user_or_dev(
    authorization: str | None = Header(default=None),
    session: AsyncSession = Depends(get_session),
) -> CurrentUser:
    current = await current_user_from_authorization(authorization, session)
    if current is not None:
        return current
    if get_settings().require_auth:
        raise HTTPException(status_code=401, detail="BYTE_AUTH_REQUIRED")
    return _DEV_USER


async def cookie_refresh_token(byte_refresh: str | None = Cookie(default=None)) -> str | None:
    return byte_refresh


# --- Role-based access control ---------------------------------------------------------
# owner > admin > member ≈ billing > viewer. Capability checks compare against this rank
# so adding a role later never silently widens access.
ROLE_RANK = {"viewer": 0, "billing": 1, "member": 1, "manager": 1, "admin": 2, "owner": 3}
ADMIN_ROLES = ("owner", "admin")
ASSIGNABLE_ROLES = ("owner", "admin", "manager", "member", "billing", "viewer")


def role_at_least(role: str, minimum: str) -> bool:
    return ROLE_RANK.get(role, 0) >= ROLE_RANK.get(minimum, 99)


def require_min_role(minimum: str):
    """Dependency factory: 403 unless the caller's role outranks `minimum`."""

    async def _dep(current: CurrentUser = Depends(require_user)) -> CurrentUser:
        if not role_at_least(current.role, minimum):
            raise HTTPException(status_code=403, detail="BYTE_FORBIDDEN")
        return current

    return _dep


require_admin = require_min_role("admin")


# Billing capability (Wave 3 plan/subscription/seat management). The dedicated ``billing`` role plus the
# admin tier (owner/admin) may manage billing; a plain viewer/member may not. Distinct from a pure rank
# check so the billing surface is gated on the billing role explicitly, not just rank >= 1.
BILLING_ROLES = ("owner", "admin", "billing")


async def require_billing_role(current: CurrentUser = Depends(require_user)) -> CurrentUser:
    """403 unless the caller holds a billing-capable role (owner/admin/billing)."""
    if str(current.role) not in BILLING_ROLES:
        raise HTTPException(status_code=403, detail="BYTE_FORBIDDEN")
    return current


# --- Google sign-in (server-side authorization-code flow) ------------------------------
GOOGLE_AUTH_ENDPOINT = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
GOOGLE_USERINFO_ENDPOINT = "https://openidconnect.googleapis.com/v1/userinfo"
GOOGLE_STATE_TTL_SECONDS = 600
_GOOGLE_STATE_PURPOSE = "byte_google_oauth"


def google_oauth_enabled() -> bool:
    settings = get_settings()
    return bool(settings.google_client_id and settings.google_client_secret)


def google_redirect_uri() -> str:
    settings = get_settings()
    return settings.google_redirect_uri or f"{settings.api_url}/api/v1/auth/google/callback"


def google_state_token(redirect_to: str = "") -> str:
    return create_access_token({"purpose": _GOOGLE_STATE_PURPOSE, "redirect_to": redirect_to}, GOOGLE_STATE_TTL_SECONDS)


def verify_google_state(state: str | None) -> dict[str, Any] | None:
    claims = decode_access_token(state or "")
    if not claims or claims.get("purpose") != _GOOGLE_STATE_PURPOSE:
        return None
    return claims


def google_authorize_url(state: str) -> str:
    settings = get_settings()
    params = {
        "client_id": settings.google_client_id,
        "redirect_uri": google_redirect_uri(),
        "response_type": "code",
        "scope": "openid email profile",
        "state": state,
        "access_type": "online",
        "include_granted_scopes": "true",
        "prompt": "select_account",
    }
    return f"{GOOGLE_AUTH_ENDPOINT}?{urlencode(params)}"


async def google_exchange_code(code: str) -> dict[str, Any]:
    settings = get_settings()
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.post(
            GOOGLE_TOKEN_ENDPOINT,
            data={
                "code": code,
                "client_id": settings.google_client_id,
                "client_secret": settings.google_client_secret,
                "redirect_uri": google_redirect_uri(),
                "grant_type": "authorization_code",
            },
        )
    if resp.status_code != 200:
        raise ValueError("BYTE_GOOGLE_TOKEN_FAILED")
    return resp.json()


async def google_fetch_userinfo(access_token: str) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(GOOGLE_USERINFO_ENDPOINT, headers={"Authorization": f"Bearer {access_token}"})
    if resp.status_code != 200:
        raise ValueError("BYTE_GOOGLE_USERINFO_FAILED")
    return resp.json()


def google_email_verified(profile: dict[str, Any]) -> bool:
    # Google returns email_verified as a JSON bool; some proxies/legacy flows stringify it. Anything
    # that is not an explicit true is treated as unverified.
    claim = profile.get("email_verified")
    return claim is True or (isinstance(claim, str) and claim.strip().lower() == "true")


async def find_or_create_google_user(
    session: AsyncSession, *, sub: str, email: str, name: str = "", email_verified: bool = False
) -> tuple[ByteUser, Organization]:
    normalized = (email or "").lower().strip()
    if not sub or not normalized:
        raise ValueError("BYTE_GOOGLE_PROFILE_INVALID")
    # An unverified Google email must never be trusted to identify a user: without this an attacker
    # whose Google account merely asserts a victim's address would be linked to (or create) that
    # account and take it over. Reject before any lookup or link.
    if not email_verified:
        raise ValueError("BYTE_GOOGLE_EMAIL_UNVERIFIED")
    result = await session.execute(select(ByteUser).where(ByteUser.google_sub == sub))
    user = result.scalar_one_or_none()
    if user is None:
        result = await session.execute(select(ByteUser).where(ByteUser.email == normalized))
        user = result.scalar_one_or_none()
        if user is not None and not user.google_sub:
            user.google_sub = sub
            await session.commit()
    if user is None:
        # Existing accounts keep signing in; a closed workspace only refuses NEW ones.
        if get_settings().signup_disabled:
            raise ValueError("BYTE_SIGNUP_DISABLED")
        seed = name or normalized.split("@")[0]
        org = Organization(name=seed or "Byte Workspace", slug=org_slug(seed))
        session.add(org)
        await session.flush()
        user = ByteUser(
            id=str(uuid4()),
            org_id=org.id,
            email=normalized,
            password_hash=hash_password(uuid4().hex + uuid4().hex),
            role="owner",
            google_sub=sub,
        )
        session.add(user)
        try:
            await session.commit()
        except IntegrityError as exc:
            await session.rollback()
            raise ValueError("BYTE_GOOGLE_LINK_FAILED") from exc
    org = await session.get(Organization, user.org_id)
    if org is None:
        raise ValueError("BYTE_ORG_MISSING")
    await session.refresh(user)
    return user, org
