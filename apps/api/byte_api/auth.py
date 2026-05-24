from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from fastapi import Cookie, Depends, Header, HTTPException, Response
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from .config import get_settings
from .crypto import (
    create_access_token,
    decode_access_token,
    hash_password,
    hash_secret,
    verify_password,
)
from .db import get_session
from .models import ByteRefreshToken, ByteUser, Organization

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
    return {"id": org.id, "name": org.name, "slug": org.slug, "plan": org.plan, "token_limit": org.token_limit}


def access_token_for(user: ByteUser) -> str:
    settings = get_settings()
    return create_access_token(
        {"sub": user.id, "org_id": user.org_id, "email": user.email, "role": user.role},
        settings.access_token_expire_minutes * 60,
    )


def utc_datetime(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value


async def issue_refresh_token(session: AsyncSession, user: ByteUser) -> str:
    settings = get_settings()
    raw = f"byte_rt_{uuid4().hex}{uuid4().hex}"
    item = ByteRefreshToken(
        id=str(uuid4()),
        org_id=user.org_id,
        user_id=user.id,
        token_hash=hash_secret(raw),
        expires_at=datetime.now(UTC) + timedelta(days=settings.refresh_token_expire_days),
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
    if not user or not verify_password(password, user.password_hash):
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
    claims = decode_access_token(authorization.removeprefix("Bearer ").strip())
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
    claims = decode_access_token(authorization.removeprefix("Bearer ").strip())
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
