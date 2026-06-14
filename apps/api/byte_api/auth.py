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
    decrypt_text,
    encrypt_text,
    equalize_password_timing,
    hash_password,
    hash_secret,
    new_cli_token,
    new_device_code,
    new_user_code,
    verify_password,
)
from .db import get_session
from .models import (
    ByteCliToken,
    ByteDeviceAuthorization,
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
    return {"id": org.id, "name": org.name, "slug": org.slug, "plan": org.plan, "token_limit": org.token_limit}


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


DEVICE_CODE_TTL_MINUTES = 10
DEVICE_POLL_INTERVAL_SECONDS = 5
CLI_TOKEN_TTL_DAYS = 90


@dataclass(frozen=True)
class DeviceStart:
    device_code: str
    user_code: str
    verification_uri: str
    verification_uri_complete: str
    interval: int
    expires_in: int


def _normalize_user_code(value: str) -> str:
    cleaned = "".join(ch for ch in (value or "").upper() if ch.isalnum())
    if len(cleaned) == 8:
        return f"{cleaned[:4]}-{cleaned[4:]}"
    return cleaned


async def issue_cli_token(
    session: AsyncSession,
    *,
    user: ByteUser | CurrentUser,
    scope: str = "cli",
    name: str = "CLI",
    client_name: str = "",
    commit: bool = True,
) -> tuple[str, ByteCliToken]:
    raw = new_cli_token()
    expires_at = None if scope == "ci" else datetime.now(UTC) + timedelta(days=CLI_TOKEN_TTL_DAYS)
    record = ByteCliToken(
        id=str(uuid4()),
        org_id=user.org_id,
        user_id=user.id,
        token_hash=hash_secret(raw),
        token_prefix=raw[:24],
        name=(name or "CLI")[:160],
        scope=scope,
        client_name=client_name[:160],
        expires_at=expires_at,
    )
    session.add(record)
    if commit:
        await session.commit()
        await session.refresh(record)
    return raw, record


async def cli_token_user(session: AsyncSession, raw: str) -> CurrentUser | None:
    digest = hash_secret(raw.strip())
    result = await session.execute(
        select(ByteCliToken).where(ByteCliToken.token_hash == digest, ByteCliToken.revoked.is_(False))
    )
    record = result.scalar_one_or_none()
    if record is None:
        return None
    if record.expires_at is not None and utc_datetime(record.expires_at) < datetime.now(UTC):
        return None
    user = await session.get(ByteUser, record.user_id)
    if user is None:
        return None
    record.last_used_at = datetime.now(UTC)
    await session.commit()
    return CurrentUser(id=user.id, org_id=user.org_id, email=user.email, role=user.role)


async def start_device_authorization(session: AsyncSession, *, client_name: str = "") -> DeviceStart:
    settings = get_settings()
    last_error: Exception | None = None
    for _ in range(6):
        device_code = new_device_code()
        user_code = new_user_code()
        row = ByteDeviceAuthorization(
            id=str(uuid4()),
            device_code_hash=hash_secret(device_code),
            user_code=user_code,
            status="pending",
            client_name=client_name[:160],
            interval_seconds=DEVICE_POLL_INTERVAL_SECONDS,
            expires_at=datetime.now(UTC) + timedelta(minutes=DEVICE_CODE_TTL_MINUTES),
        )
        session.add(row)
        try:
            await session.commit()
        except IntegrityError as exc:
            await session.rollback()
            last_error = exc
            continue
        base = (settings.web_app_url or "").rstrip("/")
        verification_uri = f"{base}/onboarding"
        return DeviceStart(
            device_code=device_code,
            user_code=user_code,
            verification_uri=verification_uri,
            verification_uri_complete=f"{verification_uri}?user_code={user_code}",
            interval=DEVICE_POLL_INTERVAL_SECONDS,
            expires_in=DEVICE_CODE_TTL_MINUTES * 60,
        )
    raise RuntimeError("BYTE_DEVICE_CODE_ALLOC_FAILED") from last_error


async def poll_device_authorization(
    session: AsyncSession, device_code: str | None
) -> tuple[str, dict[str, Any] | None]:
    if not device_code:
        return "expired_token", None
    digest = hash_secret(device_code.strip())
    result = await session.execute(
        select(ByteDeviceAuthorization).where(ByteDeviceAuthorization.device_code_hash == digest)
    )
    row = result.scalar_one_or_none()
    if row is None:
        return "expired_token", None
    now = datetime.now(UTC)
    if utc_datetime(row.expires_at) < now:
        if row.status not in {"consumed", "expired"}:
            row.status = "expired"
            await session.commit()
        return "expired_token", None
    if row.status == "pending":
        if (
            row.last_polled_at is not None
            and (now - utc_datetime(row.last_polled_at)).total_seconds() < row.interval_seconds
        ):
            row.last_polled_at = now
            row.interval_seconds = min(row.interval_seconds + 5, 60)
            await session.commit()
            return "slow_down", None
        row.last_polled_at = now
        await session.commit()
        return "authorization_pending", None
    if row.status == "denied":
        return "access_denied", None
    if row.status == "consumed":
        # Idempotent replay: a re-poll after a successful approve->consume (e.g. the original
        # approved response was dropped in transit) returns the SAME token again within the replay
        # window, so the CLI keeps the login it already earned. After the window the stored cipher is
        # purged and the status reverts to today's expired_token. A zero window (or no stored cipher)
        # keeps the original behaviour exactly.
        replayed = await _replay_consumed_token(session, row, now)
        if replayed is not None:
            return "approved", replayed
        return "expired_token", None
    if row.status == "approved":
        user = await session.get(ByteUser, row.user_id) if row.user_id else None
        org = await session.get(Organization, row.org_id) if row.org_id else None
        if user is None or org is None:
            row.status = "expired"
            await session.commit()
            return "expired_token", None
        raw, _ = await issue_cli_token(session, user=user, scope="cli", client_name=row.client_name, commit=False)
        # Persist the minted token (encrypted) + the consume timestamp BEFORE committing the consume,
        # so a re-poll can replay it. encrypt_text reuses the same Fernet data key as the other
        # at-rest secrets; if encryption ever fails we still consume (today's behaviour) and simply
        # skip replay rather than block the login.
        try:
            row.issued_token_cipher = encrypt_text(raw)
        except Exception:
            row.issued_token_cipher = None
        row.consumed_at = now
        row.status = "consumed"
        await session.commit()
        return "approved", {
            "access_token": raw,
            "token_type": "bearer",
            "user": public_user(user),
            "org": public_org(org),
        }
    return "expired_token", None


async def _replay_consumed_token(
    session: AsyncSession, row: ByteDeviceAuthorization, now: datetime
) -> dict[str, Any] | None:
    """Return the previously minted token payload for a consumed row when a re-poll arrives inside the
    replay window, else None (and purge the stored cipher once the window has passed).

    Never-worse: a zero replay window, a missing/blank cipher, a decrypt failure, or a missing
    user/org all yield None so the caller falls back to today's expired_token. The cipher is purged
    after the window so the token is not retained indefinitely."""
    window = get_settings().device_token_replay_seconds
    cipher = row.issued_token_cipher
    if window <= 0 or not cipher or row.consumed_at is None:
        return None
    if (now - utc_datetime(row.consumed_at)).total_seconds() > window:
        # Window elapsed: purge the stored token so it is not kept around, then fall through to
        # expired_token exactly as before.
        if row.issued_token_cipher is not None:
            row.issued_token_cipher = None
            await session.commit()
        return None
    try:
        raw = decrypt_text(cipher)
    except ValueError:
        return None
    user = await session.get(ByteUser, row.user_id) if row.user_id else None
    org = await session.get(Organization, row.org_id) if row.org_id else None
    if user is None or org is None or not raw:
        return None
    return {
        "access_token": raw,
        "token_type": "bearer",
        "user": public_user(user),
        "org": public_org(org),
    }


async def approve_device_authorization(session: AsyncSession, *, user: CurrentUser, user_code: str) -> str:
    code = _normalize_user_code(user_code)
    result = await session.execute(
        select(ByteDeviceAuthorization).where(ByteDeviceAuthorization.user_code == code)
    )
    row = result.scalar_one_or_none()
    if row is None:
        raise ValueError("BYTE_DEVICE_CODE_INVALID")
    if utc_datetime(row.expires_at) < datetime.now(UTC):
        raise ValueError("BYTE_DEVICE_CODE_EXPIRED")
    if row.status != "pending":
        raise ValueError("BYTE_DEVICE_CODE_USED")
    row.org_id = user.org_id
    row.user_id = user.id
    row.status = "approved"
    await session.commit()
    return row.client_name


async def device_authorization_info(session: AsyncSession, user_code: str) -> dict[str, Any] | None:
    code = _normalize_user_code(user_code)
    result = await session.execute(
        select(ByteDeviceAuthorization).where(ByteDeviceAuthorization.user_code == code)
    )
    row = result.scalar_one_or_none()
    if row is None:
        return None
    expired = utc_datetime(row.expires_at) < datetime.now(UTC)
    status = "expired" if (expired and row.status == "pending") else row.status
    return {"user_code": row.user_code, "client_name": row.client_name, "status": status}


async def require_user(
    authorization: str | None = Header(default=None),
    session: AsyncSession = Depends(get_session),
) -> CurrentUser:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="BYTE_AUTH_REQUIRED")
    raw = authorization.removeprefix("Bearer ").strip()
    if raw.startswith("byte_cli_"):
        current = await cli_token_user(session, raw)
        if current is None:
            raise HTTPException(status_code=401, detail="BYTE_AUTH_INVALID")
        return current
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
    if raw.startswith("byte_cli_"):
        return await cli_token_user(session, raw)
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
ROLE_RANK = {"viewer": 0, "billing": 1, "member": 1, "admin": 2, "owner": 3}
ADMIN_ROLES = ("owner", "admin")
ASSIGNABLE_ROLES = ("owner", "admin", "member", "billing", "viewer")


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
