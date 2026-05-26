"""Verify byte_media_bootstrap parses + applies + is idempotent."""

from __future__ import annotations

import asyncio
import json
from uuid import uuid4

from byte_api.db import SessionLocal, engine, init_db
from byte_api.media_bootstrap import apply_overrides_from_env
from byte_api.models import Base, ByteUser, Organization


def _bootstrap_user(email: str) -> tuple[int, str]:
    """Insert a fresh org + owner user; return (org_id, user_id)."""

    async def setup() -> tuple[int, str]:
        await init_db()
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with SessionLocal() as session:
            org = Organization(name=f"test-{uuid4().hex[:8]}", slug=f"test-{uuid4().hex[:8]}")
            session.add(org)
            await session.commit()
            await session.refresh(org)
            user_id = uuid4().hex
            user = ByteUser(
                id=user_id,
                org_id=int(org.id),
                email=email.lower(),
                password_hash="x",
                role="owner",
            )
            session.add(user)
            await session.commit()
            return int(org.id), user_id

    return asyncio.run(setup())


def test_apply_overrides_does_nothing_for_empty_env() -> None:
    async def go() -> None:
        async with SessionLocal() as session:
            assert await apply_overrides_from_env(session, env_value="") == []
            assert await apply_overrides_from_env(session, env_value=None) is not None

    asyncio.run(go())


def test_apply_overrides_flips_org_by_email() -> None:
    email = f"byte-{uuid4().hex[:8]}@byte.local"
    org_id, _ = _bootstrap_user(email)

    raw = json.dumps([{"email": email, "override": "on"}])

    async def run_once() -> list[dict]:
        async with SessionLocal() as session:
            return await apply_overrides_from_env(session, env_value=raw)

    actions = asyncio.run(run_once())
    assert any(action.get("status") == "updated" and action.get("to") == "on" for action in actions)

    async def verify() -> None:
        async with SessionLocal() as session:
            org = await session.get(Organization, org_id)
            assert org is not None
            assert org.media_pipeline_override == "on"

    asyncio.run(verify())

    # Idempotent: second run reports unchanged
    second = asyncio.run(run_once())
    assert all(action.get("status") in {"unchanged", "not_found"} for action in second)


def test_apply_overrides_flips_org_by_id() -> None:
    email = f"byte-{uuid4().hex[:8]}@byte.local"
    org_id, _ = _bootstrap_user(email)
    raw = json.dumps([{"org_id": org_id, "override": "off"}])

    async def go() -> None:
        async with SessionLocal() as session:
            actions = await apply_overrides_from_env(session, env_value=raw)
            assert any(action["status"] == "updated" for action in actions)
            org = await session.get(Organization, org_id)
            assert org is not None
            assert org.media_pipeline_override == "off"

    asyncio.run(go())


def test_apply_overrides_skips_unknown_email() -> None:
    raw = json.dumps([{"email": f"missing-{uuid4().hex}@byte.local", "override": "on"}])

    async def go() -> None:
        async with SessionLocal() as session:
            actions = await apply_overrides_from_env(session, env_value=raw)
            assert any(action["status"] == "not_found" for action in actions)

    asyncio.run(go())


def test_apply_overrides_rejects_invalid_override_value() -> None:
    email = f"byte-{uuid4().hex[:8]}@byte.local"
    org_id, _ = _bootstrap_user(email)
    raw = json.dumps([{"email": email, "override": "maybe"}])

    async def go() -> None:
        async with SessionLocal() as session:
            actions = await apply_overrides_from_env(session, env_value=raw)
            assert actions == []
            org = await session.get(Organization, org_id)
            assert org is not None
            assert org.media_pipeline_override == "unset"

    asyncio.run(go())


def test_apply_overrides_handles_malformed_json() -> None:
    async def go() -> None:
        async with SessionLocal() as session:
            actions = await apply_overrides_from_env(session, env_value="{ not json }")
            assert actions == []

    asyncio.run(go())


def test_apply_overrides_handles_non_list_json() -> None:
    async def go() -> None:
        async with SessionLocal() as session:
            actions = await apply_overrides_from_env(session, env_value='{"email":"x","override":"on"}')
            assert actions == []

    asyncio.run(go())
