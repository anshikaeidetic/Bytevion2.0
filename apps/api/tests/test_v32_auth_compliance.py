from __future__ import annotations

import asyncio
from typing import Any
from uuid import uuid4

from byte_api.app import create_app
from byte_api.auth import access_token_for, find_or_create_google_user
from byte_api.crypto import totp_now
from byte_api.db import SessionLocal
from byte_api.models import ByteAuditEvent, ByteChatMessage, ByteChatSession, ByteUser
from fastapi.testclient import TestClient
from sqlalchemy import select, text


def _signup(client: TestClient) -> dict[str, Any]:
    suffix = uuid4().hex[:10]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"owner-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Byte Org {suffix}"},
    )
    assert response.status_code == 200, response.text
    return response.json()


async def _add_member(org_id: int, email: str, role: str = "member") -> str:
    async with SessionLocal() as session:
        user = ByteUser(id=str(uuid4()), org_id=org_id, email=email, password_hash="x", role=role)
        session.add(user)
        await session.commit()
        return user.id


async def _token_for(user_id: str) -> str:
    async with SessionLocal() as session:
        user = await session.get(ByteUser, user_id)
        assert user is not None
        return access_token_for(user)


async def _events(action: str) -> list[ByteAuditEvent]:
    async with SessionLocal() as session:
        result = await session.execute(select(ByteAuditEvent).where(ByteAuditEvent.action == action))
        return list(result.scalars())


def test_rbac_member_denied_admin_allowed_and_audited() -> None:
    with TestClient(create_app()) as client:
        owner = _signup(client)
        org_id = int(owner["org"]["id"])
        owner_h = {"Authorization": f"Bearer {owner['access_token']}"}
        member_id = asyncio.run(_add_member(org_id, f"m-{uuid4().hex[:8]}@byte.local"))
        member_h = {"Authorization": f"Bearer {asyncio.run(_token_for(member_id))}"}

        assert client.get("/api/v1/users", headers=member_h).status_code == 403
        listed = client.get("/api/v1/users", headers=owner_h)
        assert listed.status_code == 200
        assert len(listed.json()) >= 2

        promoted = client.post(f"/api/v1/users/{member_id}/role", headers=owner_h, json={"role": "admin"})
        assert promoted.status_code == 200 and promoted.json()["role"] == "admin"

        admin_h = {"Authorization": f"Bearer {asyncio.run(_token_for(member_id))}"}
        assert client.get("/api/v1/users", headers=admin_h).status_code == 200

        changes = asyncio.run(_events("byte.user.role_changed"))
        assert any(e.user_id == owner["user"]["id"] and e.ip_address for e in changes)


def test_last_owner_cannot_be_demoted() -> None:
    with TestClient(create_app()) as client:
        owner = _signup(client)
        owner_h = {"Authorization": f"Bearer {owner['access_token']}"}
        response = client.post(f"/api/v1/users/{owner['user']['id']}/role", headers=owner_h, json={"role": "member"})
        assert response.status_code == 400


def test_login_failure_is_audited_with_context() -> None:
    with TestClient(create_app()) as client:
        owner = _signup(client)
        bad = client.post(
            "/api/v1/auth/login",
            json={"email": owner["user"]["email"], "password": "Wrong-password-123"},
        )
        assert bad.status_code == 401
        failures = [e for e in asyncio.run(_events("byte.auth.login")) if e.status == "failure"]
        assert len(failures) >= 1
        assert failures[0].method == "POST" and failures[0].path.endswith("/auth/login")


def test_mfa_enroll_verify_disable() -> None:
    with TestClient(create_app()) as client:
        owner = _signup(client)
        h = {"Authorization": f"Bearer {owner['access_token']}"}
        enroll = client.post("/api/v1/account/mfa/enroll", headers=h)
        assert enroll.status_code == 200
        secret = enroll.json()["secret"]
        assert enroll.json()["otpauth_uri"].startswith("otpauth://totp/")

        assert client.post("/api/v1/account/mfa/verify", headers=h, json={"code": "000000"}).status_code == 400
        verified = client.post("/api/v1/account/mfa/verify", headers=h, json={"code": totp_now(secret)})
        assert verified.status_code == 200 and verified.json()["mfa_enabled"] is True

        disabled = client.post("/api/v1/account/mfa/disable", headers=h, json={"code": totp_now(secret)})
        assert disabled.status_code == 200 and disabled.json()["mfa_enabled"] is False


def test_sessions_list_and_revoke() -> None:
    with TestClient(create_app()) as client:
        owner = _signup(client)
        h = {"Authorization": f"Bearer {owner['access_token']}"}
        rows = client.get("/api/v1/account/sessions", headers=h)
        assert rows.status_code == 200 and len(rows.json()) >= 1
        sid = rows.json()[0]["id"]
        assert client.delete(f"/api/v1/account/sessions/{sid}", headers=h).status_code == 200
        after = client.get("/api/v1/account/sessions", headers=h).json()
        assert all(row["id"] != sid for row in after)


def test_chat_content_is_encrypted_at_rest() -> None:
    with TestClient(create_app()) as client:
        owner = _signup(client)
        org_id = int(owner["org"]["id"])
        user_id = owner["user"]["id"]

        async def _seed_and_read() -> tuple[str, str]:
            async with SessionLocal() as session:
                chat = ByteChatSession(id=str(uuid4()), org_id=org_id, user_id=user_id, title="t")
                session.add(chat)
                await session.flush()
                message = ByteChatMessage(id=str(uuid4()), session_id=chat.id, role="user", content="secret phi note")
                session.add(message)
                await session.commit()
                message_id = message.id
            async with SessionLocal() as session:
                raw = (
                    await session.execute(
                        text("SELECT content FROM byte_chat_messages WHERE id = :i"), {"i": message_id}
                    )
                ).scalar_one()
                orm = await session.get(ByteChatMessage, message_id)
                assert orm is not None
                return raw, orm.content

        raw, decoded = asyncio.run(_seed_and_read())
        assert raw.startswith("gAAAA")
        assert decoded == "secret phi note"


def test_account_export_and_erasure() -> None:
    with TestClient(create_app()) as client:
        owner = _signup(client)
        org_id = int(owner["org"]["id"])
        owner_h = {"Authorization": f"Bearer {owner['access_token']}"}

        export = client.get("/api/v1/account/export", headers=owner_h)
        assert export.status_code == 200
        assert {"user", "org", "chats"} <= set(export.json())

        member_id = asyncio.run(_add_member(org_id, f"e-{uuid4().hex[:8]}@byte.local"))
        member_h = {"Authorization": f"Bearer {asyncio.run(_token_for(member_id))}"}
        erased = client.delete("/api/v1/account", headers=member_h)
        assert erased.status_code == 200 and erased.json()["status"] == "erased"

        async def _gone() -> ByteUser | None:
            async with SessionLocal() as session:
                return await session.get(ByteUser, member_id)

        assert asyncio.run(_gone()) is None
        assert len(asyncio.run(_events("byte.account.erased"))) >= 1


def test_retention_update() -> None:
    with TestClient(create_app()) as client:
        owner = _signup(client)
        h = {"Authorization": f"Bearer {owner['access_token']}"}
        response = client.patch("/api/v1/org/retention", headers=h, json={"retention_days": 30})
        assert response.status_code == 200 and response.json()["retention_days"] == 30


def test_google_authorize_disabled_by_default() -> None:
    with TestClient(create_app()) as client:
        assert client.get("/api/v1/auth/google/authorize").status_code == 404


def test_find_or_create_google_user_reuses_identity() -> None:
    async def _run() -> tuple[str, str, str, int, int]:
        sub = f"g-{uuid4().hex}"
        email = f"g-{uuid4().hex[:8]}@byte.local"
        async with SessionLocal() as session:
            user1, org1 = await find_or_create_google_user(session, sub=sub, email=email, name="G User", email_verified=True)
            user2, org2 = await find_or_create_google_user(session, sub=sub, email=email, name="G User", email_verified=True)
            return user1.id, user2.id, user1.role, org1.id, org2.id

    id1, id2, role, org1, org2 = asyncio.run(_run())
    assert id1 == id2
    assert role == "owner"
    assert org1 == org2
