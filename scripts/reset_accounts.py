"""Factory-reset the workspace data and provision the fixed account set.

Deletes every row from every application table (schema and alembic history stay),
then creates the five provisioned accounts. Destructive by design, so it refuses
to run without BYTE_RESET_CONFIRM=YES.

    BYTE_RESET_CONFIRM=YES BYTE_RESET_PASSWORD_ABHIRAJ=... \
      BYTE_RESET_PASSWORD_SRIHARSHITHA=... \
      BYTE_RESET_PASSWORD_DEMO1=... BYTE_RESET_PASSWORD_DEMO2=... \
      BYTE_RESET_PASSWORD_DEMO3=... python -B scripts/reset_accounts.py
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "apps" / "api"))

ACCOUNTS = [
    {"email": "abhiraj@bytevion.com", "password_env": "BYTE_RESET_PASSWORD_ABHIRAJ", "org": "Byte"},
    {"email": "sriharshitha@bytevion.com", "password_env": "BYTE_RESET_PASSWORD_SRIHARSHITHA", "org": "Byte"},
    {"email": "demo1@bytevion.com", "password_env": "BYTE_RESET_PASSWORD_DEMO1", "org": "Demo One"},
    {"email": "demo2@bytevion.com", "password_env": "BYTE_RESET_PASSWORD_DEMO2", "org": "Demo Two"},
    {"email": "demo3@bytevion.com", "password_env": "BYTE_RESET_PASSWORD_DEMO3", "org": "Demo Three"},
]


async def main() -> None:
    if os.getenv("BYTE_RESET_CONFIRM") != "YES":
        raise SystemExit("refusing: set BYTE_RESET_CONFIRM=YES to wipe all workspace data")
    missing = [account["password_env"] for account in ACCOUNTS if not os.getenv(account["password_env"])]
    if missing:
        raise SystemExit(f"refusing: missing reset password variables: {', '.join(missing)}")

    from byte_api.auth import signup_user
    from byte_api.db import SessionLocal, init_db
    from byte_api.models import Base, ByteUser, Organization
    from sqlalchemy import delete, select

    await init_db()

    async with SessionLocal() as session:
        # Children first: reversed create-order satisfies every FK without raw SQL.
        for table in reversed(Base.metadata.sorted_tables):
            await session.execute(delete(table))
        await session.commit()

        owners: dict[str, tuple] = {}
        for account in ACCOUNTS:
            password = os.environ[account["password_env"]]
            if account["org"] in owners:
                # Additional member of an existing workspace, not a new org.
                _, org = owners[account["org"]]
                from uuid import uuid4

                from byte_api.crypto import hash_password

                user = ByteUser(
                    id=str(uuid4()),
                    org_id=org.id,
                    email=account["email"],
                    password_hash=hash_password(password),
                    role="admin",
                )
                session.add(user)
                await session.commit()
            else:
                user, org = await signup_user(
                    session,
                    email=account["email"],
                    password=password,
                    org_name=account["org"],
                )
                owners[account["org"]] = (user, org)

        users = (await session.execute(select(ByteUser.email, ByteUser.role, ByteUser.org_id))).all()
        org_names = dict((await session.execute(select(Organization.id, Organization.name))).all())
        for email, role, org_id in sorted(users):
            print(f"{email}  role={role}  org={org_names.get(org_id, '?')}")
        print(f"reset complete: {len(users)} accounts")


asyncio.run(main())
