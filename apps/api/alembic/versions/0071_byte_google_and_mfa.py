"""Google sign-in + TOTP MFA on byte_users

Adds google_sub (nullable, unique) for federated identity and mfa_secret/mfa_enabled
for TOTP multi-factor. Nullable/defaulted so existing rows upgrade cleanly.

Revision ID: 0071
Revises: 0070
Create Date: 2026-05-30
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0071"
down_revision = "0070"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("byte_users") as batch:
        batch.add_column(sa.Column("google_sub", sa.String(length=64), nullable=True))
        batch.add_column(sa.Column("mfa_secret", sa.String(length=64), nullable=False, server_default=""))
        batch.add_column(sa.Column("mfa_enabled", sa.Boolean(), nullable=False, server_default=sa.false()))
        batch.create_index("ix_byte_users_google_sub", ["google_sub"], unique=True)


def downgrade() -> None:
    with op.batch_alter_table("byte_users") as batch:
        batch.drop_index("ix_byte_users_google_sub")
        batch.drop_column("mfa_enabled")
        batch.drop_column("mfa_secret")
        batch.drop_column("google_sub")
