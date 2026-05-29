"""Session metadata on refresh tokens + org data-retention window

Adds ip/user-agent/client/last-used to byte_refresh_tokens so a user can review and
revoke active sessions, and retention_days on byte_organizations for GDPR-style purge.

Revision ID: 0073
Revises: 0072
Create Date: 2026-05-30
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0073"
down_revision = "0072"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("byte_refresh_tokens") as batch:
        batch.add_column(sa.Column("ip_address", sa.String(length=64), nullable=False, server_default=""))
        batch.add_column(sa.Column("user_agent", sa.String(length=320), nullable=False, server_default=""))
        batch.add_column(sa.Column("client_name", sa.String(length=160), nullable=False, server_default=""))
        batch.add_column(sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True))
    with op.batch_alter_table("byte_organizations") as batch:
        batch.add_column(sa.Column("retention_days", sa.Integer(), nullable=False, server_default="0"))


def downgrade() -> None:
    with op.batch_alter_table("byte_organizations") as batch:
        batch.drop_column("retention_days")
    with op.batch_alter_table("byte_refresh_tokens") as batch:
        batch.drop_column("last_used_at")
        batch.drop_column("client_name")
        batch.drop_column("user_agent")
        batch.drop_column("ip_address")
