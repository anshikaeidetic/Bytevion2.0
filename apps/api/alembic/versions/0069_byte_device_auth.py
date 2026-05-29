"""byte_device_authorizations + byte_cli_tokens tables

Terminal-first onboarding: the device-code flow needs a short-lived pending
authorization row (approved from the dashboard), and approved CLIs get a
long-lived personal-access token used as a Bearer on the control plane.

Revision ID: 0069
Revises: 0068
Create Date: 2026-05-29
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0069"
down_revision = "0068"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "byte_device_authorizations",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("device_code_hash", sa.String(length=128), nullable=False),
        sa.Column("user_code", sa.String(length=16), nullable=False),
        sa.Column("org_id", sa.Integer, sa.ForeignKey("byte_organizations.id"), nullable=True),
        sa.Column("user_id", sa.String(length=36), sa.ForeignKey("byte_users.id"), nullable=True),
        sa.Column("status", sa.String(length=20), nullable=False, server_default="pending"),
        sa.Column("client_name", sa.String(length=160), nullable=False, server_default=""),
        sa.Column("interval_seconds", sa.Integer, nullable=False, server_default="5"),
        sa.Column("last_polled_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index(
        "ix_byte_device_authorizations_device_code_hash",
        "byte_device_authorizations",
        ["device_code_hash"],
        unique=True,
    )
    op.create_index(
        "ix_byte_device_authorizations_user_code",
        "byte_device_authorizations",
        ["user_code"],
        unique=True,
    )
    op.create_index("ix_byte_device_authorizations_org_id", "byte_device_authorizations", ["org_id"])
    op.create_index("ix_byte_device_authorizations_user_id", "byte_device_authorizations", ["user_id"])

    op.create_table(
        "byte_cli_tokens",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("org_id", sa.Integer, sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("user_id", sa.String(length=36), sa.ForeignKey("byte_users.id"), nullable=False),
        sa.Column("token_hash", sa.String(length=128), nullable=False),
        sa.Column("token_prefix", sa.String(length=32), nullable=False, server_default=""),
        sa.Column("name", sa.String(length=160), nullable=False, server_default="CLI"),
        sa.Column("scope", sa.String(length=40), nullable=False, server_default="cli"),
        sa.Column("client_name", sa.String(length=160), nullable=False, server_default=""),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("revoked", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_byte_cli_tokens_token_hash", "byte_cli_tokens", ["token_hash"], unique=True)
    op.create_index("ix_byte_cli_tokens_org_id", "byte_cli_tokens", ["org_id"])
    op.create_index("ix_byte_cli_tokens_user_id", "byte_cli_tokens", ["user_id"])


def downgrade() -> None:
    op.drop_index("ix_byte_cli_tokens_user_id", table_name="byte_cli_tokens")
    op.drop_index("ix_byte_cli_tokens_org_id", table_name="byte_cli_tokens")
    op.drop_index("ix_byte_cli_tokens_token_hash", table_name="byte_cli_tokens")
    op.drop_table("byte_cli_tokens")
    op.drop_index("ix_byte_device_authorizations_user_id", table_name="byte_device_authorizations")
    op.drop_index("ix_byte_device_authorizations_org_id", table_name="byte_device_authorizations")
    op.drop_index("ix_byte_device_authorizations_user_code", table_name="byte_device_authorizations")
    op.drop_index("ix_byte_device_authorizations_device_code_hash", table_name="byte_device_authorizations")
    op.drop_table("byte_device_authorizations")
