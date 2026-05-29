"""Auditor-grade context on byte_audit_events

Captures actor + request context (who/where/how) on every audit row so the trail
satisfies SOC 2 CC7 and HIPAA §164.312(b). All columns defaulted for existing rows.

Revision ID: 0072
Revises: 0071
Create Date: 2026-05-30
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0072"
down_revision = "0071"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("byte_audit_events") as batch:
        batch.add_column(sa.Column("user_id", sa.String(length=36), nullable=False, server_default=""))
        batch.add_column(sa.Column("actor_email", sa.String(length=320), nullable=False, server_default=""))
        batch.add_column(sa.Column("ip_address", sa.String(length=64), nullable=False, server_default=""))
        batch.add_column(sa.Column("user_agent", sa.String(length=320), nullable=False, server_default=""))
        batch.add_column(sa.Column("method", sa.String(length=10), nullable=False, server_default=""))
        batch.add_column(sa.Column("path", sa.String(length=240), nullable=False, server_default=""))
        batch.add_column(sa.Column("status", sa.String(length=20), nullable=False, server_default="ok"))
        batch.add_column(sa.Column("error_code", sa.String(length=80), nullable=False, server_default=""))
        batch.add_column(sa.Column("detail_json", sa.Text(), nullable=False, server_default=""))
        batch.create_index("ix_byte_audit_events_user_id", ["user_id"], unique=False)


def downgrade() -> None:
    with op.batch_alter_table("byte_audit_events") as batch:
        batch.drop_index("ix_byte_audit_events_user_id")
        batch.drop_column("detail_json")
        batch.drop_column("error_code")
        batch.drop_column("status")
        batch.drop_column("path")
        batch.drop_column("method")
        batch.drop_column("user_agent")
        batch.drop_column("ip_address")
        batch.drop_column("actor_email")
        batch.drop_column("user_id")
