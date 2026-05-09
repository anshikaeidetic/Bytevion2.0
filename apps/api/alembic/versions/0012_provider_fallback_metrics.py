"""add native provider fallback request metrics

Revision ID: 0012_provider_fallback_metrics
Revises: 0011_native_provider_outcomes
Create Date: 2026-04-28
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0012_provider_fallback_metrics"
down_revision = "0011_native_provider_outcomes"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("byte_requests") as batch:
        batch.add_column(sa.Column("fallback_attempts", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("fallback_alias", sa.String(length=120), nullable=False, server_default=""))
        batch.add_column(sa.Column("fallback_reason", sa.String(length=80), nullable=False, server_default=""))
        batch.add_column(sa.Column("fallback_status", sa.String(length=40), nullable=False, server_default=""))


def downgrade() -> None:
    with op.batch_alter_table("byte_requests") as batch:
        batch.drop_column("fallback_status")
        batch.drop_column("fallback_reason")
        batch.drop_column("fallback_alias")
        batch.drop_column("fallback_attempts")
