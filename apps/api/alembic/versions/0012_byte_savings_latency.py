"""add savings attribution and latency provenance

Revision ID: 0012_byte_savings_latency
Revises: 0011_byte_model_onboarding
Create Date: 2026-04-27
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0012_byte_savings_latency"
down_revision = "0011_byte_model_onboarding"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("byte_requests") as batch:
        batch.add_column(sa.Column("routing_savings_usd", sa.Float(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("compression_savings_usd", sa.Float(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("cache_savings_usd", sa.Float(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("runtime_savings_usd", sa.Float(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("unattributed_savings_usd", sa.Float(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("baseline_alias", sa.String(length=120), nullable=False, server_default=""))
        batch.add_column(sa.Column("byte_alias", sa.String(length=120), nullable=False, server_default=""))
        batch.add_column(sa.Column("ttft_ms", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("latency_saved_ms", sa.Integer(), nullable=False, server_default="0"))


def downgrade() -> None:
    with op.batch_alter_table("byte_requests") as batch:
        batch.drop_column("latency_saved_ms")
        batch.drop_column("ttft_ms")
        batch.drop_column("byte_alias")
        batch.drop_column("baseline_alias")
        batch.drop_column("unattributed_savings_usd")
        batch.drop_column("runtime_savings_usd")
        batch.drop_column("cache_savings_usd")
        batch.drop_column("compression_savings_usd")
        batch.drop_column("routing_savings_usd")
