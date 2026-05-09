"""add Byte code context optimizer controls and metrics

Revision ID: 0017_code_context_optimizer
Revises: 0016_endpoint_org_label_scope
Create Date: 2026-04-29
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0017_code_context_optimizer"
down_revision = "0016_endpoint_org_label_scope"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("byte_optimization_settings") as batch:
        batch.add_column(sa.Column("code_context_optimizer_enabled", sa.Boolean(), nullable=False, server_default=sa.true()))
    with op.batch_alter_table("byte_requests") as batch:
        batch.add_column(sa.Column("context_optimizer_status", sa.String(length=40), nullable=False, server_default=""))
        batch.add_column(sa.Column("context_optimizer_reason", sa.String(length=120), nullable=False, server_default=""))
        batch.add_column(sa.Column("context_optimizer_original_tokens", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("context_optimizer_optimized_tokens", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("context_optimizer_tokens_saved", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("context_optimizer_latency_ms", sa.Integer(), nullable=False, server_default="0"))


def downgrade() -> None:
    with op.batch_alter_table("byte_requests") as batch:
        batch.drop_column("context_optimizer_latency_ms")
        batch.drop_column("context_optimizer_tokens_saved")
        batch.drop_column("context_optimizer_optimized_tokens")
        batch.drop_column("context_optimizer_original_tokens")
        batch.drop_column("context_optimizer_reason")
        batch.drop_column("context_optimizer_status")
    with op.batch_alter_table("byte_optimization_settings") as batch:
        batch.drop_column("code_context_optimizer_enabled")
