"""byte verified optimization core

Revision ID: 0020_byte_verified_optimization_core
Revises: 0019_quality_dominance_profile
Create Date: 2026-05-01 00:00:00.000000
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0020_byte_verified_optimization_core"
down_revision = "0019_quality_dominance_profile"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("byte_optimization_settings") as batch:
        batch.add_column(sa.Column("verified_reuse_enabled", sa.Boolean(), nullable=False, server_default=sa.true()))
        batch.add_column(sa.Column("step_reuse_enabled", sa.Boolean(), nullable=False, server_default=sa.true()))
        batch.add_column(sa.Column("dictionary_compression_enabled", sa.Boolean(), nullable=False, server_default=sa.true()))
        batch.add_column(sa.Column("dependency_context_enabled", sa.Boolean(), nullable=False, server_default=sa.true()))
        batch.add_column(sa.Column("edit_delta_enabled", sa.Boolean(), nullable=False, server_default=sa.true()))
        batch.add_column(sa.Column("tool_contract_enabled", sa.Boolean(), nullable=False, server_default=sa.true()))

    with op.batch_alter_table("byte_requests") as batch:
        batch.add_column(sa.Column("dictionary_tokens_saved", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("step_tokens_saved", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("semantic_risk_state", sa.String(length=40), nullable=False, server_default=""))


def downgrade() -> None:
    with op.batch_alter_table("byte_requests") as batch:
        batch.drop_column("semantic_risk_state")
        batch.drop_column("step_tokens_saved")
        batch.drop_column("dictionary_tokens_saved")

    with op.batch_alter_table("byte_optimization_settings") as batch:
        batch.drop_column("tool_contract_enabled")
        batch.drop_column("edit_delta_enabled")
        batch.drop_column("dependency_context_enabled")
        batch.drop_column("dictionary_compression_enabled")
        batch.drop_column("step_reuse_enabled")
        batch.drop_column("verified_reuse_enabled")
