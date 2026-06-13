"""Byte Execution Scheduler (P3) + Computation Ledger (P7) per-org opt-out toggles.

byte_optimization_settings.execution_scheduler_enabled and computation_ledger_enabled, both default
ON -- the customer opts a layer OUT from advanced settings (the env mode stays the operator ceiling).

Revision ID: 0111
Revises: 0110
Create Date: 2026-06-13
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0111"
down_revision = "0110"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("byte_optimization_settings") as batch:
        batch.add_column(sa.Column("execution_scheduler_enabled", sa.Boolean(), nullable=False, server_default=sa.true()))
        batch.add_column(sa.Column("computation_ledger_enabled", sa.Boolean(), nullable=False, server_default=sa.true()))


def downgrade() -> None:
    with op.batch_alter_table("byte_optimization_settings") as batch:
        batch.drop_column("computation_ledger_enabled")
        batch.drop_column("execution_scheduler_enabled")
