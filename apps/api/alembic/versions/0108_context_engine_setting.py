"""Byte Context Engine per-org toggle.

One additive boolean on byte_optimization_settings: context_engine_enabled, default ON
(every layer ships on; orgs opt out from advanced settings).

Revision ID: 0108
Revises: 0107
Create Date: 2026-06-13
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0108"
down_revision = "0107"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("byte_optimization_settings") as batch:
        batch.add_column(sa.Column("context_engine_enabled", sa.Boolean(), nullable=False, server_default=sa.true()))


def downgrade() -> None:
    with op.batch_alter_table("byte_optimization_settings") as batch:
        batch.drop_column("context_engine_enabled")
