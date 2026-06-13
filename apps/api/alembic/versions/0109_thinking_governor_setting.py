"""Byte thinking governor per-org toggle.

One additive boolean on byte_optimization_settings: thinking_governor_enabled, default ON.
Mechanical agentic tool turns run with provider thinking disabled; planning and synthesis
turns keep full thinking.

Revision ID: 0109
Revises: 0108
Create Date: 2026-06-13
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0109"
down_revision = "0108"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("byte_optimization_settings") as batch:
        batch.add_column(sa.Column("thinking_governor_enabled", sa.Boolean(), nullable=False, server_default="1"))


def downgrade() -> None:
    with op.batch_alter_table("byte_optimization_settings") as batch:
        batch.drop_column("thinking_governor_enabled")
