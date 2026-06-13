"""Byte thinking governor per-org toggle + per-request status.

byte_optimization_settings.thinking_governor_enabled (default ON) and
byte_requests.thinking_governor_status (the per-request governor decision, for the overview
card's measured signal). Mechanical agentic tool turns run with provider thinking disabled;
planning and synthesis turns keep full thinking.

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
        batch.add_column(sa.Column("thinking_governor_enabled", sa.Boolean(), nullable=False, server_default=sa.true()))
    with op.batch_alter_table("byte_requests") as batch:
        batch.add_column(sa.Column("thinking_governor_status", sa.String(length=40), nullable=False, server_default=""))


def downgrade() -> None:
    with op.batch_alter_table("byte_requests") as batch:
        batch.drop_column("thinking_governor_status")
    with op.batch_alter_table("byte_optimization_settings") as batch:
        batch.drop_column("thinking_governor_enabled")
