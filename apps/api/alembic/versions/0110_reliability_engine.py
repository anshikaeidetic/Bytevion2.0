"""Byte Reliability Engine per-org toggle + per-request status.

byte_optimization_settings.reliability_engine_enabled (default ON) and
byte_requests.reliability_status (the preflight overflow-backstop decision, for the overview
card's measured signal).

Revision ID: 0110
Revises: 0109
Create Date: 2026-06-13
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0110"
down_revision = "0109"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("byte_optimization_settings") as batch:
        batch.add_column(sa.Column("reliability_engine_enabled", sa.Boolean(), nullable=False, server_default=sa.true()))
    with op.batch_alter_table("byte_requests") as batch:
        batch.add_column(sa.Column("reliability_status", sa.String(length=40), nullable=False, server_default=""))


def downgrade() -> None:
    with op.batch_alter_table("byte_requests") as batch:
        batch.drop_column("reliability_status")
    with op.batch_alter_table("byte_optimization_settings") as batch:
        batch.drop_column("reliability_engine_enabled")
