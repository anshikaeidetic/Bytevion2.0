"""add cascade_escalated to byte_requests

Phase 2 of the Byte Router program: records when the verification cascade routed a cheap
probe answer up to the strong alias (accuracy-beats-direct). The column is defaulted and
inert until BYTE_ROUTER_CASCADE_MODE=accuracy enables the escalation edge, so this migration
is additive and safe on an unchanged deploy.

Revision ID: 0079
Revises: 0078
Create Date: 2026-05-31
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0079"
down_revision = "0078"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("byte_requests", sa.Column("cascade_escalated", sa.Boolean(), nullable=False, server_default=sa.false()))


def downgrade() -> None:
    op.drop_column("byte_requests", "cascade_escalated")
