"""add router_decision_id + router_feature_json to byte_requests

Phase 0 of the Byte Router program: a stable join key from the routing decision to the
realized request, plus the named feature vector used at decision time, so the learned
router/bandit can train on Byte's own outcomes. Both columns are defaulted and inert until
a learned phase is enabled, so this migration is additive and safe on an unchanged deploy.

Revision ID: 0077
Revises: 0076
Create Date: 2026-05-31
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0077"
down_revision = "0076"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("byte_requests", sa.Column("router_decision_id", sa.Integer(), nullable=False, server_default="0"))
    op.add_column("byte_requests", sa.Column("router_feature_json", sa.Text(), nullable=False, server_default="{}"))


def downgrade() -> None:
    op.drop_column("byte_requests", "router_feature_json")
    op.drop_column("byte_requests", "router_decision_id")
