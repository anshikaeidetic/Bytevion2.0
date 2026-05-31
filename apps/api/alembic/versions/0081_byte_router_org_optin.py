"""add per-org Byte Router opt-out toggles (default ON)

Per-org switches for the router phases (learned/cascade/bandit/nway/knn). Default ON so the
optimizations deliver value out of the box; a customer turns any off in settings. Combined
with the operator env ceiling (effective = env permits AND org enabled). Additive + defaulted,
so this migration is safe on an unchanged deploy.

Revision ID: 0081
Revises: 0080
Create Date: 2026-05-31
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0081"
down_revision = "0080"
branch_labels = None
depends_on = None

_COLUMNS = (
    "router_learned_enabled",
    "router_cascade_enabled",
    "router_bandit_enabled",
    "router_nway_enabled",
    "router_knn_enabled",
)


def upgrade() -> None:
    for name in _COLUMNS:
        op.add_column("byte_optimization_settings", sa.Column(name, sa.Boolean(), nullable=False, server_default=sa.true()))


def downgrade() -> None:
    for name in reversed(_COLUMNS):
        op.drop_column("byte_optimization_settings", name)
