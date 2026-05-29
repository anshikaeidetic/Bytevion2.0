"""preset + optimization_overrides on byte_client_keys

Per-key optimization profile: a Byte key can carry a default preset / overrides
so each integration (Claude Code, Codex, a prod app) gets its own optimization
behavior without changing org-wide settings. Applied at the gateway with
precedence per-request override > per-key profile > org default.

Revision ID: 0070
Revises: 0069
Create Date: 2026-05-29
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0070"
down_revision = "0069"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("byte_client_keys") as batch:
        batch.add_column(sa.Column("preset", sa.String(length=40), nullable=True))
        batch.add_column(sa.Column("optimization_overrides_json", sa.Text, nullable=False, server_default=""))


def downgrade() -> None:
    with op.batch_alter_table("byte_client_keys") as batch:
        batch.drop_column("optimization_overrides_json")
        batch.drop_column("preset")
