"""Persist active code project file path."""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0020_code_workspace_active_path"
down_revision = "0019_native_optimization_core"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("byte_code_projects", sa.Column("active_path", sa.String(length=240), nullable=False, server_default=""))


def downgrade() -> None:
    op.drop_column("byte_code_projects", "active_path")
