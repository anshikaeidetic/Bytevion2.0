"""Per-org prompt module toggle

The prompt module (prompt-cache alignment, local splitter, adaptive shots, prompt
distill, repetition rewrite) rewrites the transcript on every request and previously
ran UNCONDITIONALLY — the one content-affecting layer with no org opt-out at all.
This adds the ``prompt_module_enabled`` column to byte_optimization_settings
(default true, matching today's behavior) so an org can turn the whole module off.
Additive only; 0045-style batch add_column.

Revision ID: 0105
Revises: 0104
Create Date: 2026-06-12
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0105"
down_revision = "0104"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("byte_optimization_settings") as batch:
        batch.add_column(sa.Column("prompt_module_enabled", sa.Boolean, nullable=False, server_default=sa.text("true")))


def downgrade() -> None:
    with op.batch_alter_table("byte_optimization_settings") as batch:
        batch.drop_column("prompt_module_enabled")
