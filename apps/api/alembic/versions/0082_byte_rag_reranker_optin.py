"""add per-org Byte Reranker opt-out toggle (default ON)

Independent per-org switch for the Byte Reranker so it can be tuned and measured separately from
the RAG budget controller it used to ride on. Default ON (effective = env rag_reranker_mode permits
AND org enabled). Additive + defaulted, so this migration is safe on an unchanged deploy.

Revision ID: 0082
Revises: 0081
Create Date: 2026-06-01
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0082"
down_revision = "0081"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("byte_optimization_settings", sa.Column("rag_reranker_enabled", sa.Boolean(), nullable=False, server_default=sa.true()))


def downgrade() -> None:
    op.drop_column("byte_optimization_settings", "rag_reranker_enabled")
