"""add byte_compressor_models + byte_reranker_models (C3/R3 learned stores)

Per-org learned models for the Compressor (keep/drop) and Reranker (relevance), mirroring
byte_router_models. Serialized weights live in model_json; status gates shadow->active promotion.
Both tables are inert until BYTE_COMPRESSOR_LEARNED_MODE / BYTE_RAG_RERANKER_LEARNED_MODE promote a
row to active AND a model beats its heuristic on a held-out split, so this migration is additive
and safe on an unchanged deploy.

Revision ID: 0083
Revises: 0082
Create Date: 2026-06-01
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0083"
down_revision = "0082"
branch_labels = None
depends_on = None

_TABLES = (
    ("byte_compressor_models", "byte_compress", "uq_byte_compressor_models_org_kind_version", "ix_byte_compressor_models_org_id"),
    ("byte_reranker_models", "byte_rag_rerank", "uq_byte_reranker_models_org_kind_version", "ix_byte_reranker_models_org_id"),
)


def upgrade() -> None:
    for table, default_kind, uq, ix in _TABLES:
        op.create_table(
            table,
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
            sa.Column("kind", sa.String(length=80), nullable=False, server_default=default_kind),
            sa.Column("version", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("status", sa.String(length=20), nullable=False, server_default="shadow"),
            sa.Column("model_json", sa.Text(), nullable=False, server_default="{}"),
            sa.Column("n_train", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("auc", sa.Float(), nullable=False, server_default="0"),
            sa.Column("holdout_pgr", sa.Float(), nullable=False, server_default="0"),
            sa.Column("trained_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
            sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
            sa.UniqueConstraint("org_id", "kind", "version", name=uq),
        )
        op.create_index(ix, table, ["org_id"])


def downgrade() -> None:
    for table, _kind, _uq, ix in reversed(_TABLES):
        op.drop_index(ix, table_name=table)
        op.drop_table(table)
