"""add byte_router_models (Phase 1 learned router store)

Per-org learned win-probability router models. Serialized weights live in model_json; status
gates shadow->active promotion. The table is inert until BYTE_ROUTER_LEARNED_MODE promotes a
row to active, so this migration is additive and safe on an unchanged deploy.

Revision ID: 0078
Revises: 0077
Create Date: 2026-05-31
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0078"
down_revision = "0077"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "byte_router_models",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("kind", sa.String(length=80), nullable=False, server_default="byte_matrix"),
        sa.Column("version", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("status", sa.String(length=20), nullable=False, server_default="shadow"),
        sa.Column("model_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("n_train", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("auc", sa.Float(), nullable=False, server_default="0"),
        sa.Column("holdout_pgr", sa.Float(), nullable=False, server_default="0"),
        sa.Column("trained_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.UniqueConstraint("org_id", "kind", "version", name="uq_byte_router_models_org_kind_version"),
    )
    op.create_index("ix_byte_router_models_org_id", "byte_router_models", ["org_id"])


def downgrade() -> None:
    op.drop_index("ix_byte_router_models_org_id", table_name="byte_router_models")
    op.drop_table("byte_router_models")
