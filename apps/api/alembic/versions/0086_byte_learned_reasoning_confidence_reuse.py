"""add learned-model stores (reasoning effort / verifier confidence / detector reuse-validity) + opt-out toggles

Three per-org learned-model tables mirroring byte_router_models (serialized weights in model_json;
status gates shadow->active promotion) and the matching reasoning_learned_enabled /
verifier_confidence_learned_enabled / answer_change_learned_enabled opt-out toggles on
byte_optimization_settings (default ON; the env mode shadow|active is the operator ceiling). Additive
and inert: every model defaults to SHADOW and cold-start == today's heuristic, so an unchanged deploy
is byte-for-byte identical until a model is promoted to active after the held-out + measurement review.

Revision ID: 0086
Revises: 0085
Create Date: 2026-06-02
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0086"
down_revision = "0085"
branch_labels = None
depends_on = None

# (table, default_kind, unique_name, index_name, has_false_reuse)
_TABLES = (
    ("byte_reasoning_models", "byte_reasoning", "uq_byte_reasoning_models_org_kind_version", "ix_byte_reasoning_models_org_id", False),
    ("byte_verifier_confidence_models", "byte_verifier_conf", "uq_byte_verifier_confidence_models_org_kind_version", "ix_byte_verifier_confidence_models_org_id", False),
    ("byte_reuse_validity_models", "byte_answer_change", "uq_byte_reuse_validity_models_org_kind_version", "ix_byte_reuse_validity_models_org_id", True),
)

_SETTINGS_COLUMNS = (
    "reasoning_learned_enabled",
    "verifier_confidence_learned_enabled",
    "answer_change_learned_enabled",
)


def upgrade() -> None:
    for table, default_kind, uq, ix, has_false_reuse in _TABLES:
        columns = [
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
            sa.Column("kind", sa.String(length=80), nullable=False, server_default=default_kind),
            sa.Column("version", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("status", sa.String(length=20), nullable=False, server_default="shadow"),
            sa.Column("model_json", sa.Text(), nullable=False, server_default="{}"),
            sa.Column("n_train", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("auc", sa.Float(), nullable=False, server_default="0"),
        ]
        if has_false_reuse:
            columns.append(sa.Column("false_reuse", sa.Float(), nullable=False, server_default="0"))
        columns.extend(
            [
                sa.Column("holdout_pgr", sa.Float(), nullable=False, server_default="0"),
                sa.Column("trained_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
                sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
                sa.UniqueConstraint("org_id", "kind", "version", name=uq),
            ]
        )
        op.create_table(table, *columns)
        op.create_index(ix, table, ["org_id"])
    for name in _SETTINGS_COLUMNS:
        op.add_column("byte_optimization_settings", sa.Column(name, sa.Boolean(), nullable=False, server_default=sa.true()))


def downgrade() -> None:
    for name in reversed(_SETTINGS_COLUMNS):
        op.drop_column("byte_optimization_settings", name)
    for table, _kind, _uq, ix, _fr in reversed(_TABLES):
        op.drop_index(ix, table_name=table)
        op.drop_table(table)
