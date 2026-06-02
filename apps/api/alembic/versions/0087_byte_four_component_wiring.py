"""add learned-model stores (triad value / adaptive temperature / self-consistency fan-out) +
the reuse-calibrator state + opt-out toggles + the answer-macro source-prompt column

Three per-org learned-model tables mirroring byte_reasoning_models (serialized weights in model_json;
status gates shadow->active promotion) and the matching triad_learned_enabled /
adaptive_temperature_enabled / self_consistency_enabled opt-out toggles on byte_optimization_settings
(default ON; the env mode shadow|active is the operator ceiling). Plus byte_reuse_calibrator_state
(per org/intent_class/risk_state serialized vCache-class ReuseCalibrator) and
byte_answer_macros.source_prompt_text (the Work-Graph answer-change veto input). Additive and inert:
every model defaults to SHADOW and cold-start == today's heuristic, the calibrator's cold-start equals
the incumbent reuse threshold, and an empty source_prompt_text skips the veto, so an unchanged deploy
is byte-for-byte identical until a model is promoted to active after the held-out + measurement review.

Revision ID: 0087
Revises: 0086
Create Date: 2026-06-02
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0087"
down_revision = "0086"
branch_labels = None
depends_on = None

# (table, default_kind, unique_name, index_name)
_TABLES = (
    ("byte_triad_value_models", "byte_triad", "uq_byte_triad_value_models_org_kind_version", "ix_byte_triad_value_models_org_id"),
    ("byte_adaptive_temp_models", "byte_adaptive_temp", "uq_byte_adaptive_temp_models_org_kind_version", "ix_byte_adaptive_temp_models_org_id"),
    ("byte_self_consistency_models", "byte_self_consistency", "uq_byte_self_consistency_models_org_kind_version", "ix_byte_self_consistency_models_org_id"),
)

_SETTINGS_COLUMNS = (
    "triad_learned_enabled",
    "adaptive_temperature_enabled",
    "self_consistency_enabled",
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

    op.create_table(
        "byte_reuse_calibrator_state",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("intent_class", sa.String(length=40), nullable=False, server_default="default"),
        sa.Column("risk_state", sa.String(length=40), nullable=False, server_default="eligible"),
        sa.Column("calibrator_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("observe_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.UniqueConstraint("org_id", "intent_class", "risk_state", name="uq_byte_reuse_calibrator_state"),
    )
    op.create_index("ix_byte_reuse_calibrator_state_org_id", "byte_reuse_calibrator_state", ["org_id"])

    for name in _SETTINGS_COLUMNS:
        op.add_column("byte_optimization_settings", sa.Column(name, sa.Boolean(), nullable=False, server_default=sa.true()))

    op.add_column("byte_answer_macros", sa.Column("source_prompt_text", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column("byte_answer_macros", "source_prompt_text")
    for name in reversed(_SETTINGS_COLUMNS):
        op.drop_column("byte_optimization_settings", name)
    op.drop_index("ix_byte_reuse_calibrator_state_org_id", table_name="byte_reuse_calibrator_state")
    op.drop_table("byte_reuse_calibrator_state")
    for table, _kind, _uq, ix in reversed(_TABLES):
        op.drop_index(ix, table_name=table)
        op.drop_table(table)
