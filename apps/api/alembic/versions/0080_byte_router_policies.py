"""add byte_router_policies (Phase 3 online router policy store)

Per-(intent_class, risk_state, preset) online router policy: the Beta-Bernoulli posteriors for
the two routing arms (route-strong vs route-efficiency) and a small online nudge to the Phase 1
score. The table is inert until BYTE_ROUTER_BANDIT_MODE != off promotes the policy from data
collection (shadow) to score perturbation (active), so this migration is additive and safe on an
unchanged deploy.

Revision ID: 0080
Revises: 0079
Create Date: 2026-05-31
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0080"
down_revision = "0079"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "byte_router_policies",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("scope_hash", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("intent_class", sa.String(length=40), nullable=False, server_default="unknown"),
        sa.Column("risk_state", sa.String(length=40), nullable=False, server_default="eligible"),
        sa.Column("preset", sa.String(length=40), nullable=False, server_default="balanced"),
        sa.Column("kind", sa.String(length=80), nullable=False, server_default="byte_matrix"),
        sa.Column("action_key", sa.String(length=40), nullable=False, server_default="route_strong"),
        sa.Column("alpha_strong", sa.Float(), nullable=False, server_default="1"),
        sa.Column("beta_strong", sa.Float(), nullable=False, server_default="1"),
        sa.Column("alpha_eff", sa.Float(), nullable=False, server_default="1"),
        sa.Column("beta_eff", sa.Float(), nullable=False, server_default="1"),
        sa.Column("nudge_bias", sa.Float(), nullable=False, server_default="0"),
        sa.Column("n_samples", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("wins", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("losses", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("reward_sum", sa.Float(), nullable=False, server_default="0"),
        sa.Column("version", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.UniqueConstraint("org_id", "scope_hash", "action_key", name="uq_byte_router_policies_scope"),
    )
    op.create_index("ix_byte_router_policies_org_id", "byte_router_policies", ["org_id"])
    op.create_index("ix_byte_router_policies_scope_hash", "byte_router_policies", ["scope_hash"])


def downgrade() -> None:
    op.drop_index("ix_byte_router_policies_scope_hash", table_name="byte_router_policies")
    op.drop_index("ix_byte_router_policies_org_id", table_name="byte_router_policies")
    op.drop_table("byte_router_policies")
