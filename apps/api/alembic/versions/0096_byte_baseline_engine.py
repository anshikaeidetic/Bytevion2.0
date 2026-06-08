"""Byte versioned org-constrained baseline engine + savings-proof labels (Wave 1)

Backs the leak-proof SAVINGS/PROOF ledger: savings becomes a confidence-scored counterfactual computed
by a VERSIONED, org-constrained baseline engine that can only ever quote the org's OWN enabled+verified
aliases at PINNED price snapshots, never a fictional model.

1. ``byte_baseline_policies``: one row per (org_id, version) - the append-only frozen baseline policy.
   ``status`` active|superseded; ``baseline_snapshot_ids_json`` is the frozen per-route snapshot set the
   version was minted against (the staleness oracle compares the live snapshot to it). Unique on
   (org_id, version).

2. ``byte_baseline_routes``: one row per frozen route (policy_version, work_class_hash, alias) carrying
   the empirical ``route_probability`` P(r | work_class_hash, policy_version) and the pinned
   ``price_snapshot_id``. Unique on (org_id, policy_version, work_class_hash, alias).

3. ``byte_router_decisions.work_class_hash``: the deterministic intent class the request routed under, so
   the engine can estimate P(r) over the org's own incumbent/precision-lane history.

4. ``byte_requests`` gains four additive proof columns: ``baseline_policy_version`` (pinned policy),
   ``confidence_score`` + ``confidence_state`` (log-only label), ``savings_status`` (the proof taxonomy).

Everything is additive with server defaults; the two new tables start empty and the engine derives a v1
lazily, so the deploy is purely additive and never-worse - existing traffic and the existing savings math
are unaffected until a policy exists. Revises 0095 (single head).

Revision ID: 0096
Revises: 0095
Create Date: 2026-06-09
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0096"
down_revision = "0095"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "byte_baseline_policies",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("status", sa.String(length=40), nullable=False, server_default="active"),
        sa.Column("confidence_state", sa.String(length=40), nullable=False, server_default="cold"),
        sa.Column("frozen_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("baseline_snapshot_ids_json", sa.Text(), nullable=False, server_default="[]"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.UniqueConstraint("org_id", "version", name="uq_byte_baseline_policies_org_version"),
    )
    op.create_index("ix_byte_baseline_policies_org_id", "byte_baseline_policies", ["org_id"])
    op.create_index("ix_byte_baseline_policies_version", "byte_baseline_policies", ["version"])

    op.create_table(
        "byte_baseline_routes",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("policy_version", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("work_class_hash", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("alias", sa.String(length=120), nullable=False, server_default=""),
        sa.Column("route_probability", sa.Float(), nullable=False, server_default="0"),
        sa.Column("price_snapshot_id", sa.String(length=36), nullable=False, server_default=""),
        sa.Column("evidence_n", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.UniqueConstraint("org_id", "policy_version", "work_class_hash", "alias", name="uq_byte_baseline_routes_key"),
    )
    op.create_index("ix_byte_baseline_routes_org_id", "byte_baseline_routes", ["org_id"])
    op.create_index("ix_byte_baseline_routes_policy_version", "byte_baseline_routes", ["policy_version"])
    op.create_index("ix_byte_baseline_routes_work_class_hash", "byte_baseline_routes", ["work_class_hash"])

    op.add_column(
        "byte_router_decisions",
        sa.Column("work_class_hash", sa.String(length=64), nullable=False, server_default=""),
    )
    op.create_index("ix_byte_router_decisions_work_class_hash", "byte_router_decisions", ["work_class_hash"])

    op.add_column("byte_requests", sa.Column("baseline_policy_version", sa.Integer(), nullable=False, server_default="0"))
    op.add_column("byte_requests", sa.Column("confidence_score", sa.Float(), nullable=False, server_default="0"))
    op.add_column("byte_requests", sa.Column("confidence_state", sa.String(length=40), nullable=False, server_default="estimated"))
    op.add_column("byte_requests", sa.Column("savings_status", sa.String(length=40), nullable=False, server_default="estimated"))


def downgrade() -> None:
    op.drop_column("byte_requests", "savings_status")
    op.drop_column("byte_requests", "confidence_state")
    op.drop_column("byte_requests", "confidence_score")
    op.drop_column("byte_requests", "baseline_policy_version")

    op.drop_index("ix_byte_router_decisions_work_class_hash", table_name="byte_router_decisions")
    op.drop_column("byte_router_decisions", "work_class_hash")

    op.drop_index("ix_byte_baseline_routes_work_class_hash", table_name="byte_baseline_routes")
    op.drop_index("ix_byte_baseline_routes_policy_version", table_name="byte_baseline_routes")
    op.drop_index("ix_byte_baseline_routes_org_id", table_name="byte_baseline_routes")
    op.drop_table("byte_baseline_routes")

    op.drop_index("ix_byte_baseline_policies_version", table_name="byte_baseline_policies")
    op.drop_index("ix_byte_baseline_policies_org_id", table_name="byte_baseline_policies")
    op.drop_table("byte_baseline_policies")
