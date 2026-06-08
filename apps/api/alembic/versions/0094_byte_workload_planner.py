"""Byte Agent Workload Planner (BAWP) tables

Two additive tables that back ``bytevion plan`` - a NO-EXECUTION cost-based query optimizer that
compiles a coding task into a costed step plan over models/routes/caches before one provider token is
spent.

1. ``byte_workload_plans``: one row per compiled plan - the signed plan IR, the projected vs baseline
   economics (cost/latency/tokens-saved), the proven-never-worse dominance verdict, and the
   calibration provenance (``cost_model_source`` calibrated|cold|mixed + ``min_evidence_n``). The task
   is stored encrypted at rest (``task_text_cipher``). Unique on ``(org_id, plan_hash)`` so a
   deterministic re-plan of the same task upserts rather than duplicates.

2. ``byte_plan_nodes``: one row per plan node (a costed step over a deterministic ``work_class_hash``)
   carrying the projected per-node deltas + the per-node layer plan + the calibration evidence count,
   and (after ``--execute``) the reconciled actual deltas joined back by request_id. Unique on
   ``(plan_id, node_id)`` and indexed on ``work_class_hash``.

Both tables are new and start empty, so the deploy is purely additive and never-worse: existing
traffic is unaffected until a plan is compiled, which only happens behind the default-OFF
``BYTE_WORKLOAD_PLANNER`` flag. Revises 0093.

Revision ID: 0094
Revises: 0093
Create Date: 2026-06-08
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0094"
down_revision = "0093"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "byte_workload_plans",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("plan_hash", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("task_text_cipher", sa.Text(), nullable=False, server_default=""),
        sa.Column("plan_ir_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("projected_cost_usd", sa.Float(), nullable=False, server_default="0"),
        sa.Column("projected_latency_ms", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("projected_tokens_saved", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("baseline_cost_usd", sa.Float(), nullable=False, server_default="0"),
        sa.Column("baseline_latency_ms", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("dominance_status", sa.String(length=40), nullable=False, server_default="neutral"),
        sa.Column("cost_model_source", sa.String(length=20), nullable=False, server_default="cold"),
        sa.Column("min_evidence_n", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("plan_signature", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("status", sa.String(length=40), nullable=False, server_default="planned"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.UniqueConstraint("org_id", "plan_hash", name="uq_byte_workload_plans_org_hash"),
    )
    op.create_index("ix_byte_workload_plans_org_id", "byte_workload_plans", ["org_id"])
    op.create_index("ix_byte_workload_plans_plan_hash", "byte_workload_plans", ["plan_hash"])

    op.create_table(
        "byte_plan_nodes",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("plan_id", sa.Integer(), sa.ForeignKey("byte_workload_plans.id"), nullable=False),
        sa.Column("node_id", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("depends_on_json", sa.Text(), nullable=False, server_default="[]"),
        sa.Column("kind", sa.String(length=40), nullable=False, server_default="route"),
        sa.Column("work_class_hash", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("selected_alias", sa.String(length=120), nullable=False, server_default=""),
        sa.Column("selected_lane", sa.String(length=40), nullable=False, server_default="efficiency"),
        sa.Column("layer_plan_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("projected_cost_delta_usd", sa.Float(), nullable=False, server_default="0"),
        sa.Column("projected_latency_delta_ms", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("cache_hit_probability", sa.Float(), nullable=False, server_default="0"),
        sa.Column("evidence_n", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("actual_cost_delta_usd", sa.Float(), nullable=False, server_default="0"),
        sa.Column("actual_latency_delta_ms", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("status", sa.String(length=40), nullable=False, server_default="planned"),
        sa.UniqueConstraint("plan_id", "node_id", name="uq_byte_plan_nodes_plan_node"),
    )
    op.create_index("ix_byte_plan_nodes_plan_id", "byte_plan_nodes", ["plan_id"])
    op.create_index("ix_byte_plan_nodes_work_class_hash", "byte_plan_nodes", ["work_class_hash"])


def downgrade() -> None:
    op.drop_index("ix_byte_plan_nodes_work_class_hash", table_name="byte_plan_nodes")
    op.drop_index("ix_byte_plan_nodes_plan_id", table_name="byte_plan_nodes")
    op.drop_table("byte_plan_nodes")
    op.drop_index("ix_byte_workload_plans_plan_hash", table_name="byte_workload_plans")
    op.drop_index("ix_byte_workload_plans_org_id", table_name="byte_workload_plans")
    op.drop_table("byte_workload_plans")
