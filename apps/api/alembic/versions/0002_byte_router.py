from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0002_byte_router"
down_revision = "0001_byte_core"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("byte_requests", sa.Column("router_profile", sa.String(length=120), nullable=False, server_default=""))
    op.add_column("byte_requests", sa.Column("router_kind", sa.String(length=80), nullable=False, server_default=""))
    op.add_column("byte_requests", sa.Column("selected_alias", sa.String(length=120), nullable=False, server_default=""))
    op.add_column("byte_requests", sa.Column("decision_score", sa.Float(), nullable=False, server_default="0"))
    op.add_column("byte_requests", sa.Column("threshold", sa.Float(), nullable=False, server_default="0"))

    op.create_table(
        "byte_router_profiles",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("slug", sa.String(length=80), nullable=False),
        sa.Column("label", sa.String(length=160), nullable=False),
        sa.Column("router_kind", sa.String(length=80), nullable=False),
        sa.Column("efficient_alias", sa.String(length=120), nullable=False),
        sa.Column("strong_alias", sa.String(length=120), nullable=False),
        sa.Column("threshold", sa.Float(), nullable=False),
        sa.Column("artifact_ref", sa.String(length=160), nullable=False),
        sa.Column("artifact_config_json", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=40), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_byte_router_profiles_org_id", "byte_router_profiles", ["org_id"])
    op.create_index("ix_byte_router_profiles_slug", "byte_router_profiles", ["slug"], unique=True)

    op.create_table(
        "byte_router_decisions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("profile_slug", sa.String(length=80), nullable=False),
        sa.Column("router_kind", sa.String(length=80), nullable=False),
        sa.Column("selected_alias", sa.String(length=120), nullable=False),
        sa.Column("selected_lane", sa.String(length=40), nullable=False),
        sa.Column("decision_score", sa.Float(), nullable=False),
        sa.Column("threshold", sa.Float(), nullable=False),
        sa.Column("prompt_tokens", sa.Integer(), nullable=False),
        sa.Column("prompt_hash", sa.String(length=32), nullable=False),
        sa.Column("surface", sa.String(length=80), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_byte_router_decisions_org_id", "byte_router_decisions", ["org_id"])
    op.create_index("ix_byte_router_decisions_profile_slug", "byte_router_decisions", ["profile_slug"])

    op.create_table(
        "byte_calibration_runs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("profile_slug", sa.String(length=80), nullable=False),
        sa.Column("target_strong_route_pct", sa.Float(), nullable=False),
        sa.Column("threshold", sa.Float(), nullable=False),
        sa.Column("sample_count", sa.Integer(), nullable=False),
        sa.Column("metrics_json", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=40), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_byte_calibration_runs_org_id", "byte_calibration_runs", ["org_id"])
    op.create_index("ix_byte_calibration_runs_profile_slug", "byte_calibration_runs", ["profile_slug"])

    op.create_table(
        "byte_evaluation_runs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("profile_slug", sa.String(length=80), nullable=False),
        sa.Column("benchmark_label", sa.String(length=160), nullable=False),
        sa.Column("sample_count", sa.Integer(), nullable=False),
        sa.Column("metrics_json", sa.Text(), nullable=False),
        sa.Column("chart_json", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=40), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_byte_evaluation_runs_org_id", "byte_evaluation_runs", ["org_id"])
    op.create_index("ix_byte_evaluation_runs_profile_slug", "byte_evaluation_runs", ["profile_slug"])

    op.create_table(
        "byte_workflow_runs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("workflow_key", sa.String(length=80), nullable=False),
        sa.Column("status", sa.String(length=40), nullable=False),
        sa.Column("summary_json", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_byte_workflow_runs_org_id", "byte_workflow_runs", ["org_id"])
    op.create_index("ix_byte_workflow_runs_workflow_key", "byte_workflow_runs", ["workflow_key"])

    op.create_table(
        "byte_metric_snapshots",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("label", sa.String(length=120), nullable=False),
        sa.Column("metrics_json", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_byte_metric_snapshots_org_id", "byte_metric_snapshots", ["org_id"])


def downgrade() -> None:
    for table in [
        "byte_metric_snapshots",
        "byte_workflow_runs",
        "byte_evaluation_runs",
        "byte_calibration_runs",
        "byte_router_decisions",
        "byte_router_profiles",
    ]:
        op.drop_table(table)
    for column in ["threshold", "decision_score", "selected_alias", "router_kind", "router_profile"]:
        op.drop_column("byte_requests", column)
