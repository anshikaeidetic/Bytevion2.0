"""add client optimization settings and benchmark runs

Revision ID: 0015_client_optimizations
Revises: 0014_provider_fallback_metrics
Create Date: 2026-04-29
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0015_client_optimizations"
down_revision = "0014_provider_fallback_metrics"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "byte_optimization_settings",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("org_id", sa.Integer(), nullable=False),
        sa.Column("default_mode", sa.String(length=40), nullable=False, server_default="balanced"),
        sa.Column("routing_enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("compression_enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("context_reuse_enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("provider_cache_signals_enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("native_outcomes_enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("provider_fallback_enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("draft_verify_enabled", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("managed_sandbox_enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("managed_sandbox_url_cipher", sa.Text(), nullable=False, server_default=""),
        sa.Column("quality_guard_enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(["org_id"], ["byte_organizations.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("org_id", name="uq_byte_optimization_settings_org"),
    )
    op.create_index(op.f("ix_byte_optimization_settings_org_id"), "byte_optimization_settings", ["org_id"], unique=False)

    op.create_table(
        "byte_optimization_benchmark_runs",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("org_id", sa.Integer(), nullable=False),
        sa.Column("suite", sa.String(length=80), nullable=False, server_default="client_smoke"),
        sa.Column("status", sa.String(length=40), nullable=False, server_default="needs_setup"),
        sa.Column("mode", sa.String(length=40), nullable=False, server_default="balanced"),
        sa.Column("sample_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("model_alias", sa.String(length=120), nullable=False, server_default=""),
        sa.Column("baseline_alias", sa.String(length=120), nullable=False, server_default=""),
        sa.Column("byte_alias", sa.String(length=120), nullable=False, server_default=""),
        sa.Column("cost_delta_usd", sa.Float(), nullable=False, server_default="0"),
        sa.Column("latency_delta_ms", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("ttft_delta_ms", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("tokens_saved", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("cached_input_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("fallback_attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("quality_guard_state", sa.String(length=40), nullable=False, server_default="not_measured"),
        sa.Column("metrics_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(["org_id"], ["byte_organizations.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_byte_optimization_benchmark_runs_org_id"), "byte_optimization_benchmark_runs", ["org_id"], unique=False)


def downgrade() -> None:
    op.drop_index(op.f("ix_byte_optimization_benchmark_runs_org_id"), table_name="byte_optimization_benchmark_runs")
    op.drop_table("byte_optimization_benchmark_runs")
    op.drop_index(op.f("ix_byte_optimization_settings_org_id"), table_name="byte_optimization_settings")
    op.drop_table("byte_optimization_settings")
