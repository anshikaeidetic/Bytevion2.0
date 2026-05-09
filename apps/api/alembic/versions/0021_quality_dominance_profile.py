"""Add Byte quality dominance and profile metrics."""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0021_quality_dominance_profile"
down_revision = "0020_code_workspace_active_path"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("byte_requests", sa.Column("dominance_status", sa.String(length=40), nullable=False, server_default="neutral"))
    op.add_column("byte_requests", sa.Column("quality_reasons_json", sa.Text(), nullable=False, server_default="[]"))
    op.add_column("byte_requests", sa.Column("stage_timings_json", sa.Text(), nullable=False, server_default="{}"))
    op.add_column("byte_requests", sa.Column("provider_latency_ms", sa.Integer(), nullable=False, server_default="0"))
    op.add_column("byte_requests", sa.Column("byte_overhead_ms", sa.Integer(), nullable=False, server_default="0"))
    op.add_column("byte_requests", sa.Column("cost_delta_usd", sa.Float(), nullable=False, server_default="0"))
    op.add_column("byte_requests", sa.Column("latency_delta_ms", sa.Integer(), nullable=False, server_default="0"))
    op.add_column("byte_requests", sa.Column("token_delta", sa.Integer(), nullable=False, server_default="0"))
    op.add_column("byte_requests", sa.Column("dominant_savings_usd", sa.Float(), nullable=False, server_default="0"))
    op.add_column("byte_optimization_benchmark_runs", sa.Column("dominance_status", sa.String(length=40), nullable=False, server_default="neutral"))


def downgrade() -> None:
    op.drop_column("byte_optimization_benchmark_runs", "dominance_status")
    op.drop_column("byte_requests", "dominant_savings_usd")
    op.drop_column("byte_requests", "token_delta")
    op.drop_column("byte_requests", "latency_delta_ms")
    op.drop_column("byte_requests", "cost_delta_usd")
    op.drop_column("byte_requests", "byte_overhead_ms")
    op.drop_column("byte_requests", "provider_latency_ms")
    op.drop_column("byte_requests", "stage_timings_json")
    op.drop_column("byte_requests", "quality_reasons_json")
    op.drop_column("byte_requests", "dominance_status")
