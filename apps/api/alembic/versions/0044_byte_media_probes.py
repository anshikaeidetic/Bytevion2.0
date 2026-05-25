"""byte_media_probes table with paired single-model and multi-model baselines

Revision ID: 0044
Revises: 0043
Create Date: 2026-05-25
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0044"
down_revision = "0043"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "byte_media_probes",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("org_id", sa.Integer, sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("request_id", sa.Integer, sa.ForeignKey("byte_requests.id"), nullable=True),
        sa.Column("modality", sa.String(length=20), nullable=False, server_default=""),
        sa.Column("qclass", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("provider_chosen", sa.String(length=80), nullable=False, server_default=""),
        sa.Column("byte_cost_usd", sa.Float, nullable=False, server_default="0"),
        sa.Column("byte_latency_ms", sa.Integer, nullable=False, server_default="0"),
        sa.Column("byte_output_hash", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("single_model_baseline_provider", sa.String(length=80), nullable=False, server_default=""),
        sa.Column("single_model_baseline_alias", sa.String(length=120), nullable=False, server_default=""),
        sa.Column("single_model_baseline_cost_usd", sa.Float, nullable=True),
        sa.Column("single_model_baseline_latency_ms", sa.Integer, nullable=True),
        sa.Column("single_model_baseline_output_hash", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("single_model_signed_cost_delta", sa.Float, nullable=True),
        sa.Column("single_model_signed_latency_delta", sa.Integer, nullable=True),
        sa.Column("single_model_accuracy_score", sa.Float, nullable=True),
        sa.Column("multi_model_baseline_provider", sa.String(length=80), nullable=False, server_default=""),
        sa.Column("multi_model_baseline_alias", sa.String(length=120), nullable=False, server_default=""),
        sa.Column("multi_model_baseline_cost_usd", sa.Float, nullable=True),
        sa.Column("multi_model_baseline_latency_ms", sa.Integer, nullable=True),
        sa.Column("multi_model_baseline_output_hash", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("multi_model_signed_cost_delta", sa.Float, nullable=True),
        sa.Column("multi_model_signed_latency_delta", sa.Integer, nullable=True),
        sa.Column("multi_model_accuracy_score", sa.Float, nullable=True),
        sa.Column("accuracy_method", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("judge_model", sa.String(length=120), nullable=False, server_default=""),
        sa.Column("dominance_status", sa.String(length=40), nullable=False, server_default="neutral"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_byte_media_probes_org_created", "byte_media_probes", ["org_id", sa.text("created_at DESC")])
    op.create_index("ix_byte_media_probes_request", "byte_media_probes", ["request_id"])
    op.create_index(
        "ix_byte_media_probes_wins",
        "byte_media_probes",
        ["org_id", "dominance_status"],
        postgresql_where=sa.text("dominance_status = 'win'"),
        sqlite_where=sa.text("dominance_status = 'win'"),
    )


def downgrade() -> None:
    op.drop_index("ix_byte_media_probes_wins", table_name="byte_media_probes")
    op.drop_index("ix_byte_media_probes_request", table_name="byte_media_probes")
    op.drop_index("ix_byte_media_probes_org_created", table_name="byte_media_probes")
    op.drop_table("byte_media_probes")
