"""byte_image_quality_probes table (paired single + multi baselines)

Revision ID: 0064
Revises: 0063
Create Date: 2026-05-27
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0064"
down_revision = "0063"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "byte_image_quality_probes",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("org_id", sa.Integer, sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("attachment_id", sa.String(length=36), nullable=False, server_default=""),
        sa.Column("question_hash", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("byte_route", sa.String(length=80), nullable=False, server_default=""),
        sa.Column("byte_cost_usd", sa.Float, nullable=False, server_default="0"),
        sa.Column("byte_latency_ms", sa.Integer, nullable=False, server_default="0"),
        sa.Column("single_model_baseline_alias", sa.String(length=160), nullable=False, server_default=""),
        sa.Column("single_model_baseline_cost_usd", sa.Float, nullable=True),
        sa.Column("single_model_baseline_latency_ms", sa.Integer, nullable=True),
        sa.Column("single_model_signed_cost_delta", sa.Float, nullable=True),
        sa.Column("single_model_signed_latency_delta", sa.Integer, nullable=True),
        sa.Column("multi_model_baseline_alias", sa.String(length=160), nullable=False, server_default=""),
        sa.Column("multi_model_baseline_cost_usd", sa.Float, nullable=True),
        sa.Column("multi_model_baseline_latency_ms", sa.Integer, nullable=True),
        sa.Column("multi_model_signed_cost_delta", sa.Float, nullable=True),
        sa.Column("multi_model_signed_latency_delta", sa.Integer, nullable=True),
        sa.Column("accuracy_state", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("dominance_status", sa.String(length=40), nullable=False, server_default="neutral"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_byte_image_quality_probes_org_created", "byte_image_quality_probes", ["org_id", sa.text("created_at DESC")])
    op.create_index("ix_byte_image_quality_probes_attachment", "byte_image_quality_probes", ["attachment_id"])


def downgrade() -> None:
    op.drop_index("ix_byte_image_quality_probes_attachment", table_name="byte_image_quality_probes")
    op.drop_index("ix_byte_image_quality_probes_org_created", table_name="byte_image_quality_probes")
    op.drop_table("byte_image_quality_probes")
