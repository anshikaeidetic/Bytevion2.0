"""byte_video_quality_probes table

Revision ID: 0060
Revises: 0059
Create Date: 2026-05-25
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0060"
down_revision = "0059"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "byte_video_quality_probes",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("attachment_id", sa.String(length=36), nullable=False, server_default=""),
        sa.Column("question_hash", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("byte_route", sa.String(length=80), nullable=False, server_default=""),
        sa.Column("baseline_route", sa.String(length=80), nullable=False, server_default=""),
        sa.Column("byte_cost_usd", sa.Float, nullable=False, server_default="0"),
        sa.Column("baseline_cost_usd", sa.Float, nullable=False, server_default="0"),
        sa.Column("byte_latency_ms", sa.Integer, nullable=False, server_default="0"),
        sa.Column("baseline_latency_ms", sa.Integer, nullable=False, server_default="0"),
        sa.Column("accuracy_state", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("dominance_status", sa.String(length=40), nullable=False, server_default="neutral"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_byte_video_quality_probes_attachment", "byte_video_quality_probes", ["attachment_id"])


def downgrade() -> None:
    op.drop_index("ix_byte_video_quality_probes_attachment", table_name="byte_video_quality_probes")
    op.drop_table("byte_video_quality_probes")
