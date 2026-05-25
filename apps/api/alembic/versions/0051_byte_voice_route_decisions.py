"""byte_voice_route_decisions table

Revision ID: 0051
Revises: 0050
Create Date: 2026-05-25
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0051"
down_revision = "0050"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "byte_voice_route_decisions",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("request_id", sa.Integer, sa.ForeignKey("byte_requests.id"), nullable=True),
        sa.Column("attachment_id", sa.String(length=36), nullable=False, server_default=""),
        sa.Column("tier_chosen", sa.Integer, nullable=False, server_default="-1"),
        sa.Column("tier_escalated_from", sa.Integer, nullable=False, server_default="-1"),
        sa.Column("escalation_reason", sa.String(length=80), nullable=False, server_default=""),
        sa.Column("provider_chosen", sa.String(length=80), nullable=False, server_default=""),
        sa.Column("provider_latency_ms", sa.Integer, nullable=False, server_default="0"),
        sa.Column("byte_overhead_ms", sa.Integer, nullable=False, server_default="0"),
        sa.Column("direct_cost_estimate_usd", sa.Float, nullable=False, server_default="0"),
        sa.Column("byte_cost_usd", sa.Float, nullable=False, server_default="0"),
        sa.Column("cost_delta_usd", sa.Float, nullable=False, server_default="0"),
        sa.Column("latency_delta_ms", sa.Integer, nullable=False, server_default="0"),
        sa.Column("wer_delta", sa.Float, nullable=False, server_default="0"),
        sa.Column("dominance_status", sa.String(length=40), nullable=False, server_default="neutral"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_byte_voice_route_decisions_request", "byte_voice_route_decisions", ["request_id"])
    op.create_index("ix_byte_voice_route_decisions_attachment", "byte_voice_route_decisions", ["attachment_id"])


def downgrade() -> None:
    op.drop_index("ix_byte_voice_route_decisions_attachment", table_name="byte_voice_route_decisions")
    op.drop_index("ix_byte_voice_route_decisions_request", table_name="byte_voice_route_decisions")
    op.drop_table("byte_voice_route_decisions")
