"""byte_video_route_decisions table

Revision ID: 0058
Revises: 0057
Create Date: 2026-05-25
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0058"
down_revision = "0057"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "byte_video_route_decisions",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("request_id", sa.Integer, sa.ForeignKey("byte_requests.id"), nullable=True),
        sa.Column("attachment_id", sa.String(length=36), nullable=False, server_default=""),
        sa.Column("chosen_tier", sa.Integer, nullable=False, server_default="-1"),
        sa.Column("chosen_provider", sa.String(length=80), nullable=False, server_default=""),
        sa.Column("question_class", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("transcript_confidence", sa.Float, nullable=False, server_default="0"),
        sa.Column("ocr_density", sa.Float, nullable=False, server_default="0"),
        sa.Column("motion_density", sa.Float, nullable=False, server_default="0"),
        sa.Column("frames_uploaded", sa.Integer, nullable=False, server_default="0"),
        sa.Column("tokens_avoided", sa.Integer, nullable=False, server_default="0"),
        sa.Column("decision_reason", sa.String(length=240), nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_byte_video_route_decisions_attachment", "byte_video_route_decisions", ["attachment_id"])
    op.create_index("ix_byte_video_route_decisions_request", "byte_video_route_decisions", ["request_id"])


def downgrade() -> None:
    op.drop_index("ix_byte_video_route_decisions_request", table_name="byte_video_route_decisions")
    op.drop_index("ix_byte_video_route_decisions_attachment", table_name="byte_video_route_decisions")
    op.drop_table("byte_video_route_decisions")
