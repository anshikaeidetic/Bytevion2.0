"""byte_image_route_decisions table

Revision ID: 0063
Revises: 0062
Create Date: 2026-05-27
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0063"
down_revision = "0062"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "byte_image_route_decisions",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("request_id", sa.Integer, sa.ForeignKey("byte_requests.id"), nullable=True),
        sa.Column("attachment_id", sa.String(length=36), nullable=False, server_default=""),
        sa.Column("chosen_tier", sa.Integer, nullable=False, server_default="-1"),
        sa.Column("chosen_provider", sa.String(length=80), nullable=False, server_default=""),
        sa.Column("chosen_alias", sa.String(length=160), nullable=False, server_default=""),
        sa.Column("question_class", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("image_class", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("ocr_density", sa.Float, nullable=False, server_default="0"),
        sa.Column("used_ocr_only_path", sa.Boolean, nullable=False, server_default=sa.text("false")),
        sa.Column("bytes_uploaded", sa.Integer, nullable=False, server_default="0"),
        sa.Column("bytes_avoided", sa.Integer, nullable=False, server_default="0"),
        sa.Column("cost_delta_usd", sa.Float, nullable=False, server_default="0"),
        sa.Column("latency_delta_ms", sa.Integer, nullable=False, server_default="0"),
        sa.Column("dominance_status", sa.String(length=40), nullable=False, server_default="neutral"),
        sa.Column("decision_reason", sa.String(length=240), nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_byte_image_route_decisions_attachment", "byte_image_route_decisions", ["attachment_id"])
    op.create_index("ix_byte_image_route_decisions_request", "byte_image_route_decisions", ["request_id"])


def downgrade() -> None:
    op.drop_index("ix_byte_image_route_decisions_request", table_name="byte_image_route_decisions")
    op.drop_index("ix_byte_image_route_decisions_attachment", table_name="byte_image_route_decisions")
    op.drop_table("byte_image_route_decisions")
