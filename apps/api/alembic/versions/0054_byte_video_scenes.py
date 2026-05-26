"""byte_video_scenes table

Revision ID: 0054
Revises: 0053
Create Date: 2026-05-25
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0054"
down_revision = "0053"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "byte_video_scenes",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("attachment_id", sa.String(length=36), sa.ForeignKey("byte_attachments.id"), nullable=False),
        sa.Column("ordinal", sa.Integer, nullable=False, server_default="0"),
        sa.Column("start_ms", sa.Integer, nullable=False, server_default="0"),
        sa.Column("end_ms", sa.Integer, nullable=False, server_default="0"),
        sa.Column("mean_motion", sa.Float, nullable=False, server_default="0"),
        sa.Column("peak_motion", sa.Float, nullable=False, server_default="0"),
        sa.Column("keyframe_count", sa.Integer, nullable=False, server_default="0"),
        sa.Column("summary_cipher", sa.Text, nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("uq_byte_video_scenes_attachment_ordinal", "byte_video_scenes", ["attachment_id", "ordinal"], unique=True)


def downgrade() -> None:
    op.drop_index("uq_byte_video_scenes_attachment_ordinal", table_name="byte_video_scenes")
    op.drop_table("byte_video_scenes")
