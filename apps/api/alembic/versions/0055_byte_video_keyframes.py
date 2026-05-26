"""byte_video_keyframes table

Revision ID: 0055
Revises: 0054
Create Date: 2026-05-25
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0055"
down_revision = "0054"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "byte_video_keyframes",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("attachment_id", sa.String(length=36), sa.ForeignKey("byte_attachments.id"), nullable=False),
        sa.Column("scene_id", sa.Integer, sa.ForeignKey("byte_video_scenes.id", ondelete="CASCADE"), nullable=False),
        sa.Column("frame_index", sa.Integer, nullable=False, server_default="0"),
        sa.Column("timestamp_ms", sa.Integer, nullable=False, server_default="0"),
        sa.Column("bytes_uri", sa.String(length=512), nullable=False, server_default=""),
        sa.Column("phash_8x8", sa.String(length=32), nullable=False, server_default=""),
        sa.Column("dhash_8x8", sa.String(length=32), nullable=False, server_default=""),
        sa.Column("ocr_text_cipher", sa.Text, nullable=False, server_default=""),
        sa.Column("caption_cipher", sa.Text, nullable=False, server_default=""),
        sa.Column("width", sa.Integer, nullable=False, server_default="0"),
        sa.Column("height", sa.Integer, nullable=False, server_default="0"),
        sa.Column("blur_score", sa.Float, nullable=False, server_default="0"),
    )
    op.create_index("ix_byte_video_keyframes_attachment_ts", "byte_video_keyframes", ["attachment_id", "timestamp_ms"])
    op.create_index("ix_byte_video_keyframes_phash", "byte_video_keyframes", ["phash_8x8"])


def downgrade() -> None:
    op.drop_index("ix_byte_video_keyframes_phash", table_name="byte_video_keyframes")
    op.drop_index("ix_byte_video_keyframes_attachment_ts", table_name="byte_video_keyframes")
    op.drop_table("byte_video_keyframes")
