"""byte_video_chapters table

Revision ID: 0056
Revises: 0055
Create Date: 2026-05-25
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0056"
down_revision = "0055"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "byte_video_chapters",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("attachment_id", sa.String(length=36), sa.ForeignKey("byte_attachments.id"), nullable=False),
        sa.Column("ordinal", sa.Integer, nullable=False, server_default="0"),
        sa.Column("start_ms", sa.Integer, nullable=False, server_default="0"),
        sa.Column("end_ms", sa.Integer, nullable=False, server_default="0"),
        sa.Column("title", sa.String(length=240), nullable=False, server_default=""),
        sa.Column("summary_cipher", sa.Text, nullable=False, server_default=""),
        sa.Column("prefix_hash", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("uq_byte_video_chapters_attachment_ordinal", "byte_video_chapters", ["attachment_id", "ordinal"], unique=True)


def downgrade() -> None:
    op.drop_index("uq_byte_video_chapters_attachment_ordinal", table_name="byte_video_chapters")
    op.drop_table("byte_video_chapters")
