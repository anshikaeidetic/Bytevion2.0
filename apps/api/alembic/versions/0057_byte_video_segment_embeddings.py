"""byte_video_segment_embeddings table

Revision ID: 0057
Revises: 0056
Create Date: 2026-05-25
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0057"
down_revision = "0056"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "byte_video_segment_embeddings",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("attachment_id", sa.String(length=36), sa.ForeignKey("byte_attachments.id"), nullable=False),
        sa.Column("scene_id", sa.Integer, sa.ForeignKey("byte_video_scenes.id", ondelete="CASCADE"), nullable=False),
        sa.Column("model_tag", sa.String(length=160), nullable=False, server_default=""),
        sa.Column("dim", sa.Integer, nullable=False, server_default="0"),
        sa.Column("vector", sa.LargeBinary, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_byte_video_segment_embeddings_attachment", "byte_video_segment_embeddings", ["attachment_id"])


def downgrade() -> None:
    op.drop_index("ix_byte_video_segment_embeddings_attachment", table_name="byte_video_segment_embeddings")
    op.drop_table("byte_video_segment_embeddings")
