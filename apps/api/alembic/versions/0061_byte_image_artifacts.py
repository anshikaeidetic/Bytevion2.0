"""byte_image_artifacts table

Revision ID: 0061
Revises: 0060
Create Date: 2026-05-27
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0061"
down_revision = "0060"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "byte_image_artifacts",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("attachment_id", sa.String(length=36), sa.ForeignKey("byte_attachments.id"), nullable=False),
        sa.Column("width", sa.Integer, nullable=False, server_default="0"),
        sa.Column("height", sa.Integer, nullable=False, server_default="0"),
        sa.Column("format", sa.String(length=20), nullable=False, server_default=""),
        sa.Column("size_bytes_original", sa.Integer, nullable=False, server_default="0"),
        sa.Column("size_bytes_normalized", sa.Integer, nullable=False, server_default="0"),
        sa.Column("phash_8x8", sa.String(length=32), nullable=False, server_default=""),
        sa.Column("dhash_8x8", sa.String(length=32), nullable=False, server_default=""),
        sa.Column("ocr_text_cipher", sa.Text, nullable=False, server_default=""),
        sa.Column("ocr_text_length", sa.Integer, nullable=False, server_default="0"),
        sa.Column("ocr_density", sa.Float, nullable=False, server_default="0"),
        sa.Column("ocr_lines", sa.Integer, nullable=False, server_default="0"),
        sa.Column("classification", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("classification_confidence", sa.Float, nullable=False, server_default="0"),
        sa.Column("edge_density", sa.Float, nullable=False, server_default="0"),
        sa.Column("color_entropy", sa.Float, nullable=False, server_default="0"),
        sa.Column("aspect_ratio", sa.Float, nullable=False, server_default="0"),
        sa.Column("dominant_color_hex", sa.String(length=16), nullable=False, server_default=""),
        sa.Column("preview_uri", sa.Text, nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("uq_byte_image_artifacts_attachment", "byte_image_artifacts", ["attachment_id"], unique=True)
    op.create_index("ix_byte_image_artifacts_phash", "byte_image_artifacts", ["phash_8x8"])


def downgrade() -> None:
    op.drop_index("ix_byte_image_artifacts_phash", table_name="byte_image_artifacts")
    op.drop_index("uq_byte_image_artifacts_attachment", table_name="byte_image_artifacts")
    op.drop_table("byte_image_artifacts")
