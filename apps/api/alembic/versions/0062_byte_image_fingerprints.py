"""byte_image_fingerprints table

Revision ID: 0062
Revises: 0061
Create Date: 2026-05-27
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0062"
down_revision = "0061"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "byte_image_fingerprints",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("org_id", sa.Integer, sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("phash_8x8", sa.String(length=32), nullable=False, server_default=""),
        sa.Column("dhash_8x8", sa.String(length=32), nullable=False, server_default=""),
        sa.Column("attachment_id", sa.String(length=36), nullable=False, server_default=""),
        sa.Column("content_sha256", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("classification", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("uq_byte_image_fingerprints_org_attachment", "byte_image_fingerprints", ["org_id", "attachment_id"], unique=True)
    op.create_index("ix_byte_image_fingerprints_org_phash", "byte_image_fingerprints", ["org_id", "phash_8x8"])


def downgrade() -> None:
    op.drop_index("ix_byte_image_fingerprints_org_phash", table_name="byte_image_fingerprints")
    op.drop_index("uq_byte_image_fingerprints_org_attachment", table_name="byte_image_fingerprints")
    op.drop_table("byte_image_fingerprints")
