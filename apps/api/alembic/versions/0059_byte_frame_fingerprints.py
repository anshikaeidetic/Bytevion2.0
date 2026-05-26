"""byte_frame_fingerprints table

Revision ID: 0059
Revises: 0058
Create Date: 2026-05-25
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0059"
down_revision = "0058"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "byte_frame_fingerprints",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("org_id", sa.Integer, sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("phash_8x8", sa.String(length=32), nullable=False, server_default=""),
        sa.Column("dhash_8x8", sa.String(length=32), nullable=False, server_default=""),
        sa.Column("attachment_id", sa.String(length=36), nullable=False, server_default=""),
        sa.Column("timestamp_ms", sa.Integer, nullable=False, server_default="0"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("uq_byte_frame_fingerprints_org_phash", "byte_frame_fingerprints", ["org_id", "phash_8x8"], unique=True)


def downgrade() -> None:
    op.drop_index("uq_byte_frame_fingerprints_org_phash", table_name="byte_frame_fingerprints")
    op.drop_table("byte_frame_fingerprints")
