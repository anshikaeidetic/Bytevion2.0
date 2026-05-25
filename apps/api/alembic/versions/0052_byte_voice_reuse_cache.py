"""byte_voice_reuse_cache table

Revision ID: 0052
Revises: 0051
Create Date: 2026-05-25
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0052"
down_revision = "0051"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "byte_voice_reuse_cache",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("org_id", sa.Integer, sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("chunk_fingerprint", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("transcript_segment_id", sa.Integer, sa.ForeignKey("byte_voice_segments.id"), nullable=False),
        sa.Column("duration_ms", sa.Integer, nullable=False, server_default="0"),
        sa.Column("hit_count", sa.Integer, nullable=False, server_default="0"),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("uq_byte_voice_reuse_cache_org_chunk", "byte_voice_reuse_cache", ["org_id", "chunk_fingerprint"], unique=True)


def downgrade() -> None:
    op.drop_index("uq_byte_voice_reuse_cache_org_chunk", table_name="byte_voice_reuse_cache")
    op.drop_table("byte_voice_reuse_cache")
