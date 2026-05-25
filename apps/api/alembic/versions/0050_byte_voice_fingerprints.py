"""byte_voice_fingerprints table

Revision ID: 0050
Revises: 0049
Create Date: 2026-05-25
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0050"
down_revision = "0049"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "byte_voice_fingerprints",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("org_id", sa.Integer, sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("content_sha256", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("acoustic_fingerprint", sa.LargeBinary, nullable=False),
        sa.Column("simhash_bucket", sa.Integer, nullable=False, server_default="0"),
        sa.Column("transcript_id", sa.String(length=36), sa.ForeignKey("byte_voice_transcripts.id"), nullable=False),
        sa.Column("duration_ms", sa.Integer, nullable=False, server_default="0"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("uq_byte_voice_fingerprints_org_sha", "byte_voice_fingerprints", ["org_id", "content_sha256"], unique=True)
    op.create_index("ix_byte_voice_fingerprints_org_bucket", "byte_voice_fingerprints", ["org_id", "simhash_bucket"])


def downgrade() -> None:
    op.drop_index("ix_byte_voice_fingerprints_org_bucket", table_name="byte_voice_fingerprints")
    op.drop_index("uq_byte_voice_fingerprints_org_sha", table_name="byte_voice_fingerprints")
    op.drop_table("byte_voice_fingerprints")
