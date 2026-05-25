"""byte_voice_transcripts table

Revision ID: 0048
Revises: 0047
Create Date: 2026-05-25
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0048"
down_revision = "0047"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "byte_voice_transcripts",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("attachment_id", sa.String(length=36), sa.ForeignKey("byte_attachments.id"), nullable=False),
        sa.Column("org_id", sa.Integer, sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("transcript_version", sa.Integer, nullable=False, server_default="1"),
        sa.Column("language", sa.String(length=20), nullable=False, server_default=""),
        sa.Column("duration_ms", sa.Integer, nullable=False, server_default="0"),
        sa.Column("spoken_ms", sa.Integer, nullable=False, server_default="0"),
        sa.Column("model_tier", sa.String(length=40), nullable=False, server_default="fingerprint"),
        sa.Column("model_ref", sa.String(length=160), nullable=False, server_default=""),
        sa.Column("wer_estimate", sa.Float, nullable=False, server_default="0"),
        sa.Column("confidence_mean", sa.Float, nullable=False, server_default="0"),
        sa.Column("confidence_min", sa.Float, nullable=False, server_default="0"),
        sa.Column("hallucination_score", sa.Float, nullable=False, server_default="0"),
        sa.Column("segment_count", sa.Integer, nullable=False, server_default="0"),
        sa.Column("transcript_text_cipher", sa.Text, nullable=False, server_default=""),
        sa.Column("token_estimate", sa.Integer, nullable=False, server_default="0"),
        sa.Column("superseded_by", sa.String(length=36), nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("uq_byte_voice_transcripts_attachment_version", "byte_voice_transcripts", ["attachment_id", "transcript_version"], unique=True)
    op.create_index("ix_byte_voice_transcripts_org_created", "byte_voice_transcripts", ["org_id", sa.text("created_at DESC")])


def downgrade() -> None:
    op.drop_index("ix_byte_voice_transcripts_org_created", table_name="byte_voice_transcripts")
    op.drop_index("uq_byte_voice_transcripts_attachment_version", table_name="byte_voice_transcripts")
    op.drop_table("byte_voice_transcripts")
