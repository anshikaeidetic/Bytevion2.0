"""byte_voice_segments table

Revision ID: 0049
Revises: 0048
Create Date: 2026-05-25
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0049"
down_revision = "0048"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "byte_voice_segments",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("transcript_id", sa.String(length=36), sa.ForeignKey("byte_voice_transcripts.id", ondelete="CASCADE"), nullable=False),
        sa.Column("seq", sa.Integer, nullable=False, server_default="0"),
        sa.Column("start_ms", sa.Integer, nullable=False, server_default="0"),
        sa.Column("end_ms", sa.Integer, nullable=False, server_default="0"),
        sa.Column("speaker_label", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("text_cipher", sa.Text, nullable=False, server_default=""),
        sa.Column("confidence", sa.Float, nullable=False, server_default="0"),
        sa.Column("is_hallucination_filtered", sa.Boolean, nullable=False, server_default=sa.text("false")),
        sa.Column("needs_rescore", sa.Boolean, nullable=False, server_default=sa.text("false")),
        sa.Column("embed_vector_id", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("word_timings_json", sa.Text, nullable=False, server_default="[]"),
    )
    op.create_index("ix_byte_voice_segments_transcript_seq", "byte_voice_segments", ["transcript_id", "seq"])
    op.create_index("ix_byte_voice_segments_transcript_start", "byte_voice_segments", ["transcript_id", "start_ms"])


def downgrade() -> None:
    op.drop_index("ix_byte_voice_segments_transcript_start", table_name="byte_voice_segments")
    op.drop_index("ix_byte_voice_segments_transcript_seq", table_name="byte_voice_segments")
    op.drop_table("byte_voice_segments")
