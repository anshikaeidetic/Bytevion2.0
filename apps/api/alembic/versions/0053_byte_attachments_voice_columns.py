"""voice columns on byte_attachments

Revision ID: 0053
Revises: 0052
Create Date: 2026-05-25
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0053"
down_revision = "0052"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("byte_attachments") as batch:
        batch.add_column(sa.Column("voice_fingerprint", sa.String(length=128), nullable=False, server_default=""))
        batch.add_column(sa.Column("voice_transcript_id", sa.String(length=36), nullable=False, server_default=""))
        batch.add_column(sa.Column("voice_tier_last", sa.Integer, nullable=False, server_default="-1"))
        batch.add_column(sa.Column("voice_duration_ms", sa.Integer, nullable=False, server_default="0"))


def downgrade() -> None:
    with op.batch_alter_table("byte_attachments") as batch:
        batch.drop_column("voice_duration_ms")
        batch.drop_column("voice_tier_last")
        batch.drop_column("voice_transcript_id")
        batch.drop_column("voice_fingerprint")
