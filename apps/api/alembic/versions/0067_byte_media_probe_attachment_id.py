"""attachment_id on byte_media_probes

Voice probes are written at upload time, before any chat request exists, so
request_id is null and the per-request dashboard drill-down can't find them.
Storing attachment_id lets probes join back to the media they measured.

Revision ID: 0067
Revises: 0066
Create Date: 2026-05-29
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0067"
down_revision = "0066"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("byte_media_probes") as batch:
        batch.add_column(sa.Column("attachment_id", sa.String(length=36), nullable=False, server_default=""))
    with op.batch_alter_table("byte_media_probes") as batch:
        batch.create_index("ix_byte_media_probes_attachment_id", ["attachment_id"])


def downgrade() -> None:
    with op.batch_alter_table("byte_media_probes") as batch:
        batch.drop_index("ix_byte_media_probes_attachment_id")
        batch.drop_column("attachment_id")
