"""indexes supporting media fingerprint cache lookups on byte_attachments

Revision ID: 0046
Revises: 0045
Create Date: 2026-05-25
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0046"
down_revision = "0045"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_index(
        "ix_byte_attachments_org_kind_media",
        "byte_attachments",
        ["org_id", "file_kind"],
        postgresql_where=sa.text("file_kind IN ('audio','video')"),
        sqlite_where=sa.text("file_kind IN ('audio','video')"),
    )
    op.create_index("ix_byte_attachments_org_sha", "byte_attachments", ["org_id", "content_sha256"])


def downgrade() -> None:
    op.drop_index("ix_byte_attachments_org_sha", table_name="byte_attachments")
    op.drop_index("ix_byte_attachments_org_kind_media", table_name="byte_attachments")
