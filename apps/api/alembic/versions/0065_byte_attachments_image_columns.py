"""image columns on byte_attachments

Revision ID: 0065
Revises: 0064
Create Date: 2026-05-27
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0065"
down_revision = "0064"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("byte_attachments") as batch:
        batch.add_column(sa.Column("image_phash", sa.String(length=32), nullable=False, server_default=""))
        batch.add_column(sa.Column("image_classification", sa.String(length=40), nullable=False, server_default=""))
        batch.add_column(sa.Column("image_tier_last", sa.Integer, nullable=False, server_default="-1"))
        batch.add_column(sa.Column("image_artifact_id", sa.Integer, nullable=False, server_default="0"))


def downgrade() -> None:
    with op.batch_alter_table("byte_attachments") as batch:
        batch.drop_column("image_artifact_id")
        batch.drop_column("image_tier_last")
        batch.drop_column("image_classification")
        batch.drop_column("image_phash")
