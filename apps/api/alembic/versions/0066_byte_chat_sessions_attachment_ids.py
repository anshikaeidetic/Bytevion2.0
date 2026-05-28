"""attachment_ids_json on byte_chat_sessions

Revision ID: 0066
Revises: 0065
Create Date: 2026-05-28
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0066"
down_revision = "0065"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("byte_chat_sessions") as batch:
        batch.add_column(sa.Column("attachment_ids_json", sa.Text(), nullable=False, server_default="[]"))


def downgrade() -> None:
    with op.batch_alter_table("byte_chat_sessions") as batch:
        batch.drop_column("attachment_ids_json")
