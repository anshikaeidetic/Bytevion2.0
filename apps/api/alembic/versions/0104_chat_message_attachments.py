"""Per-message attachment ids on chat messages

The incident's carry gap (A4): a chat turn's attachments were bound to the CURRENT
send only and never persisted, so a follow-up question ("Tell me about this in
pointers.") rebuilt its request without the document. This adds
``byte_chat_messages.attachment_ids_json`` (default ``[]``) so each user turn
records the attachment set it was asked over and the history rebuild can union
session-scoped ids into the outgoing request. Additive only; 0103-style batch
add_column.

Revision ID: 0104
Revises: 0103
Create Date: 2026-06-12
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0104"
down_revision = "0103"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("byte_chat_messages") as batch:
        batch.add_column(sa.Column("attachment_ids_json", sa.Text, nullable=False, server_default="[]"))


def downgrade() -> None:
    with op.batch_alter_table("byte_chat_messages") as batch:
        batch.drop_column("attachment_ids_json")
