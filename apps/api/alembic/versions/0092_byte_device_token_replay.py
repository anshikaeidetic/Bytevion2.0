"""device-token idempotent-replay columns on byte_device_authorizations

Adds two nullable, additive columns so the CLI device-code approve->consume path can replay the
same token on a re-poll within the replay window (a dropped approve response no longer costs the
user their login):

1. ``consumed_at`` (DateTime, nullable): the moment the token was minted/consumed.
2. ``issued_token_cipher`` (Text, nullable): the issued raw CLI token, encrypted at rest with the
   same Fernet helper as the other secrets. Purged (set NULL) once the replay window passes.

Both columns are nullable with no server default, so a row written before they existed reads back
identically and the deploy is never-worse. Revises 0091.

Revision ID: 0092
Revises: 0091
Create Date: 2026-06-03
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0092"
down_revision = "0091"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("byte_device_authorizations", sa.Column("consumed_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("byte_device_authorizations", sa.Column("issued_token_cipher", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column("byte_device_authorizations", "issued_token_cipher")
    op.drop_column("byte_device_authorizations", "consumed_at")
