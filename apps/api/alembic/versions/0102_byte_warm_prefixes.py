"""Warm-prefix snapshot table for the cache warmer (additive, forward-only)

The off-peak cache warmer used to reconstruct a "prefix" from persisted chat-history rows,
which never token-matched live traffic (wrong message shape, product-surface-only coverage,
and a cache key the live plan writer immediately overrode), so every warm write was paid and
never read. ``byte_warm_prefixes`` stores the EXACT outgoing prefix captured on the execute
path right before the provider call: the leading stable message slice + tools as encrypted
JSON, the final ``prompt_cache_key`` the request actually carried, the adapter family, and a
recurrence counter. One row per (org, alias, prefix_hash), updated in place. Purely additive;
no existing table changes.

Revision ID: 0102
Revises: 0101
Create Date: 2026-06-11
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0102"
down_revision = "0101"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "byte_warm_prefixes",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False, index=True),
        sa.Column("alias", sa.String(length=120), nullable=False, index=True),
        sa.Column("prefix_hash", sa.String(length=64), nullable=False, index=True),
        sa.Column("adapter_profile", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("prompt_cache_key", sa.String(length=160), nullable=False, server_default=""),
        sa.Column("snapshot_cipher", sa.Text(), nullable=False, server_default=""),
        sa.Column("prefix_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("seen_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.UniqueConstraint("org_id", "alias", "prefix_hash", name="uq_byte_warm_prefixes_org_alias_hash"),
    )


def downgrade() -> None:
    op.drop_table("byte_warm_prefixes")
