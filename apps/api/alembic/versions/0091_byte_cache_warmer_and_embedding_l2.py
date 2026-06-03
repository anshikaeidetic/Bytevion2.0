"""cache-warmer prefix columns on byte_requests + the content-addressed embedding L2 table

Two additive, inert schema changes that light up the cross-request cache warmer and the persistent
embedding L2:

1. ``byte_requests`` gains ``prefix_hash`` (the stable-prefix content hash), ``adapter_profile`` (the
   routed adapter family), and ``message_count``. These let the off-peak warmer pick an org's top-N
   stable prefixes from real traffic. All default to inert empty/zero, so a row written before they
   existed reads back identically and a cold org yields zero warmup candidates.

2. ``byte_embedding_vectors`` is created: a content-addressed persistent L2 for the embedding cache,
   keyed on (provider, model, text_hash) with NO org_id so identical text dedups across orgs. The
   embedding cache reads/writes it through an injectable store and warm-starts the in-process L1 from
   the hottest rows on boot. With the persist flag off the store is never bound, so this is byte-
   identical to today's pure-LRU behavior.

3. ``byte_optimization_settings`` gains ``cache_warmer_enabled`` (per-org opt-OUT, default ON via
   ``sa.true()``); the warmer is additionally env-kill-switched and amortization/frequency gated.

All three changes are purely additive (new columns default to inert values; the new table starts
empty), so the deploy is never-worse. Revises 0090.

Revision ID: 0091
Revises: 0090
Create Date: 2026-06-03
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0091"
down_revision = "0090"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("byte_requests", sa.Column("prefix_hash", sa.String(length=64), nullable=False, server_default=""))
    op.add_column("byte_requests", sa.Column("adapter_profile", sa.String(length=80), nullable=False, server_default=""))
    op.add_column("byte_requests", sa.Column("message_count", sa.Integer(), nullable=False, server_default="0"))
    op.create_index("ix_byte_requests_prefix_hash", "byte_requests", ["prefix_hash"])

    op.create_table(
        "byte_embedding_vectors",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("provider", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("model", sa.String(length=120), nullable=False, server_default=""),
        sa.Column("text_hash", sa.String(length=64), nullable=False),
        sa.Column("dim", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("vector_json", sa.Text(), nullable=False, server_default="[]"),
        sa.Column("hit_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("last_hit_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.UniqueConstraint("provider", "model", "text_hash", name="uq_byte_embedding_vector_key"),
    )
    op.create_index("ix_byte_embedding_vectors_text_hash", "byte_embedding_vectors", ["text_hash"])
    op.create_index("ix_byte_embedding_vectors_provider_model", "byte_embedding_vectors", ["provider", "model"])
    op.create_index("ix_byte_embedding_vectors_hit", "byte_embedding_vectors", ["hit_count", "last_hit_at"])

    op.add_column(
        "byte_optimization_settings",
        sa.Column("cache_warmer_enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
    )


def downgrade() -> None:
    op.drop_column("byte_optimization_settings", "cache_warmer_enabled")

    op.drop_index("ix_byte_embedding_vectors_hit", table_name="byte_embedding_vectors")
    op.drop_index("ix_byte_embedding_vectors_provider_model", table_name="byte_embedding_vectors")
    op.drop_index("ix_byte_embedding_vectors_text_hash", table_name="byte_embedding_vectors")
    op.drop_table("byte_embedding_vectors")

    op.drop_index("ix_byte_requests_prefix_hash", table_name="byte_requests")
    op.drop_column("byte_requests", "message_count")
    op.drop_column("byte_requests", "adapter_profile")
    op.drop_column("byte_requests", "prefix_hash")
