"""add the dense canonical-args embedding column for the Byte Tool Result Cache semantic-reuse layer

Adds ``byte_tool_result_cache.vector_json`` (Text, nullable) holding the JSON-encoded dense embedding
of the canonical-args string. The semantic layer (make ``tool_cache_semantic_mode`` live) loads these
vectors as the candidate set on an EXACT MISS and reuses a cached result only when the tool is
read-only AND a calibrated similarity bound is cleared. NULL == no local embedder was available at
write time (a model-less box), in which case the row is simply skipped as a semantic candidate and the
exact-hash path is byte-for-byte unchanged.

Additive + inert: the column is nullable with no server default, so a row written before it existed
reads back identically and a deploy with no embedder behaves exactly as the exact-only cache did
today. Revises 0089.

Revision ID: 0090
Revises: 0089
Create Date: 2026-06-03
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0090"
down_revision = "0089"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "byte_tool_result_cache",
        sa.Column("vector_json", sa.Text(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("byte_tool_result_cache", "vector_json")
