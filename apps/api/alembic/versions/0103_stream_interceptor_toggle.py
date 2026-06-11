"""Per-org stream interceptor toggle

The stream interceptor (early-close, bounded lookahead shaping, redaction) was the one
content-affecting layer gated only by a platform env, with no per-org opt-out. This adds the
``stream_interceptor_enabled`` column to byte_optimization_settings (default true, matching
today's behavior) so the org column joins BYTE_STREAM_INTERCEPTOR_ENABLED as the second key:
the interceptor arms only when both agree. Additive only; 0045-style batch add_column.

Revision ID: 0103
Revises: 0102
Create Date: 2026-06-11
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0103"
down_revision = "0102"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("byte_optimization_settings") as batch:
        batch.add_column(sa.Column("stream_interceptor_enabled", sa.Boolean, nullable=False, server_default=sa.text("true")))


def downgrade() -> None:
    with op.batch_alter_table("byte_optimization_settings") as batch:
        batch.drop_column("stream_interceptor_enabled")
