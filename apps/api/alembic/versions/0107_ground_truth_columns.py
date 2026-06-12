"""Ground-truth metrics columns on byte_requests.

Five additive columns that make per-request honesty persistable:

  * provider_cached_discount_usd — the PROVIDER's own prompt-cache discount on this
    request (its own surface; never folded into Byte savings_usd).
  * optimization_layers_json     — the typed per-layer attribution rows (tokens moved,
    direction, unit, informational flag) that previously lived only in the in-memory
    metrics dict.
  * forensics_json               — the full per-request story: mutations, cache
    provenance, provider channel, agentic carve-out stamp, round-2 metrics.
  * context_trimmed_tokens       — tokens DELETED from the transcript by session
    memory / window budget / distill; surfaced as telemetry, never booked as savings.
  * context_trim_source          — which layer deleted them.

Additive only; 0045-style batch add_column.

Revision ID: 0107
Revises: 0106
Create Date: 2026-06-12
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0107"
down_revision = "0106"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("byte_requests") as batch:
        batch.add_column(sa.Column("provider_cached_discount_usd", sa.Float(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("optimization_layers_json", sa.Text(), nullable=False, server_default="[]"))
        batch.add_column(sa.Column("forensics_json", sa.Text(), nullable=False, server_default="{}"))
        batch.add_column(sa.Column("context_trimmed_tokens", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("context_trim_source", sa.String(length=40), nullable=False, server_default=""))


def downgrade() -> None:
    with op.batch_alter_table("byte_requests") as batch:
        batch.drop_column("context_trim_source")
        batch.drop_column("context_trimmed_tokens")
        batch.drop_column("forensics_json")
        batch.drop_column("optimization_layers_json")
        batch.drop_column("provider_cached_discount_usd")
