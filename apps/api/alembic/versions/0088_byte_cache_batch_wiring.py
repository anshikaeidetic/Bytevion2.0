"""add the semantic-cache dense vector column + the KV cross-call provider-cache ledger columns

Wires the three already-built cache modules (byte_semantic_cache / byte_kv_cache.provider_plan /
byte_prefix_engine) into the durable schema:

* ``byte_cache_entries.vector_json`` -- the quantized dense embedding of the cached prompt (Text/JSON,
  nullable). Lets the in-memory ByteVectorIndex rewarm across restarts and lets the DB rerank reuse a
  precomputed vector instead of re-embedding. NULL == today's behaviour (no warm boost, re-embed on
  write), so an unchanged deploy is byte-for-byte identical.
* ``byte_kv_cache_events`` cross-call provider-cache ledger columns -- ``provider_cache_state``,
  ``provider_read_tokens``, ``provider_write_tokens``, ``provider_ttl_class``, ``provider_ledger_json``.
  These let ``execute_kv_cache_plan`` persist the observed read/creation tokens + the warm-prefix
  ledger snapshot per (org, route, prefix-hash) that the amortization-gated provider planner reads back.
  All default to the inert legacy values ("not_reported" / 0 / "" / "{}"), so a row written before this
  batch and a row written with the provider planner gated OFF are indistinguishable from today.

Additive + inert: every new column is nullable or server-defaulted to the current behaviour, gated
behind the existing ``provider_cache_signals`` / ``semantic_cache_enabled`` opt-outs. Revises 0087.

Revision ID: 0088
Revises: 0087
Create Date: 2026-06-02
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0088"
down_revision = "0087"
branch_labels = None
depends_on = None


# byte_kv_cache_events cross-call ledger columns: (name, type, server_default).
_KV_EVENT_COLUMNS = (
    ("provider_cache_state", sa.String(length=40), "not_reported"),
    ("provider_read_tokens", sa.Integer(), "0"),
    ("provider_write_tokens", sa.Integer(), "0"),
    ("provider_ttl_class", sa.String(length=8), ""),
    ("provider_ledger_json", sa.Text(), "{}"),
)


def upgrade() -> None:
    op.add_column("byte_cache_entries", sa.Column("vector_json", sa.Text(), nullable=True))
    for name, column_type, default in _KV_EVENT_COLUMNS:
        op.add_column(
            "byte_kv_cache_events",
            sa.Column(name, column_type, nullable=False, server_default=default),
        )


def downgrade() -> None:
    for name, _column_type, _default in reversed(_KV_EVENT_COLUMNS):
        op.drop_column("byte_kv_cache_events", name)
    op.drop_column("byte_cache_entries", "vector_json")
