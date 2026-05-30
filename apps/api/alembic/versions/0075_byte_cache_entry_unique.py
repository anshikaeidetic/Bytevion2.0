"""scope byte_cache_entries uniqueness to (org_id, alias, cache_key)

Concurrent identical requests could each insert a cache row for the same
(org_id, alias, cache_key) because the write path did a SELECT-then-INSERT with
no DB-level guard. Dedupe existing rows (keep the newest per key) and add a
unique constraint so the race resolves to a single upserted row.

Revision ID: 0075
Revises: 0074
Create Date: 2026-05-30
"""

from __future__ import annotations

from alembic import op

revision = "0075"
down_revision = "0074"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Keep the newest row per (org_id, alias, cache_key); drop older duplicates
    # so the unique constraint can be created on existing data. SQLite + Postgres
    # compatible (no-op on an empty table, e.g. the schema-drift check DB).
    op.execute(
        """
        DELETE FROM byte_cache_entries
        WHERE id NOT IN (
            SELECT MAX(id) FROM byte_cache_entries
            GROUP BY org_id, alias, cache_key
        )
        """
    )
    with op.batch_alter_table("byte_cache_entries") as batch:
        batch.create_unique_constraint("uq_byte_cache_entry_key", ["org_id", "alias", "cache_key"])


def downgrade() -> None:
    with op.batch_alter_table("byte_cache_entries") as batch:
        batch.drop_constraint("uq_byte_cache_entry_key", type_="unique")
