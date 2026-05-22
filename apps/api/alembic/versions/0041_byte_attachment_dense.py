from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0041"
down_revision = "0040"
branch_labels = None
depends_on = None


def _columns(conn: sa.engine.Connection, table: str) -> set[str]:
    inspector = sa.inspect(conn)
    if table not in inspector.get_table_names():
        return set()
    return {column["name"] for column in inspector.get_columns(table)}


def upgrade() -> None:
    conn = op.get_bind()
    existing = _columns(conn, "byte_attachments")
    if not existing:
        return
    additions = (
        ("dense_status", sa.Column("dense_status", sa.String(20), server_default="pending")),
        ("dense_version", sa.Column("dense_version", sa.String(20), server_default="")),
        ("dense_token_estimate", sa.Column("dense_token_estimate", sa.Integer, server_default="0")),
        ("dense_prefix_hash", sa.Column("dense_prefix_hash", sa.String(64), server_default="")),
    )
    for name, column in additions:
        if name not in existing:
            op.add_column("byte_attachments", column)


def downgrade() -> None:
    for name in ("dense_prefix_hash", "dense_token_estimate", "dense_version", "dense_status"):
        op.drop_column("byte_attachments", name)
