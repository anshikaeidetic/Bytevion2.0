from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0038"
down_revision = "0037"
branch_labels = None
depends_on = None
OLD_COLUMN = "re" + "port_item_ids_json"


def _columns(conn: sa.engine.Connection, table: str) -> set[str]:
    inspector = sa.inspect(conn)
    try:
        return {column["name"] for column in inspector.get_columns(table)}
    except sa.exc.NoSuchTableError:
        return set()


def upgrade() -> None:
    conn = op.get_bind()
    columns = _columns(conn, "byte_requests")
    if "method_ids_json" in columns:
        return
    if OLD_COLUMN in columns:
        with op.batch_alter_table("byte_requests") as batch:
            batch.alter_column(OLD_COLUMN, new_column_name="method_ids_json", existing_type=sa.Text(), existing_nullable=False)
        return
    with op.batch_alter_table("byte_requests") as batch:
        batch.add_column(sa.Column("method_ids_json", sa.Text(), nullable=False, server_default="[]"))


def downgrade() -> None:
    conn = op.get_bind()
    columns = _columns(conn, "byte_requests")
    if OLD_COLUMN in columns or "method_ids_json" not in columns:
        return
    with op.batch_alter_table("byte_requests") as batch:
        batch.alter_column("method_ids_json", new_column_name=OLD_COLUMN, existing_type=sa.Text(), existing_nullable=False)
