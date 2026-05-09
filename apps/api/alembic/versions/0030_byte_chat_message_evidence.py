from alembic import op
import sqlalchemy as sa

revision = "0030_byte_chat_message_evidence"
down_revision = "0029_byte_action_router_evidence"
branch_labels = None
depends_on = None


def _columns(conn: sa.engine.Connection, table: str) -> set[str]:
    inspector = sa.inspect(conn)
    try:
        return {column["name"] for column in inspector.get_columns(table)}
    except sa.exc.NoSuchTableError:
        return set()


def _indexes(conn: sa.engine.Connection, table: str) -> set[str]:
    inspector = sa.inspect(conn)
    try:
        return {index["name"] for index in inspector.get_indexes(table)}
    except sa.exc.NoSuchTableError:
        return set()


def _add_column_if_missing(conn: sa.engine.Connection, table: str, column: sa.Column) -> None:
    if column.name not in _columns(conn, table):
        op.add_column(table, column)


def upgrade() -> None:
    conn = op.get_bind()
    _add_column_if_missing(conn, "byte_chat_messages", sa.Column("request_id", sa.Integer(), nullable=False, server_default="0"))
    _add_column_if_missing(conn, "byte_chat_messages", sa.Column("byte_metrics_json", sa.Text(), nullable=False, server_default="{}"))
    if "ix_byte_chat_messages_request_id" not in _indexes(conn, "byte_chat_messages"):
        op.create_index("ix_byte_chat_messages_request_id", "byte_chat_messages", ["request_id"])


def downgrade() -> None:
    conn = op.get_bind()
    indexes = _indexes(conn, "byte_chat_messages")
    if "ix_byte_chat_messages_request_id" in indexes:
        op.drop_index("ix_byte_chat_messages_request_id", table_name="byte_chat_messages")
    columns = _columns(conn, "byte_chat_messages")
    if "byte_metrics_json" in columns:
        op.drop_column("byte_chat_messages", "byte_metrics_json")
    if "request_id" in columns:
        op.drop_column("byte_chat_messages", "request_id")
