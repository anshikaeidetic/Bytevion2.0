from alembic import op
import sqlalchemy as sa

revision = "0028_optimization_wiring_truth"
down_revision = "0027_byte_triad_engine"
branch_labels = None
depends_on = None


def _columns(conn: sa.engine.Connection, table: str) -> set[str]:
    inspector = sa.inspect(conn)
    try:
        return {column["name"] for column in inspector.get_columns(table)}
    except sa.exc.NoSuchTableError:
        return set()


def _add_column_if_missing(conn: sa.engine.Connection, table: str, column: sa.Column) -> None:
    if column.name in _columns(conn, table):
        return
    op.add_column(table, column)


def upgrade() -> None:
    conn = op.get_bind()
    for column in [
        sa.Column("output_contract_status", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("typed_context_status", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("typed_context_tokens_saved", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("typed_context_manifest_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("code_delta_status", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("prediction_prepared_tokens", sa.Integer(), nullable=False, server_default="0"),
    ]:
        _add_column_if_missing(conn, "byte_requests", column)


def downgrade() -> None:
    conn = op.get_bind()
    existing = _columns(conn, "byte_requests")
    for name in [
        "prediction_prepared_tokens",
        "code_delta_status",
        "typed_context_manifest_tokens",
        "typed_context_tokens_saved",
        "typed_context_status",
        "output_contract_status",
    ]:
        if name in existing:
            op.drop_column("byte_requests", name)
