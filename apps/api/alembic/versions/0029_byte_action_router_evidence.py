from alembic import op
import sqlalchemy as sa

revision = "0029_byte_action_router_evidence"
down_revision = "0028_research_action_methods"
branch_labels = None
depends_on = None


def _columns(conn: sa.engine.Connection, table: str) -> set[str]:
    inspector = sa.inspect(conn)
    try:
        return {column["name"] for column in inspector.get_columns(table)}
    except sa.exc.NoSuchTableError:
        return set()


def _add_column_if_missing(conn: sa.engine.Connection, table: str, column: sa.Column) -> None:
    if column.name not in _columns(conn, table):
        op.add_column(table, column)


def upgrade() -> None:
    conn = op.get_bind()
    for column in [
        sa.Column("action_router_state", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("activated_actions_json", sa.Text(), nullable=False, server_default="[]"),
        sa.Column("skipped_actions_json", sa.Text(), nullable=False, server_default="[]"),
        sa.Column("action_router_decision_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("shared_preflight_ms", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("routed_action_overhead_ms", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("fast_thought_state", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("long_context_policy", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("activated_cost_delta_json", sa.Text(), nullable=False, server_default="{}"),
    ]:
        _add_column_if_missing(conn, "byte_requests", column)


def downgrade() -> None:
    conn = op.get_bind()
    request_columns = _columns(conn, "byte_requests")
    for name in [
        "activated_cost_delta_json",
        "long_context_policy",
        "fast_thought_state",
        "routed_action_overhead_ms",
        "shared_preflight_ms",
        "action_router_decision_json",
        "skipped_actions_json",
        "activated_actions_json",
        "action_router_state",
    ]:
        if name in request_columns:
            op.drop_column("byte_requests", name)
