from alembic import op
import sqlalchemy as sa

revision = "0030"
down_revision = "0029"
branch_labels = None
depends_on = None


def _columns(conn: sa.engine.Connection, table: str) -> set[str]:
    inspector = sa.inspect(conn)
    try:
        return {column["name"] for column in inspector.get_columns(table)}
    except sa.exc.NoSuchTableError:
        return set()


def _tables(conn: sa.engine.Connection) -> set[str]:
    inspector = sa.inspect(conn)
    return set(inspector.get_table_names())


def _add_column_if_missing(conn: sa.engine.Connection, table: str, column: sa.Column) -> None:
    if column.name not in _columns(conn, table):
        op.add_column(table, column)


def upgrade() -> None:
    conn = op.get_bind()
    enabled_value = "TRUE" if conn.dialect.name == "postgresql" else "1"
    disabled_value = "FALSE" if conn.dialect.name == "postgresql" else "0"
    for column in [
        sa.Column("rag_budget_controller_enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("tool_contract_gate_enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("repair_not_retry_enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("gateway_slo_scheduler_enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("batch_offline_enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("reasoning_budget_gate_enabled", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("prediction_prepared_tokens_enabled", sa.Boolean(), nullable=False, server_default=sa.false()),
    ]:
        _add_column_if_missing(conn, "byte_optimization_settings", column)

    for column in [
        sa.Column("tool_contract_status", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("tools_before", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("tools_after", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("rag_budget_status", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("retrieval_chunks_before", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("retrieval_chunks_after", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("retrieval_tokens_before", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("retrieval_tokens_after", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("retrieval_tokens_saved", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("repair_cost_usd", sa.Float(), nullable=False, server_default="0"),
        sa.Column("slo_class", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("queue_wait_ms", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("coalesced_requests", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("batch_job_id", sa.String(length=36), nullable=False, server_default=""),
        sa.Column("savings_ledger_state", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("no_opportunity_reason", sa.String(length=160), nullable=False, server_default=""),
    ]:
        _add_column_if_missing(conn, "byte_requests", column)

    if "byte_batch_jobs" not in _tables(conn):
        op.create_table(
            "byte_batch_jobs",
            sa.Column("id", sa.String(length=36), primary_key=True),
            sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False, index=True),
            sa.Column("created_by", sa.String(length=36), nullable=False, server_default=""),
            sa.Column("status", sa.String(length=40), nullable=False, server_default="queued", index=True),
            sa.Column("model", sa.String(length=120), nullable=False, server_default=""),
            sa.Column("surface", sa.String(length=80), nullable=False, server_default="byte_batch"),
            sa.Column("messages_json", sa.Text(), nullable=False, server_default="[]"),
            sa.Column("metadata_json", sa.Text(), nullable=False, server_default="{}"),
            sa.Column("result_content", sa.Text(), nullable=False, server_default=""),
            sa.Column("metrics_json", sa.Text(), nullable=False, server_default="{}"),
            sa.Column("error_code", sa.String(length=80), nullable=False, server_default=""),
            sa.Column("request_id", sa.Integer(), nullable=False, server_default="0", index=True),
            sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
            sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
            sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        )

    existing = _columns(conn, "byte_optimization_settings")
    assignments = []
    for name in [
        "rag_budget_controller_enabled",
        "tool_contract_gate_enabled",
        "repair_not_retry_enabled",
        "gateway_slo_scheduler_enabled",
        "batch_offline_enabled",
    ]:
        if name in existing:
            assignments.append(f"{name} = {enabled_value}")
    for name in [
        "reasoning_budget_gate_enabled",
        "prediction_prepared_tokens_enabled",
    ]:
        if name in existing:
            assignments.append(f"{name} = {disabled_value}")
    if assignments:
        op.execute(f"UPDATE byte_optimization_settings SET {', '.join(assignments)}")


def downgrade() -> None:
    conn = op.get_bind()
    if "byte_batch_jobs" in _tables(conn):
        op.drop_table("byte_batch_jobs")

    request_columns = _columns(conn, "byte_requests")
    for name in [
        "no_opportunity_reason",
        "savings_ledger_state",
        "batch_job_id",
        "coalesced_requests",
        "queue_wait_ms",
        "slo_class",
        "repair_cost_usd",
        "retrieval_tokens_saved",
        "retrieval_tokens_after",
        "retrieval_tokens_before",
        "retrieval_chunks_after",
        "retrieval_chunks_before",
        "rag_budget_status",
        "tools_after",
        "tools_before",
        "tool_contract_status",
    ]:
        if name in request_columns:
            op.drop_column("byte_requests", name)

    settings_columns = _columns(conn, "byte_optimization_settings")
    for name in [
        "prediction_prepared_tokens_enabled",
        "reasoning_budget_gate_enabled",
        "batch_offline_enabled",
        "gateway_slo_scheduler_enabled",
        "repair_not_retry_enabled",
        "tool_contract_gate_enabled",
        "rag_budget_controller_enabled",
    ]:
        if name in settings_columns:
            op.drop_column("byte_optimization_settings", name)
