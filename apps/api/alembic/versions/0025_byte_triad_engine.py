from alembic import op
import sqlalchemy as sa

revision = "0025_byte_triad_engine"
down_revision = "0024_kv_policy_workspace_slug"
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
        sa.Column("triad_state", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("triad_mode", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("triad_win", sa.Boolean(), nullable=False, server_default=sa.text("0")),
        sa.Column("triad_reason", sa.String(length=160), nullable=False, server_default=""),
        sa.Column("accuracy_state", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("cost_state", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("latency_state", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("projected_cost_delta_usd", sa.Float(), nullable=False, server_default="0"),
        sa.Column("projected_latency_delta_ms", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("projected_tokens_saved", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("actual_cost_delta_usd", sa.Float(), nullable=False, server_default="0"),
        sa.Column("actual_latency_delta_ms", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("actual_tokens_saved", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("byte_added_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("reused_output_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("generated_output_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("repair_attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("repair_status", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("work_class_hash", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("triad_evidence_json", sa.Text(), nullable=False, server_default="{}"),
    ]:
        _add_column_if_missing(conn, "byte_requests", column)

    for column in [
        sa.Column("work_class_hash", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("determinant_hashes_json", sa.Text(), nullable=False, server_default="[]"),
        sa.Column("output_contract_hash", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("answer_shape_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("section_order_json", sa.Text(), nullable=False, server_default="[]"),
    ]:
        _add_column_if_missing(conn, "byte_answer_macros", column)

    indexes = {index["name"] for index in sa.inspect(conn).get_indexes("byte_answer_macros")}
    if "ix_byte_answer_macros_work_class_hash" not in indexes:
        op.create_index("ix_byte_answer_macros_work_class_hash", "byte_answer_macros", ["work_class_hash"], unique=False)

    if not _columns(conn, "byte_triad_ledger"):
        op.create_table(
            "byte_triad_ledger",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
            sa.Column("request_id", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("alias", sa.String(length=120), nullable=False, server_default=""),
            sa.Column("surface", sa.String(length=80), nullable=False, server_default=""),
            sa.Column("triad_state", sa.String(length=40), nullable=False, server_default=""),
            sa.Column("triad_mode", sa.String(length=40), nullable=False, server_default=""),
            sa.Column("triad_win", sa.Boolean(), nullable=False, server_default=sa.text("0")),
            sa.Column("triad_reason", sa.String(length=160), nullable=False, server_default=""),
            sa.Column("accuracy_state", sa.String(length=40), nullable=False, server_default=""),
            sa.Column("cost_state", sa.String(length=40), nullable=False, server_default=""),
            sa.Column("latency_state", sa.String(length=40), nullable=False, server_default=""),
            sa.Column("work_class_hash", sa.String(length=64), nullable=False, server_default=""),
            sa.Column("projected_cost_delta_usd", sa.Float(), nullable=False, server_default="0"),
            sa.Column("projected_latency_delta_ms", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("projected_tokens_saved", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("actual_cost_delta_usd", sa.Float(), nullable=False, server_default="0"),
            sa.Column("actual_latency_delta_ms", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("actual_tokens_saved", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("evidence_json", sa.Text(), nullable=False, server_default="{}"),
            sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        )
    ledger_indexes = {index["name"] for index in sa.inspect(conn).get_indexes("byte_triad_ledger")}
    if "ix_byte_triad_ledger_org_id" not in ledger_indexes:
        op.create_index("ix_byte_triad_ledger_org_id", "byte_triad_ledger", ["org_id"], unique=False)
    if "ix_byte_triad_ledger_request_id" not in ledger_indexes:
        op.create_index("ix_byte_triad_ledger_request_id", "byte_triad_ledger", ["request_id"], unique=False)
    if "ix_byte_triad_ledger_work_class_hash" not in ledger_indexes:
        op.create_index("ix_byte_triad_ledger_work_class_hash", "byte_triad_ledger", ["work_class_hash"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_byte_triad_ledger_work_class_hash", table_name="byte_triad_ledger")
    op.drop_index("ix_byte_triad_ledger_request_id", table_name="byte_triad_ledger")
    op.drop_index("ix_byte_triad_ledger_org_id", table_name="byte_triad_ledger")
    op.drop_table("byte_triad_ledger")
    op.drop_index("ix_byte_answer_macros_work_class_hash", table_name="byte_answer_macros")
    for table, names in {
        "byte_answer_macros": [
            "section_order_json",
            "answer_shape_json",
            "output_contract_hash",
            "determinant_hashes_json",
            "work_class_hash",
        ],
        "byte_requests": [
            "triad_evidence_json",
            "work_class_hash",
            "repair_status",
            "repair_attempts",
            "generated_output_tokens",
            "reused_output_tokens",
            "byte_added_tokens",
            "actual_tokens_saved",
            "actual_latency_delta_ms",
            "actual_cost_delta_usd",
            "projected_tokens_saved",
            "projected_latency_delta_ms",
            "projected_cost_delta_usd",
            "latency_state",
            "cost_state",
            "accuracy_state",
            "triad_reason",
            "triad_win",
            "triad_mode",
            "triad_state",
        ],
    }.items():
        existing = _columns(op.get_bind(), table)
        for name in names:
            if name in existing:
                op.drop_column(table, name)
