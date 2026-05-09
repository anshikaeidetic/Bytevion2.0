from alembic import op
import sqlalchemy as sa

revision = "0029"
down_revision = "0028"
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
    enabled_value = "TRUE" if conn.dialect.name == "postgresql" else "1"
    disabled_value = "FALSE" if conn.dialect.name == "postgresql" else "0"
    for column in [
        sa.Column("section_reuse_enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("context_distill_enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("output_bound_enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("runtime_evidence_enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("multi_model_routing_enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
    ]:
        _add_column_if_missing(conn, "byte_optimization_settings", column)

    existing = _columns(conn, "byte_optimization_settings")
    assignments = []
    for name in [
        "compression_enabled",
        "code_context_optimizer_enabled",
        "deep_context_enabled",
        "step_reuse_enabled",
        "dictionary_compression_enabled",
        "code_delta_enabled",
        "tool_contract_enabled",
        "output_contract_enabled",
        "reasoning_governor_enabled",
        "typed_context_enabled",
    ]:
        if name in existing:
            assignments.append(f"{name} = {disabled_value}")
    for name in [
        "work_graph_enabled",
        "answer_change_detector_enabled",
        "deterministic_verifier_enabled",
        "quality_guard_enabled",
        "section_reuse_enabled",
        "context_distill_enabled",
        "output_bound_enabled",
        "runtime_evidence_enabled",
        "context_reuse_enabled",
        "provider_cache_signals_enabled",
        "native_outcomes_enabled",
        "prefix_cache_enabled",
        "multi_model_routing_enabled",
    ]:
        if name in existing:
            assignments.append(f"{name} = {enabled_value}")
    if assignments:
        op.execute(f"UPDATE byte_optimization_settings SET {', '.join(assignments)}")


def downgrade() -> None:
    conn = op.get_bind()
    existing = _columns(conn, "byte_optimization_settings")
    for name in [
        "multi_model_routing_enabled",
        "runtime_evidence_enabled",
        "output_bound_enabled",
        "context_distill_enabled",
        "section_reuse_enabled",
    ]:
        if name in existing:
            op.drop_column("byte_optimization_settings", name)
