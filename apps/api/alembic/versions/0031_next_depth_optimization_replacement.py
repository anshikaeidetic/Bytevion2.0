from alembic import op
import sqlalchemy as sa

revision = "0031_next_depth_optimization_replacement"
down_revision = "0030_byte_chat_message_evidence"
branch_labels = None
depends_on = None


def _columns(conn: sa.engine.Connection, table: str) -> set[str]:
    inspector = sa.inspect(conn)
    try:
        return {column["name"] for column in inspector.get_columns(table)}
    except sa.exc.NoSuchTableError:
        return set()


def _tables(conn: sa.engine.Connection) -> set[str]:
    return set(sa.inspect(conn).get_table_names())


def _indexes(conn: sa.engine.Connection, table: str) -> set[str]:
    inspector = sa.inspect(conn)
    try:
        return {index["name"] for index in inspector.get_indexes(table)}
    except sa.exc.NoSuchTableError:
        return set()


def _add_column_if_missing(conn: sa.engine.Connection, table: str, column: sa.Column) -> None:
    if column.name not in _columns(conn, table):
        op.add_column(table, column)


def _create_index_if_missing(conn: sa.engine.Connection, table: str, name: str, columns: list[str]) -> None:
    if name not in _indexes(conn, table):
        op.create_index(name, table, columns)


def upgrade() -> None:
    conn = op.get_bind()
    for name in (
        "provider_payload_compiler_enabled",
        "session_memory_enabled",
        "verifier_receipts_v2_enabled",
        "streaming_coalescing_enabled",
        "tool_result_cache_enabled",
        "adaptive_calibration_enabled",
        "capability_route_planner_enabled",
        "output_contract_compiler_enabled",
    ):
        _add_column_if_missing(conn, "byte_optimization_settings", sa.Column(name, sa.Boolean(), nullable=False, server_default=sa.true()))

    request_columns = {
        "provider_payload_compiler_status": sa.Column("provider_payload_compiler_status", sa.String(40), nullable=False, server_default=""),
        "payload_bytes_before": sa.Column("payload_bytes_before", sa.Integer(), nullable=False, server_default="0"),
        "payload_bytes_after": sa.Column("payload_bytes_after", sa.Integer(), nullable=False, server_default="0"),
        "payload_bytes_avoided": sa.Column("payload_bytes_avoided", sa.Integer(), nullable=False, server_default="0"),
        "payload_tokens_avoided": sa.Column("payload_tokens_avoided", sa.Integer(), nullable=False, server_default="0"),
        "session_memory_status": sa.Column("session_memory_status", sa.String(40), nullable=False, server_default=""),
        "session_memory_tokens_saved": sa.Column("session_memory_tokens_saved", sa.Integer(), nullable=False, server_default="0"),
        "memory_facts_used": sa.Column("memory_facts_used", sa.Integer(), nullable=False, server_default="0"),
        "tool_result_cache_status": sa.Column("tool_result_cache_status", sa.String(40), nullable=False, server_default=""),
        "tool_result_cache_hit": sa.Column("tool_result_cache_hit", sa.Boolean(), nullable=False, server_default=sa.false()),
        "tool_result_tokens_saved": sa.Column("tool_result_tokens_saved", sa.Integer(), nullable=False, server_default="0"),
        "stream_coalesced_subscribers": sa.Column("stream_coalesced_subscribers", sa.Integer(), nullable=False, server_default="0"),
        "capability_route_reason": sa.Column("capability_route_reason", sa.String(160), nullable=False, server_default=""),
        "capability_score": sa.Column("capability_score", sa.Float(), nullable=False, server_default="0"),
        "calibration_policy_version": sa.Column("calibration_policy_version", sa.Integer(), nullable=False, server_default="1"),
        "output_contract_tokens_saved": sa.Column("output_contract_tokens_saved", sa.Integer(), nullable=False, server_default="0"),
        "verifier_receipt_status": sa.Column("verifier_receipt_status", sa.String(40), nullable=False, server_default=""),
        "verifier_receipt_count": sa.Column("verifier_receipt_count", sa.Integer(), nullable=False, server_default="0"),
        "decision_trace_json": sa.Column("decision_trace_json", sa.Text(), nullable=False, server_default="{}"),
    }
    for column in request_columns.values():
        _add_column_if_missing(conn, "byte_requests", column)

    tables = _tables(conn)
    if "byte_session_memory" not in tables:
        op.create_table(
            "byte_session_memory",
            sa.Column("id", sa.String(36), primary_key=True),
            sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
            sa.Column("user_id", sa.String(36), nullable=False, server_default=""),
            sa.Column("session_id", sa.String(36), nullable=False, server_default=""),
            sa.Column("scope_hash", sa.String(64), nullable=False, server_default=""),
            sa.Column("fact_key", sa.String(64), nullable=False),
            sa.Column("fact_cipher", sa.Text(), nullable=False),
            sa.Column("terms_json", sa.Text(), nullable=False, server_default="[]"),
            sa.Column("token_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("source_request_id", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("sensitivity", sa.String(40), nullable=False, server_default="normal"),
            sa.Column("status", sa.String(40), nullable=False, server_default="ready"),
            sa.Column("reuse_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
            sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
            sa.UniqueConstraint("org_id", "scope_hash", "fact_key", name="uq_byte_session_memory_fact"),
        )
    if "byte_tool_result_cache" not in tables:
        op.create_table(
            "byte_tool_result_cache",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
            sa.Column("tool_name", sa.String(120), nullable=False),
            sa.Column("args_hash", sa.String(64), nullable=False),
            sa.Column("result_cipher", sa.Text(), nullable=False),
            sa.Column("terms_json", sa.Text(), nullable=False, server_default="[]"),
            sa.Column("token_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("ttl_seconds", sa.Integer(), nullable=False, server_default="3600"),
            sa.Column("sensitivity", sa.String(40), nullable=False, server_default="normal"),
            sa.Column("status", sa.String(40), nullable=False, server_default="ready"),
            sa.Column("reuse_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("last_hit_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
            sa.UniqueConstraint("org_id", "tool_name", "args_hash", name="uq_byte_tool_result_cache_args"),
        )
    if "byte_model_capability_observations" not in tables:
        op.create_table(
            "byte_model_capability_observations",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
            sa.Column("alias", sa.String(120), nullable=False),
            sa.Column("model_id", sa.String(240), nullable=False, server_default=""),
            sa.Column("adapter_profile", sa.String(80), nullable=False, server_default=""),
            sa.Column("capability_json", sa.Text(), nullable=False, server_default="{}"),
            sa.Column("request_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("avg_latency_ms", sa.Float(), nullable=False, server_default="0"),
            sa.Column("avg_ttft_ms", sa.Float(), nullable=False, server_default="0"),
            sa.Column("verifier_pass_rate", sa.Float(), nullable=False, server_default="0"),
            sa.Column("avg_cost_usd", sa.Float(), nullable=False, server_default="0"),
            sa.Column("error_rate", sa.Float(), nullable=False, server_default="0"),
            sa.Column("last_reason", sa.String(160), nullable=False, server_default=""),
            sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
            sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
            sa.UniqueConstraint("org_id", "alias", name="uq_byte_model_capability_observations_alias"),
        )
    if "byte_optimization_policies" not in tables:
        op.create_table(
            "byte_optimization_policies",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
            sa.Column("policy_key", sa.String(80), nullable=False, server_default="adaptive"),
            sa.Column("scope_hash", sa.String(64), nullable=False, server_default=""),
            sa.Column("action_key", sa.String(80), nullable=False),
            sa.Column("status", sa.String(40), nullable=False, server_default="observing"),
            sa.Column("reason", sa.String(160), nullable=False, server_default=""),
            sa.Column("confidence", sa.Float(), nullable=False, server_default="0"),
            sa.Column("wins", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("losses", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("no_opportunities", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("version", sa.Integer(), nullable=False, server_default="1"),
            sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
            sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
            sa.UniqueConstraint("org_id", "scope_hash", "action_key", name="uq_byte_optimization_policies_action"),
        )

    for table, indexes in {
        "byte_session_memory": [
            ("ix_byte_session_memory_org_id", ["org_id"]),
            ("ix_byte_session_memory_user_id", ["user_id"]),
            ("ix_byte_session_memory_session_id", ["session_id"]),
            ("ix_byte_session_memory_scope_hash", ["scope_hash"]),
            ("ix_byte_session_memory_source_request_id", ["source_request_id"]),
        ],
        "byte_tool_result_cache": [
            ("ix_byte_tool_result_cache_org_id", ["org_id"]),
            ("ix_byte_tool_result_cache_tool_name", ["tool_name"]),
            ("ix_byte_tool_result_cache_args_hash", ["args_hash"]),
        ],
        "byte_model_capability_observations": [
            ("ix_byte_model_capability_observations_org_id", ["org_id"]),
            ("ix_byte_model_capability_observations_alias", ["alias"]),
        ],
        "byte_optimization_policies": [
            ("ix_byte_optimization_policies_org_id", ["org_id"]),
            ("ix_byte_optimization_policies_policy_key", ["policy_key"]),
            ("ix_byte_optimization_policies_scope_hash", ["scope_hash"]),
            ("ix_byte_optimization_policies_action_key", ["action_key"]),
        ],
    }.items():
        for name, columns in indexes:
            _create_index_if_missing(conn, table, name, columns)


def downgrade() -> None:
    conn = op.get_bind()
    for table in (
        "byte_optimization_policies",
        "byte_model_capability_observations",
        "byte_tool_result_cache",
        "byte_session_memory",
    ):
        if table in _tables(conn):
            op.drop_table(table)
    for table, columns in {
        "byte_requests": [
            "decision_trace_json",
            "verifier_receipt_count",
            "verifier_receipt_status",
            "output_contract_tokens_saved",
            "calibration_policy_version",
            "capability_score",
            "capability_route_reason",
            "stream_coalesced_subscribers",
            "tool_result_tokens_saved",
            "tool_result_cache_hit",
            "tool_result_cache_status",
            "memory_facts_used",
            "session_memory_tokens_saved",
            "session_memory_status",
            "payload_tokens_avoided",
            "payload_bytes_avoided",
            "payload_bytes_after",
            "payload_bytes_before",
            "provider_payload_compiler_status",
        ],
        "byte_optimization_settings": [
            "output_contract_compiler_enabled",
            "capability_route_planner_enabled",
            "adaptive_calibration_enabled",
            "tool_result_cache_enabled",
            "streaming_coalescing_enabled",
            "verifier_receipts_v2_enabled",
            "session_memory_enabled",
            "provider_payload_compiler_enabled",
        ],
    }.items():
        existing = _columns(conn, table)
        for column in columns:
            if column in existing:
                op.drop_column(table, column)
