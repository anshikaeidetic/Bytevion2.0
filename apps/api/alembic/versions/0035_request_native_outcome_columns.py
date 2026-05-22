import sqlalchemy as sa
from alembic import op

revision = "0035"
down_revision = "0034"
branch_labels = None
depends_on = None


def _columns(conn: sa.engine.Connection, table: str) -> set[str]:
    inspector = sa.inspect(conn)
    try:
        return {column["name"] for column in inspector.get_columns(table)}
    except sa.exc.NoSuchTableError:
        return set()


def upgrade() -> None:
    conn = op.get_bind()
    request_columns = {
        "native_outcome_status": sa.Column("native_outcome_status", sa.String(length=40), nullable=False, server_default=""),
        "context_pressure_score": sa.Column("context_pressure_score", sa.Float(), nullable=False, server_default="0"),
        "context_reuse_state": sa.Column("context_reuse_state", sa.String(length=40), nullable=False, server_default=""),
        "provider_cache_state": sa.Column("provider_cache_state", sa.String(length=40), nullable=False, server_default=""),
        "cached_input_tokens": sa.Column("cached_input_tokens", sa.Integer(), nullable=False, server_default="0"),
    }
    existing = _columns(conn, "byte_requests")
    for name, column in request_columns.items():
        if name not in existing:
            op.add_column("byte_requests", column)

    if not _columns(conn, "byte_usage_daily"):
        op.create_table(
            "byte_usage_daily",
            sa.Column("id", sa.String(length=36), primary_key=True),
            sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
            sa.Column("date", sa.String(length=10), nullable=False),
            sa.Column("total_requests", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("successful_reqs", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("cached_reqs", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("error_reqs", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("total_tokens_in", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("total_tokens_out", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("tokens_saved", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("cost_raw_usd", sa.Float(), nullable=False, server_default="0"),
            sa.Column("cost_byte_usd", sa.Float(), nullable=False, server_default="0"),
            sa.Column("savings_usd", sa.Float(), nullable=False, server_default="0"),
            sa.Column("avg_latency_ms", sa.Float(), nullable=False, server_default="0"),
            sa.Column("p95_latency_ms", sa.Float(), nullable=False, server_default="0"),
            sa.Column("cache_hit_rate", sa.Float(), nullable=False, server_default="0"),
        )
        op.create_index("ix_byte_usage_daily_org_id", "byte_usage_daily", ["org_id"])
        op.create_index("ix_byte_usage_daily_date", "byte_usage_daily", ["date"])

    if not _columns(conn, "byte_model_routing_stats"):
        op.create_table(
            "byte_model_routing_stats",
            sa.Column("id", sa.String(length=36), primary_key=True),
            sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
            sa.Column("date", sa.String(length=10), nullable=False),
            sa.Column("model_name", sa.String(length=120), nullable=False),
            sa.Column("request_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("token_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("cost_usd", sa.Float(), nullable=False, server_default="0"),
        )
        op.create_index("ix_byte_model_routing_stats_org_id", "byte_model_routing_stats", ["org_id"])
        op.create_index("ix_byte_model_routing_stats_date", "byte_model_routing_stats", ["date"])
        op.create_index("ix_byte_model_routing_stats_model_name", "byte_model_routing_stats", ["model_name"])

    if not _columns(conn, "byte_alerts"):
        op.create_table(
            "byte_alerts",
            sa.Column("id", sa.String(length=36), primary_key=True),
            sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
            sa.Column("type", sa.String(length=80), nullable=False),
            sa.Column("threshold", sa.Float(), nullable=False, server_default="0"),
            sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
            sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        )
        op.create_index("ix_byte_alerts_org_id", "byte_alerts", ["org_id"])


def downgrade() -> None:
    conn = op.get_bind()
    for table_name in ("byte_alerts", "byte_model_routing_stats", "byte_usage_daily"):
        if _columns(conn, table_name):
            op.drop_table(table_name)
    existing = _columns(conn, "byte_requests")
    for name in (
        "cached_input_tokens",
        "provider_cache_state",
        "context_reuse_state",
        "context_pressure_score",
        "native_outcome_status",
    ):
        if name in existing:
            op.drop_column("byte_requests", name)
