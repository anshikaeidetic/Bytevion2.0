from alembic import op
import sqlalchemy as sa

revision = "0032_single_model_governor_metrics"
down_revision = "0031_next_depth_optimization_replacement"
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
        "single_model_governor_status": sa.Column("single_model_governor_status", sa.String(40), nullable=False, server_default=""),
        "model_capability_profile_json": sa.Column("model_capability_profile_json", sa.Text(), nullable=False, server_default="{}"),
        "cacheable_prefix_tokens": sa.Column("cacheable_prefix_tokens", sa.Integer(), nullable=False, server_default="0"),
        "reasoning_budget_state": sa.Column("reasoning_budget_state", sa.String(80), nullable=False, server_default=""),
        "evidence_sketch_status": sa.Column("evidence_sketch_status", sa.String(40), nullable=False, server_default=""),
        "evidence_sketch_coverage": sa.Column("evidence_sketch_coverage", sa.Float(), nullable=False, server_default="0"),
        "deterministic_prework_status": sa.Column("deterministic_prework_status", sa.String(40), nullable=False, server_default=""),
        "output_governor_status": sa.Column("output_governor_status", sa.String(40), nullable=False, server_default=""),
        "early_close_status": sa.Column("early_close_status", sa.String(40), nullable=False, server_default=""),
        "cancelled_output_tokens": sa.Column("cancelled_output_tokens", sa.Integer(), nullable=False, server_default="0"),
    }
    existing = _columns(conn, "byte_requests")
    for name, column in request_columns.items():
        if name not in existing:
            op.add_column("byte_requests", column)


def downgrade() -> None:
    conn = op.get_bind()
    existing = _columns(conn, "byte_requests")
    for name in (
        "cancelled_output_tokens",
        "early_close_status",
        "output_governor_status",
        "deterministic_prework_status",
        "evidence_sketch_coverage",
        "evidence_sketch_status",
        "reasoning_budget_state",
        "cacheable_prefix_tokens",
        "model_capability_profile_json",
        "single_model_governor_status",
    ):
        if name in existing:
            op.drop_column("byte_requests", name)
