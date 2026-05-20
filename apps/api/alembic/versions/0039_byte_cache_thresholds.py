from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0039"
down_revision = "0038"
branch_labels = None
depends_on = None


def _table_exists(conn: sa.engine.Connection, table: str) -> bool:
    inspector = sa.inspect(conn)
    return table in inspector.get_table_names()


def upgrade() -> None:
    conn = op.get_bind()
    if _table_exists(conn, "byte_cache_thresholds"):
        return
    op.create_table(
        "byte_cache_thresholds",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("org_id", sa.Integer, sa.ForeignKey("byte_organizations.id"), index=True),
        sa.Column("intent_class", sa.String(40), server_default="unknown"),
        sa.Column("risk_state", sa.String(40), server_default="eligible"),
        sa.Column("threshold", sa.Float, server_default="0.88"),
        sa.Column("token_delta_cap", sa.Float, server_default="0.35"),
        sa.Column("sample_count", sa.Integer, server_default="0"),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.UniqueConstraint("org_id", "intent_class", "risk_state", name="uq_byte_cache_threshold"),
    )


def downgrade() -> None:
    op.drop_table("byte_cache_thresholds")
