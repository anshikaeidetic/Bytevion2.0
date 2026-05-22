from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0042"
down_revision = "0041"
branch_labels = None
depends_on = None


def _table_exists(conn: sa.engine.Connection, table: str) -> bool:
    inspector = sa.inspect(conn)
    return table in inspector.get_table_names()


def upgrade() -> None:
    conn = op.get_bind()
    if _table_exists(conn, "byte_attachment_budgets"):
        return
    op.create_table(
        "byte_attachment_budgets",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("org_id", sa.Integer, sa.ForeignKey("byte_organizations.id"), index=True),
        sa.Column("doc_type", sa.String(40), server_default="unknown"),
        sa.Column("interaction_class", sa.String(40), server_default="unknown"),
        sa.Column("budget_ratio", sa.Float, server_default="0.13"),
        sa.Column("floor_ratio", sa.Float, server_default="0.06"),
        sa.Column("sample_count", sa.Integer, server_default="0"),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.UniqueConstraint("org_id", "doc_type", "interaction_class", name="uq_byte_attachment_budget"),
    )


def downgrade() -> None:
    op.drop_table("byte_attachment_budgets")
