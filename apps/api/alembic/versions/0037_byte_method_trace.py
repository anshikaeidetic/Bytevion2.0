from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0037"
down_revision = "0036"
branch_labels = None
depends_on = None


def upgrade() -> None:
    columns = (
        sa.Column("multi_model_savings_usd", sa.Float(), nullable=False, server_default="0"),
        sa.Column("cost_reduction_pct", sa.Float(), nullable=False, server_default="0"),
        sa.Column("latency_reduction_pct", sa.Float(), nullable=False, server_default="0"),
        sa.Column("quality_gate_state", sa.String(length=40), nullable=False, server_default="not_measured"),
        sa.Column("method_family", sa.String(length=160), nullable=False, server_default=""),
        sa.Column("opportunity_state", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("discard_reason", sa.String(length=240), nullable=False, server_default=""),
        sa.Column("method_ids_json", sa.Text(), nullable=False, server_default="[]"),
        sa.Column("attribution_json", sa.Text(), nullable=False, server_default="{}"),
    )
    with op.batch_alter_table("byte_requests") as batch:
        for column in columns:
            batch.add_column(column)


def downgrade() -> None:
    with op.batch_alter_table("byte_requests") as batch:
        for name in (
            "attribution_json",
            "method_ids_json",
            "discard_reason",
            "opportunity_state",
            "method_family",
            "quality_gate_state",
            "latency_reduction_pct",
            "cost_reduction_pct",
            "multi_model_savings_usd",
        ):
            batch.drop_column(name)
