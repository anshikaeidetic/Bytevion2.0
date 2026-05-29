"""cost columns on byte_video_route_decisions

Video Q&A recorded a route decision but no cost attribution, so video had no
dominance accounting (unlike voice, which has byte_cost/cost_delta/dominance).
Add the same cost fields so video cost wins are measurable.

Revision ID: 0068
Revises: 0067
Create Date: 2026-05-29
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0068"
down_revision = "0067"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("byte_video_route_decisions") as batch:
        batch.add_column(sa.Column("byte_cost_usd", sa.Float, nullable=False, server_default="0"))
        batch.add_column(sa.Column("direct_cost_estimate_usd", sa.Float, nullable=False, server_default="0"))
        batch.add_column(sa.Column("cost_delta_usd", sa.Float, nullable=False, server_default="0"))
        batch.add_column(sa.Column("dominance_status", sa.String(length=40), nullable=False, server_default="neutral"))


def downgrade() -> None:
    with op.batch_alter_table("byte_video_route_decisions") as batch:
        batch.drop_column("dominance_status")
        batch.drop_column("cost_delta_usd")
        batch.drop_column("direct_cost_estimate_usd")
        batch.drop_column("byte_cost_usd")
