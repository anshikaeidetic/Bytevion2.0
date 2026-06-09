"""Byte BCU meter: rate-card + usage ledger + invoice-grade ByteRequest columns (Wave 2)

Backs the BCU / REVENUE ledger (real money, always >= 0): a SKU-itemized Byte Compute Unit meter plus the
per-request micro-USD revenue decomposition. MONEY IS INTEGER MICRO-UNITS - every money column here is a
BigInteger in micro-USD/micro-BCU, computed via the money/byte_bcu modules (Decimal -> int); a float never
lands in a stored money column.

1. ``byte_bcu_rate_cards``: effective-dated per-BCU rate snapshots (list/growth/enterprise tiers), mirroring
   the BytePricingSnapshot pattern - a request pins the snapshot it metered against, so re-carding is
   forward-only and historical rows keep their pinned rate.

2. ``byte_usage_ledger``: the append-only per-request itemized BCU usage ledger - the immutable source of
   truth the monthly invoice (Wave 3) reconciles to. One row per BILLABLE request.

3. ``byte_requests`` gains the additive invoice columns (server_default 0/""; FORWARD-ONLY, no historical
   backfill): the metered micro-BCU + breakdown, the bcu_fee/customer_bill/byte_supplier_cost and the
   pass_through/premium/value_share split, the pinned rate-card id, the invoice currency (default INR), and
   the ``billable`` flag (default True).

Everything is additive with server defaults; the two new tables start empty and the meter derives values at
finalize, so the deploy is purely additive and never-worse - a row written before these existed reads back
as a non-billable 0-BCU request. Revises 0096 (single head).

Revision ID: 0097
Revises: 0096
Create Date: 2026-06-09
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0097"
down_revision = "0096"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "byte_bcu_rate_cards",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=True),
        sa.Column("tier", sa.String(length=40), nullable=False, server_default="list"),
        sa.Column("per_bcu_micro_usd", sa.BigInteger(), nullable=False, server_default="10000"),
        sa.Column("currency", sa.String(length=8), nullable=False, server_default="USD"),
        sa.Column("status", sa.String(length=40), nullable=False, server_default="active"),
        sa.Column("confidence", sa.Float(), nullable=False, server_default="1"),
        sa.Column("source_label", sa.String(length=160), nullable=False, server_default="Byte BCU Rate Card"),
        sa.Column("effective_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )
    op.create_index("ix_byte_bcu_rate_cards_org_id", "byte_bcu_rate_cards", ["org_id"])
    op.create_index("ix_byte_bcu_rate_cards_tier", "byte_bcu_rate_cards", ["tier"])

    op.create_table(
        "byte_usage_ledger",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("request_id", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("surface", sa.String(length=80), nullable=False, server_default="byte"),
        sa.Column("request_type", sa.String(length=40), nullable=False, server_default="normal"),
        sa.Column("route_class", sa.String(length=40), nullable=False, server_default="simple"),
        sa.Column("bcu_total_micro", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("bcu_breakdown_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("bcu_fee_micro_usd", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("pass_through_micro_usd", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("premium_micro_usd", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("value_share_micro_usd", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("customer_bill_micro_usd", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("byte_supplier_cost_micro_usd", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("bcu_rate_snapshot_id", sa.String(length=36), nullable=False, server_default=""),
        sa.Column("invoice_currency", sa.String(length=8), nullable=False, server_default="INR"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )
    op.create_index("ix_byte_usage_ledger_org_id", "byte_usage_ledger", ["org_id"])
    op.create_index("ix_byte_usage_ledger_request_id", "byte_usage_ledger", ["request_id"])
    op.create_index("ix_byte_usage_ledger_created_at", "byte_usage_ledger", ["created_at"])

    op.add_column("byte_requests", sa.Column("bcu_total_micro", sa.BigInteger(), nullable=False, server_default="0"))
    op.add_column("byte_requests", sa.Column("bcu_breakdown_json", sa.Text(), nullable=False, server_default="{}"))
    op.add_column("byte_requests", sa.Column("bcu_fee_micro_usd", sa.BigInteger(), nullable=False, server_default="0"))
    op.add_column("byte_requests", sa.Column("customer_bill_micro_usd", sa.BigInteger(), nullable=False, server_default="0"))
    op.add_column("byte_requests", sa.Column("byte_supplier_cost_micro_usd", sa.BigInteger(), nullable=False, server_default="0"))
    op.add_column("byte_requests", sa.Column("pass_through_micro_usd", sa.BigInteger(), nullable=False, server_default="0"))
    op.add_column("byte_requests", sa.Column("premium_micro_usd", sa.BigInteger(), nullable=False, server_default="0"))
    op.add_column("byte_requests", sa.Column("value_share_micro_usd", sa.BigInteger(), nullable=False, server_default="0"))
    op.add_column("byte_requests", sa.Column("bcu_rate_snapshot_id", sa.String(length=36), nullable=False, server_default=""))
    op.add_column("byte_requests", sa.Column("invoice_currency", sa.String(length=8), nullable=False, server_default="INR"))
    op.add_column("byte_requests", sa.Column("billable", sa.Boolean(), nullable=False, server_default=sa.true()))


def downgrade() -> None:
    op.drop_column("byte_requests", "billable")
    op.drop_column("byte_requests", "invoice_currency")
    op.drop_column("byte_requests", "bcu_rate_snapshot_id")
    op.drop_column("byte_requests", "value_share_micro_usd")
    op.drop_column("byte_requests", "premium_micro_usd")
    op.drop_column("byte_requests", "pass_through_micro_usd")
    op.drop_column("byte_requests", "byte_supplier_cost_micro_usd")
    op.drop_column("byte_requests", "customer_bill_micro_usd")
    op.drop_column("byte_requests", "bcu_fee_micro_usd")
    op.drop_column("byte_requests", "bcu_breakdown_json")
    op.drop_column("byte_requests", "bcu_total_micro")

    op.drop_index("ix_byte_usage_ledger_created_at", table_name="byte_usage_ledger")
    op.drop_index("ix_byte_usage_ledger_request_id", table_name="byte_usage_ledger")
    op.drop_index("ix_byte_usage_ledger_org_id", table_name="byte_usage_ledger")
    op.drop_table("byte_usage_ledger")

    op.drop_index("ix_byte_bcu_rate_cards_tier", table_name="byte_bcu_rate_cards")
    op.drop_index("ix_byte_bcu_rate_cards_org_id", table_name="byte_bcu_rate_cards")
    op.drop_table("byte_bcu_rate_cards")
