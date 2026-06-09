"""Byte billing Wave 3: provider mode + plans/subscriptions/seats/usage-meter + invoices + durable
idempotency + webhook de-dup.

Backs the four-ledger revenue model + Razorpay collection (GATED INERT). Everything is additive with server
defaults; the new tables start empty and the ``provider_mode`` column defaults to ``byok`` (the never-bill-
provider-cost default), so the deploy is purely additive and never changes an existing customer's bill.

1. ``byte_organizations.provider_mode``: byok (default) | managed. BYOK -> customer_bill = BCU fee only;
   managed -> pass_through + procurement premium + BCU fee.
2. ``byte_plans``: the platform fee + included BCU + overage rate + seats + provider_mode + bcu_tier.
3. ``byte_subscriptions``: one per org (unique), the trialing/active/past_due/canceled FSM, the Razorpay
   plan/subscription/customer ids (org -> customer 1:1), the pinned invoice currency + frozen FX snapshot.
4. ``byte_seats``: assigned seats counted against the subscription seat quota.
5. ``byte_usage_meter``: the integer-cumulative per-(org, period) micro-BCU meter for included-BCU drawdown.
6. ``byte_billing_invoices``: the monthly invoice assembled from OUR usage ledger (Razorpay only collects);
   once finalized it is sealed (a late event lands in the NEXT period, never reopens a sealed invoice).
7. ``byte_idempotency``: the DURABLE money-path idempotency table (replaces the in-memory store for money).
8. ``byte_webhook_events``: the de-dup ledger of processed Razorpay event ids (signature-verified first).

Revises 0097 (single head).

Revision ID: 0098
Revises: 0097
Create Date: 2026-06-09
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0098"
down_revision = "0097"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("byte_organizations", sa.Column("provider_mode", sa.String(length=16), nullable=False, server_default="byok"))

    op.create_table(
        "byte_plans",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("slug", sa.String(length=80), nullable=False),
        sa.Column("name", sa.String(length=160), nullable=False, server_default=""),
        sa.Column("platform_fee_micro_usd", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("included_bcu_micro", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("overage_rate_micro_usd", sa.BigInteger(), nullable=False, server_default="10000"),
        sa.Column("seats", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("provider_mode", sa.String(length=16), nullable=False, server_default="byok"),
        sa.Column("bcu_tier", sa.String(length=40), nullable=False, server_default="list"),
        sa.Column("monthly_value_share_cap_micro_usd", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("currency", sa.String(length=8), nullable=False, server_default="INR"),
        sa.Column("status", sa.String(length=40), nullable=False, server_default="active"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.UniqueConstraint("slug", name="uq_byte_plans_slug"),
    )
    op.create_index("ix_byte_plans_slug", "byte_plans", ["slug"])

    op.create_table(
        "byte_subscriptions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("plan_id", sa.Integer(), sa.ForeignKey("byte_plans.id"), nullable=False),
        sa.Column("status", sa.String(length=40), nullable=False, server_default="trialing"),
        sa.Column("current_period_start", sa.DateTime(timezone=True), nullable=True),
        sa.Column("current_period_end", sa.DateTime(timezone=True), nullable=True),
        sa.Column("committed_bcu_micro", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("seats_purchased", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("razorpay_plan_id", sa.String(length=80), nullable=False, server_default=""),
        sa.Column("razorpay_subscription_id", sa.String(length=80), nullable=False, server_default=""),
        sa.Column("razorpay_customer_id", sa.String(length=80), nullable=False, server_default=""),
        sa.Column("invoice_currency", sa.String(length=8), nullable=False, server_default="INR"),
        sa.Column("fx_usd_to_currency_micro", sa.BigInteger(), nullable=False, server_default="1000000"),
        sa.Column("fx_snapshot_id", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.UniqueConstraint("org_id", name="uq_byte_subscriptions_org"),
    )
    op.create_index("ix_byte_subscriptions_org_id", "byte_subscriptions", ["org_id"])
    op.create_index("ix_byte_subscriptions_plan_id", "byte_subscriptions", ["plan_id"])
    op.create_index("ix_byte_subscriptions_razorpay_subscription_id", "byte_subscriptions", ["razorpay_subscription_id"])
    op.create_index("ix_byte_subscriptions_razorpay_customer_id", "byte_subscriptions", ["razorpay_customer_id"])

    op.create_table(
        "byte_seats",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("principal_id", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("status", sa.String(length=40), nullable=False, server_default="active"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.UniqueConstraint("org_id", "principal_id", name="uq_byte_seats_org_principal"),
    )
    op.create_index("ix_byte_seats_org_id", "byte_seats", ["org_id"])

    op.create_table(
        "byte_usage_meter",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("period_start", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("period_end", sa.DateTime(timezone=True), nullable=True),
        sa.Column("metered_bcu_micro", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("metered_customer_bill_micro_usd", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("committed_bcu_micro", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("invoice_currency", sa.String(length=8), nullable=False, server_default="INR"),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.UniqueConstraint("org_id", "period_start", name="uq_byte_usage_meter_org_period"),
    )
    op.create_index("ix_byte_usage_meter_org_id", "byte_usage_meter", ["org_id"])
    op.create_index("ix_byte_usage_meter_period_start", "byte_usage_meter", ["period_start"])

    op.create_table(
        "byte_billing_invoices",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("subscription_id", sa.Integer(), sa.ForeignKey("byte_subscriptions.id"), nullable=True),
        sa.Column("period_start", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("period_end", sa.DateTime(timezone=True), nullable=True),
        sa.Column("pass_through_micro_usd", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("platform_micro_usd", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("bcu_micro_usd", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("premium_micro_usd", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("value_share_micro_usd", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("customer_bill_micro_usd", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("total_minor_units", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("invoice_currency", sa.String(length=8), nullable=False, server_default="INR"),
        sa.Column("fx_usd_to_currency_micro", sa.BigInteger(), nullable=False, server_default="1000000"),
        sa.Column("status", sa.String(length=40), nullable=False, server_default="open"),
        sa.Column("sealed", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("ledger_checkpoint_id", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("razorpay_invoice_id", sa.String(length=80), nullable=False, server_default=""),
        sa.Column("razorpay_order_id", sa.String(length=80), nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.UniqueConstraint("org_id", "period_start", name="uq_byte_billing_invoices_org_period"),
    )
    op.create_index("ix_byte_billing_invoices_org_id", "byte_billing_invoices", ["org_id"])
    op.create_index("ix_byte_billing_invoices_subscription_id", "byte_billing_invoices", ["subscription_id"])
    op.create_index("ix_byte_billing_invoices_period_start", "byte_billing_invoices", ["period_start"])
    op.create_index("ix_byte_billing_invoices_razorpay_invoice_id", "byte_billing_invoices", ["razorpay_invoice_id"])
    op.create_index("ix_byte_billing_invoices_razorpay_order_id", "byte_billing_invoices", ["razorpay_order_id"])

    op.create_table(
        "byte_idempotency",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("scope", sa.String(length=80), nullable=False, server_default=""),
        sa.Column("org_id", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("key", sa.String(length=200), nullable=False, server_default=""),
        sa.Column("fingerprint", sa.String(length=128), nullable=False, server_default=""),
        sa.Column("response_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("status", sa.String(length=40), nullable=False, server_default="pending"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.UniqueConstraint("scope", "org_id", "key", name="uq_byte_idempotency_scope_org_key"),
    )
    op.create_index("ix_byte_idempotency_scope", "byte_idempotency", ["scope"])
    op.create_index("ix_byte_idempotency_org_id", "byte_idempotency", ["org_id"])

    op.create_table(
        "byte_webhook_events",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("provider", sa.String(length=40), nullable=False, server_default="razorpay"),
        sa.Column("event_id", sa.String(length=120), nullable=False, server_default=""),
        sa.Column("event_type", sa.String(length=80), nullable=False, server_default=""),
        sa.Column("org_id", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("status", sa.String(length=40), nullable=False, server_default="processed"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.UniqueConstraint("provider", "event_id", name="uq_byte_webhook_events_provider_event"),
    )
    op.create_index("ix_byte_webhook_events_provider", "byte_webhook_events", ["provider"])
    op.create_index("ix_byte_webhook_events_event_id", "byte_webhook_events", ["event_id"])
    op.create_index("ix_byte_webhook_events_org_id", "byte_webhook_events", ["org_id"])


def downgrade() -> None:
    op.drop_index("ix_byte_webhook_events_org_id", table_name="byte_webhook_events")
    op.drop_index("ix_byte_webhook_events_event_id", table_name="byte_webhook_events")
    op.drop_index("ix_byte_webhook_events_provider", table_name="byte_webhook_events")
    op.drop_table("byte_webhook_events")

    op.drop_index("ix_byte_idempotency_org_id", table_name="byte_idempotency")
    op.drop_index("ix_byte_idempotency_scope", table_name="byte_idempotency")
    op.drop_table("byte_idempotency")

    op.drop_index("ix_byte_billing_invoices_razorpay_order_id", table_name="byte_billing_invoices")
    op.drop_index("ix_byte_billing_invoices_razorpay_invoice_id", table_name="byte_billing_invoices")
    op.drop_index("ix_byte_billing_invoices_period_start", table_name="byte_billing_invoices")
    op.drop_index("ix_byte_billing_invoices_subscription_id", table_name="byte_billing_invoices")
    op.drop_index("ix_byte_billing_invoices_org_id", table_name="byte_billing_invoices")
    op.drop_table("byte_billing_invoices")

    op.drop_index("ix_byte_usage_meter_period_start", table_name="byte_usage_meter")
    op.drop_index("ix_byte_usage_meter_org_id", table_name="byte_usage_meter")
    op.drop_table("byte_usage_meter")

    op.drop_index("ix_byte_seats_org_id", table_name="byte_seats")
    op.drop_table("byte_seats")

    op.drop_index("ix_byte_subscriptions_razorpay_customer_id", table_name="byte_subscriptions")
    op.drop_index("ix_byte_subscriptions_razorpay_subscription_id", table_name="byte_subscriptions")
    op.drop_index("ix_byte_subscriptions_plan_id", table_name="byte_subscriptions")
    op.drop_index("ix_byte_subscriptions_org_id", table_name="byte_subscriptions")
    op.drop_table("byte_subscriptions")

    op.drop_index("ix_byte_plans_slug", table_name="byte_plans")
    op.drop_table("byte_plans")

    op.drop_column("byte_organizations", "provider_mode")
