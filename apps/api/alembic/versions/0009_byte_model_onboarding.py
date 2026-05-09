"""add beta model onboarding and pricing provenance

Revision ID: 0009_byte_model_onboarding
Revises: 0008_byte_product
Create Date: 2026-04-26
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0009_byte_model_onboarding"
down_revision = "0008_byte_product"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "byte_model_connections",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False, index=True),
        sa.Column("created_by", sa.String(length=36), nullable=False, server_default=""),
        sa.Column("endpoint_id", sa.Integer(), sa.ForeignKey("byte_endpoints.id"), nullable=True, index=True),
        sa.Column("label", sa.String(length=160), nullable=False, index=True),
        sa.Column("base_url_cipher", sa.Text(), nullable=False),
        sa.Column("secret_cipher", sa.Text(), nullable=False),
        sa.Column("adapter_profile", sa.String(length=80), nullable=False, server_default="byte_adapter"),
        sa.Column("default_model_prefix", sa.String(length=80), nullable=False, server_default=""),
        sa.Column("status", sa.String(length=40), nullable=False, server_default="configured"),
        sa.Column("secret_last4", sa.String(length=8), nullable=False, server_default=""),
        sa.Column("last_fetch_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_error", sa.Text(), nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.UniqueConstraint("org_id", "label", name="uq_byte_model_connections_org_label"),
    )
    op.create_table(
        "byte_pricing_snapshots",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=True, index=True),
        sa.Column("connection_id", sa.Integer(), sa.ForeignKey("byte_model_connections.id"), nullable=True, index=True),
        sa.Column("model_id", sa.String(length=240), nullable=False, index=True),
        sa.Column("input_price_per_million", sa.Float(), nullable=False, server_default="0"),
        sa.Column("output_price_per_million", sa.Float(), nullable=False, server_default="0"),
        sa.Column("currency", sa.String(length=8), nullable=False, server_default="USD"),
        sa.Column("source_type", sa.String(length=40), nullable=False, server_default="model_endpoint"),
        sa.Column("source_label", sa.String(length=160), nullable=False, server_default="Byte Pricing Catalog"),
        sa.Column("source_url_hash", sa.String(length=128), nullable=False, server_default=""),
        sa.Column("raw_hash", sa.String(length=128), nullable=False, server_default=""),
        sa.Column("status", sa.String(length=40), nullable=False, server_default="verified"),
        sa.Column("confidence", sa.Float(), nullable=False, server_default="0"),
        sa.Column("fetched_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_table(
        "byte_provider_models",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False, index=True),
        sa.Column("connection_id", sa.Integer(), sa.ForeignKey("byte_model_connections.id"), nullable=False, index=True),
        sa.Column("alias_id", sa.Integer(), sa.ForeignKey("byte_aliases.id"), nullable=True, index=True),
        sa.Column("model_id", sa.String(length=240), nullable=False, index=True),
        sa.Column("byte_alias", sa.String(length=160), nullable=False, index=True),
        sa.Column("display_label", sa.String(length=240), nullable=False, server_default=""),
        sa.Column("enabled", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("compare_enabled", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("pricing_status", sa.String(length=40), nullable=False, server_default="pending"),
        sa.Column("price_snapshot_id", sa.String(length=36), nullable=False, server_default=""),
        sa.Column("input_price_per_million", sa.Float(), nullable=False, server_default="0"),
        sa.Column("output_price_per_million", sa.Float(), nullable=False, server_default="0"),
        sa.Column("currency", sa.String(length=8), nullable=False, server_default="USD"),
        sa.Column("context_window", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("capabilities_json", sa.Text(), nullable=False, server_default="[]"),
        sa.Column("fetched_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_verified_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.UniqueConstraint("org_id", "connection_id", "model_id", name="uq_byte_provider_models_org_connection_model"),
        sa.UniqueConstraint("org_id", "byte_alias", name="uq_byte_provider_models_org_alias"),
    )
    with op.batch_alter_table("byte_requests") as batch:
        batch.add_column(sa.Column("price_snapshot_id", sa.String(length=36), nullable=False, server_default=""))
        batch.add_column(sa.Column("pricing_status", sa.String(length=40), nullable=False, server_default="pending"))
        batch.add_column(sa.Column("usage_source", sa.String(length=40), nullable=False, server_default="estimated"))
        batch.add_column(sa.Column("input_price_per_million", sa.Float(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("output_price_per_million", sa.Float(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("billing_currency", sa.String(length=8), nullable=False, server_default="USD"))


def downgrade() -> None:
    with op.batch_alter_table("byte_requests") as batch:
        batch.drop_column("billing_currency")
        batch.drop_column("output_price_per_million")
        batch.drop_column("input_price_per_million")
        batch.drop_column("usage_source")
        batch.drop_column("pricing_status")
        batch.drop_column("price_snapshot_id")
    op.drop_table("byte_provider_models")
    op.drop_table("byte_pricing_snapshots")
    op.drop_table("byte_model_connections")
