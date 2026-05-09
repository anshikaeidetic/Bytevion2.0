from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0001_byte_core"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table("byte_organizations", sa.Column("id", sa.Integer(), primary_key=True), sa.Column("name", sa.String(length=160), nullable=False), sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False))
    op.create_table("byte_endpoints", sa.Column("id", sa.Integer(), primary_key=True), sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False), sa.Column("label", sa.String(length=160), nullable=False), sa.Column("endpoint_cipher", sa.Text(), nullable=False), sa.Column("secret_cipher", sa.Text(), nullable=False), sa.Column("adapter_profile", sa.String(length=80), nullable=False), sa.Column("status", sa.String(length=40), nullable=False), sa.Column("secret_last4", sa.String(length=8), nullable=False), sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False))
    op.create_index("ix_byte_endpoints_org_id", "byte_endpoints", ["org_id"])
    op.create_index("ix_byte_endpoints_label", "byte_endpoints", ["label"], unique=True)
    op.create_table("byte_aliases", sa.Column("id", sa.Integer(), primary_key=True), sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False), sa.Column("endpoint_id", sa.Integer(), sa.ForeignKey("byte_endpoints.id"), nullable=False), sa.Column("alias", sa.String(length=120), nullable=False), sa.Column("model_cipher", sa.Text(), nullable=False), sa.Column("input_price_per_million", sa.Float(), nullable=False), sa.Column("output_price_per_million", sa.Float(), nullable=False), sa.Column("enabled", sa.Boolean(), nullable=False), sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False))
    op.create_index("ix_byte_aliases_alias", "byte_aliases", ["alias"], unique=True)
    op.create_index("ix_byte_aliases_org_id", "byte_aliases", ["org_id"])
    op.create_index("ix_byte_aliases_endpoint_id", "byte_aliases", ["endpoint_id"])
    op.create_table("byte_client_keys", sa.Column("id", sa.Integer(), primary_key=True), sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False), sa.Column("name", sa.String(length=160), nullable=False), sa.Column("key_hash", sa.String(length=128), nullable=False), sa.Column("key_prefix", sa.String(length=16), nullable=False), sa.Column("active", sa.Boolean(), nullable=False), sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False))
    op.create_index("ix_byte_client_keys_key_hash", "byte_client_keys", ["key_hash"], unique=True)
    op.create_index("ix_byte_client_keys_org_id", "byte_client_keys", ["org_id"])
    op.create_table("byte_requests", sa.Column("id", sa.Integer(), primary_key=True), sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False), sa.Column("surface", sa.String(length=80), nullable=False), sa.Column("alias", sa.String(length=120), nullable=False), sa.Column("status", sa.String(length=40), nullable=False), sa.Column("latency_ms", sa.Integer(), nullable=False), sa.Column("tokens_in", sa.Integer(), nullable=False), sa.Column("tokens_out", sa.Integer(), nullable=False), sa.Column("cost_usd", sa.Float(), nullable=False), sa.Column("route_layer", sa.String(length=80), nullable=False), sa.Column("cache_layer", sa.String(length=80), nullable=False), sa.Column("error_code", sa.String(length=80), nullable=False), sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False))
    op.create_index("ix_byte_requests_org_id", "byte_requests", ["org_id"])
    op.create_table("byte_audit_events", sa.Column("id", sa.Integer(), primary_key=True), sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False), sa.Column("action", sa.String(length=120), nullable=False), sa.Column("target", sa.String(length=160), nullable=False), sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False))
    op.create_index("ix_byte_audit_events_org_id", "byte_audit_events", ["org_id"])
    op.create_table("byte_cache_entries", sa.Column("id", sa.Integer(), primary_key=True), sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False), sa.Column("cache_key", sa.String(length=128), nullable=False), sa.Column("alias", sa.String(length=120), nullable=False), sa.Column("answer_cipher", sa.Text(), nullable=False), sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False))
    op.create_index("ix_byte_cache_entries_org_id", "byte_cache_entries", ["org_id"])
    op.create_index("ix_byte_cache_entries_cache_key", "byte_cache_entries", ["cache_key"])
    op.create_table("byte_policy_rules", sa.Column("id", sa.Integer(), primary_key=True), sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False), sa.Column("name", sa.String(length=160), nullable=False), sa.Column("enabled", sa.Boolean(), nullable=False), sa.Column("rule_json", sa.Text(), nullable=False), sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False))
    op.create_index("ix_byte_policy_rules_org_id", "byte_policy_rules", ["org_id"])


def downgrade() -> None:
    for table in ["byte_policy_rules", "byte_cache_entries", "byte_audit_events", "byte_requests", "byte_client_keys", "byte_aliases", "byte_endpoints", "byte_organizations"]:
        op.drop_table(table)
