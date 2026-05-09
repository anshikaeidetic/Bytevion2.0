from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0003_byte_kv_cache"
down_revision = "0002_byte_router"
branch_labels = None
depends_on = None


def upgrade() -> None:
    for column in [
        sa.Column("kv_policy", sa.String(length=80), nullable=False, server_default=""),
        sa.Column("kv_hit_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("kv_miss_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("kv_hit_rate", sa.Float(), nullable=False, server_default="0"),
        sa.Column("kv_saved_ttft_ms", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("kv_transfer_ms", sa.Integer(), nullable=False, server_default="0"),
    ]:
        op.add_column("byte_requests", column)

    op.create_table(
        "byte_kv_cache_policies",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("slug", sa.String(length=80), nullable=False),
        sa.Column("label", sa.String(length=160), nullable=False),
        sa.Column("enabled", sa.Boolean(), nullable=False),
        sa.Column("chunk_tokens", sa.Integer(), nullable=False),
        sa.Column("gpu_budget_mb", sa.Integer(), nullable=False),
        sa.Column("cpu_budget_mb", sa.Integer(), nullable=False),
        sa.Column("disk_budget_mb", sa.Integer(), nullable=False),
        sa.Column("remote_budget_mb", sa.Integer(), nullable=False),
        sa.Column("admission_min_tokens", sa.Integer(), nullable=False),
        sa.Column("ttl_seconds", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=40), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.UniqueConstraint("org_id", "slug", name="uq_byte_kv_cache_policies_org_slug"),
    )
    op.create_index("ix_byte_kv_cache_policies_org_id", "byte_kv_cache_policies", ["org_id"])
    op.create_index("ix_byte_kv_cache_policies_slug", "byte_kv_cache_policies", ["slug"])

    op.create_table(
        "byte_kv_cache_chunks",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("policy_slug", sa.String(length=80), nullable=False),
        sa.Column("alias", sa.String(length=120), nullable=False),
        sa.Column("chunk_key", sa.String(length=128), nullable=False),
        sa.Column("tier", sa.String(length=40), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=False),
        sa.Column("byte_count", sa.Integer(), nullable=False),
        sa.Column("reuse_count", sa.Integer(), nullable=False),
        sa.Column("last_hit_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_byte_kv_cache_chunks_alias", "byte_kv_cache_chunks", ["alias"])
    op.create_index("ix_byte_kv_cache_chunks_chunk_key", "byte_kv_cache_chunks", ["chunk_key"], unique=True)
    op.create_index("ix_byte_kv_cache_chunks_org_id", "byte_kv_cache_chunks", ["org_id"])
    op.create_index("ix_byte_kv_cache_chunks_policy_slug", "byte_kv_cache_chunks", ["policy_slug"])

    op.create_table(
        "byte_kv_cache_events",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("policy_slug", sa.String(length=80), nullable=False),
        sa.Column("alias", sa.String(length=120), nullable=False),
        sa.Column("surface", sa.String(length=80), nullable=False),
        sa.Column("prompt_hash", sa.String(length=32), nullable=False),
        sa.Column("chunk_count", sa.Integer(), nullable=False),
        sa.Column("hit_chunks", sa.Integer(), nullable=False),
        sa.Column("miss_chunks", sa.Integer(), nullable=False),
        sa.Column("total_tokens", sa.Integer(), nullable=False),
        sa.Column("hit_tokens", sa.Integer(), nullable=False),
        sa.Column("miss_tokens", sa.Integer(), nullable=False),
        sa.Column("hit_rate", sa.Float(), nullable=False),
        sa.Column("ttft_saved_ms", sa.Integer(), nullable=False),
        sa.Column("transfer_ms", sa.Integer(), nullable=False),
        sa.Column("kv_footprint_mb", sa.Float(), nullable=False),
        sa.Column("placement_json", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_byte_kv_cache_events_alias", "byte_kv_cache_events", ["alias"])
    op.create_index("ix_byte_kv_cache_events_org_id", "byte_kv_cache_events", ["org_id"])
    op.create_index("ix_byte_kv_cache_events_policy_slug", "byte_kv_cache_events", ["policy_slug"])


def downgrade() -> None:
    for table in ["byte_kv_cache_events", "byte_kv_cache_chunks", "byte_kv_cache_policies"]:
        op.drop_table(table)
    for column in ["kv_transfer_ms", "kv_saved_ttft_ms", "kv_hit_rate", "kv_miss_tokens", "kv_hit_tokens", "kv_policy"]:
        op.drop_column("byte_requests", column)
