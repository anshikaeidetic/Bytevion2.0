from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0004_byte_compressor"
down_revision = "0003_byte_kv_cache"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("byte_requests", sa.Column("compressor_profile", sa.String(length=80), nullable=False, server_default=""))
    op.add_column("byte_requests", sa.Column("compression_status", sa.String(length=40), nullable=False, server_default=""))
    op.add_column("byte_requests", sa.Column("original_tokens", sa.Integer(), nullable=False, server_default="0"))
    op.add_column("byte_requests", sa.Column("compressed_tokens", sa.Integer(), nullable=False, server_default="0"))
    op.add_column("byte_requests", sa.Column("compression_ratio", sa.Float(), nullable=False, server_default="1"))
    op.add_column("byte_requests", sa.Column("compressor_latency_ms", sa.Integer(), nullable=False, server_default="0"))

    op.create_table(
        "byte_compressor_profiles",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("slug", sa.String(length=80), nullable=False),
        sa.Column("label", sa.String(length=160), nullable=False),
        sa.Column("enabled", sa.Boolean(), nullable=False),
        sa.Column("target_rate", sa.Float(), nullable=False),
        sa.Column("force_tokens_json", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=40), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_byte_compressor_profiles_org_id", "byte_compressor_profiles", ["org_id"])
    op.create_index("ix_byte_compressor_profiles_slug", "byte_compressor_profiles", ["slug"], unique=True)

    op.create_table(
        "byte_compression_runs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("profile_slug", sa.String(length=80), nullable=False),
        sa.Column("surface", sa.String(length=80), nullable=False),
        sa.Column("status", sa.String(length=40), nullable=False),
        sa.Column("original_tokens", sa.Integer(), nullable=False),
        sa.Column("compressed_tokens", sa.Integer(), nullable=False),
        sa.Column("compression_ratio", sa.Float(), nullable=False),
        sa.Column("saved_tokens", sa.Integer(), nullable=False),
        sa.Column("latency_ms", sa.Integer(), nullable=False),
        sa.Column("prompt_hash", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_byte_compression_runs_org_id", "byte_compression_runs", ["org_id"])
    op.create_index("ix_byte_compression_runs_profile_slug", "byte_compression_runs", ["profile_slug"])


def downgrade() -> None:
    op.drop_table("byte_compression_runs")
    op.drop_table("byte_compressor_profiles")
    for column in [
        "compressor_latency_ms",
        "compression_ratio",
        "compressed_tokens",
        "original_tokens",
        "compression_status",
        "compressor_profile",
    ]:
        op.drop_column("byte_requests", column)
