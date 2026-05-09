from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0007_byte_engine_profiles"
down_revision = "0006_byte_quantizer"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "byte_engine_profiles",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("slug", sa.String(length=80), nullable=False),
        sa.Column("label", sa.String(length=160), nullable=False),
        sa.Column("backend", sa.String(length=40), nullable=False),
        sa.Column("enabled", sa.Boolean(), nullable=False),
        sa.Column("endpoint_id", sa.Integer(), sa.ForeignKey("byte_endpoints.id"), nullable=True),
        sa.Column("auto_alias", sa.String(length=120), nullable=False),
        sa.Column("host", sa.String(length=160), nullable=False),
        sa.Column("port", sa.Integer(), nullable=False),
        sa.Column("model_cipher", sa.Text(), nullable=False),
        sa.Column("secret_cipher", sa.Text(), nullable=False),
        sa.Column("source_dir", sa.Text(), nullable=False),
        sa.Column("configured_pin", sa.String(length=80), nullable=False),
        sa.Column("command_cipher", sa.Text(), nullable=False),
        sa.Column("block_size", sa.Integer(), nullable=False),
        sa.Column("prefix_sharing", sa.Boolean(), nullable=False),
        sa.Column("chunked_prefill", sa.Boolean(), nullable=False),
        sa.Column("scheduler_policy", sa.String(length=80), nullable=False),
        sa.Column("max_batch_tokens", sa.Integer(), nullable=False),
        sa.Column("max_sequences", sa.Integer(), nullable=False),
        sa.Column("memory_utilization", sa.Float(), nullable=False),
        sa.Column("swap_space_gb", sa.Integer(), nullable=False),
        sa.Column("cpu_offload_gb", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=40), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_byte_engine_profiles_endpoint_id", "byte_engine_profiles", ["endpoint_id"])
    op.create_index("ix_byte_engine_profiles_org_id", "byte_engine_profiles", ["org_id"])
    op.create_index("ix_byte_engine_profiles_slug", "byte_engine_profiles", ["slug"], unique=True)


def downgrade() -> None:
    op.drop_table("byte_engine_profiles")
