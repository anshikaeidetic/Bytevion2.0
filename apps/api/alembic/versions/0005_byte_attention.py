from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0005_byte_attention"
down_revision = "0004_byte_compressor"
branch_labels = None
depends_on = None


def upgrade() -> None:
    request_columns = [
        sa.Column("attention_profile", sa.String(length=80), nullable=False, server_default=""),
        sa.Column("attention_status", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("attention_kernel", sa.String(length=80), nullable=False, server_default=""),
        sa.Column("attention_latency_ms", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("attention_error_code", sa.String(length=80), nullable=False, server_default=""),
    ]
    for column in request_columns:
        op.add_column("byte_requests", column)

    op.create_table(
        "byte_attention_source_pins",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("configured_pin", sa.String(length=80), nullable=False),
        sa.Column("pinned_commit", sa.String(length=80), nullable=False),
        sa.Column("observed_head", sa.String(length=80), nullable=False),
        sa.Column("current_commit", sa.String(length=80), nullable=False),
        sa.Column("current_tag", sa.String(length=80), nullable=False),
        sa.Column("source_dir", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=40), nullable=False),
        sa.Column("manifest_json", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_byte_attention_source_pins_org_id", "byte_attention_source_pins", ["org_id"])

    op.create_table(
        "byte_attention_probes",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("status", sa.String(length=40), nullable=False),
        sa.Column("package_state", sa.String(length=40), nullable=False),
        sa.Column("gpu_state", sa.String(length=40), nullable=False),
        sa.Column("cuda_state", sa.String(length=40), nullable=False),
        sa.Column("device_name", sa.String(length=160), nullable=False),
        sa.Column("compute_capability", sa.String(length=40), nullable=False),
        sa.Column("build_tool_state", sa.String(length=40), nullable=False),
        sa.Column("latency_ms", sa.Integer(), nullable=False),
        sa.Column("error_code", sa.String(length=80), nullable=False),
        sa.Column("manifest_json", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_byte_attention_probes_org_id", "byte_attention_probes", ["org_id"])

    op.create_table(
        "byte_attention_benchmark_runs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("suite", sa.String(length=80), nullable=False),
        sa.Column("status", sa.String(length=40), nullable=False),
        sa.Column("fingerprint", sa.String(length=80), nullable=False),
        sa.Column("iterations", sa.Integer(), nullable=False),
        sa.Column("sequence_length", sa.Integer(), nullable=False),
        sa.Column("head_dim", sa.Integer(), nullable=False),
        sa.Column("latency_ms", sa.Integer(), nullable=False),
        sa.Column("artifact_json", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_byte_attention_benchmark_runs_org_id", "byte_attention_benchmark_runs", ["org_id"])


def downgrade() -> None:
    op.drop_table("byte_attention_benchmark_runs")
    op.drop_table("byte_attention_probes")
    op.drop_table("byte_attention_source_pins")
    for column in ["attention_error_code", "attention_latency_ms", "attention_kernel", "attention_status", "attention_profile"]:
        op.drop_column("byte_requests", column)
