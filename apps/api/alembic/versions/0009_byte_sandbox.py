from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0009_byte_sandbox"
down_revision = "0008_byte_engine_profiles"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "byte_sandbox_profiles",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("slug", sa.String(length=80), nullable=False),
        sa.Column("label", sa.String(length=160), nullable=False),
        sa.Column("enabled", sa.Boolean(), nullable=False),
        sa.Column("max_files", sa.Integer(), nullable=False),
        sa.Column("max_file_bytes", sa.Integer(), nullable=False),
        sa.Column("max_stdin_bytes", sa.Integer(), nullable=False),
        sa.Column("max_args", sa.Integer(), nullable=False),
        sa.Column("compile_timeout_ms", sa.Integer(), nullable=False),
        sa.Column("run_timeout_ms", sa.Integer(), nullable=False),
        sa.Column("compile_cpu_time_ms", sa.Integer(), nullable=False),
        sa.Column("run_cpu_time_ms", sa.Integer(), nullable=False),
        sa.Column("compile_memory_limit", sa.Integer(), nullable=False),
        sa.Column("run_memory_limit", sa.Integer(), nullable=False),
        sa.Column("output_preview_chars", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=40), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_byte_sandbox_profiles_org_id", "byte_sandbox_profiles", ["org_id"])
    op.create_index("ix_byte_sandbox_profiles_slug", "byte_sandbox_profiles", ["slug"], unique=True)

    op.create_table(
        "byte_sandbox_runs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("profile_slug", sa.String(length=80), nullable=False),
        sa.Column("language", sa.String(length=80), nullable=False),
        sa.Column("version", sa.String(length=80), nullable=False),
        sa.Column("status", sa.String(length=40), nullable=False),
        sa.Column("run_status", sa.String(length=40), nullable=False),
        sa.Column("compile_status", sa.String(length=40), nullable=False),
        sa.Column("exit_code", sa.Integer(), nullable=False),
        sa.Column("signal", sa.String(length=80), nullable=False),
        sa.Column("latency_ms", sa.Integer(), nullable=False),
        sa.Column("file_count", sa.Integer(), nullable=False),
        sa.Column("input_bytes", sa.Integer(), nullable=False),
        sa.Column("stdout_bytes", sa.Integer(), nullable=False),
        sa.Column("stderr_bytes", sa.Integer(), nullable=False),
        sa.Column("output_bytes", sa.Integer(), nullable=False),
        sa.Column("request_hash", sa.String(length=32), nullable=False),
        sa.Column("error_code", sa.String(length=80), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_byte_sandbox_runs_language", "byte_sandbox_runs", ["language"])
    op.create_index("ix_byte_sandbox_runs_org_id", "byte_sandbox_runs", ["org_id"])
    op.create_index("ix_byte_sandbox_runs_profile_slug", "byte_sandbox_runs", ["profile_slug"])
    op.create_index("ix_byte_sandbox_runs_request_hash", "byte_sandbox_runs", ["request_hash"])


def downgrade() -> None:
    op.drop_table("byte_sandbox_runs")
    op.drop_table("byte_sandbox_profiles")
