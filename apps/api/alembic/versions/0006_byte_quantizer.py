from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0006_byte_quantizer"
down_revision = ("0005_byte_attention", "0005_byte_speculator")
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "byte_quantization_profiles",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("slug", sa.String(length=80), nullable=False),
        sa.Column("label", sa.String(length=160), nullable=False),
        sa.Column("enabled", sa.Boolean(), nullable=False),
        sa.Column("w_bit", sa.Integer(), nullable=False),
        sa.Column("q_group_size", sa.Integer(), nullable=False),
        sa.Column("salient_ratio", sa.Float(), nullable=False),
        sa.Column("calibration_mode", sa.String(length=40), nullable=False),
        sa.Column("status", sa.String(length=40), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_byte_quantization_profiles_org_id", "byte_quantization_profiles", ["org_id"])
    op.create_index("ix_byte_quantization_profiles_slug", "byte_quantization_profiles", ["slug"], unique=True)

    op.create_table(
        "byte_quantization_jobs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("profile_slug", sa.String(length=80), nullable=False),
        sa.Column("label", sa.String(length=160), nullable=False),
        sa.Column("source_cipher", sa.Text(), nullable=False),
        sa.Column("calibration_set_label", sa.String(length=160), nullable=False),
        sa.Column("artifact_ref", sa.String(length=160), nullable=False),
        sa.Column("status", sa.String(length=40), nullable=False),
        sa.Column("fingerprint", sa.String(length=80), nullable=False),
        sa.Column("manifest_json", sa.Text(), nullable=False),
        sa.Column("error_code", sa.String(length=80), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_byte_quantization_jobs_artifact_ref", "byte_quantization_jobs", ["artifact_ref"])
    op.create_index("ix_byte_quantization_jobs_org_id", "byte_quantization_jobs", ["org_id"])
    op.create_index("ix_byte_quantization_jobs_profile_slug", "byte_quantization_jobs", ["profile_slug"])

    op.create_table(
        "byte_quantization_artifacts",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("job_id", sa.Integer(), sa.ForeignKey("byte_quantization_jobs.id"), nullable=True),
        sa.Column("profile_slug", sa.String(length=80), nullable=False),
        sa.Column("artifact_ref", sa.String(length=160), nullable=False),
        sa.Column("label", sa.String(length=160), nullable=False),
        sa.Column("fingerprint", sa.String(length=80), nullable=False),
        sa.Column("manifest_json", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=40), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_byte_quantization_artifacts_artifact_ref", "byte_quantization_artifacts", ["artifact_ref"], unique=True)
    op.create_index("ix_byte_quantization_artifacts_job_id", "byte_quantization_artifacts", ["job_id"])
    op.create_index("ix_byte_quantization_artifacts_org_id", "byte_quantization_artifacts", ["org_id"])
    op.create_index("ix_byte_quantization_artifacts_profile_slug", "byte_quantization_artifacts", ["profile_slug"])


def downgrade() -> None:
    op.drop_table("byte_quantization_artifacts")
    op.drop_table("byte_quantization_jobs")
    op.drop_table("byte_quantization_profiles")
