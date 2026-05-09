from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0005_byte_speculator"
down_revision = "0004_byte_compressor"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("byte_requests", sa.Column("speculator_profile", sa.String(length=80), nullable=False, server_default=""))
    op.add_column("byte_requests", sa.Column("speculator_status", sa.String(length=40), nullable=False, server_default=""))
    op.add_column("byte_requests", sa.Column("speculator_mode", sa.String(length=40), nullable=False, server_default=""))
    op.add_column("byte_requests", sa.Column("draft_tokens", sa.Integer(), nullable=False, server_default="0"))
    op.add_column("byte_requests", sa.Column("accepted_tokens", sa.Integer(), nullable=False, server_default="0"))
    op.add_column("byte_requests", sa.Column("accept_rate", sa.Float(), nullable=False, server_default="0"))
    op.add_column("byte_requests", sa.Column("speculator_latency_ms", sa.Integer(), nullable=False, server_default="0"))

    op.create_table(
        "byte_speculator_profiles",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("slug", sa.String(length=80), nullable=False),
        sa.Column("label", sa.String(length=160), nullable=False),
        sa.Column("enabled", sa.Boolean(), nullable=False),
        sa.Column("mode", sa.String(length=40), nullable=False),
        sa.Column("draft_model_cipher", sa.Text(), nullable=False),
        sa.Column("steps", sa.Integer(), nullable=False),
        sa.Column("topk", sa.Integer(), nullable=False),
        sa.Column("draft_tokens", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=40), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_byte_speculator_profiles_org_id", "byte_speculator_profiles", ["org_id"])
    op.create_index("ix_byte_speculator_profiles_slug", "byte_speculator_profiles", ["slug"], unique=True)

    op.create_table(
        "byte_draft_training_jobs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("label", sa.String(length=160), nullable=False),
        sa.Column("profile_slug", sa.String(length=80), nullable=False),
        sa.Column("status", sa.String(length=40), nullable=False),
        sa.Column("dataset_cipher", sa.Text(), nullable=False),
        sa.Column("base_model_cipher", sa.Text(), nullable=False),
        sa.Column("output_cipher", sa.Text(), nullable=False),
        sa.Column("pid", sa.Integer(), nullable=False),
        sa.Column("exit_code", sa.Integer(), nullable=False),
        sa.Column("summary_json", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_byte_draft_training_jobs_org_id", "byte_draft_training_jobs", ["org_id"])
    op.create_index("ix_byte_draft_training_jobs_profile_slug", "byte_draft_training_jobs", ["profile_slug"])


def downgrade() -> None:
    op.drop_table("byte_draft_training_jobs")
    op.drop_table("byte_speculator_profiles")
    for column in [
        "speculator_latency_ms",
        "accept_rate",
        "accepted_tokens",
        "draft_tokens",
        "speculator_mode",
        "speculator_status",
        "speculator_profile",
    ]:
        op.drop_column("byte_requests", column)
