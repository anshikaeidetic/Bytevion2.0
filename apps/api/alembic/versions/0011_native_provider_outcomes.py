"""add native provider speculator and compact outcome records

Revision ID: 0011_native_provider_outcomes
Revises: 0010_byte_savings_latency
Create Date: 2026-04-28
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0011_native_provider_outcomes"
down_revision = "0010_byte_savings_latency"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("byte_speculator_profiles") as batch:
        batch.add_column(sa.Column("draft_alias", sa.String(length=120), nullable=False, server_default=""))
        batch.add_column(sa.Column("verify_alias", sa.String(length=120), nullable=False, server_default=""))
        batch.add_column(sa.Column("acceptance_threshold", sa.Float(), nullable=False, server_default="0.72"))
        batch.add_column(sa.Column("max_preview_tokens", sa.Integer(), nullable=False, server_default="64"))

    with op.batch_alter_table("byte_quantization_profiles") as batch:
        batch.add_column(sa.Column("target_token_ratio", sa.Float(), nullable=False, server_default="0.62"))
        batch.add_column(sa.Column("preserve_terms_json", sa.Text(), nullable=False, server_default="[]"))
        batch.add_column(sa.Column("quality_gate_state", sa.String(length=40), nullable=False, server_default="not_measured"))

    op.create_table(
        "byte_speculator_runs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False, index=True),
        sa.Column("profile_slug", sa.String(length=80), nullable=False, index=True),
        sa.Column("requested_alias", sa.String(length=120), nullable=False, server_default=""),
        sa.Column("draft_alias", sa.String(length=120), nullable=False, server_default=""),
        sa.Column("verify_alias", sa.String(length=120), nullable=False, server_default=""),
        sa.Column("selected_path", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("outcome_status", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("prompt_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("draft_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("accepted_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("accept_rate", sa.Float(), nullable=False, server_default="0"),
        sa.Column("acceptance_score", sa.Float(), nullable=False, server_default="0"),
        sa.Column("latency_ms", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("draft_latency_ms", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("verify_latency_ms", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("latency_saved_ms", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("cost_saved_usd", sa.Float(), nullable=False, server_default="0"),
        sa.Column("error_code", sa.String(length=80), nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )

    op.create_table(
        "byte_compact_runs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False, index=True),
        sa.Column("profile_slug", sa.String(length=80), nullable=False, index=True),
        sa.Column("label", sa.String(length=160), nullable=False, server_default=""),
        sa.Column("outcome_status", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("original_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("compact_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("saved_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("target_token_ratio", sa.Float(), nullable=False, server_default="0.62"),
        sa.Column("salient_ratio", sa.Float(), nullable=False, server_default="0.08"),
        sa.Column("cost_saved_usd", sa.Float(), nullable=False, server_default="0"),
        sa.Column("latency_saved_ms", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("quality_gate_state", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("prompt_hash", sa.String(length=32), nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )


def downgrade() -> None:
    op.drop_table("byte_compact_runs")
    op.drop_table("byte_speculator_runs")
    with op.batch_alter_table("byte_quantization_profiles") as batch:
        batch.drop_column("quality_gate_state")
        batch.drop_column("preserve_terms_json")
        batch.drop_column("target_token_ratio")
    with op.batch_alter_table("byte_speculator_profiles") as batch:
        batch.drop_column("max_preview_tokens")
        batch.drop_column("acceptance_threshold")
        batch.drop_column("verify_alias")
        batch.drop_column("draft_alias")
