"""Byte Savings Fabric v3 runtime and certification state.

Revision ID: 0113
Revises: 0112
Create Date: 2026-07-12
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0113"
down_revision = "0112"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("byte_requests") as batch:
        batch.add_column(sa.Column("client_key_id", sa.Integer(), nullable=True))
        batch.add_column(sa.Column("principal_id", sa.String(36), nullable=False, server_default=""))
        batch.add_column(sa.Column("team_id", sa.String(36), nullable=False, server_default=""))
        batch.add_column(sa.Column("cost_center_id", sa.String(36), nullable=False, server_default=""))
        batch.add_column(sa.Column("session_id", sa.String(128), nullable=False, server_default=""))
        batch.add_column(sa.Column("tool_id", sa.String(80), nullable=False, server_default=""))
        batch.add_column(sa.Column("attribution_confidence", sa.String(24), nullable=False, server_default="derived"))
        batch.add_column(sa.Column("direct_input_tokens", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("actual_input_tokens", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("theoretical_saving_ceiling_pct", sa.Float(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("certification_ids_json", sa.Text(), nullable=False, server_default="[]"))
        batch.add_column(sa.Column("transform_regions_json", sa.Text(), nullable=False, server_default="[]"))
    for column in ("client_key_id", "principal_id", "team_id", "cost_center_id", "session_id", "tool_id"):
        op.create_index(f"ix_byte_requests_{column}", "byte_requests", [column])

    with op.batch_alter_table("byte_optimization_paired_samples") as batch:
        batch.alter_column(
            "org_id",
            existing_type=sa.Integer(),
            nullable=True,
        )
        batch.alter_column(
            "gate_cell_id",
            existing_type=sa.Integer(),
            nullable=True,
        )
        batch.add_column(sa.Column("certification_id", sa.String(36), nullable=False, server_default=""))
    op.create_index(
        "ix_byte_optimization_paired_samples_certification_id",
        "byte_optimization_paired_samples",
        ["certification_id"],
    )
    with op.batch_alter_table("byte_request_method_effects") as batch:
        batch.add_column(sa.Column("certification_id", sa.String(36), nullable=False, server_default=""))
    op.create_index(
        "ix_byte_request_method_effects_certification_id",
        "byte_request_method_effects",
        ["certification_id"],
    )

    op.create_table(
        "byte_method_certifications",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=True),
        sa.Column("scope_key", sa.String(64), nullable=False, server_default="global"),
        sa.Column("provider_family", sa.String(80), nullable=False),
        sa.Column("model_revision", sa.String(240), nullable=False),
        sa.Column("native_surface", sa.String(80), nullable=False),
        sa.Column("capability_signature", sa.String(64), nullable=False),
        sa.Column("modality", sa.String(40), nullable=False, server_default="text"),
        sa.Column("context_regime", sa.String(80), nullable=False, server_default="general"),
        sa.Column("method_id", sa.String(80), nullable=False),
        sa.Column("method_version", sa.String(40), nullable=False),
        sa.Column("proof_class", sa.String(40), nullable=False),
        sa.Column("activation_state", sa.String(24), nullable=False, server_default="observing"),
        sa.Column("consecutive_passing_windows", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("latest_window_samples", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("eligible_samples", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("cost_reduction_pct", sa.Float(), nullable=False, server_default="0"),
        sa.Column("cost_reduction_lcb_pct", sa.Float(), nullable=False, server_default="0"),
        sa.Column("ttft_delta_ucb_ms", sa.Float(), nullable=False, server_default="0"),
        sa.Column("p50_delta_ucb_ms", sa.Float(), nullable=False, server_default="0"),
        sa.Column("p95_delta_ucb_ms", sa.Float(), nullable=False, server_default="0"),
        sa.Column("observed_direct_p50_ms", sa.Float(), nullable=False, server_default="0"),
        sa.Column("predicted_overhead_ms", sa.Float(), nullable=False, server_default="0"),
        sa.Column("direct_pass_byte_fail_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("endpoint_mismatch_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("verbatim_failure_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("last_failure_reason", sa.String(240), nullable=False, server_default=""),
        sa.Column("evidence_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("last_evaluated_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("activated_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("demoted_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint(
            "scope_key", "provider_family", "model_revision", "native_surface",
            "capability_signature", "modality", "context_regime", "method_id",
            "method_version", name="uq_byte_method_certification_cell",
        ),
    )
    for column in ("org_id", "provider_family", "model_revision", "native_surface", "capability_signature", "method_id", "activation_state"):
        op.create_index(f"ix_byte_method_certifications_{column}", "byte_method_certifications", [column])
    op.create_index(
        "ix_byte_method_certifications_runtime",
        "byte_method_certifications",
        ["provider_family", "model_revision", "native_surface", "capability_signature", "activation_state"],
    )

    op.create_table(
        "byte_endpoint_compatibility",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=True),
        sa.Column("scope_key", sa.String(64), nullable=False, server_default="global"),
        sa.Column("endpoint_fingerprint", sa.String(64), nullable=False),
        sa.Column("provider_family", sa.String(80), nullable=False),
        sa.Column("model_revision", sa.String(240), nullable=False),
        sa.Column("native_surface", sa.String(80), nullable=False),
        sa.Column("capability_signature", sa.String(64), nullable=False),
        sa.Column("status", sa.String(24), nullable=False, server_default="pending"),
        sa.Column("capabilities_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("probe_result_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("last_error", sa.String(240), nullable=False, server_default=""),
        sa.Column("probed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint(
            "scope_key", "endpoint_fingerprint", "model_revision", "native_surface",
            "capability_signature", name="uq_byte_endpoint_compatibility_cell",
        ),
    )
    for column in ("org_id", "endpoint_fingerprint", "provider_family", "model_revision", "native_surface", "capability_signature", "status"):
        op.create_index(f"ix_byte_endpoint_compatibility_{column}", "byte_endpoint_compatibility", [column])

    op.create_table(
        "byte_prefix_survival_stats",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("provider_account_id", sa.Integer(), nullable=False),
        sa.Column("model_revision", sa.String(240), nullable=False),
        sa.Column("native_surface", sa.String(80), nullable=False),
        sa.Column("segment", sa.String(40), nullable=False),
        sa.Column("prefix_digest", sa.String(64), nullable=False),
        sa.Column("observations", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("survivals", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("survival_probability", sa.Float(), nullable=False, server_default="0"),
        sa.Column("last_seen_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint(
            "org_id",
            "provider_account_id",
            "model_revision",
            "native_surface",
            "segment",
            "prefix_digest",
            name="uq_byte_prefix_survival_stat",
        ),
    )
    for column in (
        "org_id",
        "provider_account_id",
        "model_revision",
        "native_surface",
        "segment",
        "prefix_digest",
    ):
        op.create_index(
            f"ix_byte_prefix_survival_stats_{column}",
            "byte_prefix_survival_stats",
            [column],
        )
    op.create_index(
        "ix_byte_prefix_survival_scope",
        "byte_prefix_survival_stats",
        [
            "org_id",
            "provider_account_id",
            "model_revision",
            "native_surface",
            "segment",
        ],
    )

    op.create_table(
        "byte_context_sessions",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("session_hash", sa.String(64), nullable=False),
        sa.Column("lineage_hash", sa.String(64), nullable=False, server_default=""),
        sa.Column("endpoint_fingerprint", sa.String(64), nullable=False, server_default=""),
        sa.Column("model_revision", sa.String(240), nullable=False, server_default=""),
        sa.Column("native_surface", sa.String(80), nullable=False, server_default="chat"),
        sa.Column("last_node_digest", sa.String(64), nullable=False, server_default=""),
        sa.Column("checkpoint_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("last_seen_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("org_id", "session_hash", name="uq_byte_context_session_hash"),
    )
    for column in ("org_id", "session_hash", "lineage_hash"):
        op.create_index(f"ix_byte_context_sessions_{column}", "byte_context_sessions", [column])

    op.create_table(
        "byte_context_nodes",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("session_id", sa.String(36), sa.ForeignKey("byte_context_sessions.id"), nullable=False),
        sa.Column("node_digest", sa.String(64), nullable=False),
        sa.Column("parent_digest", sa.String(64), nullable=False, server_default=""),
        sa.Column("node_type", sa.String(40), nullable=False),
        sa.Column("resource_key_hash", sa.String(64), nullable=False, server_default=""),
        sa.Column("source_digest", sa.String(64), nullable=False),
        sa.Column("reconstructed_digest", sa.String(64), nullable=False),
        sa.Column("payload_cipher", sa.Text(), nullable=False, server_default=""),
        sa.Column("metadata_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("org_id", "node_digest", name="uq_byte_context_node_digest"),
    )
    for column in ("org_id", "session_id", "node_digest", "parent_digest", "node_type"):
        op.create_index(f"ix_byte_context_nodes_{column}", "byte_context_nodes", [column])

    op.create_table(
        "byte_asset_references",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("endpoint_fingerprint", sa.String(64), nullable=False),
        sa.Column("model_revision", sa.String(240), nullable=False),
        sa.Column("content_hash", sa.String(64), nullable=False),
        sa.Column("media_type", sa.String(80), nullable=False, server_default="application/octet-stream"),
        sa.Column("byte_size", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("provider_handle_cipher", sa.Text(), nullable=False, server_default=""),
        sa.Column("reference_count", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("org_id", "endpoint_fingerprint", "model_revision", "content_hash", name="uq_byte_asset_reference"),
    )
    for column in ("org_id", "endpoint_fingerprint", "model_revision", "content_hash"):
        op.create_index(f"ix_byte_asset_references_{column}", "byte_asset_references", [column])

    op.create_table(
        "byte_calibration_jobs",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=True),
        sa.Column("state", sa.String(24), nullable=False, server_default="queued"),
        sa.Column("method_id", sa.String(80), nullable=False),
        sa.Column("provider_family", sa.String(80), nullable=False),
        sa.Column("model_revision", sa.String(240), nullable=False),
        sa.Column("native_surface", sa.String(80), nullable=False, server_default="chat"),
        sa.Column("capability_signature", sa.String(64), nullable=False, server_default=""),
        sa.Column("dimensions_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("credential_env_name", sa.String(120), nullable=False, server_default=""),
        sa.Column("customer_funded", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("max_attempts", sa.Integer(), nullable=False, server_default="3"),
        sa.Column("last_error", sa.String(240), nullable=False, server_default=""),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    for column in ("org_id", "state", "method_id", "provider_family", "model_revision"):
        op.create_index(f"ix_byte_calibration_jobs_{column}", "byte_calibration_jobs", [column])


def downgrade() -> None:
    raise RuntimeError("0113 is an irreversible Byte Savings Fabric migration")
