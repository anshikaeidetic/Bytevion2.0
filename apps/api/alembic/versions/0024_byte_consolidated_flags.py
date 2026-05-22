import sqlalchemy as sa
from alembic import op

revision = "0024"
down_revision = "0023"
branch_labels = None
depends_on = None


def upgrade() -> None:
    conn = op.get_bind()
    with op.batch_alter_table("byte_optimization_settings") as batch:
        batch.add_column(sa.Column("deep_context_enabled", sa.Boolean(), nullable=False, server_default=sa.true()))
        batch.add_column(sa.Column("work_graph_enabled", sa.Boolean(), nullable=False, server_default=sa.false()))
        batch.add_column(sa.Column("answer_change_detector_enabled", sa.Boolean(), nullable=False, server_default=sa.false()))
        batch.add_column(sa.Column("claim_level_cascade_enabled", sa.Boolean(), nullable=False, server_default=sa.false()))
        batch.add_column(sa.Column("deterministic_verifier_enabled", sa.Boolean(), nullable=False, server_default=sa.false()))
        batch.add_column(sa.Column("reasoning_governor_enabled", sa.Boolean(), nullable=False, server_default=sa.false()))
        batch.add_column(sa.Column("typed_context_enabled", sa.Boolean(), nullable=False, server_default=sa.false()))

    if conn.dialect.name == "postgresql":
        op.execute(
            "UPDATE byte_optimization_settings SET deep_context_enabled = "
            "(dependency_context_enabled IS TRUE AND context_graph_enabled IS TRUE)"
        )
    else:
        op.execute(
            "UPDATE byte_optimization_settings SET deep_context_enabled = "
            "CAST((CASE WHEN dependency_context_enabled = 1 AND context_graph_enabled = 1 THEN 1 ELSE 0 END) AS BOOLEAN)"
        )

    with op.batch_alter_table("byte_requests") as batch:
        batch.add_column(sa.Column("work_graph_status", sa.String(length=40), nullable=False, server_default=""))
        batch.add_column(sa.Column("claims_reused", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("claims_invalidated", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("claims_generated", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("delta_only_tokens", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("verification_status", sa.String(length=40), nullable=False, server_default=""))
        batch.add_column(sa.Column("cascade_savings_usd", sa.Float(), nullable=False, server_default="0.0"))
        batch.add_column(sa.Column("reasoning_budget_tokens", sa.Integer(), nullable=False, server_default="0"))
        batch.alter_column("recursive_context_status", new_column_name="deep_context_status")
        batch.alter_column("recursive_chunks_scanned", new_column_name="deep_context_chunks_scanned")
        batch.alter_column("recursive_chunks_selected", new_column_name="deep_context_chunks_selected")
        batch.alter_column("recursive_context_tokens_saved", new_column_name="deep_context_tokens_saved")
        batch.alter_column("recursive_context_manifest_tokens", new_column_name="deep_context_manifest_tokens")
        batch.alter_column("recursive_context_reason", new_column_name="deep_context_reason")

    with op.batch_alter_table("byte_optimization_settings") as batch:
        batch.drop_column("context_graph_enabled")
        batch.drop_column("edit_delta_enabled")
        batch.drop_column("tool_gate_enabled")

    op.create_table(
        "byte_work_claims",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("alias", sa.String(length=120), nullable=False),
        sa.Column("claim_type", sa.String(length=40), nullable=False),
        sa.Column("claim_id", sa.String(length=128), nullable=False),
        sa.Column("content_digest", sa.String(length=64), nullable=False),
        sa.Column("source_messages_json", sa.Text(), nullable=False, server_default="[]"),
        sa.Column("determinants_json", sa.Text(), nullable=False, server_default="[]"),
        sa.Column("output_contract", sa.String(length=240), nullable=False, server_default=""),
        sa.Column("intent_class", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("reuse_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("last_verified_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_byte_work_claims_org_id", "byte_work_claims", ["org_id"])

    op.create_table(
        "byte_answer_macros",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("alias", sa.String(length=120), nullable=False),
        sa.Column("fingerprint", sa.String(length=64), nullable=False),
        sa.Column("determinant_variables_json", sa.Text(), nullable=False, server_default="[]"),
        sa.Column("last_work_class", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("reuse_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("last_hit_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_byte_answer_macros_org_id", "byte_answer_macros", ["org_id"])

    op.create_table(
        "byte_verification_receipts",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("alias", sa.String(length=120), nullable=False),
        sa.Column("claim_id", sa.String(length=128), nullable=False),
        sa.Column("verifier_type", sa.String(length=40), nullable=False),
        sa.Column("passed", sa.Boolean(), nullable=False),
        sa.Column("score", sa.Float(), nullable=False, server_default="0.0"),
        sa.Column("details_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_byte_verification_receipts_org_id", "byte_verification_receipts", ["org_id"])


def downgrade() -> None:
    op.drop_table("byte_verification_receipts")
    op.drop_table("byte_answer_macros")
    op.drop_table("byte_work_claims")

    with op.batch_alter_table("byte_optimization_settings") as batch:
        batch.add_column(sa.Column("context_graph_enabled", sa.Boolean(), nullable=False, server_default=sa.false()))
        batch.add_column(sa.Column("edit_delta_enabled", sa.Boolean(), nullable=False, server_default=sa.false()))
        batch.add_column(sa.Column("tool_gate_enabled", sa.Boolean(), nullable=False, server_default=sa.false()))

    with op.batch_alter_table("byte_requests") as batch:
        batch.alter_column("deep_context_status", new_column_name="recursive_context_status")
        batch.alter_column("deep_context_chunks_scanned", new_column_name="recursive_chunks_scanned")
        batch.alter_column("deep_context_chunks_selected", new_column_name="recursive_chunks_selected")
        batch.alter_column("deep_context_tokens_saved", new_column_name="recursive_context_tokens_saved")
        batch.alter_column("deep_context_manifest_tokens", new_column_name="recursive_context_manifest_tokens")
        batch.alter_column("deep_context_reason", new_column_name="recursive_context_reason")
        batch.drop_column("reasoning_budget_tokens")
        batch.drop_column("cascade_savings_usd")
        batch.drop_column("verification_status")
        batch.drop_column("delta_only_tokens")
        batch.drop_column("claims_generated")
        batch.drop_column("claims_invalidated")
        batch.drop_column("claims_reused")
        batch.drop_column("work_graph_status")

    with op.batch_alter_table("byte_optimization_settings") as batch:
        batch.drop_column("typed_context_enabled")
        batch.drop_column("reasoning_governor_enabled")
        batch.drop_column("deterministic_verifier_enabled")
        batch.drop_column("claim_level_cascade_enabled")
        batch.drop_column("answer_change_detector_enabled")
        batch.drop_column("work_graph_enabled")
        batch.drop_column("deep_context_enabled")
