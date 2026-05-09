"""add native optimization core settings and proof fields

Revision ID: 0017_native_optimization_core
Revises: 0016_cache_modes_single_model
Create Date: 2026-04-30
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0017_native_optimization_core"
down_revision = "0016_cache_modes_single_model"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("byte_optimization_settings") as batch:
        batch.add_column(sa.Column("prefix_cache_enabled", sa.Boolean(), nullable=False, server_default=sa.true()))
        batch.add_column(sa.Column("response_cache_enabled", sa.Boolean(), nullable=False, server_default=sa.true()))
        batch.add_column(sa.Column("semantic_reuse_enabled", sa.Boolean(), nullable=False, server_default=sa.true()))
        batch.add_column(sa.Column("context_graph_enabled", sa.Boolean(), nullable=False, server_default=sa.true()))
        batch.add_column(sa.Column("code_delta_enabled", sa.Boolean(), nullable=False, server_default=sa.true()))
        batch.add_column(sa.Column("tool_gate_enabled", sa.Boolean(), nullable=False, server_default=sa.true()))
        batch.add_column(sa.Column("output_contract_enabled", sa.Boolean(), nullable=False, server_default=sa.true()))
    with op.batch_alter_table("byte_requests") as batch:
        batch.add_column(sa.Column("provider_call_skipped", sa.Boolean(), nullable=False, server_default=sa.false()))
        batch.add_column(sa.Column("input_tokens_removed", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("schema_tokens_avoided", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("prediction_accepted_tokens", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("prediction_rejected_tokens", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("response_cache_status", sa.String(length=40), nullable=False, server_default=""))
        batch.add_column(sa.Column("response_cache_key", sa.String(length=128), nullable=False, server_default=""))
        batch.add_column(sa.Column("decision_reason", sa.String(length=160), nullable=False, server_default=""))
    with op.batch_alter_table("byte_cache_entries") as batch:
        batch.add_column(sa.Column("prompt_hash", sa.String(length=64), nullable=False, server_default=""))
        batch.add_column(sa.Column("semantic_terms_json", sa.Text(), nullable=False, server_default="[]"))
        batch.add_column(sa.Column("prompt_tokens", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("completion_tokens", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("quality_guard_state", sa.String(length=40), nullable=False, server_default="passed_basic"))
        batch.add_column(sa.Column("reuse_count", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("last_hit_at", sa.DateTime(timezone=True), nullable=True))
        batch.add_column(sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("byte_cache_entries") as batch:
        batch.drop_column("expires_at")
        batch.drop_column("last_hit_at")
        batch.drop_column("reuse_count")
        batch.drop_column("quality_guard_state")
        batch.drop_column("completion_tokens")
        batch.drop_column("prompt_tokens")
        batch.drop_column("semantic_terms_json")
        batch.drop_column("prompt_hash")
    with op.batch_alter_table("byte_requests") as batch:
        batch.drop_column("decision_reason")
        batch.drop_column("response_cache_key")
        batch.drop_column("response_cache_status")
        batch.drop_column("prediction_rejected_tokens")
        batch.drop_column("prediction_accepted_tokens")
        batch.drop_column("schema_tokens_avoided")
        batch.drop_column("input_tokens_removed")
        batch.drop_column("provider_call_skipped")
    with op.batch_alter_table("byte_optimization_settings") as batch:
        batch.drop_column("output_contract_enabled")
        batch.drop_column("tool_gate_enabled")
        batch.drop_column("code_delta_enabled")
        batch.drop_column("context_graph_enabled")
        batch.drop_column("semantic_reuse_enabled")
        batch.drop_column("response_cache_enabled")
        batch.drop_column("prefix_cache_enabled")
