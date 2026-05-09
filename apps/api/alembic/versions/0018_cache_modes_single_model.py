"""add cache modes and single model optimization metrics

Revision ID: 0018_cache_modes_single_model
Revises: 0017_code_context_optimizer
Create Date: 2026-04-30
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0018_cache_modes_single_model"
down_revision = "0017_code_context_optimizer"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("byte_optimization_settings") as batch:
        batch.add_column(sa.Column("cache_mode", sa.String(length=40), nullable=False, server_default="hybrid"))
    with op.batch_alter_table("byte_requests") as batch:
        batch.add_column(sa.Column("single_model_savings_usd", sa.Float(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("cache_mode", sa.String(length=40), nullable=False, server_default="hybrid"))
        batch.add_column(sa.Column("exact_hit_tokens", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("semantic_hit_tokens", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("semantic_similarity", sa.Float(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("provider_cached_tokens", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("prompt_tokens_saved", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("context_tokens_saved", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("output_tokens_avoided", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("quality_guard_state", sa.String(length=40), nullable=False, server_default="not_measured"))
        batch.add_column(sa.Column("quality_guard_score", sa.Float(), nullable=False, server_default="0"))
    with op.batch_alter_table("byte_kv_cache_policies") as batch:
        batch.add_column(sa.Column("cache_mode", sa.String(length=40), nullable=False, server_default="hybrid"))
        batch.add_column(sa.Column("semantic_threshold", sa.Float(), nullable=False, server_default="0.62"))
        batch.add_column(sa.Column("semantic_max_candidates", sa.Integer(), nullable=False, server_default="12"))
    with op.batch_alter_table("byte_kv_cache_chunks") as batch:
        batch.add_column(sa.Column("semantic_fingerprint", sa.String(length=80), nullable=False, server_default=""))
        batch.add_column(sa.Column("semantic_terms_json", sa.Text(), nullable=False, server_default="[]"))
    with op.batch_alter_table("byte_kv_cache_events") as batch:
        batch.add_column(sa.Column("cache_mode", sa.String(length=40), nullable=False, server_default="hybrid"))
        batch.add_column(sa.Column("exact_hit_tokens", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("semantic_hit_tokens", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("semantic_similarity", sa.Float(), nullable=False, server_default="0"))


def downgrade() -> None:
    with op.batch_alter_table("byte_kv_cache_events") as batch:
        batch.drop_column("semantic_similarity")
        batch.drop_column("semantic_hit_tokens")
        batch.drop_column("exact_hit_tokens")
        batch.drop_column("cache_mode")
    with op.batch_alter_table("byte_kv_cache_chunks") as batch:
        batch.drop_column("semantic_terms_json")
        batch.drop_column("semantic_fingerprint")
    with op.batch_alter_table("byte_kv_cache_policies") as batch:
        batch.drop_column("semantic_max_candidates")
        batch.drop_column("semantic_threshold")
        batch.drop_column("cache_mode")
    with op.batch_alter_table("byte_requests") as batch:
        batch.drop_column("quality_guard_score")
        batch.drop_column("quality_guard_state")
        batch.drop_column("output_tokens_avoided")
        batch.drop_column("context_tokens_saved")
        batch.drop_column("prompt_tokens_saved")
        batch.drop_column("provider_cached_tokens")
        batch.drop_column("semantic_similarity")
        batch.drop_column("semantic_hit_tokens")
        batch.drop_column("exact_hit_tokens")
        batch.drop_column("cache_mode")
        batch.drop_column("single_model_savings_usd")
    with op.batch_alter_table("byte_optimization_settings") as batch:
        batch.drop_column("cache_mode")
