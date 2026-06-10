"""Byte Frontier program schema (additive, forward-only).

Five runtime layers land together: Salvage Not Regenerate (verified draft transmutation),
the Gateway-Virtual Toolspace (context paging + deferred catalogs), the Prefix Forge (prompt
physical design for provider caches), the Loop Sentinel (trajectory health), and Loop
Short-Circuit + Conversation Futures (gateway-side loop continuation + budgeted speculative
pre-generation), governed by the Byte Exchange (calibrated composition). Everything here is
additive with server defaults, so the deploy is zero-downtime:

  * Seven per-org opt-out toggles on ``byte_optimization_settings`` (default ON; the matching
    ``BYTE_*_MODE`` env is the operator ceiling, default shadow, so nothing acts until promoted).
  * ``byte_cache_entries`` gains ``prompt_cipher`` (the cached prompt, encrypted exactly like the
    answer, feeding the salvage equivalence veto) and ``speculative`` (pre-generated rows that may
    NEVER blind-serve - they only enter a response through the salvage verification lane).
  * Five evidence/calibration tables: salvage acceptance stats, toolspace pages and tool-usage
    priors, the futures transition/spend ledger, and the exchange's measured per-action outcomes.

Revises 0099 (single head).

Revision ID: 0100
Revises: 0099
Create Date: 2026-06-10
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0100"
down_revision = "0099"
branch_labels = None
depends_on = None

_SETTINGS_TOGGLES = (
    "answer_salvage_enabled",
    "virtual_toolspace_enabled",
    "prefix_forge_enabled",
    "loop_sentinel_enabled",
    "loop_short_circuit_enabled",
    "conversation_futures_enabled",
    "exchange_composer_enabled",
)


def upgrade() -> None:
    for column in _SETTINGS_TOGGLES:
        op.add_column("byte_optimization_settings", sa.Column(column, sa.Boolean(), nullable=False, server_default=sa.true()))

    op.add_column("byte_cache_entries", sa.Column("prompt_cipher", sa.Text(), nullable=False, server_default=""))
    op.add_column("byte_cache_entries", sa.Column("speculative", sa.Boolean(), nullable=False, server_default=sa.false()))

    op.create_table(
        "byte_salvage_stats",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False, index=True),
        sa.Column("scope", sa.String(length=120), nullable=False, server_default="default", index=True),
        sa.Column("stats_json", sa.Text(), nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.UniqueConstraint("org_id", "scope", name="uq_byte_salvage_stats_scope"),
    )

    op.create_table(
        "byte_toolspace_pages",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False, index=True),
        sa.Column("handle", sa.String(length=40), nullable=False, index=True),
        sa.Column("content_cipher", sa.Text(), nullable=False, server_default=""),
        sa.Column("token_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("recalls", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.UniqueConstraint("org_id", "handle", name="uq_byte_toolspace_pages_handle"),
    )

    op.create_table(
        "byte_tool_usage_priors",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False, index=True),
        sa.Column("work_class_hash", sa.String(length=64), nullable=False, server_default="", index=True),
        sa.Column("tool_name", sa.String(length=200), nullable=False, index=True),
        sa.Column("calls", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("last_called_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.UniqueConstraint("org_id", "work_class_hash", "tool_name", name="uq_byte_tool_usage_priors_scope"),
    )

    op.create_table(
        "byte_futures_ledger",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False, index=True),
        sa.Column("kind", sa.String(length=40), nullable=False, server_default="transition", index=True),
        sa.Column("from_hash", sa.String(length=64), nullable=False, server_default="", index=True),
        sa.Column("to_hash", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("spend_usd", sa.Float(), nullable=False, server_default="0"),
        sa.Column("day", sa.String(length=16), nullable=False, server_default="", index=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )

    op.create_table(
        "byte_exchange_outcomes",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False, index=True),
        sa.Column("work_class_hash", sa.String(length=64), nullable=False, server_default="", index=True),
        sa.Column("action_key", sa.String(length=80), nullable=False, index=True),
        sa.Column("samples", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("ewma_tokens_saved", sa.Float(), nullable=False, server_default="0"),
        sa.Column("ewma_latency_ms", sa.Float(), nullable=False, server_default="0"),
        sa.Column("regressions", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.UniqueConstraint("org_id", "work_class_hash", "action_key", name="uq_byte_exchange_outcomes_scope"),
    )


def downgrade() -> None:
    op.drop_table("byte_exchange_outcomes")
    op.drop_table("byte_futures_ledger")
    op.drop_table("byte_tool_usage_priors")
    op.drop_table("byte_toolspace_pages")
    op.drop_table("byte_salvage_stats")
    op.drop_column("byte_cache_entries", "speculative")
    op.drop_column("byte_cache_entries", "prompt_cipher")
    for column in reversed(_SETTINGS_TOGGLES):
        op.drop_column("byte_optimization_settings", column)
