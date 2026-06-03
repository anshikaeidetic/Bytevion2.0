"""wire the four-component innovation surface (tool cache / token economics / arbitrage viability /
output compiler) into the durable schema

Adds the persistent backing for the four already-built + unit-tested module layers:

* ``byte_tool_policies`` -- per-(org, tool) curated cacheability override for the Byte Tool Result
  Cache. Absent == cold start (annotation + allowlist decide), so an org with no rows is byte-for-byte
  what it was before tool policies existed.
* ``byte_tool_result_cache.canonical_args_hash`` (String(64), nullable, indexed) -- the org-scoped
  canonical-args hash the binding path keys on. NULL == a legacy row keyed only by ``args_hash``, read
  back identically; strictly additive.
* ``byte_token_economics_models`` -- per-org learned acceptance regressor, mirroring
  ``byte_router_models`` (status defaults SHADOW, cold-start reproduces the static 0.0625 / 0.2 ratios).
* ``byte_output_compiler_models`` -- per-org learned output-compiler savings model, mirroring
  ``byte_compressor_models`` (status defaults SHADOW).
* ``byte_arbitrage_ledger`` -- one row per arbitrage decision (incumbent vs selected, realized +
  viability-adjusted economics, served SLO). Additive telemetry; written only after the never-worse
  gate has run, so it never changes routing.
* ``byte_model_equivalence`` -- curated provider-channel equivalence + measured quality drift feeding
  the arbitrage equivalence_overrides. Empty table == today's pattern-only canonicalization.
* four ``byte_optimization_settings`` per-org opt-OUT toggles (default ON via ``sa.true()``):
  ``token_economics_learned_enabled`` / ``output_compiler_learned_enabled`` /
  ``provider_arbitrage_viability_enabled`` / ``tool_cache_bind_enabled``.

Additive + inert: every new table is empty on an unchanged deploy, every learned model defaults to
SHADOW and cold-start == today's heuristic, the new cache column is nullable, and the new settings
toggles default ON but ride the env mode/flag ceiling (the behaviour-changing learned layers default
shadow at the env level), so a deploy is byte-for-byte identical until a model is promoted or a flag
flipped. Revises 0088.

Revision ID: 0089
Revises: 0088
Create Date: 2026-06-03
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0089"
down_revision = "0088"
branch_labels = None
depends_on = None


# (table, default_kind, metric_name, unique_name, index_name) for the two learned-model stores.
_MODEL_TABLES = (
    (
        "byte_token_economics_models",
        "byte_token_economics",
        "r2",
        "uq_byte_token_economics_models_org_kind_version",
        "ix_byte_token_economics_models_org_id",
    ),
    (
        "byte_output_compiler_models",
        "byte_output_compiler",
        "savings",
        "uq_byte_output_compiler_models_org_kind_version",
        "ix_byte_output_compiler_models_org_id",
    ),
)

# New per-org opt-OUT toggles on byte_optimization_settings (default ON).
_SETTINGS_COLUMNS = (
    "token_economics_learned_enabled",
    "output_compiler_learned_enabled",
    "provider_arbitrage_viability_enabled",
    "tool_cache_bind_enabled",
)


def upgrade() -> None:
    op.create_table(
        "byte_tool_policies",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("tool_name", sa.String(length=120), nullable=False),
        sa.Column("cacheable", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("ttl_seconds", sa.Integer(), nullable=True),
        sa.Column("idempotent", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("read_only", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("sensitivity", sa.String(length=40), nullable=False, server_default="normal"),
        sa.Column("source_version", sa.String(length=80), nullable=False, server_default=""),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.UniqueConstraint("org_id", "tool_name", name="uq_byte_tool_policies_org_tool"),
    )
    op.create_index("ix_byte_tool_policies_org_id", "byte_tool_policies", ["org_id"])
    op.create_index("ix_byte_tool_policies_tool_name", "byte_tool_policies", ["tool_name"])

    op.add_column(
        "byte_tool_result_cache",
        sa.Column("canonical_args_hash", sa.String(length=64), nullable=True),
    )
    op.create_index(
        "ix_byte_tool_result_cache_canonical_args_hash",
        "byte_tool_result_cache",
        ["canonical_args_hash"],
    )

    for table, default_kind, metric, uq, ix in _MODEL_TABLES:
        op.create_table(
            table,
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
            sa.Column("kind", sa.String(length=80), nullable=False, server_default=default_kind),
            sa.Column("version", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("status", sa.String(length=20), nullable=False, server_default="shadow"),
            sa.Column("model_json", sa.Text(), nullable=False, server_default="{}"),
            sa.Column("n_train", sa.Integer(), nullable=False, server_default="0"),
            sa.Column(metric, sa.Float(), nullable=False, server_default="0"),
            sa.Column("trained_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
            sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
            sa.UniqueConstraint("org_id", "kind", "version", name=uq),
        )
        op.create_index(ix, table, ["org_id"])

    op.create_table(
        "byte_arbitrage_ledger",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("canonical_model", sa.String(length=120), nullable=False, server_default=""),
        sa.Column("original_alias", sa.String(length=160), nullable=False, server_default=""),
        sa.Column("selected_alias", sa.String(length=160), nullable=False, server_default=""),
        sa.Column("status", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("savings_pct", sa.Float(), nullable=False, server_default="0"),
        sa.Column("realized_savings_usd", sa.Float(), nullable=False, server_default="0"),
        sa.Column("viability_score", sa.Float(), nullable=False, server_default="1"),
        sa.Column("effective_price", sa.Float(), nullable=False, server_default="0"),
        sa.Column("original_effective_price", sa.Float(), nullable=False, server_default="0"),
        sa.Column("quality_drift", sa.Float(), nullable=False, server_default="0"),
        sa.Column("provider_channel", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("served_latency_ms", sa.Float(), nullable=False, server_default="0"),
        sa.Column("slo_class", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.UniqueConstraint("id", name="uq_byte_arbitrage_ledger_id"),
    )
    op.create_index("ix_byte_arbitrage_ledger_org_id", "byte_arbitrage_ledger", ["org_id"])
    op.create_index("ix_byte_arbitrage_ledger_canonical_model", "byte_arbitrage_ledger", ["canonical_model"])
    op.create_index("ix_byte_arbitrage_ledger_created_at", "byte_arbitrage_ledger", ["created_at"])
    op.create_index("ix_byte_arbitrage_ledger_org_created", "byte_arbitrage_ledger", ["org_id", "created_at"])

    op.create_table(
        "byte_model_equivalence",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=True),
        sa.Column("canonical_model", sa.String(length=120), nullable=False, server_default=""),
        sa.Column("group_key", sa.String(length=120), nullable=False, server_default=""),
        sa.Column("provider_channel", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("model_id", sa.String(length=240), nullable=False, server_default=""),
        sa.Column("equivalent", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("measured_quality_drift", sa.Float(), nullable=False, server_default="0"),
        sa.Column("sample_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("note", sa.String(length=240), nullable=False, server_default=""),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.UniqueConstraint("org_id", "canonical_model", "provider_channel", "model_id", name="uq_byte_model_equivalence_scope"),
    )
    op.create_index("ix_byte_model_equivalence_org_id", "byte_model_equivalence", ["org_id"])
    op.create_index("ix_byte_model_equivalence_canonical_model", "byte_model_equivalence", ["canonical_model"])

    for name in _SETTINGS_COLUMNS:
        op.add_column(
            "byte_optimization_settings",
            sa.Column(name, sa.Boolean(), nullable=False, server_default=sa.true()),
        )


def downgrade() -> None:
    for name in reversed(_SETTINGS_COLUMNS):
        op.drop_column("byte_optimization_settings", name)

    op.drop_index("ix_byte_model_equivalence_canonical_model", table_name="byte_model_equivalence")
    op.drop_index("ix_byte_model_equivalence_org_id", table_name="byte_model_equivalence")
    op.drop_table("byte_model_equivalence")

    op.drop_index("ix_byte_arbitrage_ledger_org_created", table_name="byte_arbitrage_ledger")
    op.drop_index("ix_byte_arbitrage_ledger_created_at", table_name="byte_arbitrage_ledger")
    op.drop_index("ix_byte_arbitrage_ledger_canonical_model", table_name="byte_arbitrage_ledger")
    op.drop_index("ix_byte_arbitrage_ledger_org_id", table_name="byte_arbitrage_ledger")
    op.drop_table("byte_arbitrage_ledger")

    for table, _kind, _metric, _uq, ix in reversed(_MODEL_TABLES):
        op.drop_index(ix, table_name=table)
        op.drop_table(table)

    op.drop_index("ix_byte_tool_result_cache_canonical_args_hash", table_name="byte_tool_result_cache")
    op.drop_column("byte_tool_result_cache", "canonical_args_hash")

    op.drop_index("ix_byte_tool_policies_tool_name", table_name="byte_tool_policies")
    op.drop_index("ix_byte_tool_policies_org_id", table_name="byte_tool_policies")
    op.drop_table("byte_tool_policies")
