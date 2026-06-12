"""Pillar 3 round-2 optimization layers: groundwire, coprocessor, immune, lexicon.

Four per-org opt-out toggles (default true; the env MODE is the operator ceiling and
defaults to "shadow", so nothing mutates until an operator activates a layer) plus the
three round-2 state tables:

  * byte_immune_stats   — per (org, scope, signature) failure EWMAs (vaccine EV gate).
  * byte_immune_rules   — per (org, scope, signature) distilled antibody rule.
  * byte_lexicon_motifs — per (org, scope) verified-motif list for macro compression.

Additive only; 0045-style batch add_column + create_table.

Revision ID: 0106
Revises: 0105
Create Date: 2026-06-12
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0106"
down_revision = "0105"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("byte_optimization_settings") as batch:
        batch.add_column(sa.Column("grounding_contract_enabled", sa.Boolean, nullable=False, server_default=sa.text("true")))
        batch.add_column(sa.Column("deterministic_coprocessor_enabled", sa.Boolean, nullable=False, server_default=sa.text("true")))
        batch.add_column(sa.Column("immune_memory_enabled", sa.Boolean, nullable=False, server_default=sa.text("true")))
        batch.add_column(sa.Column("lexicon_macros_enabled", sa.Boolean, nullable=False, server_default=sa.text("true")))
    op.create_table(
        "byte_immune_stats",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("org_id", sa.Integer, sa.ForeignKey("byte_organizations.id"), nullable=False, index=True),
        sa.Column("scope", sa.String(80), nullable=False, server_default=""),
        sa.Column("signature", sa.String(40), nullable=False, server_default=""),
        sa.Column("stats_json", sa.Text, nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.UniqueConstraint("org_id", "scope", "signature", name="uq_byte_immune_stats_scope_sig"),
    )
    op.create_table(
        "byte_immune_rules",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("org_id", sa.Integer, sa.ForeignKey("byte_organizations.id"), nullable=False, index=True),
        sa.Column("scope", sa.String(80), nullable=False, server_default=""),
        sa.Column("signature", sa.String(40), nullable=False, server_default=""),
        sa.Column("rule_json", sa.Text, nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.UniqueConstraint("org_id", "scope", "signature", name="uq_byte_immune_rules_scope_sig"),
    )
    op.create_table(
        "byte_lexicon_motifs",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("org_id", sa.Integer, sa.ForeignKey("byte_organizations.id"), nullable=False, index=True),
        sa.Column("scope", sa.String(80), nullable=False, server_default=""),
        sa.Column("motifs_json", sa.Text, nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.UniqueConstraint("org_id", "scope", name="uq_byte_lexicon_motifs_scope"),
    )


def downgrade() -> None:
    op.drop_table("byte_lexicon_motifs")
    op.drop_table("byte_immune_rules")
    op.drop_table("byte_immune_stats")
    with op.batch_alter_table("byte_optimization_settings") as batch:
        batch.drop_column("lexicon_macros_enabled")
        batch.drop_column("immune_memory_enabled")
        batch.drop_column("deterministic_coprocessor_enabled")
        batch.drop_column("grounding_contract_enabled")
