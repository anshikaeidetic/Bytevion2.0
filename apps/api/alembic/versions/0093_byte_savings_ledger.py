"""Byte Savings Ledger: hash-chained receipt columns on byte_requests + the paired request probe

Two additive, inert schema changes that back the Byte Savings Ledger — a tamper-evident receipt for
the savings each request claims:

1. ``byte_requests`` gains five ledger columns: ``ledger_prev_hash`` (link to the prior entry),
   ``ledger_entry_hash`` (this entry's content digest), ``ledger_signature`` (detached signature over
   that digest), ``ledger_basis_json`` (the exact inputs the claim was computed from), and
   ``regression_axes_json`` (the never-worse axes checked). All default inert (empty / "{}" / "[]"),
   so a row written before they existed reads back identically and a request that never reaches the
   ledger is byte-identical to today.

2. ``byte_request_probe`` is created: a paired dominance probe for text requests, parallel to
   ``byte_media_probes``. Per request it records Byte's measured cost/latency/output-hash alongside
   one shadow baseline (the user's one-model default), the signed deltas, how accuracy was checked,
   and the equivalence verdict; ``dominance_status='win'`` only fires when the baseline loses while
   staying equivalent. The table starts empty, so this is never-worse.

Both changes are purely additive (new columns default to inert values; the new table starts empty),
so the deploy is never-worse. Revises 0092.

Revision ID: 0093
Revises: 0092
Create Date: 2026-06-03
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0093"
down_revision = "0092"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("byte_requests") as batch:
        batch.add_column(sa.Column("ledger_prev_hash", sa.String(length=64), nullable=False, server_default=""))
        batch.add_column(sa.Column("ledger_entry_hash", sa.String(length=64), nullable=False, server_default=""))
        batch.add_column(sa.Column("ledger_signature", sa.String(length=128), nullable=False, server_default=""))
        batch.add_column(sa.Column("ledger_basis_json", sa.Text(), nullable=False, server_default="{}"))
        batch.add_column(sa.Column("regression_axes_json", sa.Text(), nullable=False, server_default="[]"))

    op.create_table(
        "byte_request_probe",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("request_id", sa.String(length=36), nullable=False, server_default=""),
        sa.Column("byte_cost_usd", sa.Float(), nullable=False, server_default="0"),
        sa.Column("byte_latency_ms", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("byte_output_hash", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("baseline_alias", sa.String(length=120), nullable=False, server_default=""),
        sa.Column("baseline_cost_usd", sa.Float(), nullable=False, server_default="0"),
        sa.Column("baseline_latency_ms", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("baseline_output_hash", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("signed_cost_delta", sa.Float(), nullable=False, server_default="0"),
        sa.Column("signed_latency_delta", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("accuracy_method", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("equivalence_verdict", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("dominance_status", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )
    op.create_index("ix_byte_request_probe_org_id", "byte_request_probe", ["org_id"])
    op.create_index("ix_byte_request_probe_request_id", "byte_request_probe", ["request_id"])


def downgrade() -> None:
    op.drop_index("ix_byte_request_probe_request_id", table_name="byte_request_probe")
    op.drop_index("ix_byte_request_probe_org_id", table_name="byte_request_probe")
    op.drop_table("byte_request_probe")

    with op.batch_alter_table("byte_requests") as batch:
        batch.drop_column("regression_axes_json")
        batch.drop_column("ledger_basis_json")
        batch.drop_column("ledger_signature")
        batch.drop_column("ledger_entry_hash")
        batch.drop_column("ledger_prev_hash")
