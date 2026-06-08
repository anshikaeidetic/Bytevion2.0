"""savings-receipt hash chain + signed checkpoint tables (F-receipts)

Two additive tables that back ``bytevion receipt export|verify``: a tamper-evident, append-only
per-org hash chain over the real economic record, sealed by a per-org HMAC-signed checkpoint.

1. ``byte_receipt_entries``: one immutable link per finalized ``byte_requests`` row, carrying a frozen
   snapshot of that request's economic fields (raw/byte/savings split + dominance verdict + the
   price-snapshot id + the usage source) plus the chain linkage. ``entry_hash`` =
   ``sha256_hex(prev_hash + canonical_json(<entry fields excluding entry_hash>))`` using the same
   canonical JSON as the attestation envelope, so a CLI verifier reproduces it byte-for-byte and a
   tampered/removed/reordered entry breaks the chain at that point. Unique on ``(org_id, seq)`` and
   indexed on ``entry_hash``.

2. ``byte_receipt_checkpoints``: a signed seal over the chain head - the ``head_hash`` + ``count`` at
   seal time, the aggregated raw/byte/savings totals over the window, the regressed-verdict count,
   and the per-org HMAC ``signature`` from ``byte_attest.sign_for_org``. A skeptic verifies it OFFLINE
   with only the per-org key (no server) and walks the chain to the bound head.

Both tables are new and start empty, so the deploy is purely additive and never-worse: existing
traffic is unaffected until a receipt is exported. Proves INTEGRITY + internal consistency of Byte's
own record, NOT provider-countersigned ground truth. Revises 0092.

Revision ID: 0093
Revises: 0092
Create Date: 2026-06-08
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0093"
down_revision = "0092"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "byte_receipt_entries",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("seq", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("request_id", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("prev_hash", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("entry_hash", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("raw_cost_usd", sa.Float(), nullable=False, server_default="0"),
        sa.Column("byte_cost_usd", sa.Float(), nullable=False, server_default="0"),
        sa.Column("savings_usd", sa.Float(), nullable=False, server_default="0"),
        sa.Column("dominance_status", sa.String(length=40), nullable=False, server_default="neutral"),
        sa.Column("price_snapshot_id", sa.String(length=36), nullable=False, server_default=""),
        sa.Column("usage_source", sa.String(length=40), nullable=False, server_default="estimated"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.UniqueConstraint("org_id", "seq", name="uq_byte_receipt_entry_org_seq"),
    )
    op.create_index("ix_byte_receipt_entries_org_id", "byte_receipt_entries", ["org_id"])
    op.create_index("ix_byte_receipt_entries_request_id", "byte_receipt_entries", ["request_id"])
    op.create_index("ix_byte_receipt_entries_entry_hash", "byte_receipt_entries", ["entry_hash"])
    op.create_index("ix_byte_receipt_entries_org_seq", "byte_receipt_entries", ["org_id", "seq"])

    op.create_table(
        "byte_receipt_checkpoints",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("head_hash", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("window_start", sa.DateTime(timezone=True), nullable=True),
        sa.Column("window_end", sa.DateTime(timezone=True), nullable=True),
        sa.Column("total_raw_usd", sa.Float(), nullable=False, server_default="0"),
        sa.Column("total_byte_usd", sa.Float(), nullable=False, server_default="0"),
        sa.Column("total_savings_usd", sa.Float(), nullable=False, server_default="0"),
        sa.Column("regressed_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("schema_version", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("signature", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("signed_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )
    op.create_index("ix_byte_receipt_checkpoints_org_id", "byte_receipt_checkpoints", ["org_id"])


def downgrade() -> None:
    op.drop_index("ix_byte_receipt_checkpoints_org_id", table_name="byte_receipt_checkpoints")
    op.drop_table("byte_receipt_checkpoints")
    op.drop_index("ix_byte_receipt_entries_org_seq", table_name="byte_receipt_entries")
    op.drop_index("ix_byte_receipt_entries_entry_hash", table_name="byte_receipt_entries")
    op.drop_index("ix_byte_receipt_entries_request_id", table_name="byte_receipt_entries")
    op.drop_index("ix_byte_receipt_entries_org_id", table_name="byte_receipt_entries")
    op.drop_table("byte_receipt_entries")
