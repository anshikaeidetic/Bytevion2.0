"""Byte receipts Wave 4: the v1->v2 receipt SEGMENT (additive, forward-only).

The savings-receipt chain stays a single per-org append-only hash chain; v2 is a NEW SEGMENT appended onto
the same chain, NOT a rewrite. Each entry carries a ``schema_version`` (server_default ``byte.receipt.v1``)
that selects the field set the chain hash commits to:

  * v1 entries hash the ORIGINAL 10-key economic body BYTE-IDENTICALLY (so every already-sealed v1 hash keeps
    verifying - the v2 snapshot columns are NEVER folded into a v1 entry's preimage). v1 rows are NOT
    backfilled with the new columns' real values; they keep the server-default 0/"".
  * v2 entries ADD the BCU/billing snapshot (``bcu_fee_micro_usd``, ``customer_bill_micro_usd``,
    ``byte_supplier_cost_micro_usd``, ``confidence_score``, ``baseline_policy_version``) into the hashed body,
    so a v2 receipt attests the invoice-grade record too.

The checkpoint gains v2 totals (``total_bcu_fee_micro_usd``, ``total_customer_bill_micro_usd``,
``total_supplier_cost_micro_usd``) summed over the WHOLE chain (v1 entries contribute 0 to them, which is
exactly right - they predate the BCU meter). Money is integer micro-USD, mirroring the usage ledger.

Everything is additive with a server default, so the deploy never changes an existing sealed v1 receipt's
hashes and the v1 chain verifies identically to before this migration.

Revises 0098 (single head).

Revision ID: 0099
Revises: 0098
Create Date: 2026-06-09
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0099"
down_revision = "0098"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Per-entry schema version: v1 keeps the original 10-key hash body; v2 adds the BCU snapshot.
    op.add_column(
        "byte_receipt_entries",
        sa.Column("schema_version", sa.String(length=40), nullable=False, server_default="byte.receipt.v1"),
    )
    # v2 snapshot columns (integer micro-USD + the proof labels). Additive server_default 0; v1 rows keep 0
    # and these are NEVER hashed for a v1 entry, so every sealed v1 hash is unchanged.
    op.add_column("byte_receipt_entries", sa.Column("bcu_fee_micro_usd", sa.BigInteger(), nullable=False, server_default="0"))
    op.add_column("byte_receipt_entries", sa.Column("customer_bill_micro_usd", sa.BigInteger(), nullable=False, server_default="0"))
    op.add_column("byte_receipt_entries", sa.Column("byte_supplier_cost_micro_usd", sa.BigInteger(), nullable=False, server_default="0"))
    op.add_column("byte_receipt_entries", sa.Column("confidence_score", sa.Float(), nullable=False, server_default="0"))
    op.add_column("byte_receipt_entries", sa.Column("baseline_policy_version", sa.Integer(), nullable=False, server_default="0"))

    # Checkpoint v2 totals (whole-chain integer micro-USD sums; v1 entries contribute 0).
    op.add_column("byte_receipt_checkpoints", sa.Column("total_bcu_fee_micro_usd", sa.BigInteger(), nullable=False, server_default="0"))
    op.add_column("byte_receipt_checkpoints", sa.Column("total_customer_bill_micro_usd", sa.BigInteger(), nullable=False, server_default="0"))
    op.add_column("byte_receipt_checkpoints", sa.Column("total_supplier_cost_micro_usd", sa.BigInteger(), nullable=False, server_default="0"))


def downgrade() -> None:
    op.drop_column("byte_receipt_checkpoints", "total_supplier_cost_micro_usd")
    op.drop_column("byte_receipt_checkpoints", "total_customer_bill_micro_usd")
    op.drop_column("byte_receipt_checkpoints", "total_bcu_fee_micro_usd")

    op.drop_column("byte_receipt_entries", "baseline_policy_version")
    op.drop_column("byte_receipt_entries", "confidence_score")
    op.drop_column("byte_receipt_entries", "byte_supplier_cost_micro_usd")
    op.drop_column("byte_receipt_entries", "customer_bill_micro_usd")
    op.drop_column("byte_receipt_entries", "bcu_fee_micro_usd")
    op.drop_column("byte_receipt_entries", "schema_version")
