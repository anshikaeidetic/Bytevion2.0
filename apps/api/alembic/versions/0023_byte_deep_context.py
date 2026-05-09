"""Add Byte Deep Context request metrics.

Revision ID: 0023_byte_deep_context
Revises: 0022_byte_verified_optimization_core
Create Date: 2026-05-02 00:00:00.000000
"""

from alembic import op
import sqlalchemy as sa


revision = "0023_byte_deep_context"
down_revision = "0022_byte_verified_optimization_core"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("byte_requests") as batch:
        batch.add_column(sa.Column("recursive_context_status", sa.String(length=40), nullable=False, server_default=""))
        batch.add_column(sa.Column("recursive_chunks_scanned", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("recursive_chunks_selected", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("recursive_context_tokens_saved", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("recursive_context_manifest_tokens", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("recursive_context_reason", sa.String(length=160), nullable=False, server_default=""))


def downgrade() -> None:
    with op.batch_alter_table("byte_requests") as batch:
        batch.drop_column("recursive_context_reason")
        batch.drop_column("recursive_context_manifest_tokens")
        batch.drop_column("recursive_context_tokens_saved")
        batch.drop_column("recursive_chunks_selected")
        batch.drop_column("recursive_chunks_scanned")
        batch.drop_column("recursive_context_status")
