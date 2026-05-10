from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0036"
down_revision = "0035"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        op.alter_column(
            "byte_client_keys",
            "key_prefix",
            existing_type=sa.String(length=16),
            type_=sa.String(length=32),
            existing_nullable=False,
        )
        return
    with op.batch_alter_table("byte_client_keys") as batch:
        batch.alter_column("key_prefix", existing_type=sa.String(length=16), type_=sa.String(length=32), existing_nullable=False)


def downgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        op.alter_column(
            "byte_client_keys",
            "key_prefix",
            existing_type=sa.String(length=32),
            type_=sa.String(length=16),
            existing_nullable=False,
        )
        return
    with op.batch_alter_table("byte_client_keys") as batch:
        batch.alter_column("key_prefix", existing_type=sa.String(length=32), type_=sa.String(length=16), existing_nullable=False)
