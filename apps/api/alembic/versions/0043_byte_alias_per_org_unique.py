"""scope byte_aliases.alias uniqueness to (org_id, alias)

Revision ID: 0043
Revises: 0042
Create Date: 2026-05-24
"""

from __future__ import annotations

from alembic import op

revision = "0043"
down_revision = "0042"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("byte_aliases") as batch:
        batch.drop_index("ix_byte_aliases_alias")
        batch.create_index("ix_byte_aliases_alias", ["alias"], unique=False)
        batch.create_unique_constraint("uq_byte_aliases_org_alias", ["org_id", "alias"])


def downgrade() -> None:
    with op.batch_alter_table("byte_aliases") as batch:
        batch.drop_constraint("uq_byte_aliases_org_alias", type_="unique")
        batch.drop_index("ix_byte_aliases_alias")
        batch.create_index("ix_byte_aliases_alias", ["alias"], unique=True)
