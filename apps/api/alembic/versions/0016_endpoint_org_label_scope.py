from __future__ import annotations

from alembic import op

revision = "0016_endpoint_org_label_scope"
down_revision = "0015_client_optimizations"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("byte_endpoints") as batch:
        batch.drop_index("ix_byte_endpoints_label")
        batch.create_index("ix_byte_endpoints_label", ["label"], unique=False)
        batch.create_unique_constraint("uq_byte_endpoints_org_label", ["org_id", "label"])


def downgrade() -> None:
    with op.batch_alter_table("byte_endpoints") as batch:
        batch.drop_constraint("uq_byte_endpoints_org_label", type_="unique")
        batch.drop_index("ix_byte_endpoints_label")
        batch.create_index("ix_byte_endpoints_label", ["label"], unique=True)
