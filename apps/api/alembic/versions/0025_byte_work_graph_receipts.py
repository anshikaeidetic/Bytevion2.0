from alembic import op
import sqlalchemy as sa

revision = "0025_byte_work_graph_receipts"
down_revision = "0024_byte_consolidated_flags"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("byte_requests") as batch:
        batch.add_column(sa.Column("work_fingerprint", sa.String(length=64), nullable=False, server_default=""))

    with op.batch_alter_table("byte_work_claims") as batch:
        batch.add_column(sa.Column("work_fingerprint", sa.String(length=64), nullable=False, server_default=""))
        batch.add_column(sa.Column("content_text", sa.Text(), nullable=False, server_default=""))
        batch.add_column(sa.Column("output_section", sa.String(length=120), nullable=False, server_default=""))
        batch.add_column(sa.Column("verified_state", sa.String(length=40), nullable=False, server_default="pending"))
        batch.add_column(sa.Column("verified_score", sa.Float(), nullable=False, server_default="0.0"))
        batch.add_column(sa.Column("last_hit_at", sa.DateTime(timezone=True), nullable=True))
    op.create_index("ix_byte_work_claims_work_fingerprint", "byte_work_claims", ["work_fingerprint"])

    with op.batch_alter_table("byte_verification_receipts") as batch:
        batch.add_column(sa.Column("request_id", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("work_fingerprint", sa.String(length=64), nullable=False, server_default=""))
    op.create_index("ix_byte_verification_receipts_request_id", "byte_verification_receipts", ["request_id"])
    op.create_index("ix_byte_verification_receipts_work_fingerprint", "byte_verification_receipts", ["work_fingerprint"])


def downgrade() -> None:
    op.drop_index("ix_byte_verification_receipts_work_fingerprint", table_name="byte_verification_receipts")
    op.drop_index("ix_byte_verification_receipts_request_id", table_name="byte_verification_receipts")
    with op.batch_alter_table("byte_verification_receipts") as batch:
        batch.drop_column("work_fingerprint")
        batch.drop_column("request_id")

    op.drop_index("ix_byte_work_claims_work_fingerprint", table_name="byte_work_claims")
    with op.batch_alter_table("byte_work_claims") as batch:
        batch.drop_column("last_hit_at")
        batch.drop_column("verified_score")
        batch.drop_column("verified_state")
        batch.drop_column("output_section")
        batch.drop_column("content_text")
        batch.drop_column("work_fingerprint")

    with op.batch_alter_table("byte_requests") as batch:
        batch.drop_column("work_fingerprint")
