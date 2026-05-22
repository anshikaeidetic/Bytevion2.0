from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0040"
down_revision = "0039"
branch_labels = None
depends_on = None


def _table_exists(conn: sa.engine.Connection, table: str) -> bool:
    inspector = sa.inspect(conn)
    return table in inspector.get_table_names()


def upgrade() -> None:
    conn = op.get_bind()
    if _table_exists(conn, "byte_attachments"):
        return
    op.create_table(
        "byte_attachments",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("org_id", sa.Integer, sa.ForeignKey("byte_organizations.id"), index=True),
        sa.Column("user_id", sa.String(36), server_default="", index=True),
        sa.Column("filename", sa.String(260), server_default=""),
        sa.Column("mime_type", sa.String(160), server_default=""),
        sa.Column("file_kind", sa.String(40), server_default="binary"),
        sa.Column("size_bytes", sa.Integer, server_default="0"),
        sa.Column("content_sha256", sa.String(64), index=True),
        sa.Column("status", sa.String(40), server_default="ready"),
        sa.Column("error_code", sa.String(80), server_default=""),
        sa.Column("canonical_cipher", sa.Text, server_default=""),
        sa.Column("token_estimate", sa.Integer, server_default="0"),
        sa.Column("section_count", sa.Integer, server_default="0"),
        sa.Column("extractor_version", sa.String(20), server_default="1"),
        sa.Column("reuse_count", sa.Integer, server_default="0"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True),
        sa.UniqueConstraint("org_id", "content_sha256", name="uq_byte_attachment_content"),
    )


def downgrade() -> None:
    op.drop_table("byte_attachments")
