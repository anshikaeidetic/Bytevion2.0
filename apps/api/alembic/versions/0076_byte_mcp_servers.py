"""add byte_mcp_servers (Byte MCP host registry)

Per-org registry of upstream MCP servers Byte can host. Auth headers are stored
encrypted in headers_cipher; the row never carries a plaintext secret. The whole
feature is opt-in (BYTE_MCP_AWARE_ENABLED) — the table is inert until a server is
registered, so this migration is additive and safe on an unchanged deploy.

Revision ID: 0076
Revises: 0075
Create Date: 2026-05-30
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0076"
down_revision = "0075"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "byte_mcp_servers",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("name", sa.String(length=80), nullable=False),
        sa.Column("url", sa.String(length=500), nullable=False, server_default=""),
        sa.Column("transport", sa.String(length=20), nullable=False, server_default="http"),
        sa.Column("headers_cipher", sa.Text(), nullable=False, server_default=""),
        sa.Column("enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.UniqueConstraint("org_id", "name", name="uq_byte_mcp_servers_org_name"),
    )
    op.create_index("ix_byte_mcp_servers_org_id", "byte_mcp_servers", ["org_id"])


def downgrade() -> None:
    op.drop_index("ix_byte_mcp_servers_org_id", table_name="byte_mcp_servers")
    op.drop_table("byte_mcp_servers")
