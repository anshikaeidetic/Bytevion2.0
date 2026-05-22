from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0010"
down_revision = "0009"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("byte_organizations") as batch:
        batch.add_column(sa.Column("slug", sa.String(length=120), nullable=False, server_default="byte-workspace"))
        batch.add_column(sa.Column("plan", sa.String(length=40), nullable=False, server_default="free"))
        batch.add_column(sa.Column("token_limit", sa.Integer(), nullable=False, server_default="1000000"))
    with op.batch_alter_table("byte_client_keys") as batch:
        batch.add_column(sa.Column("created_by", sa.String(length=36), nullable=False, server_default=""))
        batch.add_column(sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True))
        batch.add_column(sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True))
    with op.batch_alter_table("byte_requests") as batch:
        batch.add_column(sa.Column("raw_cost_usd", sa.Float(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("byte_cost_usd", sa.Float(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("savings_usd", sa.Float(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("is_comparison", sa.Boolean(), nullable=False, server_default=sa.false()))
        batch.add_column(sa.Column("compare_pair_id", sa.String(length=36), nullable=False, server_default=""))
        batch.add_column(sa.Column("compare_side", sa.String(length=20), nullable=False, server_default=""))

    op.create_table(
        "byte_users",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("email", sa.String(length=320), nullable=False),
        sa.Column("password_hash", sa.Text(), nullable=False),
        sa.Column("role", sa.String(length=40), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_byte_users_email", "byte_users", ["email"], unique=True)
    op.create_index("ix_byte_users_org_id", "byte_users", ["org_id"])
    op.create_table(
        "byte_refresh_tokens",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("user_id", sa.String(length=36), sa.ForeignKey("byte_users.id"), nullable=False),
        sa.Column("token_hash", sa.String(length=128), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("revoked", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_byte_refresh_tokens_token_hash", "byte_refresh_tokens", ["token_hash"], unique=True)
    op.create_table(
        "byte_chat_sessions",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("user_id", sa.String(length=36), sa.ForeignKey("byte_users.id"), nullable=False),
        sa.Column("title", sa.String(length=240), nullable=False),
        sa.Column("mode", sa.String(length=20), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_table(
        "byte_chat_messages",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("session_id", sa.String(length=36), sa.ForeignKey("byte_chat_sessions.id"), nullable=False),
        sa.Column("role", sa.String(length=20), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("panel", sa.String(length=20), nullable=False),
        sa.Column("model_used", sa.String(length=120), nullable=False),
        sa.Column("latency_ms", sa.Integer(), nullable=False),
        sa.Column("tokens_in", sa.Integer(), nullable=False),
        sa.Column("tokens_out", sa.Integer(), nullable=False),
        sa.Column("cost_usd", sa.Float(), nullable=False),
        sa.Column("cache_hit", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_byte_chat_messages_session_id", "byte_chat_messages", ["session_id"])
    op.create_table(
        "byte_code_projects",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("user_id", sa.String(length=36), sa.ForeignKey("byte_users.id"), nullable=False),
        sa.Column("name", sa.String(length=160), nullable=False),
        sa.Column("language", sa.String(length=80), nullable=False),
        sa.Column("files_json", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )


def downgrade() -> None:
    for table in ["byte_code_projects", "byte_chat_messages", "byte_chat_sessions", "byte_refresh_tokens", "byte_users"]:
        op.drop_table(table)
    for column in ["raw_cost_usd", "byte_cost_usd", "savings_usd", "is_comparison", "compare_pair_id", "compare_side"]:
        with op.batch_alter_table("byte_requests") as batch:
            batch.drop_column(column)
    for column in ["created_by", "last_used_at", "expires_at"]:
        with op.batch_alter_table("byte_client_keys") as batch:
            batch.drop_column(column)
    for column in ["slug", "plan", "token_limit"]:
        with op.batch_alter_table("byte_organizations") as batch:
            batch.drop_column(column)
