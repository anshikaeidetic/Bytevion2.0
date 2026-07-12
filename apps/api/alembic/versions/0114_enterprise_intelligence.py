"""Byte enterprise identity, spend, subscriptions, and reconciliation.

Revision ID: 0114
Revises: 0113
Create Date: 2026-07-12
"""

from __future__ import annotations

import json

import sqlalchemy as sa
from alembic import op

revision = "0114"
down_revision = "0113"
branch_labels = None
depends_on = None


def _indexes(table: str, columns: tuple[str, ...]) -> None:
    for column in columns:
        op.create_index(f"ix_{table}_{column}", table, [column])


def upgrade() -> None:
    with op.batch_alter_table("byte_organizations") as batch:
        batch.add_column(sa.Column("raw_content_retention", sa.Boolean(), nullable=False, server_default=sa.false()))
        batch.add_column(sa.Column("base_currency", sa.String(8), nullable=False, server_default="USD"))

    with op.batch_alter_table("byte_client_keys") as batch:
        batch.add_column(sa.Column("principal_id", sa.String(36), nullable=False, server_default=""))
        batch.add_column(sa.Column("team_id", sa.String(36), nullable=False, server_default=""))
        batch.add_column(sa.Column("cost_center_id", sa.String(36), nullable=False, server_default=""))
        batch.add_column(sa.Column("key_type", sa.String(24), nullable=False, server_default="person"))
    _indexes("byte_client_keys", ("principal_id", "team_id", "cost_center_id"))

    op.create_table(
        "byte_principals",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("user_id", sa.String(36), sa.ForeignKey("byte_users.id"), nullable=True),
        sa.Column("principal_key", sa.String(160), nullable=False),
        sa.Column("principal_type", sa.String(24), nullable=False, server_default="person"),
        sa.Column("display_name", sa.String(160), nullable=False, server_default=""),
        sa.Column("email", sa.String(320), nullable=False, server_default=""),
        sa.Column("active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("metadata_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("scim_deleted_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("org_id", "principal_key", name="uq_byte_principal_key"),
    )
    _indexes("byte_principals", ("org_id", "user_id", "principal_key", "principal_type", "email"))

    op.create_table(
        "byte_teams",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("name", sa.String(160), nullable=False),
        sa.Column("manager_principal_id", sa.String(36), nullable=False, server_default=""),
        sa.Column("external_id", sa.String(160), nullable=False, server_default=""),
        sa.Column("active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("org_id", "name", name="uq_byte_team_name"),
    )
    _indexes("byte_teams", ("org_id", "name", "manager_principal_id", "external_id"))

    op.create_table(
        "byte_cost_centers",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("code", sa.String(80), nullable=False),
        sa.Column("name", sa.String(160), nullable=False),
        sa.Column("owner_principal_id", sa.String(36), nullable=False, server_default=""),
        sa.Column("active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("org_id", "code", name="uq_byte_cost_center_code"),
    )
    _indexes("byte_cost_centers", ("org_id", "code", "owner_principal_id"))

    op.create_table(
        "byte_team_memberships",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("team_id", sa.String(36), sa.ForeignKey("byte_teams.id"), nullable=False),
        sa.Column("principal_id", sa.String(36), sa.ForeignKey("byte_principals.id"), nullable=False),
        sa.Column("membership_role", sa.String(24), nullable=False, server_default="member"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("team_id", "principal_id", name="uq_byte_team_membership"),
    )
    _indexes("byte_team_memberships", ("org_id", "team_id", "principal_id"))

    op.create_table(
        "byte_identity_links",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("principal_id", sa.String(36), sa.ForeignKey("byte_principals.id"), nullable=False),
        sa.Column("source", sa.String(40), nullable=False),
        sa.Column("external_subject", sa.String(320), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False, server_default="1"),
        sa.Column("attributes_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("org_id", "source", "external_subject", name="uq_byte_identity_link"),
    )
    _indexes("byte_identity_links", ("org_id", "principal_id", "source", "external_subject"))

    op.create_table(
        "byte_external_accounts",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("provider", sa.String(40), nullable=False),
        sa.Column("name", sa.String(160), nullable=False),
        sa.Column("base_url", sa.String(500), nullable=False, server_default=""),
        sa.Column("secret_config", sa.Text(), nullable=False, server_default=""),
        sa.Column("config_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("scopes_json", sa.Text(), nullable=False, server_default="[]"),
        sa.Column("enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("status", sa.String(24), nullable=False, server_default="configured"),
        sa.Column("cursor_cipher", sa.Text(), nullable=False, server_default=""),
        sa.Column("last_sync_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_error", sa.String(240), nullable=False, server_default=""),
        sa.Column("created_by", sa.String(36), nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("org_id", "provider", "name", name="uq_byte_external_account"),
    )
    _indexes("byte_external_accounts", ("org_id", "provider", "status"))

    op.create_table(
        "byte_ai_subscriptions",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("external_account_id", sa.String(36), sa.ForeignKey("byte_external_accounts.id"), nullable=True),
        sa.Column("source_key", sa.String(240), nullable=False),
        sa.Column("vendor", sa.String(80), nullable=False),
        sa.Column("product", sa.String(160), nullable=False),
        sa.Column("billing_period", sa.String(24), nullable=False, server_default="monthly"),
        sa.Column("unit_price", sa.Float(), nullable=False, server_default="0"),
        sa.Column("currency", sa.String(8), nullable=False, server_default="USD"),
        sa.Column("purchased_seats", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("active_seats", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("status", sa.String(24), nullable=False, server_default="active"),
        sa.Column("renews_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("source_updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("org_id", "source_key", name="uq_byte_ai_subscription_source"),
    )
    _indexes("byte_ai_subscriptions", ("org_id", "external_account_id", "source_key", "vendor", "product", "status"))

    op.create_table(
        "byte_ai_seats",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("subscription_id", sa.String(36), sa.ForeignKey("byte_ai_subscriptions.id"), nullable=False),
        sa.Column("seat_key", sa.String(240), nullable=False),
        sa.Column("principal_id", sa.String(36), nullable=False, server_default=""),
        sa.Column("assignee_email", sa.String(320), nullable=False, server_default=""),
        sa.Column("status", sa.String(24), nullable=False, server_default="assigned"),
        sa.Column("last_activity_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("subscription_id", "seat_key", name="uq_byte_ai_seat"),
    )
    _indexes("byte_ai_seats", ("org_id", "subscription_id", "seat_key", "principal_id", "assignee_email", "status"))

    op.create_table(
        "byte_external_cost_events",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("external_account_id", sa.String(36), sa.ForeignKey("byte_external_accounts.id"), nullable=False),
        sa.Column("source_event_id", sa.String(240), nullable=False),
        sa.Column("source_priority", sa.Integer(), nullable=False, server_default="2"),
        sa.Column("granularity", sa.String(24), nullable=False, server_default="invoice-only"),
        sa.Column("vendor", sa.String(80), nullable=False),
        sa.Column("service", sa.String(120), nullable=False, server_default=""),
        sa.Column("model", sa.String(240), nullable=False, server_default=""),
        sa.Column("tool", sa.String(80), nullable=False, server_default=""),
        sa.Column("principal_id", sa.String(36), nullable=False, server_default=""),
        sa.Column("team_id", sa.String(36), nullable=False, server_default=""),
        sa.Column("cost_center_id", sa.String(36), nullable=False, server_default=""),
        sa.Column("request_external_id", sa.String(240), nullable=False, server_default=""),
        sa.Column("input_tokens", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("output_tokens", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("usage_quantity", sa.Float(), nullable=False, server_default="0"),
        sa.Column("source_amount", sa.Float(), nullable=False, server_default="0"),
        sa.Column("source_currency", sa.String(8), nullable=False, server_default="USD"),
        sa.Column("normalized_amount_usd", sa.Float(), nullable=False, server_default="0"),
        sa.Column("attribution_confidence", sa.Float(), nullable=False, server_default="0"),
        sa.Column("source_payload_hash", sa.String(64), nullable=False, server_default=""),
        sa.Column("occurred_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("external_account_id", "source_event_id", name="uq_byte_external_cost_event"),
    )
    _indexes("byte_external_cost_events", ("org_id", "external_account_id", "granularity", "vendor", "service", "model", "tool", "principal_id", "team_id", "cost_center_id", "request_external_id", "occurred_at"))
    op.create_index("ix_byte_external_cost_events_period", "byte_external_cost_events", ["org_id", "occurred_at"])

    op.create_table(
        "byte_external_invoices",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("external_account_id", sa.String(36), sa.ForeignKey("byte_external_accounts.id"), nullable=False),
        sa.Column("invoice_number", sa.String(160), nullable=False),
        sa.Column("vendor", sa.String(80), nullable=False),
        sa.Column("period_start", sa.DateTime(timezone=True), nullable=False),
        sa.Column("period_end", sa.DateTime(timezone=True), nullable=False),
        sa.Column("source_amount", sa.Float(), nullable=False, server_default="0"),
        sa.Column("source_currency", sa.String(8), nullable=False, server_default="USD"),
        sa.Column("normalized_amount_usd", sa.Float(), nullable=False, server_default="0"),
        sa.Column("status", sa.String(24), nullable=False, server_default="open"),
        sa.Column("source_hash", sa.String(64), nullable=False, server_default=""),
        sa.Column("received_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("external_account_id", "invoice_number", name="uq_byte_external_invoice"),
    )
    _indexes("byte_external_invoices", ("org_id", "external_account_id", "invoice_number", "vendor", "status"))

    op.create_table(
        "byte_connector_sync_runs",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("external_account_id", sa.String(36), sa.ForeignKey("byte_external_accounts.id"), nullable=False),
        sa.Column("status", sa.String(24), nullable=False, server_default="running"),
        sa.Column("cursor_before_hash", sa.String(64), nullable=False, server_default=""),
        sa.Column("cursor_after_hash", sa.String(64), nullable=False, server_default=""),
        sa.Column("rows_read", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("rows_written", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("rows_deduplicated", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("error_code", sa.String(80), nullable=False, server_default=""),
        sa.Column("error_detail", sa.String(240), nullable=False, server_default=""),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
    )
    _indexes("byte_connector_sync_runs", ("org_id", "external_account_id", "status"))

    op.create_table(
        "byte_budgets",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("name", sa.String(160), nullable=False),
        sa.Column("scope_type", sa.String(24), nullable=False, server_default="organization"),
        sa.Column("scope_id", sa.String(36), nullable=False, server_default=""),
        sa.Column("period", sa.String(24), nullable=False, server_default="monthly"),
        sa.Column("amount", sa.Float(), nullable=False, server_default="0"),
        sa.Column("currency", sa.String(8), nullable=False, server_default="USD"),
        sa.Column("warning_threshold_pct", sa.Float(), nullable=False, server_default="80"),
        sa.Column("critical_threshold_pct", sa.Float(), nullable=False, server_default="100"),
        sa.Column("active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    _indexes("byte_budgets", ("org_id", "scope_type", "scope_id"))

    op.create_table(
        "byte_alerts",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("budget_id", sa.String(36), sa.ForeignKey("byte_budgets.id"), nullable=True),
        sa.Column("alert_type", sa.String(40), nullable=False),
        sa.Column("severity", sa.String(16), nullable=False, server_default="warning"),
        sa.Column("status", sa.String(24), nullable=False, server_default="open"),
        sa.Column("title", sa.String(160), nullable=False),
        sa.Column("detail_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("opened_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("resolved_at", sa.DateTime(timezone=True), nullable=True),
    )
    _indexes("byte_alerts", ("org_id", "budget_id", "alert_type", "severity", "status"))

    op.create_table(
        "byte_tool_events",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("request_id", sa.Integer(), sa.ForeignKey("byte_requests.id"), nullable=True),
        sa.Column("principal_id", sa.String(36), nullable=False, server_default=""),
        sa.Column("session_id", sa.String(128), nullable=False, server_default=""),
        sa.Column("harness", sa.String(80), nullable=False, server_default=""),
        sa.Column("tool_name", sa.String(160), nullable=False),
        sa.Column("call_id_hash", sa.String(64), nullable=False, server_default=""),
        sa.Column("arguments_hash", sa.String(64), nullable=False, server_default=""),
        sa.Column("result_hash", sa.String(64), nullable=False, server_default=""),
        sa.Column("status", sa.String(24), nullable=False, server_default="unknown"),
        sa.Column("duration_ms", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    _indexes("byte_tool_events", ("org_id", "request_id", "principal_id", "session_id", "harness", "tool_name", "status", "created_at"))

    op.create_table(
        "byte_scim_tokens",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("token_hash", sa.String(128), nullable=False),
        sa.Column("name", sa.String(160), nullable=False),
        sa.Column("active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_by", sa.String(36), nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("token_hash", name="uq_byte_scim_token_hash"),
    )
    _indexes("byte_scim_tokens", ("org_id", "token_hash"))

    op.execute(
        sa.text(
            """
            INSERT INTO byte_principals
                (id, org_id, user_id, principal_key, principal_type, display_name, email, active, metadata_json)
            SELECT id, org_id, id, lower(email), 'person', email, email, true, '{}'
            FROM byte_users
            WHERE NOT EXISTS (
                SELECT 1 FROM byte_principals p WHERE p.id = byte_users.id
            )
            """
        )
    )
    op.execute(
        sa.text(
            """
            UPDATE byte_client_keys
            SET principal_id = created_by
            WHERE created_by <> '' AND EXISTS (
                SELECT 1 FROM byte_principals p WHERE p.id = byte_client_keys.created_by
            )
            """
        )
    )
    connection = op.get_bind()
    # Buffered read (NO stream_results): a server-side cursor puts this shared migration
    # connection into stream mode, and asyncpg then reports rowcount -1 for every later
    # statement on it - including alembic's own alembic_version bump, which fails the whole
    # migration with "-1 found". The filtered id+forensics_json subset is safe to buffer.
    result = connection.execute(
        sa.text(
            "SELECT id, forensics_json FROM byte_requests "
            "WHERE client_key_id IS NULL AND forensics_json <> ''"
        )
    )
    updates: list[dict[str, int]] = []
    while True:
        rows = result.fetchmany(1000)
        if not rows:
            break
        for request_id, raw_forensics in rows:
            try:
                evidence = json.loads(raw_forensics or "{}")
            except (TypeError, ValueError):
                continue
            client = evidence.get("client") if isinstance(evidence, dict) else None
            try:
                key_id = int(client.get("key_id") or 0) if isinstance(client, dict) else 0
            except (TypeError, ValueError):
                key_id = 0
            if key_id > 0:
                updates.append({"request_id": int(request_id), "key_id": key_id})
    # Drain the server-side cursor FULLY before issuing writes: on postgres/asyncpg an
    # interleaved UPDATE on the same connection while a stream_results cursor is still open
    # leaves the transaction unable to report a rowcount, which fails alembic's version bump.
    if updates:
        connection.execute(
            sa.text(
                "UPDATE byte_requests SET client_key_id = :key_id, "
                "attribution_confidence = 'derived' WHERE id = :request_id"
            ),
            updates,
        )
    op.execute(
        sa.text(
            """
            UPDATE byte_requests
            SET principal_id = COALESCE(
                    NULLIF((SELECT k.principal_id FROM byte_client_keys k WHERE k.id = byte_requests.client_key_id), ''),
                    principal_id
                ),
                team_id = COALESCE(
                    NULLIF((SELECT k.team_id FROM byte_client_keys k WHERE k.id = byte_requests.client_key_id), ''),
                    team_id
                ),
                cost_center_id = COALESCE(
                    NULLIF((SELECT k.cost_center_id FROM byte_client_keys k WHERE k.id = byte_requests.client_key_id), ''),
                    cost_center_id
                )
            WHERE client_key_id IS NOT NULL
            """
        )
    )
def downgrade() -> None:
    raise RuntimeError("0114 is an irreversible Byte enterprise intelligence migration")
