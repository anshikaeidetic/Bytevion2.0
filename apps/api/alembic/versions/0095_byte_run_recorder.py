"""Byte turn-level run recorder tables (F-proof recorder)

Two additive tables plus one opt-out flag that back the turn-level RECORDER and ``bytevion run-diff``.
The gateway already records the economic/decision ledger but not the prompt / response / streaming-
delta / tool I/O of an agentic session - these tables are that missing primitive, teed in NON-BLOCKINGLY
so the live stream's TTFT and inter-token timing are never perturbed.

1. ``byte_run_bundles``: one row per recorded agentic session - an opaque ``bundle_id`` (indexed), the
   originating ``session_id`` + ``label``, the ``turn_count`` and ``status``. Unique on
   ``(org_id, bundle_id)``.

2. ``byte_run_turns``: one row per recorded LLM turn - the request / response / ordered streaming deltas
   (each delta carrying its wall-clock arrival offset in ms) encrypted at rest, plus the tool calls and
   tool results that captured the agent's observed environment, plus ``request_id`` (the correlation key
   that makes the ``execute_chat`` recursion record each turn exactly once), ``finish_reason``,
   ``cost_usd``, ``latency_ms``. Unique on ``(bundle_id, turn_index)`` and indexed on ``request_id``.

3. ``byte_optimization_settings.run_recorder_enabled``: per-org opt-OUT (default TRUE) layered under the
   env ceiling ``BYTE_RUN_RECORDER``.

Both tables are new and start empty and the column is additive with a server default, so the deploy is
purely additive and never-worse: existing traffic is unaffected until a session is recorded, which only
happens when the recorder is on (default) AND the org keeps the opt-out enabled. Revises 0094.

Revision ID: 0095
Revises: 0094
Create Date: 2026-06-09
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0095"
down_revision = "0094"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "byte_run_bundles",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("org_id", sa.Integer(), sa.ForeignKey("byte_organizations.id"), nullable=False),
        sa.Column("bundle_id", sa.String(length=36), nullable=False),
        sa.Column("session_id", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("label", sa.String(length=160), nullable=False, server_default=""),
        sa.Column("turn_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("status", sa.String(length=40), nullable=False, server_default="recording"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.UniqueConstraint("org_id", "bundle_id", name="uq_byte_run_bundles_org_bundle"),
    )
    op.create_index("ix_byte_run_bundles_org_id", "byte_run_bundles", ["org_id"])
    op.create_index("ix_byte_run_bundles_bundle_id", "byte_run_bundles", ["bundle_id"])

    op.create_table(
        "byte_run_turns",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("bundle_id", sa.Integer(), sa.ForeignKey("byte_run_bundles.id"), nullable=False),
        sa.Column("turn_index", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("depends_on_json", sa.Text(), nullable=False, server_default="[]"),
        sa.Column("request_json_cipher", sa.Text(), nullable=False, server_default=""),
        sa.Column("response_json_cipher", sa.Text(), nullable=False, server_default=""),
        sa.Column("deltas_json_cipher", sa.Text(), nullable=False, server_default=""),
        sa.Column("tool_calls_json", sa.Text(), nullable=False, server_default="[]"),
        sa.Column("tool_results_json", sa.Text(), nullable=False, server_default="[]"),
        sa.Column("request_id", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("finish_reason", sa.String(length=40), nullable=False, server_default=""),
        sa.Column("cost_usd", sa.Float(), nullable=False, server_default="0"),
        sa.Column("latency_ms", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.UniqueConstraint("bundle_id", "turn_index", name="uq_byte_run_turns_bundle_turn"),
    )
    op.create_index("ix_byte_run_turns_bundle_id", "byte_run_turns", ["bundle_id"])
    op.create_index("ix_byte_run_turns_request_id", "byte_run_turns", ["request_id"])

    op.add_column(
        "byte_optimization_settings",
        sa.Column("run_recorder_enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
    )


def downgrade() -> None:
    op.drop_column("byte_optimization_settings", "run_recorder_enabled")
    op.drop_index("ix_byte_run_turns_request_id", table_name="byte_run_turns")
    op.drop_index("ix_byte_run_turns_bundle_id", table_name="byte_run_turns")
    op.drop_table("byte_run_turns")
    op.drop_index("ix_byte_run_bundles_bundle_id", table_name="byte_run_bundles")
    op.drop_index("ix_byte_run_bundles_org_id", table_name="byte_run_bundles")
    op.drop_table("byte_run_bundles")
