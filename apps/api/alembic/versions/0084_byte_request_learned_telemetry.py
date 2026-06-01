"""add byte_requests compressor_decision_json + reranker_trace_json (C3/R3 training telemetry)

Per-request learned-model training telemetry: the compressor's decision features and the rerank
trace (per-chunk features + which chunk fed a verified answer), so train_compressor_model /
train_reranker_model can build examples from real outcomes. Additive, defaulted, empty until the
finalize path records them — safe on an unchanged deploy.

Revision ID: 0084
Revises: 0083
Create Date: 2026-06-01
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0084"
down_revision = "0083"
branch_labels = None
depends_on = None

_COLUMNS = (
    ("compressor_decision_json", "{}"),
    ("reranker_trace_json", "[]"),
)


def upgrade() -> None:
    for name, default in _COLUMNS:
        op.add_column("byte_requests", sa.Column(name, sa.Text(), nullable=False, server_default=default))


def downgrade() -> None:
    for name, _default in reversed(_COLUMNS):
        op.drop_column("byte_requests", name)
