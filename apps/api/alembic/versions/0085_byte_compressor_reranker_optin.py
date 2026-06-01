"""add per-org opt-out toggles for Byte Compressor/Reranker learned + local-ONNX layers

compressor_learned_enabled / rag_reranker_learned_enabled (C3/R3) and compressor_pruner_enabled /
rag_cross_encoder_enabled (C4/R4 local ONNX) on byte_optimization_settings. Default ON
(server_default true so existing rows backfill on add), mirroring the router phase opt-in (0081).
Two-layer gate: the env mode is the operator ceiling AND this per-org toggle the customer control.

Revision ID: 0085
Revises: 0084
Create Date: 2026-06-01
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0085"
down_revision = "0084"
branch_labels = None
depends_on = None

_COLUMNS = (
    "compressor_learned_enabled",
    "rag_reranker_learned_enabled",
    "compressor_pruner_enabled",
    "rag_cross_encoder_enabled",
)


def upgrade() -> None:
    for name in _COLUMNS:
        op.add_column(
            "byte_optimization_settings",
            sa.Column(name, sa.Boolean(), nullable=False, server_default=sa.true()),
        )


def downgrade() -> None:
    for name in reversed(_COLUMNS):
        op.drop_column("byte_optimization_settings", name)
