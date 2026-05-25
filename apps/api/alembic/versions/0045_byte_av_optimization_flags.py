"""byte_optimization_settings flags for audio/video pipeline

Revision ID: 0045
Revises: 0044
Create Date: 2026-05-25
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0045"
down_revision = "0044"
branch_labels = None
depends_on = None


_BOOL_COLUMNS = [
    ("voice_silence_gate_enabled", True),
    ("voice_segment_reuse_enabled", True),
    ("voice_embed_rag_enabled", True),
    ("voice_rescore_enabled", True),
    ("voice_confidence_gate_enabled", True),
    ("video_scene_segmenter_enabled", True),
    ("video_chapter_index_enabled", True),
    ("video_keyframe_gate_enabled", True),
    ("video_transcript_router_enabled", True),
    ("video_token_compactor_enabled", True),
    ("av_provider_arbitrage_enabled", True),
    ("av_dominance_probe_enabled", True),
]


def upgrade() -> None:
    with op.batch_alter_table("byte_optimization_settings") as batch:
        for name, default in _BOOL_COLUMNS:
            batch.add_column(sa.Column(name, sa.Boolean, nullable=False, server_default=sa.text("true" if default else "false")))


def downgrade() -> None:
    with op.batch_alter_table("byte_optimization_settings") as batch:
        for name, _ in reversed(_BOOL_COLUMNS):
            batch.drop_column(name)
