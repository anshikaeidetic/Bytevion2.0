"""byte_requests + byte_organizations dominance columns for audio/video pipeline

Revision ID: 0047
Revises: 0046
Create Date: 2026-05-25
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0047"
down_revision = "0046"
branch_labels = None
depends_on = None


_REQUEST_STR_DEFAULTS = [
    ("media_modality", 20),
    ("media_qclass", 40),
    ("media_fingerprint", 128),
    ("media_probe_id", 36),
    ("voice_provider", 80),
    ("voice_single_model_dominance_status", 40),
    ("voice_multi_model_dominance_status", 40),
    ("video_provider", 80),
    ("video_single_model_dominance_status", 40),
    ("video_multi_model_dominance_status", 40),
    ("video_attachment_id", 36),
]

_REQUEST_INT_DEFAULTS = [
    "voice_tier",
    "voice_duration_ms",
    "voice_spoken_ms",
    "voice_single_model_latency_delta_ms",
    "voice_multi_model_latency_delta_ms",
    "video_route_tier",
    "video_single_model_latency_delta_ms",
    "video_multi_model_latency_delta_ms",
    "frames_uploaded",
    "tokens_avoided",
]

_REQUEST_FLOAT_DEFAULTS = [
    "voice_wer_estimate",
    "voice_confidence_mean",
    "voice_single_model_cost_delta_usd",
    "voice_single_model_wer_delta",
    "voice_multi_model_cost_delta_usd",
    "voice_multi_model_wer_delta",
    "video_single_model_cost_delta_usd",
    "video_multi_model_cost_delta_usd",
]


def upgrade() -> None:
    with op.batch_alter_table("byte_requests") as batch:
        for name, length in _REQUEST_STR_DEFAULTS:
            default = "neutral" if name.endswith("_dominance_status") else ""
            batch.add_column(sa.Column(name, sa.String(length=length), nullable=False, server_default=default))
        for name in _REQUEST_INT_DEFAULTS:
            default = "-1" if name in {"voice_tier", "video_route_tier"} else "0"
            batch.add_column(sa.Column(name, sa.Integer, nullable=False, server_default=default))
        for name in _REQUEST_FLOAT_DEFAULTS:
            batch.add_column(sa.Column(name, sa.Float, nullable=False, server_default="0"))

    with op.batch_alter_table("byte_organizations") as batch:
        batch.add_column(sa.Column("media_pipeline_override", sa.String(length=8), nullable=False, server_default="unset"))


def downgrade() -> None:
    with op.batch_alter_table("byte_organizations") as batch:
        batch.drop_column("media_pipeline_override")

    with op.batch_alter_table("byte_requests") as batch:
        for name in reversed(_REQUEST_FLOAT_DEFAULTS):
            batch.drop_column(name)
        for name in reversed(_REQUEST_INT_DEFAULTS):
            batch.drop_column(name)
        for name, _ in reversed(_REQUEST_STR_DEFAULTS):
            batch.drop_column(name)
