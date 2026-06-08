"""Top-level decider for the media pipeline.

Reads the kill switch + per-org override + per-feature flags, classifies the
incoming request, picks a tier, and hands off to the orchestrator. Phase 1
ships the gate logic; Phase 2/3 fill in real classification and dispatch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from .config import get_settings
from .models import ByteOptimizationSettings, Organization


@dataclass(slots=True)
class MediaRoutePlan:
    enabled: bool
    reason: str
    modality: str = ""
    qclass: str = ""
    tier: int = -1
    provider_hint: str = ""

    @classmethod
    def skip(cls, reason: str) -> MediaRoutePlan:
        return cls(enabled=False, reason=reason)


async def gate(session: AsyncSession, *, org: Organization, settings_row: ByteOptimizationSettings | None) -> tuple[bool, str]:
    """Apply kill switch + per-org override + at-least-one-feature-on gate.

    Returns (enabled, reason). The reason string is intentionally short and
    machine-readable so it can be written into `ByteRequest.decision_trace_json`.
    """

    runtime = get_settings()
    override = (org.media_pipeline_override or "unset").strip().lower()
    if override == "off":
        return False, "org_override_off"
    if override == "on":
        return True, "org_override_on"
    if not runtime.media_pipeline_enabled:
        return False, "kill_switch_off"
    if runtime.media_override_bootstrap:
        # Deployment-wide opt-out default: with the bootstrap on, an org that has not set its
        # override runs the pipeline (layered on the env kill-switch above), and any org can still
        # turn it off per-org. Off by default so this is strictly never-worse.
        return True, "bootstrap_default_on"
    if settings_row is None:
        return False, "settings_missing"
    flags = [
        settings_row.voice_silence_gate_enabled,
        settings_row.voice_segment_reuse_enabled,
        settings_row.voice_embed_rag_enabled,
        settings_row.voice_rescore_enabled,
        settings_row.voice_confidence_gate_enabled,
        settings_row.video_scene_segmenter_enabled,
        settings_row.video_chapter_index_enabled,
        settings_row.video_keyframe_gate_enabled,
        settings_row.video_transcript_router_enabled,
        settings_row.video_token_compactor_enabled,
        settings_row.av_provider_arbitrage_enabled,
        settings_row.av_dominance_probe_enabled,
    ]
    if not any(flags):
        return False, "all_features_off"
    return True, "enabled"


async def route(session: AsyncSession, *, org: Organization, settings_row: ByteOptimizationSettings | None, attachments: list[Any], prompt_text: str) -> MediaRoutePlan:
    enabled, reason = await gate(session, org=org, settings_row=settings_row)
    if not enabled:
        return MediaRoutePlan.skip(reason)
    has_audio = any(getattr(a, "file_kind", "") == "audio" for a in attachments)
    has_video = any(getattr(a, "file_kind", "") == "video" for a in attachments)
    if not has_audio and not has_video:
        return MediaRoutePlan.skip("no_media_attachment")
    if has_audio and has_video:
        modality = "mixed"
    elif has_video:
        modality = "video"
    else:
        modality = "audio"
    _ = prompt_text  # qclass classification lands in Phase 2/3
    return MediaRoutePlan(enabled=True, reason=reason, modality=modality, qclass="", tier=-1, provider_hint="")
