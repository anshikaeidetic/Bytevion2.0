"""REST endpoints for the media pipeline (Phase 1: dominance + flag surface).

Wired up in `app.py` via `register_media_routes(app)`. All endpoints honor
the existing org-scoped auth (`require_user`).
"""

from __future__ import annotations

from typing import Any

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from . import byte_av_dominance, byte_av_preset
from .auth import CurrentUser, require_user
from .db import get_session
from .models import ByteOptimizationSettings, Organization

_BOOL_FLAGS = (
    "voice_silence_gate_enabled",
    "voice_segment_reuse_enabled",
    "voice_embed_rag_enabled",
    "voice_rescore_enabled",
    "voice_confidence_gate_enabled",
    "video_scene_segmenter_enabled",
    "video_chapter_index_enabled",
    "video_keyframe_gate_enabled",
    "video_transcript_router_enabled",
    "video_token_compactor_enabled",
    "av_provider_arbitrage_enabled",
    "av_dominance_probe_enabled",
)


class MediaOptimizationsPatch(BaseModel):
    voice_silence_gate_enabled: bool | None = None
    voice_segment_reuse_enabled: bool | None = None
    voice_embed_rag_enabled: bool | None = None
    voice_rescore_enabled: bool | None = None
    voice_confidence_gate_enabled: bool | None = None
    video_scene_segmenter_enabled: bool | None = None
    video_chapter_index_enabled: bool | None = None
    video_keyframe_gate_enabled: bool | None = None
    video_transcript_router_enabled: bool | None = None
    video_token_compactor_enabled: bool | None = None
    av_provider_arbitrage_enabled: bool | None = None
    av_dominance_probe_enabled: bool | None = None
    media_pipeline_override: str | None = Field(default=None, pattern="^(unset|on|off)$")


async def _load_settings(session: AsyncSession, org_id: int) -> ByteOptimizationSettings:
    row = (await session.execute(select(ByteOptimizationSettings).where(ByteOptimizationSettings.org_id == org_id))).scalar_one_or_none()
    if row is not None:
        return row
    row = ByteOptimizationSettings(org_id=org_id)
    session.add(row)
    await session.flush()
    return row


async def _load_org(session: AsyncSession, org_id: int) -> Organization:
    # `require_user` already verified the org exists; this is a fresh fetch in
    # the request-scoped session so subsequent updates are tracked.
    org = await session.get(Organization, org_id)
    if org is None:  # pragma: no cover - defensive; require_user invariant
        raise HTTPException(status_code=404, detail="BYTE_ORG_NOT_FOUND")
    return org


def _settings_payload(row: ByteOptimizationSettings, org: Organization) -> dict[str, Any]:
    payload = {name: bool(getattr(row, name)) for name in _BOOL_FLAGS}
    payload["media_pipeline_override"] = org.media_pipeline_override
    payload["presets"] = byte_av_preset.list_presets()
    return payload


def register_media_routes(app: FastAPI) -> None:
    @app.get("/api/v1/media/optimizations")
    async def get_media_optimizations(current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        row = await _load_settings(session, current.org_id)
        org = await _load_org(session, current.org_id)
        return _settings_payload(row, org)

    @app.patch("/api/v1/media/optimizations")
    async def patch_media_optimizations(payload: MediaOptimizationsPatch, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        if current.role not in {"owner", "admin"}:
            raise HTTPException(status_code=403, detail="BYTE_ADMIN_REQUIRED")
        row = await _load_settings(session, current.org_id)
        diff = payload.model_dump(exclude_unset=True)
        for name in _BOOL_FLAGS:
            if name in diff and diff[name] is not None:
                setattr(row, name, bool(diff[name]))
        org = await _load_org(session, current.org_id)
        override = diff.get("media_pipeline_override")
        if override is not None:
            org.media_pipeline_override = override
        await session.commit()
        await session.refresh(row)
        await session.refresh(org)
        return _settings_payload(row, org)

    @app.get("/api/v1/media/dominance/summary")
    async def media_dominance_summary(current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        return await byte_av_dominance.workspace_summary(session, org_id=current.org_id)

    @app.get("/api/v1/media/dominance/{request_id}")
    async def media_dominance_for_request(request_id: int, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        probe = await byte_av_dominance.get_probe(session, org_id=current.org_id, request_id=request_id)
        if probe is None:
            raise HTTPException(status_code=404, detail="BYTE_MEDIA_PROBE_NOT_FOUND")
        return probe

    @app.post("/api/v1/media/dominance/probe")
    async def trigger_media_dominance_probe(payload: dict[str, Any], current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        # Phase 1 stub: real probe scheduling lands once the orchestrator can
        # actually run an A/V request. Returning a deterministic shape now keeps
        # the frontend integration honest without faking a result.
        _ = (payload, session)
        return {"status": "pending", "org_id": current.org_id, "note": "BYTE_MEDIA_PROBE_PENDING_PHASE_2"}
