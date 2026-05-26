"""REST endpoints for the media pipeline (Phase 1: dominance + flag surface).

Wired up in `app.py` via `register_media_routes(app)`. All endpoints honor
the existing org-scoped auth (`require_user`).
"""

from __future__ import annotations

from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from . import byte_av_dominance, byte_av_preset
from .auth import CurrentUser, require_user
from .crypto import decrypt_text
from .db import get_session
from .models import (
    ByteAttachment,
    ByteOptimizationSettings,
    ByteVideoChapter,
    ByteVideoKeyframe,
    ByteVideoRouteDecision,
    ByteVideoScene,
    ByteVoiceFingerprint,
    ByteVoiceReuseCache,
    ByteVoiceRouteDecision,
    ByteVoiceSegment,
    ByteVoiceTranscript,
    Organization,
)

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

    @app.get("/api/v1/voice/{attachment_id}/transcript")
    async def voice_transcript(attachment_id: str, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        return await _voice_transcript_impl(session, org_id=current.org_id, attachment_id=attachment_id)

    @app.get("/api/v1/voice/{attachment_id}/segments")
    async def voice_segments(
        attachment_id: str,
        from_ms: int | None = Query(default=None, ge=0),
        to_ms: int | None = Query(default=None, ge=0),
        q: str | None = Query(default=None, max_length=240),
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, Any]:
        return await _voice_segments_impl(session, org_id=current.org_id, attachment_id=attachment_id, from_ms=from_ms, to_ms=to_ms, q=q)

    @app.post("/api/v1/voice/{attachment_id}/search")
    async def voice_search(
        attachment_id: str,
        payload: dict[str, Any],
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, Any]:
        return await _voice_search_impl(session, org_id=current.org_id, attachment_id=attachment_id, payload=payload)

    @app.post("/api/v1/voice/{attachment_id}/escalate")
    async def voice_escalate(
        attachment_id: str,
        payload: dict[str, Any],
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, Any]:
        return await _voice_escalate_impl(session, org_id=current.org_id, attachment_id=attachment_id, payload=payload)

    @app.get("/api/v1/voice/{attachment_id}/route-trace")
    async def voice_route_trace(attachment_id: str, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        return await _voice_route_trace_impl(session, org_id=current.org_id, attachment_id=attachment_id)

    @app.get("/api/v1/voice/reuse-stats")
    async def voice_reuse_stats(current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        return await _voice_reuse_stats_impl(session, org_id=current.org_id)

    @app.get("/api/v1/video/{attachment_id}/chapters")
    async def video_chapters(attachment_id: str, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        return await _video_chapters_impl(session, org_id=current.org_id, attachment_id=attachment_id)

    @app.get("/api/v1/video/{attachment_id}/scenes")
    async def video_scenes(attachment_id: str, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        return await _video_scenes_impl(session, org_id=current.org_id, attachment_id=attachment_id)

    @app.get("/api/v1/video/{attachment_id}/keyframes")
    async def video_keyframes(
        attachment_id: str,
        scene_id: int | None = Query(default=None, ge=0),
        limit: int = Query(default=20, ge=1, le=200),
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, Any]:
        return await _video_keyframes_impl(session, org_id=current.org_id, attachment_id=attachment_id, scene_id=scene_id, limit=limit)

    @app.get("/api/v1/video/{attachment_id}/frame_at")
    async def video_frame_at(
        attachment_id: str,
        timestamp_ms: int = Query(default=0, ge=0),
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, Any]:
        return await _video_frame_at_impl(session, org_id=current.org_id, attachment_id=attachment_id, timestamp_ms=timestamp_ms)

    @app.post("/api/v1/video/{attachment_id}/segment_search")
    async def video_segment_search(
        attachment_id: str,
        payload: dict[str, Any],
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, Any]:
        return await _video_segment_search_impl(session, org_id=current.org_id, attachment_id=attachment_id, payload=payload)

    @app.get("/api/v1/video/{attachment_id}/route_trace")
    async def video_route_trace(
        attachment_id: str,
        request_id: int | None = Query(default=None),
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, Any]:
        return await _video_route_trace_impl(session, org_id=current.org_id, attachment_id=attachment_id, request_id=request_id)


async def _voice_transcript_impl(session: AsyncSession, *, org_id: int, attachment_id: str) -> dict[str, Any]:
    transcript = await _latest_transcript(session, org_id=org_id, attachment_id=attachment_id)
    if transcript is None:
        raise HTTPException(status_code=404, detail="BYTE_VOICE_TRANSCRIPT_NOT_FOUND")
    return _transcript_summary(transcript)


async def _voice_segments_impl(
    session: AsyncSession,
    *,
    org_id: int,
    attachment_id: str,
    from_ms: int | None,
    to_ms: int | None,
    q: str | None,
) -> dict[str, Any]:
    transcript = await _latest_transcript(session, org_id=org_id, attachment_id=attachment_id)
    if transcript is None:
        raise HTTPException(status_code=404, detail="BYTE_VOICE_TRANSCRIPT_NOT_FOUND")
    seg_query = select(ByteVoiceSegment).where(ByteVoiceSegment.transcript_id == transcript.id).order_by(ByteVoiceSegment.seq.asc())
    rows = list((await session.execute(seg_query)).scalars())
    needle = (q or "").strip().lower()
    out: list[dict[str, Any]] = []
    for row in rows:
        if row.is_hallucination_filtered:
            continue
        text = decrypt_text(row.text_cipher) if row.text_cipher else ""
        if from_ms is not None and row.end_ms < from_ms:
            continue
        if to_ms is not None and row.start_ms > to_ms:
            continue
        if needle and needle not in text.lower():
            continue
        out.append({
            "seq": row.seq,
            "start_ms": row.start_ms,
            "end_ms": row.end_ms,
            "speaker_label": row.speaker_label,
            "text": text,
            "confidence": row.confidence,
            "needs_rescore": row.needs_rescore,
        })
    return {"transcript_id": transcript.id, "attachment_id": attachment_id, "segments": out}


async def _voice_search_impl(session: AsyncSession, *, org_id: int, attachment_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    transcript = await _latest_transcript(session, org_id=org_id, attachment_id=attachment_id)
    if transcript is None:
        raise HTTPException(status_code=404, detail="BYTE_VOICE_TRANSCRIPT_NOT_FOUND")
    question = str(payload.get("question") or "").strip().lower()
    k = max(1, min(20, int(payload.get("k") or 4)))
    if not question:
        return {"transcript_id": transcript.id, "matches": []}
    seg_query = select(ByteVoiceSegment).where(
        ByteVoiceSegment.transcript_id == transcript.id,
        ByteVoiceSegment.is_hallucination_filtered.is_(False),
    ).order_by(ByteVoiceSegment.seq.asc())
    rows = list((await session.execute(seg_query)).scalars())
    scored: list[tuple[float, ByteVoiceSegment, str]] = []
    for row in rows:
        text = decrypt_text(row.text_cipher) if row.text_cipher else ""
        score = _lexical_score(question, text.lower())
        if score > 0:
            scored.append((score, row, text))
    scored.sort(key=lambda item: -item[0])
    return {
        "transcript_id": transcript.id,
        "matches": [
            {
                "seq": row.seq,
                "start_ms": row.start_ms,
                "end_ms": row.end_ms,
                "text": text,
                "score": round(score, 4),
            }
            for score, row, text in scored[:k]
        ],
    }


async def _voice_escalate_impl(session: AsyncSession, *, org_id: int, attachment_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    transcript = await _latest_transcript(session, org_id=org_id, attachment_id=attachment_id)
    if transcript is None:
        raise HTTPException(status_code=404, detail="BYTE_VOICE_TRANSCRIPT_NOT_FOUND")
    target_tier = max(transcript.transcript_version + 1, int(payload.get("target_tier") or transcript.transcript_version + 1))
    return {
        "transcript_id": transcript.id,
        "current_version": transcript.transcript_version,
        "requested_version": target_tier,
        "status": "queued",
        "note": "BYTE_VOICE_ESCALATE_PENDING_ORCHESTRATOR",
    }


async def _voice_route_trace_impl(session: AsyncSession, *, org_id: int, attachment_id: str) -> dict[str, Any]:
    attachment = await _load_attachment(session, org_id=org_id, attachment_id=attachment_id)
    if attachment is None:
        raise HTTPException(status_code=404, detail="BYTE_ATTACHMENT_NOT_FOUND")
    rows = list((await session.execute(
        select(ByteVoiceRouteDecision)
        .where(ByteVoiceRouteDecision.attachment_id == attachment_id)
        .order_by(desc(ByteVoiceRouteDecision.created_at))
        .limit(50)
    )).scalars())
    return {
        "attachment_id": attachment_id,
        "decisions": [_route_decision_payload(row) for row in rows],
    }


async def _voice_reuse_stats_impl(session: AsyncSession, *, org_id: int) -> dict[str, Any]:
    fp_total = (await session.execute(select(func.count(ByteVoiceFingerprint.id)).where(ByteVoiceFingerprint.org_id == org_id))).scalar_one() or 0
    reuse_total = (await session.execute(select(func.count(ByteVoiceReuseCache.id)).where(ByteVoiceReuseCache.org_id == org_id))).scalar_one() or 0
    hit_sum = (await session.execute(select(func.coalesce(func.sum(ByteVoiceReuseCache.hit_count), 0)).where(ByteVoiceReuseCache.org_id == org_id))).scalar_one() or 0
    return {
        "fingerprints": int(fp_total),
        "reuse_chunks": int(reuse_total),
        "reuse_hits": int(hit_sum),
    }


async def _latest_transcript(session: AsyncSession, *, org_id: int, attachment_id: str) -> ByteVoiceTranscript | None:
    result = await session.execute(
        select(ByteVoiceTranscript)
        .where(ByteVoiceTranscript.org_id == org_id, ByteVoiceTranscript.attachment_id == attachment_id)
        .order_by(desc(ByteVoiceTranscript.transcript_version))
        .limit(1)
    )
    return result.scalar_one_or_none()


async def _load_attachment(session: AsyncSession, *, org_id: int, attachment_id: str) -> ByteAttachment | None:
    item = await session.get(ByteAttachment, attachment_id)
    if item is None or item.org_id != org_id:
        return None
    return item


def _transcript_summary(transcript: ByteVoiceTranscript) -> dict[str, Any]:
    text = decrypt_text(transcript.transcript_text_cipher) if transcript.transcript_text_cipher else ""
    return {
        "id": transcript.id,
        "attachment_id": transcript.attachment_id,
        "transcript_version": transcript.transcript_version,
        "language": transcript.language,
        "duration_ms": transcript.duration_ms,
        "spoken_ms": transcript.spoken_ms,
        "model_tier": transcript.model_tier,
        "model_ref": transcript.model_ref,
        "confidence_mean": transcript.confidence_mean,
        "confidence_min": transcript.confidence_min,
        "hallucination_score": transcript.hallucination_score,
        "segment_count": transcript.segment_count,
        "token_estimate": transcript.token_estimate,
        "text": text,
        "superseded_by": transcript.superseded_by or None,
        "created_at": transcript.created_at.isoformat() if transcript.created_at else None,
    }


def _route_decision_payload(row: ByteVoiceRouteDecision) -> dict[str, Any]:
    return {
        "id": row.id,
        "request_id": row.request_id,
        "attachment_id": row.attachment_id,
        "tier_chosen": row.tier_chosen,
        "tier_escalated_from": row.tier_escalated_from,
        "escalation_reason": row.escalation_reason,
        "provider_chosen": row.provider_chosen,
        "provider_latency_ms": row.provider_latency_ms,
        "byte_overhead_ms": row.byte_overhead_ms,
        "direct_cost_estimate_usd": row.direct_cost_estimate_usd,
        "byte_cost_usd": row.byte_cost_usd,
        "cost_delta_usd": row.cost_delta_usd,
        "latency_delta_ms": row.latency_delta_ms,
        "wer_delta": row.wer_delta,
        "dominance_status": row.dominance_status,
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }


def _lexical_score(question: str, text: str) -> float:
    if not question or not text:
        return 0.0
    q_terms = {term for term in question.split() if len(term) >= 3}
    if not q_terms:
        return 0.0
    matches = sum(1 for term in q_terms if term in text)
    return matches / len(q_terms)


async def _video_chapters_impl(session: AsyncSession, *, org_id: int, attachment_id: str) -> dict[str, Any]:
    attachment = await _load_attachment(session, org_id=org_id, attachment_id=attachment_id)
    if attachment is None:
        raise HTTPException(status_code=404, detail="BYTE_ATTACHMENT_NOT_FOUND")
    rows = list((await session.execute(
        select(ByteVideoChapter).where(ByteVideoChapter.attachment_id == attachment_id).order_by(ByteVideoChapter.ordinal.asc())
    )).scalars())
    return {
        "attachment_id": attachment_id,
        "chapters": [
            {
                "id": row.id,
                "ordinal": row.ordinal,
                "start_ms": row.start_ms,
                "end_ms": row.end_ms,
                "title": row.title,
                "summary": decrypt_text(row.summary_cipher) if row.summary_cipher else "",
            }
            for row in rows
        ],
    }


async def _video_scenes_impl(session: AsyncSession, *, org_id: int, attachment_id: str) -> dict[str, Any]:
    attachment = await _load_attachment(session, org_id=org_id, attachment_id=attachment_id)
    if attachment is None:
        raise HTTPException(status_code=404, detail="BYTE_ATTACHMENT_NOT_FOUND")
    rows = list((await session.execute(
        select(ByteVideoScene).where(ByteVideoScene.attachment_id == attachment_id).order_by(ByteVideoScene.ordinal.asc())
    )).scalars())
    return {
        "attachment_id": attachment_id,
        "scenes": [
            {
                "id": row.id,
                "ordinal": row.ordinal,
                "start_ms": row.start_ms,
                "end_ms": row.end_ms,
                "mean_motion": row.mean_motion,
                "peak_motion": row.peak_motion,
                "keyframe_count": row.keyframe_count,
            }
            for row in rows
        ],
    }


async def _video_keyframes_impl(session: AsyncSession, *, org_id: int, attachment_id: str, scene_id: int | None, limit: int) -> dict[str, Any]:
    attachment = await _load_attachment(session, org_id=org_id, attachment_id=attachment_id)
    if attachment is None:
        raise HTTPException(status_code=404, detail="BYTE_ATTACHMENT_NOT_FOUND")
    query = select(ByteVideoKeyframe).where(ByteVideoKeyframe.attachment_id == attachment_id)
    if scene_id is not None:
        query = query.where(ByteVideoKeyframe.scene_id == scene_id)
    query = query.order_by(ByteVideoKeyframe.timestamp_ms.asc()).limit(limit)
    rows = list((await session.execute(query)).scalars())
    return {
        "attachment_id": attachment_id,
        "keyframes": [_keyframe_payload(row) for row in rows],
    }


async def _video_frame_at_impl(session: AsyncSession, *, org_id: int, attachment_id: str, timestamp_ms: int) -> dict[str, Any]:
    attachment = await _load_attachment(session, org_id=org_id, attachment_id=attachment_id)
    if attachment is None:
        raise HTTPException(status_code=404, detail="BYTE_ATTACHMENT_NOT_FOUND")
    rows = list((await session.execute(
        select(ByteVideoKeyframe)
        .where(ByteVideoKeyframe.attachment_id == attachment_id)
        .order_by(ByteVideoKeyframe.timestamp_ms.asc())
    )).scalars())
    if not rows:
        return {"attachment_id": attachment_id, "frame": None}
    nearest = min(rows, key=lambda r: abs(r.timestamp_ms - timestamp_ms))
    return {"attachment_id": attachment_id, "frame": _keyframe_payload(nearest)}


async def _video_segment_search_impl(session: AsyncSession, *, org_id: int, attachment_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    attachment = await _load_attachment(session, org_id=org_id, attachment_id=attachment_id)
    if attachment is None:
        raise HTTPException(status_code=404, detail="BYTE_ATTACHMENT_NOT_FOUND")
    question = str(payload.get("question") or "").strip().lower()
    k = max(1, min(20, int(payload.get("k") or 4)))
    if not question:
        return {"attachment_id": attachment_id, "matches": []}

    chapter_rows = list((await session.execute(
        select(ByteVideoChapter).where(ByteVideoChapter.attachment_id == attachment_id).order_by(ByteVideoChapter.ordinal.asc())
    )).scalars())
    keyframe_rows = list((await session.execute(
        select(ByteVideoKeyframe).where(ByteVideoKeyframe.attachment_id == attachment_id)
    )).scalars())

    haystack: list[tuple[float, dict[str, Any]]] = []
    for chapter in chapter_rows:
        summary = decrypt_text(chapter.summary_cipher) if chapter.summary_cipher else ""
        score = _lexical_score(question, f"{chapter.title} {summary}".lower())
        if score > 0:
            haystack.append((score, {
                "kind": "chapter",
                "id": chapter.id,
                "ordinal": chapter.ordinal,
                "start_ms": chapter.start_ms,
                "end_ms": chapter.end_ms,
                "title": chapter.title,
                "score": round(score, 4),
            }))
    for frame in keyframe_rows:
        text = decrypt_text(frame.ocr_text_cipher) if frame.ocr_text_cipher else ""
        if not text:
            continue
        score = _lexical_score(question, text.lower())
        if score > 0:
            haystack.append((score, {
                "kind": "keyframe",
                "id": frame.id,
                "scene_id": frame.scene_id,
                "timestamp_ms": frame.timestamp_ms,
                "ocr_text": text,
                "score": round(score, 4),
            }))
    haystack.sort(key=lambda item: -item[0])
    return {"attachment_id": attachment_id, "matches": [match for _score, match in haystack[:k]]}


async def _video_route_trace_impl(session: AsyncSession, *, org_id: int, attachment_id: str, request_id: int | None) -> dict[str, Any]:
    attachment = await _load_attachment(session, org_id=org_id, attachment_id=attachment_id)
    if attachment is None:
        raise HTTPException(status_code=404, detail="BYTE_ATTACHMENT_NOT_FOUND")
    query = select(ByteVideoRouteDecision).where(ByteVideoRouteDecision.attachment_id == attachment_id)
    if request_id is not None:
        query = query.where(ByteVideoRouteDecision.request_id == request_id)
    query = query.order_by(desc(ByteVideoRouteDecision.created_at)).limit(20)
    rows = list((await session.execute(query)).scalars())
    return {
        "attachment_id": attachment_id,
        "decisions": [
            {
                "id": row.id,
                "request_id": row.request_id,
                "chosen_tier": row.chosen_tier,
                "chosen_provider": row.chosen_provider,
                "question_class": row.question_class,
                "transcript_confidence": row.transcript_confidence,
                "ocr_density": row.ocr_density,
                "motion_density": row.motion_density,
                "frames_uploaded": row.frames_uploaded,
                "tokens_avoided": row.tokens_avoided,
                "decision_reason": row.decision_reason,
                "created_at": row.created_at.isoformat() if row.created_at else None,
            }
            for row in rows
        ],
    }


def _keyframe_payload(row: ByteVideoKeyframe) -> dict[str, Any]:
    return {
        "id": row.id,
        "scene_id": row.scene_id,
        "frame_index": row.frame_index,
        "timestamp_ms": row.timestamp_ms,
        "bytes_uri": row.bytes_uri,
        "phash": row.phash_8x8,
        "ocr_text": decrypt_text(row.ocr_text_cipher) if row.ocr_text_cipher else "",
        "blur_score": row.blur_score,
        "width": row.width,
        "height": row.height,
    }
