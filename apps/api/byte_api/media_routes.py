"""REST endpoints for the media pipeline (Phase 1: dominance + flag surface).

Wired up in `app.py` via `register_media_routes(app)`. All endpoints honor
the existing org-scoped auth (`require_user`).
"""

from __future__ import annotations

import contextlib
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from . import byte_av_dominance, byte_av_preset, byte_bcu, byte_media_cache
from .auth import CurrentUser, require_user
from .config import get_settings
from .crypto import decrypt_text
from .db import get_session
from .models import (
    ByteAttachment,
    ByteImageArtifact,
    ByteImageRouteDecision,
    ByteOptimizationSettings,
    ByteRequest,
    ByteVideoChapter,
    ByteVideoKeyframe,
    ByteVideoQualityProbe,
    ByteVideoRouteDecision,
    ByteVideoScene,
    ByteVoiceFingerprint,
    ByteVoiceReuseCache,
    ByteVoiceRouteDecision,
    ByteVoiceSegment,
    ByteVoiceTranscript,
    Organization,
)
from .services import (
    _org_plan_slug,
    _record_fields_for_columns,
    _resolve_bcu_rate_card,
    record_usage_ledger,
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

    @app.post("/api/v1/video/{attachment_id}/question")
    async def video_question(
        attachment_id: str,
        payload: dict[str, Any],
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, Any]:
        return await _video_question_impl(session, org_id=current.org_id, attachment_id=attachment_id, payload=payload)

    @app.get("/api/v1/image/{attachment_id}/preflight")
    async def image_preflight(attachment_id: str, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        return await _image_preflight_impl(session, org_id=current.org_id, attachment_id=attachment_id)

    @app.get("/api/v1/image/{attachment_id}/ocr")
    async def image_ocr(attachment_id: str, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        return await _image_ocr_impl(session, org_id=current.org_id, attachment_id=attachment_id)

    @app.get("/api/v1/image/{attachment_id}/route_trace")
    async def image_route_trace(
        attachment_id: str,
        request_id: int | None = Query(default=None),
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, Any]:
        return await _image_route_trace_impl(session, org_id=current.org_id, attachment_id=attachment_id, request_id=request_id)

    @app.post("/api/v1/image/{attachment_id}/question")
    async def image_question(
        attachment_id: str,
        payload: dict[str, Any],
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, Any]:
        return await _image_question_impl(session, org_id=current.org_id, attachment_id=attachment_id, payload=payload)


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
    # Dense re-rank: when a local embedder is available, blend cosine similarity into the score of the
    # lexically-matched segments. Never-worse: the lexical hit set is unchanged and lexical stays the
    # floor (a blended score can only raise a segment, never demote it below its lexical score).
    scored = _blend_dense_rerank(question, scored, text_at=lambda item: item[2])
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


def _blend_dense_rerank(question: str, scored: list, text_at) -> list:
    """Blend dense cosine similarity into a lexically-scored candidate list, never-worse.

    ``scored`` is a list of tuples whose FIRST element is the lexical score; ``text_at(item)`` returns the
    candidate's text. When a local embedder is available, each item's score becomes
    ``max(lexical, 0.5*lexical + 0.5*max(0, cosine))`` -- the lexical score is a strict floor, so a dense
    match can only promote an item and the lexical hit set is preserved. When no embedder is available
    (or anything fails) the list is returned unchanged, so the pure-lexical path is byte-identical."""
    if not scored:
        return scored
    try:
        from byte_audio.embed_rag import cosine, embed_query, embed_segments
        from byte_rag import embedder

        if not embedder.available():
            return scored
        q_vec = embed_query(question)
        if not q_vec:
            return scored
        texts = [str(text_at(item) or "") for item in scored]
        doc_vecs = embed_segments(texts)
        if not doc_vecs or len(doc_vecs) != len(scored):
            return scored
        blended: list = []
        for item, doc_vec in zip(scored, doc_vecs, strict=False):
            lexical = float(item[0])
            sim = max(0.0, cosine(q_vec, doc_vec))
            final = max(lexical, 0.5 * lexical + 0.5 * sim)
            blended.append((final, *item[1:]))
        return blended
    except Exception:
        return scored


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
    # Dense re-rank over the lexically-matched chapters/keyframes (never-worse: lexical stays the floor,
    # the hit set is unchanged). The blended score is written back into each match dict so the surfaced
    # "score" reflects the final ranking.
    haystack = _blend_dense_rerank(
        question, haystack, text_at=lambda item: f"{item[1].get('title', '')} {item[1].get('ocr_text', '')}".strip()
    )
    for blended_score, match in haystack:
        match["score"] = round(float(blended_score), 4)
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


async def _load_image_artifact(session: AsyncSession, *, attachment_id: str) -> ByteImageArtifact | None:
    result = await session.execute(
        select(ByteImageArtifact).where(ByteImageArtifact.attachment_id == attachment_id).limit(1)
    )
    return result.scalar_one_or_none()


def _artifact_payload(row: ByteImageArtifact) -> dict[str, Any]:
    return {
        "id": row.id,
        "attachment_id": row.attachment_id,
        "width": row.width,
        "height": row.height,
        "format": row.format,
        "size_bytes_original": row.size_bytes_original,
        "size_bytes_normalized": row.size_bytes_normalized,
        "phash_8x8": row.phash_8x8,
        "dhash_8x8": row.dhash_8x8,
        "classification": row.classification,
        "classification_confidence": row.classification_confidence,
        "edge_density": row.edge_density,
        "color_entropy": row.color_entropy,
        "aspect_ratio": row.aspect_ratio,
        "dominant_color_hex": row.dominant_color_hex,
        "ocr_density": row.ocr_density,
        "ocr_lines": row.ocr_lines,
        "ocr_text_length": row.ocr_text_length,
        "preview_uri": row.preview_uri,
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }


async def _image_preflight_impl(session: AsyncSession, *, org_id: int, attachment_id: str) -> dict[str, Any]:
    attachment = await _load_attachment(session, org_id=org_id, attachment_id=attachment_id)
    if attachment is None:
        raise HTTPException(status_code=404, detail="BYTE_ATTACHMENT_NOT_FOUND")
    artifact = await _load_image_artifact(session, attachment_id=attachment_id)
    if artifact is None:
        raise HTTPException(status_code=404, detail="BYTE_IMAGE_ARTIFACT_NOT_FOUND")
    return _artifact_payload(artifact)


async def _image_ocr_impl(session: AsyncSession, *, org_id: int, attachment_id: str) -> dict[str, Any]:
    attachment = await _load_attachment(session, org_id=org_id, attachment_id=attachment_id)
    if attachment is None:
        raise HTTPException(status_code=404, detail="BYTE_ATTACHMENT_NOT_FOUND")
    artifact = await _load_image_artifact(session, attachment_id=attachment_id)
    if artifact is None:
        raise HTTPException(status_code=404, detail="BYTE_IMAGE_ARTIFACT_NOT_FOUND")
    text = decrypt_text(artifact.ocr_text_cipher) if artifact.ocr_text_cipher else ""
    return {
        "attachment_id": attachment_id,
        "text": text,
        "density": artifact.ocr_density,
        "lines": artifact.ocr_lines,
        "character_count": artifact.ocr_text_length,
    }


async def _image_route_trace_impl(session: AsyncSession, *, org_id: int, attachment_id: str, request_id: int | None) -> dict[str, Any]:
    attachment = await _load_attachment(session, org_id=org_id, attachment_id=attachment_id)
    if attachment is None:
        raise HTTPException(status_code=404, detail="BYTE_ATTACHMENT_NOT_FOUND")
    query = select(ByteImageRouteDecision).where(ByteImageRouteDecision.attachment_id == attachment_id)
    if request_id is not None:
        query = query.where(ByteImageRouteDecision.request_id == request_id)
    query = query.order_by(desc(ByteImageRouteDecision.created_at)).limit(20)
    rows = list((await session.execute(query)).scalars())
    return {
        "attachment_id": attachment_id,
        "decisions": [
            {
                "id": row.id,
                "request_id": row.request_id,
                "chosen_tier": row.chosen_tier,
                "chosen_provider": row.chosen_provider,
                "chosen_alias": row.chosen_alias,
                "question_class": row.question_class,
                "image_class": row.image_class,
                "ocr_density": row.ocr_density,
                "used_ocr_only_path": row.used_ocr_only_path,
                "bytes_uploaded": row.bytes_uploaded,
                "bytes_avoided": row.bytes_avoided,
                "cost_delta_usd": row.cost_delta_usd,
                "latency_delta_ms": row.latency_delta_ms,
                "dominance_status": row.dominance_status,
                "decision_reason": row.decision_reason,
                "created_at": row.created_at.isoformat() if row.created_at else None,
            }
            for row in rows
        ],
    }


async def _image_question_impl(session: AsyncSession, *, org_id: int, attachment_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    attachment = await _load_attachment(session, org_id=org_id, attachment_id=attachment_id)
    if attachment is None:
        raise HTTPException(status_code=404, detail="BYTE_ATTACHMENT_NOT_FOUND")
    artifact = await _load_image_artifact(session, attachment_id=attachment_id)
    if artifact is None:
        raise HTTPException(status_code=404, detail="BYTE_IMAGE_ARTIFACT_NOT_FOUND")
    question = str(payload.get("question") or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="BYTE_IMAGE_QUESTION_REQUIRED")
    image_b64 = str(payload.get("image_b64") or "")

    from byte_image import dominance as image_dominance
    from byte_image import measure as image_measure
    from byte_image import native_bridge as image_native_bridge
    from byte_image import preflight as image_preflight_mod
    from byte_image import provider_arb as image_provider_arb
    from byte_image import router as image_router
    from byte_image.sweet_spots import for_profile

    # Tier 0: cache hit — zero provider cost on repeat questions.
    img_fingerprint = artifact.phash_8x8 or attachment_id
    qhash = byte_media_cache.question_hash(question)
    cache_result = await byte_media_cache.lookup(org_id=org_id, fingerprint=img_fingerprint, qhash=qhash, session=session)
    if cache_result is not None:
        return {**cache_result.payload, "cache_hit": True, "tier": 0}

    plan = image_router.select_tier(
        question=question,
        image_class=artifact.classification,
        ocr_density=artifact.ocr_density,
        fingerprint_hit=False,
    )

    # Tier 1: OCR-only path — no provider call needed and no bytes required.
    if plan.tier == 1:
        ocr_text = decrypt_text(artifact.ocr_text_cipher) if artifact.ocr_text_cipher else ""
        await image_dominance.record_route(
            session,
            request_id=None,
            attachment_id=attachment_id,
            tier=plan.tier,
            provider_alias="byte_local_ocr",
            chosen_alias="byte_local_ocr",
            question_class=plan.question_class,
            image_class=plan.image_class,
            ocr_density=plan.ocr_density,
            used_ocr_only_path=True,
            bytes_uploaded=0,
            bytes_avoided=int(artifact.size_bytes_normalized),
            decision_reason=plan.reason,
        )
        attachment.image_tier_last = plan.tier
        await session.commit()
        result = {
            "attachment_id": attachment_id,
            "tier": plan.tier,
            "answer": ocr_text,
            "provider_alias": "byte_local_ocr",
            "question_class": plan.question_class,
            "image_class": plan.image_class,
            "bytes_uploaded": 0,
            "bytes_avoided": int(artifact.size_bytes_normalized),
            "used_ocr_only_path": True,
            "reason": plan.reason,
        }
        await byte_media_cache.remember(org_id=org_id, fingerprint=img_fingerprint, qhash=qhash, payload=result, session=session)
        return result

    # Tier 2+ needs the original bytes — validate now (whitespace-tolerant).
    if not image_b64:
        raise HTTPException(status_code=400, detail="BYTE_IMAGE_BYTES_REQUIRED")
    try:
        import base64

        normalized_b64 = "".join(image_b64.split())
        image_bytes = base64.b64decode(normalized_b64, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="BYTE_IMAGE_BYTES_INVALID") from exc

    # Tier 2/3: pick provider, downscale, ask.
    choice = await image_provider_arb.choose(session, org_id=org_id, tier=plan.tier)
    if isinstance(choice, image_provider_arb.ImageProviderFailure):
        raise HTTPException(status_code=409, detail=choice.reason or "BYTE_IMAGE_PROVIDER_UNAVAILABLE")
    sweet = for_profile(choice.adapter_profile)
    # Honor the router's tier-specific resolution, but only to downscale further
    # than the provider sweet spot (Tier 2 → 512). Never upscale past the sweet
    # spot: per provider docs, bigger images cost more without improving answer
    # quality, so capping at the sweet spot keeps the cost win without accuracy loss.
    if 0 < plan.target_short_side_px < sweet.short_side_px:
        from dataclasses import replace as _dc_replace

        sweet = _dc_replace(sweet, short_side_px=plan.target_short_side_px, reason=f"tier{plan.tier}_{sweet.reason}")
    try:
        preflighted = image_preflight_mod.preflight(image_bytes, sweet)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    answer = await image_native_bridge.ask(
        base_url=choice.base_url,
        secret_key=choice.secret_key,
        adapter_profile=choice.adapter_profile,
        model_ref=choice.model_ref,
        question=question,
        image_bytes=preflighted.encoded_bytes,
        media_type="image/jpeg",
    )
    bytes_uploaded = int(preflighted.size_bytes_normalized)
    bytes_avoided = max(0, int(preflighted.size_bytes_original) - bytes_uploaded)

    await image_dominance.record_route(
        session,
        request_id=None,
        attachment_id=attachment_id,
        tier=plan.tier,
        provider_alias=choice.provider_alias,
        chosen_alias=choice.provider_label,
        question_class=plan.question_class,
        image_class=plan.image_class,
        ocr_density=plan.ocr_density,
        used_ocr_only_path=False,
        bytes_uploaded=bytes_uploaded,
        bytes_avoided=bytes_avoided,
        decision_reason=plan.reason,
    )

    # Probe with estimated baselines:
    # single-model = same model, full-res image (no downscale).
    # multi-model  = strongest enabled model, full-res image.
    byte_cost_est = _estimate_cost_usd(choice.input_price_per_million, bytes_uploaded)
    single_baseline_cost = _estimate_cost_usd(choice.input_price_per_million, preflighted.size_bytes_original)
    multi_choice = await image_provider_arb.baseline_user_default(session, org_id=org_id)
    multi_price = multi_choice.input_price_per_million if isinstance(multi_choice, image_provider_arb.ImageProviderChoice) else choice.input_price_per_million
    multi_baseline_cost = _estimate_cost_usd(multi_price, preflighted.size_bytes_original)
    await image_measure.record_probe(
        session,
        org_id=org_id,
        attachment_id=attachment_id,
        question=question,
        byte_route=f"tier_{plan.tier}",
        byte_cost_usd=byte_cost_est,
        byte_latency_ms=answer.provider_latency_ms,
        single_model_baseline_alias=choice.provider_alias,
        single_model_baseline_cost_usd=single_baseline_cost,
        multi_model_baseline_alias=multi_choice.provider_alias if isinstance(multi_choice, image_provider_arb.ImageProviderChoice) else "",
        multi_model_baseline_cost_usd=multi_baseline_cost,
    )
    attachment.image_tier_last = plan.tier
    await session.commit()
    # Wave 2: mint the billable media (image) BCU row - one processed frame, metered server-side.
    await _record_media_usage(
        session, org_id=org_id, surface="byte_media_image", modality="image",
        alias=choice.provider_alias, attachment_id=attachment_id, byte_cost_usd=byte_cost_est,
        frames=1, multi_candidate=False, latency_ms=int(answer.provider_latency_ms or 0),
    )
    result = {
        "attachment_id": attachment_id,
        "tier": plan.tier,
        "answer": answer.text,
        "provider_alias": choice.provider_alias,
        "provider_label": choice.provider_label,
        "model_ref": choice.model_ref,
        "question_class": plan.question_class,
        "image_class": plan.image_class,
        "bytes_uploaded": bytes_uploaded,
        "bytes_avoided": bytes_avoided,
        "provider_latency_ms": answer.provider_latency_ms,
        "used_ocr_only_path": False,
        "reason": plan.reason,
    }
    await byte_media_cache.remember(org_id=org_id, fingerprint=img_fingerprint, qhash=qhash, payload=result, session=session)
    return result


async def _video_tier2_answer(
    *,
    choice: Any,
    kf_rows: list,
    transcript_text: str,
    question: str,
    scene_count: int,
    max_frames: int,
    _native_complete: Any,
) -> tuple[str, int, int, int]:
    """Return (answer_text, frames_uploaded, tokens_avoided, elapsed_ms) for Tier 2/3."""
    import time as _t2

    usable_frames = _decode_keyframe_frames(kf_rows, choice.adapter_profile)
    if usable_frames:
        ctx = f"Transcript:\n{transcript_text[:4000]}\n\nQuestion: {question}" if transcript_text else question
        call_payload = {
            "adapter_profile": choice.adapter_profile,
            "endpoint_url": choice.base_url,
            "secret_key": choice.secret_key,
            "model_ref": choice.model_ref,
            "messages": [{"role": "user", "content": ctx}],
            "byte_vision_images": usable_frames,
        }
        t0 = int(_t2.perf_counter() * 1000)
        res = await _native_complete(call_payload)
        return res.content, len(usable_frames), 0, int(_t2.perf_counter() * 1000) - t0
    if transcript_text:
        prompt = f"Transcript:\n{transcript_text[:8000]}\n\nQuestion: {question}"
        call_payload = {
            "adapter_profile": choice.adapter_profile,
            "endpoint_url": choice.base_url,
            "secret_key": choice.secret_key,
            "model_ref": choice.model_ref,
            "messages": [{"role": "user", "content": prompt}],
        }
        t0 = int(_t2.perf_counter() * 1000)
        res = await _native_complete(call_payload)
        return res.content, 0, min(max_frames, max(1, scene_count)) * 85, int(_t2.perf_counter() * 1000) - t0
    raise HTTPException(status_code=404, detail="BYTE_VIDEO_INSUFFICIENT_CONTEXT")


def _decode_keyframe_frames(kf_rows: list, adapter_profile: str) -> list[dict]:
    """Decode DB-stored encrypted keyframe bytes into base64-encoded dicts for the vision provider."""
    import base64 as _b64

    from byte_image import preflight as _img_pf
    from byte_image.sweet_spots import for_profile as _sp

    result: list[dict] = []
    for row in kf_rows:
        if not row.bytes_uri or row.bytes_uri.startswith("http"):
            continue
        try:
            uri = row.bytes_uri
            if uri.startswith("data:"):
                # Keyframes are stored verbatim as inline data URIs at intake
                # (byte_video.intake._inline_thumb_uri), NOT encrypted. Decode the
                # base64 payload directly — running decrypt_text on plaintext raised
                # and silently dropped every frame, so vision Q&A saw no image.
                _, _, b64payload = uri.partition(",")
                raw = _b64.b64decode(b64payload) if b64payload else None
            else:
                # Encrypted-blob fallback (e.g. object-store ciphertext path).
                raw = decrypt_text(uri).encode("latin-1")
            if not raw:
                continue
            pf = _img_pf.preflight(raw, _sp(adapter_profile))
            result.append({"b64": _b64.b64encode(pf.encoded_bytes).decode("ascii"), "media_type": "image/jpeg"})
        except Exception:
            continue
    return result


async def _video_question_impl(session: AsyncSession, *, org_id: int, attachment_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    import time as _time

    attachment = await _load_attachment(session, org_id=org_id, attachment_id=attachment_id)
    if attachment is None:
        raise HTTPException(status_code=404, detail="BYTE_ATTACHMENT_NOT_FOUND")
    question = str(payload.get("question") or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="BYTE_VIDEO_QUESTION_REQUIRED")

    from byte_image import provider_arb as image_provider_arb
    from byte_video import router as video_router

    from byte_api.native_adapters import complete as _native_complete

    # Tier 0: semantic cache — zero provider cost on repeat questions.
    qhash = byte_media_cache.question_hash(question)
    cache_result = await byte_media_cache.lookup(org_id=org_id, fingerprint=attachment_id, qhash=qhash, session=session)
    if cache_result is not None:
        return {**cache_result.payload, "cache_hit": True, "tier": 0}

    # Load transcript metrics.
    transcript = await _latest_transcript(session, org_id=org_id, attachment_id=attachment_id)
    transcript_confidence = float(transcript.confidence_mean) if transcript else 0.0
    transcript_text = decrypt_text(transcript.transcript_text_cipher) if transcript and transcript.transcript_text_cipher else ""

    # Scene metrics for router input.
    scene_rows = list((await session.execute(
        select(ByteVideoScene).where(ByteVideoScene.attachment_id == attachment_id)
    )).scalars())
    scene_count = len(scene_rows)
    mean_motion = (sum(s.mean_motion for s in scene_rows) / scene_count) if scene_rows else 0.0

    probe_row = (await session.execute(
        select(ByteVideoQualityProbe)
        .where(ByteVideoQualityProbe.attachment_id == attachment_id)
        .order_by(desc(ByteVideoQualityProbe.id))
        .limit(1)
    )).scalar_one_or_none()
    ocr_density = float(probe_row.ocr_density) if probe_row else 0.0

    plan = video_router.select_tier(
        question=question,
        transcript_confidence=transcript_confidence,
        ocr_density=ocr_density,
        motion_density=mean_motion,
        scene_count=max(1, scene_count),
        scene_span_ms=sum(max(0, s.end_ms - s.start_ms) for s in scene_rows) if scene_rows else 0,
    )

    answer_text = ""
    provider_alias = ""
    frames_uploaded = 0
    tokens_avoided = 0
    tier_used = plan.tier
    elapsed_ms = 0

    # Tier 1: transcript-only — no frame upload.
    # The provider receives only text; frame-upload cost avoided entirely.
    if plan.tier == 1 and transcript_text:
        choice = await image_provider_arb.choose(session, org_id=org_id, tier=2)
        if isinstance(choice, image_provider_arb.ImageProviderFailure):
            raise HTTPException(status_code=409, detail=choice.reason or "BYTE_VIDEO_PROVIDER_UNAVAILABLE")
        prompt = f"Transcript:\n{transcript_text[:8000]}\n\nQuestion: {question}"
        call_payload = {
            "adapter_profile": choice.adapter_profile,
            "endpoint_url": choice.base_url,
            "secret_key": choice.secret_key,
            "model_ref": choice.model_ref,
            "messages": [{"role": "user", "content": prompt}],
        }
        t0 = int(_time.perf_counter() * 1000)
        native_result = await _native_complete(call_payload)
        elapsed_ms = int(_time.perf_counter() * 1000) - t0
        answer_text = native_result.content
        provider_alias = choice.provider_alias
        frames_uploaded = 0
        tokens_avoided = min(4, max(1, scene_count)) * 85
    else:
        # Tier 2/3: load keyframes if available, otherwise fall back to transcript.
        max_frames = 4 if plan.tier <= 2 else 6
        kf_rows = list((await session.execute(
            select(ByteVideoKeyframe)
            .where(ByteVideoKeyframe.attachment_id == attachment_id)
            .order_by(ByteVideoKeyframe.timestamp_ms.asc())
            .limit(max_frames)
        )).scalars())

        choice = await image_provider_arb.choose(session, org_id=org_id, tier=plan.tier)
        if isinstance(choice, image_provider_arb.ImageProviderFailure):
            raise HTTPException(status_code=409, detail=choice.reason or "BYTE_VIDEO_PROVIDER_UNAVAILABLE")

        answer_text, frames_uploaded, tokens_avoided, elapsed_ms = await _video_tier2_answer(
            choice=choice,
            kf_rows=kf_rows,
            transcript_text=transcript_text,
            question=question,
            scene_count=scene_count,
            max_frames=max_frames,
            _native_complete=_native_complete,
        )
        if not frames_uploaded and transcript_text:
            tier_used = 1
        provider_alias = choice.provider_alias

    # Cost attribution (token-based, so it doesn't inherit the bytes-as-tokens
    # coarseness of the image probe). byte tokens = uploaded frames at the vision
    # per-frame rate + any transcript text sent. The naive direct baseline would
    # have shipped `tokens_avoided` more input tokens (no keyframe gating / no
    # transcript routing), so cost_delta is the per-request cost win.
    _price = float(getattr(choice, "input_price_per_million", 0.0) or 0.0)
    _transcript_chars = min(len(transcript_text), 8000) if tier_used == 1 else 0
    _byte_tokens = frames_uploaded * _VIDEO_VISION_TOKENS_PER_FRAME + (_transcript_chars // 4)
    byte_cost_usd = _video_token_cost_usd(_price, _byte_tokens)
    direct_cost_estimate_usd = _video_token_cost_usd(_price, _byte_tokens + tokens_avoided)
    cost_delta_usd = max(0.0, direct_cost_estimate_usd - byte_cost_usd)
    dominance_status = "win" if cost_delta_usd > 1e-9 else "neutral"

    session.add(ByteVideoRouteDecision(
        request_id=None,
        attachment_id=attachment_id,
        chosen_tier=tier_used,
        chosen_provider=provider_alias[:80],
        question_class=plan.question_class,
        transcript_confidence=transcript_confidence,
        ocr_density=ocr_density,
        motion_density=mean_motion,
        frames_uploaded=frames_uploaded,
        tokens_avoided=tokens_avoided,
        decision_reason=plan.reason[:240],
        byte_cost_usd=byte_cost_usd,
        direct_cost_estimate_usd=direct_cost_estimate_usd,
        cost_delta_usd=cost_delta_usd,
        dominance_status=dominance_status,
    ))
    await session.commit()
    # Wave 2: mint the billable media (video) BCU row - metered on the frames actually uploaded (the
    # processed units), server-recomputed from byte_cost_usd, never the caller-supplied media cost.
    await _record_media_usage(
        session, org_id=org_id, surface="byte_media_video", modality="video",
        alias=provider_alias, attachment_id=attachment_id, byte_cost_usd=byte_cost_usd,
        frames=int(frames_uploaded or 0), multi_candidate=False, latency_ms=int(elapsed_ms or 0),
    )

    response = {
        "attachment_id": attachment_id,
        "tier": tier_used,
        "answer": answer_text,
        "provider_alias": provider_alias,
        "question_class": plan.question_class,
        "transcript_confidence": transcript_confidence,
        "frames_uploaded": frames_uploaded,
        "tokens_avoided": tokens_avoided,
        "provider_latency_ms": elapsed_ms,
        "byte_cost_usd": byte_cost_usd,
        "direct_cost_estimate_usd": direct_cost_estimate_usd,
        "cost_delta_usd": cost_delta_usd,
        "dominance_status": dominance_status,
        "reason": plan.reason,
    }
    await byte_media_cache.remember(org_id=org_id, fingerprint=attachment_id, qhash=qhash, payload=response, session=session)
    return response


async def _record_media_usage(
    session: Any,
    *,
    org_id: int,
    surface: str,
    modality: str,
    alias: str,
    attachment_id: str,
    byte_cost_usd: float,
    duration_ms: int = 0,
    frames: int = 0,
    multi_candidate: bool = False,
    latency_ms: int = 0,
) -> None:
    """Mint a BILLABLE media ByteRequest + usage-ledger row (Wave 2).

    Media (audio/video/image) wrote NO billable ByteRequest before - only probe/route-decision rows. This
    mints a media BCU on the duration/units actually processed (server-recomputed, never the caller-supplied
    figure) so media usage is metered uniformly. byte_supplier_cost is recomputed server-side from Byte's
    own ``byte_cost_usd`` (the coarse caller-supplied media cost is recomputed, never trusted). Never raises
    into the media response path."""
    from .money import to_micro_usd

    try:
        plan = await _org_plan_slug(session, org_id)
        rate_card = await _resolve_bcu_rate_card(session, org_id, plan)
        supplier_micro = to_micro_usd(max(0.0, float(byte_cost_usd)))
        meter = byte_bcu.meter_media(
            plan=plan,
            per_bcu_rate_usd=rate_card.get("rate_usd"),
            modality=modality,
            duration_ms=max(0, int(duration_ms)),
            frames=max(0, int(frames)),
            multi_candidate=multi_candidate,
            provider_supplier_cost_micro_usd=supplier_micro,
            billable=True,
        )
        record_fields = {
            **meter.as_record_fields(),
            "byte_supplier_cost_micro_usd": supplier_micro,
            "bcu_rate_snapshot_id": str(rate_card.get("snapshot_id") or ""),
            "invoice_currency": get_settings().billing_currency_default.upper(),
            "_meter": meter,
        }
        record = ByteRequest(
            org_id=org_id,
            surface=surface,
            alias=str(alias or modality),
            status="ok",
            latency_ms=max(0, int(latency_ms)),
            tokens_in=0,
            tokens_out=0,
            cost_usd=float(max(0.0, byte_cost_usd)),
            raw_cost_usd=float(max(0.0, byte_cost_usd)),
            byte_cost_usd=float(max(0.0, byte_cost_usd)),
            savings_usd=0.0,
            usage_source="media",
            media_modality=modality,
            media_fingerprint=str(attachment_id or "")[:128],
            **_record_fields_for_columns(record_fields),
        )
        session.add(record)
        await session.flush()
        await record_usage_ledger(session, org_id=org_id, request_id=record.id, surface=surface, record_fields=record_fields)
        await session.commit()
    except Exception:
        with contextlib.suppress(Exception):
            await session.rollback()


def _estimate_cost_usd(input_price_per_million: float, bytes_uploaded: int) -> float:
    # Rough cost surface for the probe row — bytes_uploaded x per-byte rate.
    # Image-token billing is provider-specific; this is a coarse signed-delta
    # input until the per-provider image-token math lands in byte_av_dominance.
    return float(bytes_uploaded) / 1_000_000.0 * float(input_price_per_million or 0.0) * 0.001


# Approximate vision input tokens billed per low-detail keyframe; matches the
# per-frame avoidance heuristic used when crediting transcript-only routing.
_VIDEO_VISION_TOKENS_PER_FRAME = 85


def _video_token_cost_usd(input_price_per_million: float, tokens: int) -> float:
    return float(max(0, tokens)) / 1_000_000.0 * float(input_price_per_million or 0.0)
