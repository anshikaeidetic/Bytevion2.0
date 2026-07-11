"""Read-only REST endpoints for prepared audio, video, and image artifacts.

Wired up in `app.py` via `register_media_routes(app)`. All endpoints honor
the existing org-scoped auth (`require_user`).
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from .auth import CurrentUser, require_user
from .crypto import decrypt_text
from .db import get_session
from .models import (
    ByteAttachment,
    ByteImageArtifact,
    ByteVideoChapter,
    ByteVideoKeyframe,
    ByteVideoScene,
    ByteVoiceSegment,
    ByteVoiceTranscript,
)

_LOG = logging.getLogger("byte.media")


def register_media_routes(app: FastAPI) -> None:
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

    @app.get("/api/v1/image/{attachment_id}/preflight")
    async def image_preflight(attachment_id: str, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        return await _image_preflight_impl(session, org_id=current.org_id, attachment_id=attachment_id)

    @app.get("/api/v1/image/{attachment_id}/ocr")
    async def image_ocr(attachment_id: str, current: CurrentUser = Depends(require_user), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        return await _image_ocr_impl(session, org_id=current.org_id, attachment_id=attachment_id)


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
        text = decrypt_text(row.text_cipher) if row.text_cipher else ""
        if from_ms is not None and row.end_ms < from_ms:
            continue
        if to_ms is not None and row.start_ms > to_ms:
            continue
        if needle and needle not in text.lower():
            continue
        out.append(
            {
                "seq": row.seq,
                "start_ms": row.start_ms,
                "end_ms": row.end_ms,
                "speaker_label": row.speaker_label,
                "text": text,
                "confidence": row.confidence,
            }
        )
    return {"transcript_id": transcript.id, "attachment_id": attachment_id, "segments": out}


async def _voice_search_impl(session: AsyncSession, *, org_id: int, attachment_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    transcript = await _latest_transcript(session, org_id=org_id, attachment_id=attachment_id)
    if transcript is None:
        raise HTTPException(status_code=404, detail="BYTE_VOICE_TRANSCRIPT_NOT_FOUND")
    question = str(payload.get("question") or "").strip().lower()
    k = max(1, min(20, int(payload.get("k") or 4)))
    if not question:
        return {"transcript_id": transcript.id, "matches": []}
    seg_query = (
        select(ByteVoiceSegment)
        .where(ByteVoiceSegment.transcript_id == transcript.id)
        .order_by(ByteVoiceSegment.seq.asc())
    )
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


async def _latest_transcript(session: AsyncSession, *, org_id: int, attachment_id: str) -> ByteVoiceTranscript | None:
    result = await session.execute(
        select(ByteVoiceTranscript).where(ByteVoiceTranscript.org_id == org_id, ByteVoiceTranscript.attachment_id == attachment_id).order_by(desc(ByteVoiceTranscript.transcript_version)).limit(1)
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
    rows = list((await session.execute(select(ByteVideoChapter).where(ByteVideoChapter.attachment_id == attachment_id).order_by(ByteVideoChapter.ordinal.asc()))).scalars())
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
    rows = list((await session.execute(select(ByteVideoScene).where(ByteVideoScene.attachment_id == attachment_id).order_by(ByteVideoScene.ordinal.asc()))).scalars())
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
    rows = list((await session.execute(select(ByteVideoKeyframe).where(ByteVideoKeyframe.attachment_id == attachment_id).order_by(ByteVideoKeyframe.timestamp_ms.asc()))).scalars())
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

    chapter_rows = list((await session.execute(select(ByteVideoChapter).where(ByteVideoChapter.attachment_id == attachment_id).order_by(ByteVideoChapter.ordinal.asc()))).scalars())
    keyframe_rows = list((await session.execute(select(ByteVideoKeyframe).where(ByteVideoKeyframe.attachment_id == attachment_id))).scalars())

    haystack: list[tuple[float, dict[str, Any]]] = []
    for chapter in chapter_rows:
        summary = decrypt_text(chapter.summary_cipher) if chapter.summary_cipher else ""
        score = _lexical_score(question, f"{chapter.title} {summary}".lower())
        if score > 0:
            haystack.append(
                (
                    score,
                    {
                        "kind": "chapter",
                        "id": chapter.id,
                        "ordinal": chapter.ordinal,
                        "start_ms": chapter.start_ms,
                        "end_ms": chapter.end_ms,
                        "title": chapter.title,
                        "score": round(score, 4),
                    },
                )
            )
    for frame in keyframe_rows:
        text = decrypt_text(frame.ocr_text_cipher) if frame.ocr_text_cipher else ""
        if not text:
            continue
        score = _lexical_score(question, text.lower())
        if score > 0:
            haystack.append(
                (
                    score,
                    {
                        "kind": "keyframe",
                        "id": frame.id,
                        "scene_id": frame.scene_id,
                        "timestamp_ms": frame.timestamp_ms,
                        "ocr_text": text,
                        "score": round(score, 4),
                    },
                )
            )
    haystack.sort(key=lambda item: -item[0])
    return {"attachment_id": attachment_id, "matches": [match for _score, match in haystack[:k]]}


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
    result = await session.execute(select(ByteImageArtifact).where(ByteImageArtifact.attachment_id == attachment_id).limit(1))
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


# Floor for a billed audio span: a real provider call must meter >=1 BCU unit.
# meter_media bills audio at 25 units/sec, so a span under ~40ms rounds to 0
# units. Flagged windows can have a near-zero span yet still drive a real
# rescore call, so we floor the metered duration when a provider call occurred.
_MIN_AUDIO_BILL_MS = 40

# Same floor for a transcript-only video answer (50 units/sec -> 1 unit at 20ms):
# a video with no indexed scenes still makes a real text completion over the
# transcript, which must not meter $0.
_MIN_VIDEO_BILL_MS = 20
