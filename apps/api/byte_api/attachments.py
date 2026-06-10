"""File attachment endpoints and chat-time expansion.

Uploads are content-addressed: the same bytes are extracted once and
reused across requests. Phase 1a injects the full canonical content into
the prompt; the question-conditioned distillation lands in Phase 1c.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

_LOG = logging.getLogger("byte_api.attachments")

from byte_attachments.densify import densify
from byte_attachments.engine import (
    DENSE_VERSION,
    EXTRACTOR_VERSION,
    CanonicalDocument,
    canonical_from_dict,
    canonical_to_prompt,
    content_sha256,
    dense_to_prompt,
    detect_file_kind,
    downscale_image,
    extract,
    transcribe_media,
)
from byte_attachments.interaction import classify_interaction
from byte_attachments.optimizer import distill, plan_dense
from fastapi import Depends, FastAPI, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from .auth import CurrentUser, require_user
from .config import get_settings
from .crypto import decrypt_text, encrypt_text
from .db import SessionLocal, get_session
from .models import ByteAttachment, ByteClientKey, ByteVoiceRouteDecision, Organization
from .schemas import AttachmentOut, ByteMessage, ChatRequest

MAX_ATTACHMENT_BYTES = 50 * 1024 * 1024
MAX_REQUEST_ATTACHMENTS = 12
# Kinds whose extraction is too slow for the request path -- transcribed in the background.
ASYNC_KINDS = frozenset({"audio", "video"})

# Strong refs so fire-and-forget background tasks aren't garbage-collected mid-run.
_BACKGROUND_TASKS: set[asyncio.Task[Any]] = set()


def _spawn_background(coro: Any) -> None:
    task = asyncio.create_task(coro)
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)


def _attachment_out(record: ByteAttachment) -> AttachmentOut:
    return AttachmentOut(
        id=record.id,
        filename=record.filename,
        mime_type=record.mime_type,
        file_kind=record.file_kind,
        size_bytes=record.size_bytes,
        status=record.status,
        error_code=record.error_code,
        token_estimate=record.token_estimate,
        section_count=record.section_count,
        dense_status=record.dense_status,
        dense_token_estimate=record.dense_token_estimate,
        created_at=record.created_at.isoformat() if record.created_at else None,
    )


def _dense_prefix_hash(document: CanonicalDocument) -> str:
    """Content address for the document's dense prefix -- stable across questions."""
    return content_sha256(dense_to_prompt(document).encode("utf-8"))


async def _densify_background(attachment_id: str) -> None:
    """Build the dense representation off the request path, then mark it ready."""
    async with SessionLocal() as session:
        record = await session.get(ByteAttachment, attachment_id)
        if record is None or record.status != "ready" or not record.canonical_cipher:
            return
        if record.dense_status == "ready" and record.dense_version == DENSE_VERSION:
            return
        try:
            document = canonical_from_dict(json.loads(decrypt_text(record.canonical_cipher)))
        except (ValueError, json.JSONDecodeError):
            record.dense_status = "failed"
            await session.commit()
            return
        loop = asyncio.get_running_loop()
        try:
            dense = await loop.run_in_executor(None, densify, document)
        except Exception:
            dense = None
        if dense is None:
            record.dense_status = "failed"
            await session.commit()
            return
        document.dense = dense
        record.canonical_cipher = encrypt_text(json.dumps(document.to_dict()))
        record.dense_status = "ready"
        record.dense_version = DENSE_VERSION
        record.dense_token_estimate = dense.dense_token_estimate
        record.dense_prefix_hash = _dense_prefix_hash(document)
        await session.commit()


async def _transcribe_background(attachment_id: str, filename: str, data: bytes) -> None:
    """Transcribe an audio or video attachment off the request path, then mark it ready.

    When `BYTE_MEDIA_PIPELINE_ENABLED=true` AND the org has an active media
    pipeline override that isn't `off`, the new `byte_voice_intake` runs first
    and routes through the user's wired native LLM. Otherwise the legacy local
    transcription path runs (dark deploy by default).
    """
    runtime = get_settings()
    use_new_pipeline = runtime.media_pipeline_enabled
    voice_outcome = None
    if use_new_pipeline:  # pragma: no cover - dark-deploy gate; off in tests and prod default
        try:
            from byte_audio import intake as byte_voice_intake
            from byte_video import intake as byte_video_intake
            from byte_video import transcript_router as byte_video_transcript_router
        except Exception:
            byte_voice_intake = None
            byte_video_intake = None
            byte_video_transcript_router = None
        if byte_voice_intake is not None and byte_video_intake is not None:
            async with SessionLocal() as session:
                record = await session.get(ByteAttachment, attachment_id)
                if record is None:
                    return
                org = await session.get(Organization, record.org_id)
                if org is None:
                    # Org was deleted -- fall through to legacy transcription path.
                    pass
                else:
                    override = (getattr(org, "media_pipeline_override", "unset") or "unset").lower()
                    if override != "off":
                        try:
                            if record.file_kind == "video":
                                video_outcome = await byte_video_intake.ingest(session, attachment=record, video_bytes=data)
                                audio_bytes = None
                                # Org flag: `video_transcript_router` gates the video->audio demux
                                # (and the voice ingest it feeds). Off -> the visual pipeline above
                                # still runs; the video simply gets no transcript.
                                from .media_routes import _org_flag_enabled

                                if byte_video_transcript_router is not None and await _org_flag_enabled(session, int(record.org_id), "video_transcript_router_enabled"):
                                    demuxed = byte_video_transcript_router.demux_audio(data)
                                    audio_bytes = demuxed.wav_bytes if demuxed is not None else None
                                if audio_bytes:
                                    voice_outcome = await byte_voice_intake.ingest(session, attachment=record, audio_bytes=audio_bytes)
                                if video_outcome.ok:
                                    record.status = "ready"
                                    record.error_code = ""
                                    record.canonical_cipher = encrypt_text(
                                        json.dumps({"source": "byte_video_pipeline", "attachment_id": record.id})
                                    )
                                    record.last_used_at = datetime.now(UTC)
                                    await session.commit()
                                    return
                            else:
                                voice_outcome = await byte_voice_intake.ingest(session, attachment=record, audio_bytes=data)
                                if voice_outcome.ok:
                                    record.status = "ready"
                                    record.error_code = ""
                                    record.canonical_cipher = encrypt_text(
                                        json.dumps({"source": "byte_voice_pipeline", "attachment_id": record.id})
                                    )
                                    record.last_used_at = datetime.now(UTC)
                                    await session.commit()
                                    return
                        except Exception:
                            _LOG.exception(
                                "BYTE_MEDIA_PIPELINE_INGEST_FAILED attachment_id=%s file_kind=%s",
                                attachment_id,
                                record.file_kind,
                            )
                            await session.rollback()
                            voice_outcome = None

    loop = asyncio.get_running_loop()
    try:
        document = await loop.run_in_executor(None, transcribe_media, filename, data)
    except Exception:
        document = None
    async with SessionLocal() as session:
        record = await session.get(ByteAttachment, attachment_id)
        if record is None:
            return
        if document is not None and document.status == "ready":
            record.file_kind = document.file_kind
            record.status = "ready"
            record.error_code = ""
            record.canonical_cipher = encrypt_text(json.dumps(document.to_dict()))
            record.token_estimate = document.token_estimate
            record.section_count = len(document.sections)
        else:
            record.status = "failed"
            record.error_code = document.error_code if document is not None else "BYTE_ATTACHMENT_EXTRACT_FAILED"
        record.last_used_at = datetime.now(UTC)
        await session.commit()
    if document is not None and document.status == "ready":
        await _densify_background(attachment_id)


async def _image_background(attachment_id: str, data: bytes) -> None:
    """Index an image asynchronously: preflight + fingerprint + classify + OCR.

    Gated by `BYTE_MEDIA_PIPELINE_ENABLED` AND the org's `media_pipeline_override`
    (the same kill switch the voice/video paths use). Failures are logged but
    not surfaced — indexing is best-effort, the attachment row stays usable.
    """
    runtime = get_settings()
    if not runtime.media_pipeline_enabled:
        return
    try:
        from byte_image import intake as byte_image_intake
    except Exception:
        _LOG.exception("BYTE_IMAGE_INTAKE_IMPORT_FAILED attachment_id=%s", attachment_id)
        return
    async with SessionLocal() as session:
        record = await session.get(ByteAttachment, attachment_id)
        if record is None:
            return
        org = await session.get(Organization, record.org_id)
        if org is None:
            # Org was deleted -- skip image indexing entirely.
            return
        override = (getattr(org, "media_pipeline_override", "unset") or "unset").lower()
        if override == "off":
            return
        try:
            result = await byte_image_intake.ingest(session, attachment=record, image_bytes=data)
            await session.commit()
            if not getattr(result, "ok", False):
                _LOG.warning(
                    "BYTE_IMAGE_INTAKE_SKIPPED attachment_id=%s reason=%s",
                    attachment_id,
                    getattr(result, "skipped_reason", "unknown"),
                )
        except Exception:
            await session.rollback()
            _LOG.exception("BYTE_IMAGE_INTAKE_FAILED attachment_id=%s", attachment_id)


async def _video_index_background(attachment_id: str, data: bytes) -> None:
    """Extract keyframes, scenes, and chapters for a video attachment off the request path.

    Gated by `BYTE_MEDIA_PIPELINE_ENABLED` AND the org's `media_pipeline_override`
    (the same kill switch the voice/video paths use). Failures are logged but
    not surfaced -- indexing is best-effort, the attachment row stays usable.
    """
    runtime = get_settings()
    if not runtime.media_pipeline_enabled:
        return
    try:
        from byte_video import intake as byte_video_intake
    except Exception:
        _LOG.exception("BYTE_VIDEO_INTAKE_IMPORT_FAILED attachment_id=%s", attachment_id)
        return
    async with SessionLocal() as session:
        record = await session.get(ByteAttachment, attachment_id)
        if record is None:
            return
        org = await session.get(Organization, record.org_id)
        if org is None:
            # Org was deleted -- skip video indexing entirely.
            return
        override = (getattr(org, "media_pipeline_override", "unset") or "unset").lower()
        if override == "off":
            return
        try:
            result = await byte_video_intake.ingest(session, attachment=record, video_bytes=data)
            await session.commit()
            if not getattr(result, "ok", False):
                _LOG.warning(
                    "BYTE_VIDEO_INTAKE_SKIPPED attachment_id=%s reason=%s",
                    attachment_id,
                    getattr(result, "skipped_reason", "unknown"),
                )
        except Exception:
            await session.rollback()
            _LOG.exception("BYTE_VIDEO_INTAKE_FAILED attachment_id=%s", attachment_id)


async def _store_async_attachment(
    session: AsyncSession,
    existing: ByteAttachment | None,
    *,
    org_id: int,
    user_id: str,
    filename: str,
    mime_type: str,
    digest: str,
    data: bytes,
) -> ByteAttachment:
    """Record an audio/video upload as extracting and start background transcription."""
    record = existing or ByteAttachment(id=str(uuid4()), org_id=org_id, content_sha256=digest)
    record.user_id = user_id
    record.filename = filename[:260]
    record.mime_type = mime_type[:160]
    record.file_kind = detect_file_kind(filename, mime_type)
    record.size_bytes = len(data)
    record.status = "extracting"
    record.error_code = ""
    record.canonical_cipher = ""
    record.token_estimate = 0
    record.section_count = 0
    record.extractor_version = EXTRACTOR_VERSION
    record.dense_status = "pending"
    record.dense_version = ""
    if existing is None:
        session.add(record)
    await session.commit()
    _spawn_background(_transcribe_background(record.id, filename, data))
    if record.file_kind == "video":
        _spawn_background(_video_index_background(record.id, data))
    return record


async def _store_attachment(
    session: AsyncSession,
    *,
    org_id: int,
    user_id: str,
    filename: str,
    mime_type: str,
    data: bytes,
) -> ByteAttachment:
    """Store an upload, reusing the extraction if the same bytes already exist."""
    digest = content_sha256(data)
    existing = (
        await session.execute(
            select(ByteAttachment).where(
                ByteAttachment.org_id == org_id,
                ByteAttachment.content_sha256 == digest,
            )
        )
    ).scalar_one_or_none()
    if existing is not None and existing.status == "ready" and existing.extractor_version == EXTRACTOR_VERSION:
        existing.reuse_count += 1
        existing.last_used_at = datetime.now(UTC)
        await session.commit()
        if existing.dense_status != "ready" or existing.dense_version != DENSE_VERSION:
            _spawn_background(_densify_background(existing.id))
        # Retry image indexing if the first run never landed an artifact -- the
        # background task may have failed silently on a prior upload.
        if existing.file_kind == "image" and not getattr(existing, "image_artifact_id", 0):
            _spawn_background(_image_background(existing.id, data))
        return existing
    if detect_file_kind(filename, mime_type) in ASYNC_KINDS:
        return await _store_async_attachment(
            session, existing, org_id=org_id, user_id=user_id, filename=filename, mime_type=mime_type, digest=digest, data=data
        )
    document = extract(filename, data, mime_type)
    canonical_cipher = encrypt_text(json.dumps(document.to_dict())) if document.status == "ready" else ""
    if existing is not None:
        existing.filename = filename[:260]
        existing.mime_type = mime_type[:160]
        existing.file_kind = document.file_kind
        existing.status = document.status
        existing.error_code = document.error_code
        existing.canonical_cipher = canonical_cipher
        existing.token_estimate = document.token_estimate
        existing.section_count = len(document.sections)
        existing.extractor_version = EXTRACTOR_VERSION
        existing.dense_status = "pending"
        existing.dense_version = ""
        existing.last_used_at = datetime.now(UTC)
        await session.commit()
        if document.status == "ready":
            _spawn_background(_densify_background(existing.id))
            if existing.file_kind == "image":
                _spawn_background(_image_background(existing.id, data))
        return existing
    record = ByteAttachment(
        id=str(uuid4()),
        org_id=org_id,
        user_id=user_id,
        filename=filename[:260],
        mime_type=mime_type[:160],
        file_kind=document.file_kind,
        size_bytes=len(data),
        content_sha256=digest,
        status=document.status,
        error_code=document.error_code,
        canonical_cipher=canonical_cipher,
        token_estimate=document.token_estimate,
        section_count=len(document.sections),
        extractor_version=EXTRACTOR_VERSION,
    )
    session.add(record)
    await session.commit()
    if document.status == "ready":
        _spawn_background(_densify_background(record.id))
        if record.file_kind == "image":
            _spawn_background(_image_background(record.id, data))
    return record


def attachment_context_bundle(documents: list[CanonicalDocument], question: str) -> dict[str, Any]:
    """A small, serializable handle on the loaded attachments -- carried on
    request metadata so a later cascade can verify with a digest of every
    document without re-decrypting the DB rows."""
    digests = [digest for digest in (dense_to_prompt(document) for document in documents) if digest]
    return {
        "question": question,
        "doc_digest": "\n\n".join(digests).strip(),
        "kinds": [document.file_kind for document in documents],
    }


async def _load_documents(session: AsyncSession, attachment_ids: list[str] | None, org_id: int) -> list[CanonicalDocument]:
    ids = list(dict.fromkeys(attachment_ids or []))[:MAX_REQUEST_ATTACHMENTS]
    if not ids:
        return []
    rows = (
        await session.execute(
            select(ByteAttachment).where(
                ByteAttachment.org_id == org_id,
                ByteAttachment.id.in_(ids),
            )
        )
    ).scalars().all()
    by_id = {row.id: row for row in rows}
    documents: list[CanonicalDocument] = []
    for attachment_id in ids:
        record = by_id.get(attachment_id)
        if record is None or record.status != "ready" or not record.canonical_cipher:
            continue
        try:
            documents.append(canonical_from_dict(json.loads(decrypt_text(record.canonical_cipher))))
        except (ValueError, json.JSONDecodeError):
            continue
    return documents


def _inject_context(request: ChatRequest, context: str, extra_metadata: dict[str, Any]) -> ChatRequest:
    messages = [ByteMessage(role=message.role, content=message.content) for message in request.messages]
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].role == "user":
            messages[index] = ByteMessage(role="user", content=f"{context}\n\n{messages[index].content}")
            break
    else:
        messages.append(ByteMessage(role="user", content=context))
    update: dict[str, Any] = {"messages": messages}
    if extra_metadata:
        update["metadata"] = {**dict(request.metadata or {}), **extra_metadata}
    return request.model_copy(update=update)


def _vision_dim(question: str) -> int:
    length = len(question or "")
    if length < 80:
        return 640
    if length > 400:
        return 1024
    return 768


def _vision_images(documents: list[CanonicalDocument], *, question: str, full: bool) -> list[dict[str, str]]:
    """Collect image bytes for visual attachments; the byte path downscales per question."""
    images: list[dict[str, str]] = []
    for document in documents:
        if not document.image_b64 or not document.image_media_type:
            continue
        if full:
            images.append({"b64": document.image_b64, "media_type": document.image_media_type})
            continue
        try:
            resized, media_type = downscale_image(base64.b64decode(document.image_b64), _vision_dim(question))
            images.append({"b64": base64.b64encode(resized).decode("ascii"), "media_type": media_type})
        except Exception:
            images.append({"b64": document.image_b64, "media_type": document.image_media_type})
    return images


def _inject_dense_prefix(request: ChatRequest, dense_blocks: list[str]) -> ChatRequest:
    """Prepend the dense attachment blocks as a system message -- a stable,
    provider-cacheable prefix that does not change between questions."""
    if not dense_blocks:
        return request
    messages = [ByteMessage(role="system", content="\n\n".join(dense_blocks))]
    messages.extend(ByteMessage(role=message.role, content=message.content) for message in request.messages)
    return request.model_copy(update={"messages": messages})


async def _voice_route_metrics(session: AsyncSession, attachment_ids: list[str]) -> dict[str, Any]:
    """Return aggregated voice-route cost metrics for the given attachments."""
    if not attachment_ids:
        return {}
    rows = (
        await session.execute(
            select(ByteVoiceRouteDecision)
            .where(ByteVoiceRouteDecision.attachment_id.in_(attachment_ids))
            .order_by(ByteVoiceRouteDecision.created_at.desc())
        )
    ).scalars().all()
    if not rows:
        return {}
    seen: set[str] = set()
    total_delta = 0.0
    for row in rows:
        aid = str(row.attachment_id)
        if aid in seen:
            continue
        seen.add(aid)
        total_delta += float(row.cost_delta_usd or 0.0)
    if total_delta == 0.0:
        return {}
    return {"voice_single_model_cost_delta_usd": total_delta}


async def expand_request_attachments(session: AsyncSession, request: ChatRequest, org_id: int) -> ChatRequest:
    """Byte path: send each attachment's dense, cacheable representation as a
    stable prefix, escalating to raw sections only where the question needs them."""
    documents = await _load_documents(session, getattr(request, "attachment_ids", None), org_id)
    if not documents:
        return request
    question = ""
    for message in reversed(request.messages):
        if message.role == "user":
            question = message.content
            break
    dense_blocks: list[str] = []
    suffix_blocks: list[str] = []
    prefix_hashes: list[str] = []
    levels: list[str] = []
    full_tokens = 0
    distilled_tokens = 0
    for document in documents:
        plan = plan_dense(document, question)
        if plan.dense_prefix:
            dense_blocks.append(plan.dense_prefix)
            prefix_hashes.append(content_sha256(plan.dense_prefix.encode("utf-8")))
            if plan.escalation_text:
                suffix_blocks.append(plan.escalation_text)
            full_tokens += document.token_estimate
            distilled_tokens += plan.dense_tokens + plan.escalation_tokens
            levels.append(plan.level_used)
        else:
            result = distill(document, question)
            if result.prompt_text:
                suffix_blocks.append(result.prompt_text)
                full_tokens += result.full_tokens
                distilled_tokens += result.distilled_tokens
                levels.append("distill")
    if not dense_blocks and not suffix_blocks:
        return request
    extra_metadata: dict[str, Any] = {
        "byte_attachments": {
            "count": len(documents),
            "full_tokens": full_tokens,
            "distilled_tokens": distilled_tokens,
            "levels": levels,
        },
    }
    interaction = classify_interaction(question, documents)
    extra_metadata["byte_interaction"] = {
        "kind": interaction.kind,
        "anchor_strength": round(interaction.anchor_strength, 4),
        "doc_structure_score": round(interaction.doc_structure_score, 4),
    }
    extra_metadata["byte_attachment_bundle"] = attachment_context_bundle(documents, question)
    if prefix_hashes:
        extra_metadata["byte_dense_prefix_hash"] = content_sha256("".join(prefix_hashes).encode("utf-8"))
    images = _vision_images(documents, question=question, full=False)
    # Merge with any inline images already staged on the request (a /v1 request can
    # carry both an attached doc and a pasted image) so neither source is dropped.
    existing_vision = list((request.metadata or {}).get("byte_vision_images") or [])
    if images or existing_vision:
        extra_metadata["byte_vision_images"] = [*existing_vision, *images]
    av_ids = list(getattr(request, "attachment_ids", None) or [])
    if av_ids:
        av_metrics = await _voice_route_metrics(session, av_ids)
        if av_metrics:
            extra_metadata["av_request_metrics"] = av_metrics
    expanded = request
    if dense_blocks:
        expanded = _inject_dense_prefix(expanded, dense_blocks)
    if suffix_blocks:
        expanded = _inject_context(expanded, "\n\n".join(suffix_blocks), {})
    return expanded.model_copy(update={"metadata": {**dict(expanded.metadata or {}), **extra_metadata}})


async def expand_request_attachments_full(session: AsyncSession, request: ChatRequest, org_id: int) -> ChatRequest:
    """Direct compare lane: inject the complete attachment content, unoptimized."""
    documents = await _load_documents(session, getattr(request, "attachment_ids", None), org_id)
    if not documents:
        return request
    blocks = [text for text in (canonical_to_prompt(document) for document in documents) if text]
    if not blocks:
        return request
    images = _vision_images(documents, question="", full=True)
    extra_metadata: dict[str, Any] = {"byte_vision_images": images} if images else {}
    return _inject_context(request, "\n\n".join(blocks), extra_metadata)


def register_attachment_routes(app: FastAPI, require_api_key: Any) -> None:
    @app.post("/api/v1/attachments", response_model=AttachmentOut)
    async def upload_attachment(
        file: UploadFile,
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
    ) -> AttachmentOut:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="BYTE_ATTACHMENT_EMPTY")
        if len(data) > MAX_ATTACHMENT_BYTES:
            raise HTTPException(status_code=413, detail="BYTE_ATTACHMENT_TOO_LARGE")
        record = await _store_attachment(
            session,
            org_id=current.org_id,
            user_id=str(current.id),
            filename=file.filename or "file",
            mime_type=file.content_type or "",
            data=data,
        )
        return _attachment_out(record)

    @app.get("/api/v1/attachments")
    async def list_attachments(
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, list[AttachmentOut]]:
        rows = (
            await session.execute(
                select(ByteAttachment)
                .where(ByteAttachment.org_id == current.org_id)
                .order_by(ByteAttachment.created_at.desc())
                .limit(100)
            )
        ).scalars().all()
        return {"attachments": [_attachment_out(row) for row in rows]}

    @app.get("/api/v1/attachments/{attachment_id}", response_model=AttachmentOut)
    async def get_attachment(
        attachment_id: str,
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
    ) -> AttachmentOut:
        record = await session.get(ByteAttachment, attachment_id)
        if record is None or record.org_id != current.org_id:
            raise HTTPException(status_code=404, detail="BYTE_ATTACHMENT_NOT_FOUND")
        return _attachment_out(record)

    @app.delete("/api/v1/attachments/{attachment_id}")
    async def delete_attachment(
        attachment_id: str,
        current: CurrentUser = Depends(require_user),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, str]:
        record = await session.get(ByteAttachment, attachment_id)
        if record is None or record.org_id != current.org_id:
            raise HTTPException(status_code=404, detail="BYTE_ATTACHMENT_NOT_FOUND")
        await session.delete(record)
        await session.commit()
        return {"status": "deleted", "id": attachment_id}

    # ----- Client-key (/v1) attachment API -------------------------------------
    # Lets a Byte API key — i.e. a coding harness, SDK, or conversational client —
    # upload a doc/image/code file and then reference it via `attachment_ids` on a
    # /v1 chat request, getting the full attachment stack (densify, dense-prefix,
    # RAG budget, context distill, dependency context) per API. Org is the key's org,
    # so uploads dedupe and reuse across the dashboard and every client in the org.
    @app.post("/v1/attachments", response_model=AttachmentOut)
    async def upload_attachment_api(
        file: UploadFile,
        api_key: ByteClientKey = Depends(require_api_key),
        session: AsyncSession = Depends(get_session),
    ) -> AttachmentOut:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="BYTE_ATTACHMENT_EMPTY")
        if len(data) > MAX_ATTACHMENT_BYTES:
            raise HTTPException(status_code=413, detail="BYTE_ATTACHMENT_TOO_LARGE")
        record = await _store_attachment(
            session,
            org_id=api_key.org_id,
            user_id="",
            filename=file.filename or "file",
            mime_type=file.content_type or "",
            data=data,
        )
        return _attachment_out(record)

    @app.get("/v1/attachments")
    async def list_attachments_api(
        api_key: ByteClientKey = Depends(require_api_key),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, list[AttachmentOut]]:
        rows = (
            await session.execute(
                select(ByteAttachment)
                .where(ByteAttachment.org_id == api_key.org_id)
                .order_by(ByteAttachment.created_at.desc())
                .limit(100)
            )
        ).scalars().all()
        return {"attachments": [_attachment_out(row) for row in rows]}

    @app.get("/v1/attachments/{attachment_id}", response_model=AttachmentOut)
    async def get_attachment_api(
        attachment_id: str,
        api_key: ByteClientKey = Depends(require_api_key),
        session: AsyncSession = Depends(get_session),
    ) -> AttachmentOut:
        record = await session.get(ByteAttachment, attachment_id)
        if record is None or record.org_id != api_key.org_id:
            raise HTTPException(status_code=404, detail="BYTE_ATTACHMENT_NOT_FOUND")
        return _attachment_out(record)

    @app.delete("/v1/attachments/{attachment_id}")
    async def delete_attachment_api(
        attachment_id: str,
        api_key: ByteClientKey = Depends(require_api_key),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, str]:
        record = await session.get(ByteAttachment, attachment_id)
        if record is None or record.org_id != api_key.org_id:
            raise HTTPException(status_code=404, detail="BYTE_ATTACHMENT_NOT_FOUND")
        await session.delete(record)
        await session.commit()
        return {"status": "deleted", "id": attachment_id}
