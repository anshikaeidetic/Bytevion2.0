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
import re
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

_LOG = logging.getLogger("byte_api.attachments")

from byte_attachments.densify import densify
from byte_attachments.engine import (
    DENSE_VERSION,
    EXTRACTOR_VERSION,
    CanonicalDocument,
    DocumentSection,
    approx_tokens,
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
from .models import (
    ByteAttachment,
    ByteClientKey,
    ByteVideoChapter,
    ByteVoiceRouteDecision,
    ByteVoiceTranscript,
    Organization,
)
from .schemas import AttachmentOut, ByteMessage, ChatRequest

MAX_ATTACHMENT_BYTES = 50 * 1024 * 1024
MAX_REQUEST_ATTACHMENTS = 12
# Kinds whose extraction is too slow for the request path -- transcribed in the background.
ASYNC_KINDS = frozenset({"audio", "video"})
# Readiness poll cadence for await_attachments_ready (tests monkeypatch this down).
_READY_POLL_SECONDS = 0.25
# Statuses a poll can wait through; anything else (failed/unsupported/missing) is terminal.
_TRANSIENT_STATUSES = frozenset({"extracting"})
# Stub canonicals written by the org-routed media pipeline -- the real content lives in
# the persisted voice/video transcript rows and is resolved at load time.
_PIPELINE_STUB_SOURCES = frozenset({"byte_voice_pipeline", "byte_video_pipeline"})


class AttachmentNotReady(Exception):
    """A referenced attachment is missing, failed, or still extracting.

    Raised LOUDLY instead of silently answering without the document. Maps to
    HTTP 409 ``BYTE_ATTACHMENT_NOT_READY`` on non-streaming chat and to an SSE
    error event on streaming chat.
    """

    code = "BYTE_ATTACHMENT_NOT_READY"

    def __init__(self, ids: list[str], statuses: dict[str, str]):
        self.ids = list(ids)
        self.statuses = dict(statuses)
        detail = ", ".join(f"{aid}={self.statuses.get(aid, 'unknown')}" for aid in self.ids)
        super().__init__(f"{self.code}: {detail}")


@dataclass
class AttachmentReadiness:
    """Outcome of a successful readiness await: the READY rows, request-ordered."""

    rows: list[ByteAttachment] = field(default_factory=list)
    waited_ms: int = 0


async def await_attachments_ready(
    session: AsyncSession,
    attachment_ids: list[str] | None,
    org_id: int,
    *,
    timeout_s: float | None = None,
) -> AttachmentReadiness:
    """Wait (bounded) for every referenced attachment to be READY.

    Polls every ``_READY_POLL_SECONDS`` within ``timeout_s`` (default
    ``settings.attachment_ready_timeout_seconds``). A missing id or a
    terminally failed row raises :class:`AttachmentNotReady` immediately;
    rows still extracting at the deadline raise too. ``populate_existing``
    keeps re-polls honest against background commits from other sessions.
    """
    ids = list(dict.fromkeys(attachment_ids or []))[:MAX_REQUEST_ATTACHMENTS]
    if not ids:
        return AttachmentReadiness([], 0)
    budget = get_settings().attachment_ready_timeout_seconds if timeout_s is None else float(timeout_s)
    started = time.monotonic()
    while True:
        rows = (
            await session.execute(
                select(ByteAttachment)
                .where(
                    ByteAttachment.org_id == org_id,
                    ByteAttachment.id.in_(ids),
                )
                .execution_options(populate_existing=True)
            )
        ).scalars().all()
        by_id = {row.id: row for row in rows}
        statuses = {aid: (by_id[aid].status or "unknown") if aid in by_id else "missing" for aid in ids}
        terminal = [aid for aid, status in statuses.items() if status != "ready" and status not in _TRANSIENT_STATUSES]
        if terminal:
            raise AttachmentNotReady(terminal, {aid: statuses[aid] for aid in terminal})
        pending = [aid for aid, status in statuses.items() if status != "ready"]
        if not pending:
            return AttachmentReadiness([by_id[aid] for aid in ids], int((time.monotonic() - started) * 1000))
        if time.monotonic() - started >= budget:
            raise AttachmentNotReady(pending, {aid: statuses[aid] for aid in pending})
        await asyncio.sleep(_READY_POLL_SECONDS)

# Strong refs so fire-and-forget background tasks aren't garbage-collected mid-run.
_BACKGROUND_TASKS: set[asyncio.Task[Any]] = set()

# Attachment ids with an image-index pass in flight on this worker. A duplicate
# upload of the same bytes lands on the dedup branch and would otherwise spawn a
# second concurrent ingest, racing the artifact/fingerprint unique constraints.
_IMAGE_INDEX_INFLIGHT: set[str] = set()


def _spawn_background(coro: Any) -> None:
    task = asyncio.create_task(coro)
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)


def _spawn_image_index_once(attachment_id: str, data: bytes) -> None:
    """Spawn _image_background unless one is already running for this attachment
    on this worker (cheap same-process dedup; ingest itself stays idempotent)."""
    if attachment_id in _IMAGE_INDEX_INFLIGHT:
        return
    _IMAGE_INDEX_INFLIGHT.add(attachment_id)

    async def _guarded() -> None:
        try:
            await _image_background(attachment_id, data)
        finally:
            _IMAGE_INDEX_INFLIGHT.discard(attachment_id)

    coro = _guarded()
    try:
        _spawn_background(coro)
    except Exception:
        # Scheduling failed -> the coro's finally never runs; clear the marker
        # ourselves so the attachment isn't stuck "in flight" forever.
        coro.close()
        _IMAGE_INDEX_INFLIGHT.discard(attachment_id)
        raise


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
            # The fresh canonical is the new truth: stamp the pipeline version and reset
            # the dense view so the copy-on-write refresh path re-densifies the new text.
            record.extractor_version = EXTRACTOR_VERSION
            record.dense_status = "pending"
            record.dense_version = ""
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
    """Record an audio/video upload as extracting and start background transcription.

    Copy-on-write refresh: when the existing row is already READY with a usable
    canonical, its status and canonical are NOT zeroed up front -- the row keeps
    serving the old content while the background run re-transcribes, and the
    fresh canonical (or a failed status) lands only on completion. Only a row
    with nothing servable is flipped to ``extracting`` immediately.
    """
    record = existing or ByteAttachment(id=str(uuid4()), org_id=org_id, content_sha256=digest)
    refresh_in_place = existing is not None and existing.status == "ready" and bool(existing.canonical_cipher)
    record.user_id = user_id
    record.filename = filename[:260]
    record.mime_type = mime_type[:160]
    record.file_kind = detect_file_kind(filename, mime_type)
    record.size_bytes = len(data)
    if not refresh_in_place:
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
    # One owner for the video scene/keyframe/chapter index. When the new pipeline is
    # on, _transcribe_background already runs byte_video_intake.ingest (which DELETEs
    # then re-INSERTs the derived rows); spawning _video_index_background too would
    # ingest the same attachment twice on separate sessions and race the unique
    # constraints. Only run the standalone indexer on the legacy path (pipeline off).
    if record.file_kind == "video" and not get_settings().media_pipeline_enabled:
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
            _spawn_image_index_once(existing.id, data)
        return existing
    if detect_file_kind(filename, mime_type) in ASYNC_KINDS:
        return await _store_async_attachment(
            session, existing, org_id=org_id, user_id=user_id, filename=filename, mime_type=mime_type, digest=digest, data=data
        )
    # extract() is CPU-bound (PDF/docx/OCR parsing) -- run it off the event loop so a
    # large upload never stalls every other in-flight request on this worker.
    loop = asyncio.get_running_loop()
    document = await loop.run_in_executor(None, extract, filename, data, mime_type)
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
                _spawn_image_index_once(existing.id, data)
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
            _spawn_image_index_once(record.id, data)
    return record


def attachment_context_bundle(documents: list[CanonicalDocument], question: str) -> dict[str, Any]:
    """A small, serializable handle on the loaded attachments -- carried on
    request metadata so a later cascade can detect document-grounded requests.

    Carries a content DIGEST (sha256 + token count), never the raw document
    text: request metadata is logged, cached, and replayed, and the dense text
    must not leak through those channels. A consumer that needs the text
    re-derives it from the encrypted rows via ``attachment_dense_digest``.
    """
    digests = [digest for digest in (dense_to_prompt(document) for document in documents) if digest]
    joined = "\n\n".join(digests).strip()
    return {
        "question": question,
        "doc_sha256": content_sha256(joined.encode("utf-8")) if joined else "",
        "doc_tokens": approx_tokens(joined),
        "kinds": [document.file_kind for document in documents],
    }


async def attachment_dense_digest(session: AsyncSession, attachment_ids: list[str] | None, org_id: int) -> str:
    """Re-derive the dense digest TEXT from the encrypted attachment rows.

    The metadata bundle deliberately carries only ``doc_sha256``/``doc_tokens``;
    a consumer that genuinely needs the text (the speculative-cascade oracle)
    decrypts it at the point of use instead of riding it through metadata.
    """
    documents = await _load_documents(session, attachment_ids, org_id)
    return "\n\n".join(digest for digest in (dense_to_prompt(document) for document in documents) if digest).strip()


async def resolve_media_canonical(session: AsyncSession, record: ByteAttachment) -> CanonicalDocument | None:
    """Resolve a media-pipeline STUB canonical into a real canonical document.

    The org-routed voice/video pipeline persists ``{"source": "byte_voice_pipeline"}``
    as the row's canonical and keeps the actual content in the transcript tables.
    Build a canonical document from the newest persisted transcript (plus video
    chapter summaries when present) so chat expansion sees the real words instead
    of an empty document. Returns None when nothing is resolvable -- the caller
    treats that as non-ready.
    """
    sections: list[DocumentSection] = []
    transcript = (
        await session.execute(
            select(ByteVoiceTranscript)
            .where(
                ByteVoiceTranscript.org_id == record.org_id,
                ByteVoiceTranscript.attachment_id == record.id,
            )
            .order_by(ByteVoiceTranscript.transcript_version.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
    if transcript is not None and transcript.transcript_text_cipher:
        try:
            text = decrypt_text(transcript.transcript_text_cipher).strip()
        except ValueError:
            text = ""
        if text:
            sections.append(DocumentSection("s0", "transcript", "Transcript", text, approx_tokens(text)))
    if record.file_kind == "video":
        chapters = (
            await session.execute(
                select(ByteVideoChapter)
                .where(ByteVideoChapter.attachment_id == record.id)
                .order_by(ByteVideoChapter.ordinal)
            )
        ).scalars().all()
        for chapter in chapters:
            summary = ""
            if chapter.summary_cipher:
                try:
                    summary = decrypt_text(chapter.summary_cipher).strip()
                except ValueError:
                    summary = ""
            if summary:
                title = chapter.title.strip() or f"Chapter {chapter.ordinal + 1}"
                sections.append(
                    DocumentSection(f"c{chapter.ordinal}", "chapter", title, summary, approx_tokens(summary))
                )
    if not sections:
        return None
    return CanonicalDocument(
        file_kind=record.file_kind or "audio",
        filename=record.filename or "media",
        status="ready",
        sections=sections,
        token_estimate=sum(section.token_estimate for section in sections),
        extractor="byte_media_pipeline",
    )


async def _load_document_rows(
    session: AsyncSession,
    attachment_ids: list[str] | None,
    org_id: int,
    *,
    strict: bool = False,
) -> list[tuple[ByteAttachment, CanonicalDocument]]:
    """Load (row, canonical document) pairs for the referenced attachments.

    Default mode silently skips rows that are missing, non-ready, or
    undecryptable (the legacy behaviour). ``strict=True`` raises
    :class:`AttachmentNotReady` instead, so a chat request can never quietly
    answer without a document it referenced.
    """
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
    pairs: list[tuple[ByteAttachment, CanonicalDocument]] = []
    for attachment_id in ids:
        record = by_id.get(attachment_id)
        if record is None or record.status != "ready" or not record.canonical_cipher:
            if strict:
                if record is None:
                    status = "missing"
                elif record.status != "ready":
                    status = record.status or "unknown"
                else:
                    status = "empty_canonical"
                raise AttachmentNotReady([attachment_id], {attachment_id: status})
            continue
        try:
            payload = json.loads(decrypt_text(record.canonical_cipher))
        except (ValueError, json.JSONDecodeError):
            if strict:
                raise AttachmentNotReady([attachment_id], {attachment_id: "undecryptable"})
            continue
        if isinstance(payload, dict) and str(payload.get("source") or "") in _PIPELINE_STUB_SOURCES:
            document = await resolve_media_canonical(session, record)
            if document is None:
                if strict:
                    raise AttachmentNotReady([attachment_id], {attachment_id: "transcript_missing"})
                continue
        else:
            document = canonical_from_dict(payload)
        pairs.append((record, document))
    return pairs


async def _load_documents(
    session: AsyncSession,
    attachment_ids: list[str] | None,
    org_id: int,
    *,
    strict: bool = False,
) -> list[CanonicalDocument]:
    return [document for _, document in await _load_document_rows(session, attachment_ids, org_id, strict=strict)]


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
    # Informational ONLY: the delta was booked ONCE at ingest on the route-decision
    # row. Emitting it under voice_single_model_cost_delta_usd would re-book the
    # same savings into every chat request that references the attachment.
    return {"voice_route_cost_delta_usd": total_delta, "booked": False}


def _attachment_identity(rows: list[ByteAttachment]) -> str:
    """Stable identity for the SET of documents on a request: the sha256 of the
    sorted content hashes. Mixed into cache/replay keys so the same words with a
    different document never collide -- even when expansion produced no text."""
    return content_sha256("\n".join(sorted(row.content_sha256 or "" for row in rows)).encode("utf-8"))


def _attachment_used_stamp(
    record: ByteAttachment, document: CanonicalDocument, *, level: str, delivered_tokens: int
) -> dict[str, Any]:
    return {
        "id": record.id,
        "sha256": record.content_sha256,
        "filename": record.filename,
        "full_tokens": int(document.token_estimate),
        "delivered_tokens": int(delivered_tokens),
        "level": level,
    }


# Inlined-attachment detection: harnesses paste file bodies straight into the user turn (no
# attachment_ids handle). Only blocks above this floor are treated as attachments so short snippets
# are never touched.
_INLINE_MIN_TOKENS = 400
_FENCE_RE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
_DATA_URI_RE = re.compile(r"data:[\w.+-]+/[\w.+-]+;base64,[A-Za-z0-9+/=\s]{200,}")


def _detect_inlined_attachments(text: str) -> list[tuple[str, str]]:
    """Conservative (kind, body) blocks inside a user turn: large fenced code blocks, base64 data
    URIs, and a large pasted body when the whole turn clears the floor. Size-gated by token count."""
    if not isinstance(text, str) or not text.strip():
        return []
    found: list[tuple[str, str]] = []
    for match in _FENCE_RE.finditer(text):
        body = match.group(1)
        if approx_tokens(body) >= _INLINE_MIN_TOKENS:
            found.append(("code", body))
    for match in _DATA_URI_RE.finditer(text):
        body = match.group(0)
        if approx_tokens(body) >= _INLINE_MIN_TOKENS:
            found.append(("binary", body))
    if not found and approx_tokens(text) >= _INLINE_MIN_TOKENS:
        found.append(("text", text))
    return found


def _inline_document(kind: str, body: str) -> CanonicalDocument:
    """Build a CanonicalDocument from a pasted block; split on blank lines so the optimizer has
    sections to select from."""
    chunks = [chunk.strip() for chunk in re.split(r"\n\s*\n", body) if chunk.strip()] or [body]
    sections = [
        DocumentSection(section_id=f"s{index}", kind="text", title=f"block {index}", text=chunk, token_estimate=approx_tokens(chunk))
        for index, chunk in enumerate(chunks)
    ]
    return CanonicalDocument(
        file_kind=kind,
        filename="inline",
        status="ready",
        sections=sections,
        token_estimate=sum(section.token_estimate for section in sections),
    )


def _distill_inlined(text: str, question: str) -> tuple[int, int]:
    """Distill any inlined attachment blocks in ``text``; returns (full_tokens, distilled_tokens)
    accumulated only over blocks that produced a real reduction (honest: never books a non-reduction)."""
    full = 0
    distilled = 0
    for kind, body in _detect_inlined_attachments(text):
        document = _inline_document(kind, body)
        result = distill(document, question)
        if not result.prompt_text:
            continue
        if result.distilled_tokens >= result.full_tokens:
            continue  # only a real reduction is booked
        full += result.full_tokens
        distilled += result.distilled_tokens
    return full, distilled


def _stamp_inlined_attachments(request: ChatRequest) -> ChatRequest:
    """No attachment_ids handle: detect inlined attachment content in the latest user turn and stamp
    the full/distilled basis services.py prices via the would-have-paid baseline. Non-destructive:
    messages are untouched; only metadata is added when a real reduction exists."""
    question = ""
    body_text = ""
    for message in reversed(request.messages):
        if message.role == "user":
            question = message.content
            body_text = message.content
            break
    if not body_text:
        return request
    full_tokens, distilled_tokens = _distill_inlined(body_text, question)
    if full_tokens <= 0 or distilled_tokens >= full_tokens:
        return request
    extra_metadata: dict[str, Any] = {
        "byte_attachments": {
            "count": 1,
            "full_tokens": full_tokens,
            "distilled_tokens": distilled_tokens,
            "levels": ["inline_distill"],
        },
    }
    return request.model_copy(update={"metadata": {**dict(request.metadata or {}), **extra_metadata}})


async def expand_request_attachments(session: AsyncSession, request: ChatRequest, org_id: int) -> ChatRequest:
    """Byte path: send each attachment's dense, cacheable representation as a
    stable prefix, escalating to raw sections only where the question needs them.

    Loud by construction: referenced attachments are awaited to readiness and
    loaded strictly (a missing/failed/extracting row raises AttachmentNotReady),
    and the request is stamped with ``byte_attachments_used`` +
    ``byte_attachment_identity`` even when expansion injected nothing.
    """
    attachment_ids = list(getattr(request, "attachment_ids", None) or [])
    if not attachment_ids:
        return _stamp_inlined_attachments(request)
    await await_attachments_ready(session, attachment_ids, org_id)
    pairs = await _load_document_rows(session, attachment_ids, org_id, strict=True)
    if not pairs:
        return request
    documents = [document for _, document in pairs]
    question = ""
    for message in reversed(request.messages):
        if message.role == "user":
            question = message.content
            break
    dense_blocks: list[str] = []
    suffix_blocks: list[str] = []
    prefix_hashes: list[str] = []
    levels: list[str] = []
    attachments_used: list[dict[str, Any]] = []
    full_tokens = 0
    distilled_tokens = 0
    for record, document in pairs:
        plan = plan_dense(document, question)
        if plan.dense_prefix:
            dense_blocks.append(plan.dense_prefix)
            prefix_hashes.append(content_sha256(plan.dense_prefix.encode("utf-8")))
            if plan.escalation_text:
                suffix_blocks.append(plan.escalation_text)
            full_tokens += document.token_estimate
            distilled_tokens += plan.dense_tokens + plan.escalation_tokens
            levels.append(plan.level_used)
            attachments_used.append(
                _attachment_used_stamp(record, document, level=plan.level_used, delivered_tokens=plan.dense_tokens + plan.escalation_tokens)
            )
        else:
            result = distill(document, question)
            if result.prompt_text:
                suffix_blocks.append(result.prompt_text)
                full_tokens += result.full_tokens
                distilled_tokens += result.distilled_tokens
                levels.append("distill")
                attachments_used.append(
                    _attachment_used_stamp(record, document, level="distill", delivered_tokens=result.distilled_tokens)
                )
            else:
                attachments_used.append(_attachment_used_stamp(record, document, level="none", delivered_tokens=0))
    extra_metadata: dict[str, Any] = {
        "byte_attachments": {
            "count": len(documents),
            "full_tokens": full_tokens,
            "distilled_tokens": distilled_tokens,
            "levels": levels,
        },
        "byte_attachments_used": attachments_used,
        "byte_attachment_identity": _attachment_identity([record for record, _ in pairs]),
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
    av_metrics: dict[str, Any] = {}
    if av_ids:
        av_metrics = dict(await _voice_route_metrics(session, av_ids))
    # The attachment token reduction is priced by services.py off the byte_attachments
    # {full_tokens,distilled_tokens} basis above (would-have-paid baseline), never a separate
    # av_request_metrics delta -- folding one here would double-count against compression.
    if av_metrics:
        extra_metadata["av_request_metrics"] = av_metrics
    expanded = request
    if dense_blocks:
        expanded = _inject_dense_prefix(expanded, dense_blocks)
    if suffix_blocks:
        expanded = _inject_context(expanded, "\n\n".join(suffix_blocks), {})
    return expanded.model_copy(update={"metadata": {**dict(expanded.metadata or {}), **extra_metadata}})


async def expand_request_attachments_full(session: AsyncSession, request: ChatRequest, org_id: int) -> ChatRequest:
    """Direct compare lane: inject the complete attachment content, unoptimized.

    Same readiness/strictness contract as the byte expander, and the same
    ``byte_attachments_used`` / ``byte_attachment_identity`` stamps -- so a
    compare pair can prove which documents each lane actually saw.
    """
    attachment_ids = list(getattr(request, "attachment_ids", None) or [])
    if not attachment_ids:
        return request
    await await_attachments_ready(session, attachment_ids, org_id)
    pairs = await _load_document_rows(session, attachment_ids, org_id, strict=True)
    if not pairs:
        return request
    documents = [document for _, document in pairs]
    blocks: list[str] = []
    attachments_used: list[dict[str, Any]] = []
    for record, document in pairs:
        text = canonical_to_prompt(document)
        if text:
            blocks.append(text)
        attachments_used.append(
            _attachment_used_stamp(record, document, level="full" if text else "none", delivered_tokens=approx_tokens(text))
        )
    images = _vision_images(documents, question="", full=True)
    extra_metadata: dict[str, Any] = {
        "byte_attachments_used": attachments_used,
        "byte_attachment_identity": _attachment_identity([record for record, _ in pairs]),
    }
    if images:
        extra_metadata["byte_vision_images"] = images
    if not blocks:
        return request.model_copy(update={"metadata": {**dict(request.metadata or {}), **extra_metadata}})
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
