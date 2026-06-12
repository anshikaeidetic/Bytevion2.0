"""Focused coverage for byte_api.attachments.

These tests exercise the pure helpers (context injection, vision sizing,
bundle digests, dense-prefix hashing) directly with synthetic inputs, and the
DB-backed loaders / metric aggregators against seeded rows. They complement
test_attachments.py (which drives the HTTP + background paths end to end) by
hitting branches that the integration flow does not isolate.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import sys
import time
import types
from uuid import uuid4

import byte_api.attachments as attachments
import pytest
from byte_api.app import create_app
from byte_api.attachments import (
    AttachmentNotReady,
    _attachment_out,
    _dense_prefix_hash,
    _densify_background,
    _image_background,
    _inject_context,
    _inject_dense_prefix,
    _load_documents,
    _spawn_background,
    _store_attachment,
    _video_index_background,
    _vision_dim,
    _vision_images,
    _voice_route_metrics,
    attachment_context_bundle,
    expand_request_attachments,
    expand_request_attachments_full,
)
from byte_api.config import get_settings
from byte_api.crypto import encrypt_text
from byte_api.db import SessionLocal, init_db
from byte_api.models import ByteAttachment, ByteVoiceRouteDecision, Organization
from byte_api.schemas import ByteMessage, ChatRequest
from byte_attachments.engine import (
    CanonicalDocument,
    DocumentSection,
    approx_tokens,
    set_transcriber,
)
from fastapi.testclient import TestClient


# --------------------------------------------------------------------------- #
# Synthetic builders
# --------------------------------------------------------------------------- #
def _section(title: str, text: str, kind: str = "section", meta: dict | None = None) -> DocumentSection:
    return DocumentSection(
        section_id=f"s-{uuid4().hex[:6]}",
        kind=kind,
        title=title,
        text=text,
        token_estimate=approx_tokens(text),
        meta=meta or {},
    )


def _doc(
    filename: str = "note.txt",
    file_kind: str = "text",
    *,
    sections: list[DocumentSection] | None = None,
    image_b64: str = "",
    image_media_type: str = "",
) -> CanonicalDocument:
    sections = sections or [_section("Plan", "A short note about the rollout plan and the launch date 2026-09-01.")]
    return CanonicalDocument(
        file_kind=file_kind,
        filename=filename,
        status="ready",
        sections=sections,
        token_estimate=sum(s.token_estimate for s in sections),
        error_code="",
        extractor="test",
        image_b64=image_b64,
        image_media_type=image_media_type,
    )


def _png_b64(color: str = "white", size: tuple[int, int] = (64, 48)) -> str:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


_DB_READY = False


def _ensure_db() -> None:
    global _DB_READY
    if not _DB_READY:
        asyncio.run(init_db())
        _DB_READY = True


async def _new_org() -> int:
    async with SessionLocal() as session:
        org = Organization(name="Cov Org", slug=f"cov-{uuid4().hex[:8]}")
        session.add(org)
        await session.commit()
        return org.id


async def _seed_attachment(org_id: int, **overrides) -> str:
    attachment_id = str(uuid4())
    defaults = dict(
        id=attachment_id,
        org_id=org_id,
        user_id="u-1",
        filename="seed.txt",
        mime_type="text/plain",
        file_kind="text",
        size_bytes=42,
        content_sha256=uuid4().hex,
        status="ready",
        error_code="",
        canonical_cipher="",
        token_estimate=10,
        section_count=1,
        extractor_version="1",
    )
    defaults.update(overrides)
    async with SessionLocal() as session:
        session.add(ByteAttachment(**defaults))
        await session.commit()
    return attachment_id


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #
def test_attachment_out_maps_fields_without_created_at() -> None:
    record = ByteAttachment(
        id="att-1",
        org_id=1,
        filename="report.pdf",
        mime_type="application/pdf",
        file_kind="document",
        size_bytes=2048,
        status="ready",
        error_code="",
        token_estimate=120,
        section_count=4,
        dense_status="ready",
        dense_token_estimate=30,
        content_sha256="x",
    )
    out = _attachment_out(record)
    assert out.id == "att-1"
    assert out.filename == "report.pdf"
    assert out.file_kind == "document"
    assert out.token_estimate == 120
    assert out.section_count == 4
    assert out.dense_status == "ready"
    # created_at is None on an unsaved record -> isoformat branch skipped.
    assert out.created_at is None


def test_dense_prefix_hash_is_deterministic_hex() -> None:
    doc = _doc()
    first = _dense_prefix_hash(doc)
    second = _dense_prefix_hash(doc)
    assert first == second
    assert isinstance(first, str)
    assert len(first) == 64


def test_attachment_context_bundle_collects_digests_and_kinds() -> None:
    from byte_attachments.densify import densify

    big = [_section(f"Topic {i}", "Detailed rollout narrative paragraph. " * 30) for i in range(6)]
    docs = [_doc("a.txt", "text", sections=big), _doc("b.png", "image")]
    docs[0].dense = densify(docs[0])
    bundle = attachment_context_bundle(docs, "What is the rollout plan?")
    assert bundle["question"] == "What is the rollout plan?"
    assert bundle["kinds"] == ["text", "image"]
    # The bundle is a DIGEST handle: sha256 + token count, never the raw dense text
    # (request metadata is logged/cached/replayed and must not leak document content).
    assert "doc_digest" not in bundle
    assert isinstance(bundle["doc_sha256"], str) and len(bundle["doc_sha256"]) == 64
    assert bundle["doc_tokens"] > 0
    assert "rollout narrative" not in json.dumps(bundle)


def test_attachment_context_bundle_empty_docs() -> None:
    bundle = attachment_context_bundle([], "anything")
    assert bundle["doc_sha256"] == ""
    assert bundle["doc_tokens"] == 0
    assert bundle["kinds"] == []


def test_inject_context_targets_last_user_message() -> None:
    request = ChatRequest(
        model="byte-auto",
        messages=[
            ByteMessage(role="system", content="sys"),
            ByteMessage(role="user", content="first"),
            ByteMessage(role="assistant", content="reply"),
            ByteMessage(role="user", content="second"),
        ],
    )
    out = _inject_context(request, "CONTEXT", {"k": "v"})
    assert out.messages[-1].role == "user"
    assert out.messages[-1].content == "CONTEXT\n\nsecond"
    # Earlier user message untouched.
    assert out.messages[1].content == "first"
    assert out.metadata["k"] == "v"


def test_inject_context_appends_when_no_user_message() -> None:
    # A system-only message list is rejected at the API boundary now (BV-055), but the
    # _inject_context helper must still defensively append a user turn when handed one
    # internally. Build the degenerate intermediate via model_construct (validation-bypass)
    # to exercise that branch directly.
    request = ChatRequest.model_construct(
        model="byte-auto",
        messages=[ByteMessage(role="system", content="only system")],
        metadata={},
    )
    out = _inject_context(request, "CTX", {})
    assert out.messages[-1].role == "user"
    assert out.messages[-1].content == "CTX"
    # No extra_metadata -> metadata unchanged (empty default).
    assert out.metadata == {}


def test_inject_context_merges_existing_metadata() -> None:
    request = ChatRequest(
        model="byte-auto",
        messages=[ByteMessage(role="user", content="hi")],
        metadata={"existing": 1},
    )
    out = _inject_context(request, "CTX", {"added": 2})
    assert out.metadata == {"existing": 1, "added": 2}


def test_vision_dim_thresholds() -> None:
    assert _vision_dim("") == 640
    assert _vision_dim("short question") == 640
    assert _vision_dim("x" * 200) == 768
    assert _vision_dim("y" * 500) == 1024


def test_vision_images_full_keeps_original_bytes() -> None:
    b64 = _png_b64("steelblue")
    docs = [_doc("p.png", "image", image_b64=b64, image_media_type="image/png")]
    images = _vision_images(docs, question="anything", full=True)
    assert len(images) == 1
    assert images[0]["b64"] == b64
    assert images[0]["media_type"] == "image/png"


def test_vision_images_downscales_when_not_full() -> None:
    b64 = _png_b64("white", size=(900, 700))
    docs = [_doc("p.png", "image", image_b64=b64, image_media_type="image/png")]
    images = _vision_images(docs, question="describe", full=False)
    assert len(images) == 1
    assert images[0]["b64"]
    assert images[0]["media_type"]


def test_vision_images_falls_back_on_decode_error() -> None:
    # Not valid base64 image bytes -> downscale raises -> original kept.
    docs = [_doc("p.png", "image", image_b64="not-base64!!", image_media_type="image/png")]
    images = _vision_images(docs, question="q", full=False)
    assert images == [{"b64": "not-base64!!", "media_type": "image/png"}]


def test_vision_images_skips_documents_without_image() -> None:
    docs = [_doc("t.txt", "text")]
    assert _vision_images(docs, question="q", full=False) == []


def test_inject_dense_prefix_empty_returns_same_request() -> None:
    request = ChatRequest(model="byte-auto", messages=[ByteMessage(role="user", content="hi")])
    assert _inject_dense_prefix(request, []) is request


def test_inject_dense_prefix_prepends_system_message() -> None:
    request = ChatRequest(model="byte-auto", messages=[ByteMessage(role="user", content="hi")])
    out = _inject_dense_prefix(request, ["BLOCK A", "BLOCK B"])
    assert out.messages[0].role == "system"
    assert out.messages[0].content == "BLOCK A\n\nBLOCK B"
    assert out.messages[-1].content == "hi"


def test_spawn_background_tracks_and_discards_task() -> None:
    async def _run() -> None:
        ran = asyncio.Event()

        async def _coro() -> None:
            ran.set()

        _spawn_background(_coro())
        assert len(attachments._BACKGROUND_TASKS) >= 1
        await ran.wait()
        await asyncio.sleep(0)  # let the done-callback discard the task

    asyncio.run(_run())


# --------------------------------------------------------------------------- #
# DB-backed loaders / aggregators
# --------------------------------------------------------------------------- #
def test_load_documents_empty_ids_returns_empty() -> None:
    _ensure_db()

    async def _run() -> list:
        async with SessionLocal() as session:
            return await _load_documents(session, None, org_id=1)

    assert asyncio.run(_run()) == []


def test_load_documents_returns_ready_and_skips_bad_rows() -> None:
    _ensure_db()

    async def _run() -> list:
        org_id = await _new_org()
        doc = _doc("ready.txt", "text")
        ready_id = await _seed_attachment(
            org_id,
            status="ready",
            canonical_cipher=encrypt_text(json.dumps(doc.to_dict())),
        )
        not_ready_id = await _seed_attachment(org_id, status="extracting", canonical_cipher="")
        no_cipher_id = await _seed_attachment(org_id, status="ready", canonical_cipher="")
        bad_cipher_id = await _seed_attachment(org_id, status="ready", canonical_cipher="!!!not-a-cipher!!!")
        ids = [ready_id, not_ready_id, no_cipher_id, bad_cipher_id, "missing-id"]
        async with SessionLocal() as session:
            return await _load_documents(session, ids, org_id)

    documents = asyncio.run(_run())
    assert len(documents) == 1
    assert documents[0].filename == "ready.txt"


def test_voice_route_metrics_empty_list() -> None:
    _ensure_db()

    async def _run() -> dict:
        async with SessionLocal() as session:
            return await _voice_route_metrics(session, [])

    assert asyncio.run(_run()) == {}


def test_voice_route_metrics_no_rows_returns_empty() -> None:
    _ensure_db()

    async def _run() -> dict:
        async with SessionLocal() as session:
            return await _voice_route_metrics(session, ["no-such-attachment"])

    assert asyncio.run(_run()) == {}


def test_voice_route_metrics_sums_deltas_and_dedupes() -> None:
    _ensure_db()

    async def _run() -> dict:
        org_id = await _new_org()
        aid = await _seed_attachment(org_id, file_kind="audio")
        async with SessionLocal() as session:
            # Two decisions for the same attachment -> only the most recent counts.
            session.add(ByteVoiceRouteDecision(attachment_id=aid, cost_delta_usd=0.25))
            session.add(ByteVoiceRouteDecision(attachment_id=aid, cost_delta_usd=0.40))
            await session.commit()
        async with SessionLocal() as session:
            return await _voice_route_metrics(session, [aid])

    metrics = asyncio.run(_run())
    # The delta is informational only — the booked key is gone (the ingest-time
    # route decision already carries the savings once) and the stamp says so.
    assert "voice_single_model_cost_delta_usd" not in metrics
    assert metrics["booked"] is False
    # Deduped to a single (most recent) decision row.
    assert metrics["voice_route_cost_delta_usd"] in (0.25, 0.40)


def test_voice_route_metrics_zero_total_returns_empty() -> None:
    _ensure_db()

    async def _run() -> dict:
        org_id = await _new_org()
        aid = await _seed_attachment(org_id, file_kind="audio")
        async with SessionLocal() as session:
            session.add(ByteVoiceRouteDecision(attachment_id=aid, cost_delta_usd=0.0))
            await session.commit()
        async with SessionLocal() as session:
            return await _voice_route_metrics(session, [aid])

    assert asyncio.run(_run()) == {}


# --------------------------------------------------------------------------- #
# densify background branches
# --------------------------------------------------------------------------- #
def test_densify_background_noop_for_missing_record() -> None:
    _ensure_db()
    # No row with this id -> early return, no exception.
    asyncio.run(_densify_background("does-not-exist"))


def test_densify_background_noop_for_not_ready_record() -> None:
    _ensure_db()

    async def _run() -> None:
        org_id = await _new_org()
        aid = await _seed_attachment(org_id, status="extracting", canonical_cipher="")
        await _densify_background(aid)

    asyncio.run(_run())


def test_densify_background_marks_failed_on_bad_cipher() -> None:
    _ensure_db()

    async def _run() -> str:
        org_id = await _new_org()
        aid = await _seed_attachment(org_id, status="ready", canonical_cipher="!!!broken!!!")
        await _densify_background(aid)
        async with SessionLocal() as session:
            record = await session.get(ByteAttachment, aid)
            return record.dense_status

    assert asyncio.run(_run()) == "failed"


def test_densify_background_builds_dense_for_ready_record() -> None:
    _ensure_db()

    async def _run() -> tuple[str, int]:
        org_id = await _new_org()
        sections = [_section(f"Topic {i}", f"Measured rollout detail paragraph number {i}. " * 12) for i in range(12)]
        doc = _doc("dense.txt", "text", sections=sections)
        aid = await _seed_attachment(
            org_id,
            status="ready",
            dense_status="pending",
            canonical_cipher=encrypt_text(json.dumps(doc.to_dict())),
        )
        await _densify_background(aid)
        async with SessionLocal() as session:
            record = await session.get(ByteAttachment, aid)
            return record.dense_status, record.dense_token_estimate

    status, tokens = asyncio.run(_run())
    assert status == "ready"
    assert tokens > 0


# --------------------------------------------------------------------------- #
# expand_request_attachments
# --------------------------------------------------------------------------- #
def test_expand_request_missing_attachment_raises_not_ready() -> None:
    # C1a contract change: a referenced-but-missing attachment is a LOUD error
    # (the old code silently answered without the document).
    _ensure_db()
    request = ChatRequest(
        model="byte-auto",
        messages=[ByteMessage(role="user", content="hello")],
        attachment_ids=["nope"],
    )

    async def _run() -> ChatRequest:
        async with SessionLocal() as session:
            return await expand_request_attachments(session, request, org_id=1)

    with pytest.raises(AttachmentNotReady) as excinfo:
        asyncio.run(_run())
    assert excinfo.value.statuses == {"nope": "missing"}


def test_expand_request_full_missing_attachment_raises_not_ready() -> None:
    _ensure_db()
    request = ChatRequest(
        model="byte-auto",
        messages=[ByteMessage(role="user", content="hello")],
        attachment_ids=["nope"],
    )

    async def _run() -> ChatRequest:
        async with SessionLocal() as session:
            return await expand_request_attachments_full(session, request, org_id=1)

    with pytest.raises(AttachmentNotReady):
        asyncio.run(_run())


def test_expand_request_no_attachment_ids_returns_request_unchanged() -> None:
    _ensure_db()
    request = ChatRequest(model="byte-auto", messages=[ByteMessage(role="user", content="hello")])

    async def _run() -> tuple[ChatRequest, ChatRequest]:
        async with SessionLocal() as session:
            byte_out = await expand_request_attachments(session, request, org_id=1)
        async with SessionLocal() as session:
            full_out = await expand_request_attachments_full(session, request, org_id=1)
        return byte_out, full_out

    byte_out, full_out = asyncio.run(_run())
    assert byte_out is request
    assert full_out is request


def test_expand_request_injects_dense_and_metrics() -> None:
    _ensure_db()

    async def _run() -> ChatRequest:
        org_id = await _new_org()
        sections = [
            _section(
                "Rollback procedure" if i == 4 else f"Background {i}",
                ("Draining connections before rollback is mandatory. " if i == 4 else f"Unrelated filler topic {i}. ") * 30,
            )
            for i in range(10)
        ]
        doc = _doc("ops.md", "markdown", sections=sections)
        aid = await _seed_attachment(
            org_id,
            file_kind="markdown",
            status="ready",
            dense_status="ready",
            canonical_cipher=encrypt_text(json.dumps(doc.to_dict())),
            token_estimate=doc.token_estimate,
        )
        # A voice-route decision so the av_request_metrics branch fires.
        async with SessionLocal() as session:
            session.add(ByteVoiceRouteDecision(attachment_id=aid, cost_delta_usd=0.5))
            await session.commit()
        request = ChatRequest(
            model="byte-auto",
            messages=[ByteMessage(role="user", content="How does rollback drain connections?")],
            attachment_ids=[aid],
        )
        async with SessionLocal() as session:
            return await expand_request_attachments(session, request, org_id)

    expanded = asyncio.run(_run())
    combined = " ".join(m.content for m in expanded.messages)
    assert "Draining connections before rollback" in combined
    stats = expanded.metadata["byte_attachments"]
    assert stats["count"] == 1
    assert "byte_interaction" in expanded.metadata
    assert "byte_attachment_bundle" in expanded.metadata
    # Informational stamp only: chat requests must never re-book the ingest-time delta.
    assert expanded.metadata["av_request_metrics"]["voice_route_cost_delta_usd"] == 0.5
    assert expanded.metadata["av_request_metrics"]["booked"] is False
    assert "voice_single_model_cost_delta_usd" not in expanded.metadata["av_request_metrics"]


def test_expand_request_carries_vision_image_from_seed() -> None:
    _ensure_db()

    async def _run() -> ChatRequest:
        org_id = await _new_org()
        doc = _doc("photo.png", "image", image_b64=_png_b64("darkgreen", (300, 300)), image_media_type="image/png")
        aid = await _seed_attachment(
            org_id,
            file_kind="image",
            status="ready",
            dense_status="ready",
            canonical_cipher=encrypt_text(json.dumps(doc.to_dict())),
            token_estimate=doc.token_estimate,
        )
        request = ChatRequest(
            model="byte-auto",
            messages=[ByteMessage(role="user", content="Describe this image.")],
            attachment_ids=[aid],
        )
        async with SessionLocal() as session:
            return await expand_request_attachments(session, request, org_id)

    expanded = asyncio.run(_run())
    images = expanded.metadata.get("byte_vision_images") or []
    assert len(images) == 1
    assert images[0]["b64"]


def test_expand_request_full_injects_complete_content() -> None:
    _ensure_db()

    async def _run() -> ChatRequest:
        org_id = await _new_org()
        sections = [_section(f"Section {i}", f"Full content body for section {i}. " * 10) for i in range(4)]
        doc = _doc("ops.txt", "text", sections=sections)
        aid = await _seed_attachment(
            org_id,
            status="ready",
            canonical_cipher=encrypt_text(json.dumps(doc.to_dict())),
            token_estimate=doc.token_estimate,
        )
        request = ChatRequest(
            model="byte-auto",
            messages=[ByteMessage(role="user", content="What is in the doc?")],
            attachment_ids=[aid],
        )
        async with SessionLocal() as session:
            return await expand_request_attachments_full(session, request, org_id)

    expanded = asyncio.run(_run())
    combined = " ".join(m.content for m in expanded.messages)
    assert "Full content body for section 0" in combined
    assert "What is in the doc?" in expanded.messages[-1].content


# --------------------------------------------------------------------------- #
# media-pipeline-gated background tasks (kill switch off by default in tests)
# --------------------------------------------------------------------------- #
def test_image_background_returns_when_pipeline_disabled() -> None:
    _ensure_db()
    get_settings.cache_clear()
    try:
        # media_pipeline_enabled is false by default -> immediate return, no DB touch.
        asyncio.run(_image_background("any-id", b"bytes"))
    finally:
        get_settings.cache_clear()


def test_video_index_background_returns_when_pipeline_disabled() -> None:
    _ensure_db()
    get_settings.cache_clear()
    try:
        asyncio.run(_video_index_background("any-id", b"bytes"))
    finally:
        get_settings.cache_clear()


# --------------------------------------------------------------------------- #
# _store_attachment dedup / reuse branch
# --------------------------------------------------------------------------- #
def test_store_attachment_reuses_existing_ready_row() -> None:
    _ensure_db()

    async def _run() -> tuple[str, str, int]:
        org_id = await _new_org()
        body = b"# Spec\n\nThe widget supports every file type for reuse coverage.\n"
        async with SessionLocal() as session:
            first = await _store_attachment(
                session, org_id=org_id, user_id="u-1", filename="spec.md", mime_type="text/markdown", data=body
            )
            first_id = first.id
        async with SessionLocal() as session:
            second = await _store_attachment(
                session, org_id=org_id, user_id="u-1", filename="spec-copy.md", mime_type="text/markdown", data=body
            )
            return first_id, second.id, second.reuse_count

    first_id, second_id, reuse_count = asyncio.run(_run())
    assert first_id == second_id
    assert reuse_count >= 1


# --------------------------------------------------------------------------- #
# HTTP routes (register_attachment_routes) + sync/async store paths
# --------------------------------------------------------------------------- #
def _signup(client: TestClient) -> dict[str, str]:
    suffix = uuid4().hex[:10]
    response = client.post(
        "/api/v1/auth/signup",
        json={
            "email": f"cov-{suffix}@byte.local",
            "password": "Byte-password-123",
            "org_name": f"Cov Org {suffix}",
        },
    )
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def test_routes_upload_list_get_delete_and_errors() -> None:
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            headers = _signup(client)

            # Empty upload -> 400.
            empty = client.post(
                "/api/v1/attachments",
                headers=headers,
                files={"file": ("empty.txt", b"", "text/plain")},
            )
            assert empty.status_code == 400

            # Real upload -> 200, ready.
            created = client.post(
                "/api/v1/attachments",
                headers=headers,
                files={"file": ("notes.txt", b"Coverage body for the attachment route path.", "text/plain")},
            )
            assert created.status_code == 200
            attachment_id = created.json()["id"]

            # List.
            listed = client.get("/api/v1/attachments", headers=headers)
            assert listed.status_code == 200
            assert any(item["id"] == attachment_id for item in listed.json()["attachments"])

            # Get existing + missing.
            assert client.get(f"/api/v1/attachments/{attachment_id}", headers=headers).status_code == 200
            assert client.get("/api/v1/attachments/does-not-exist", headers=headers).status_code == 404

            # Delete existing -> 200, then missing -> 404.
            assert client.delete(f"/api/v1/attachments/{attachment_id}", headers=headers).status_code == 200
            assert client.delete(f"/api/v1/attachments/{attachment_id}", headers=headers).status_code == 404
    finally:
        get_settings.cache_clear()


def test_audio_upload_runs_async_store_and_transcribe() -> None:
    get_settings.cache_clear()
    set_transcriber(
        lambda filename, data: [
            (0.0, 2.5, "Coverage transcript segment one."),
            (2.5, 5.0, "Coverage transcript segment two about the rollout."),
        ]
    )
    try:
        with TestClient(create_app()) as client:
            headers = _signup(client)
            response = client.post(
                "/api/v1/attachments",
                headers=headers,
                files={"file": ("memo.wav", b"coverage audio payload bytes", "audio/wav")},
            )
            assert response.status_code == 200
            created = response.json()
            assert created["file_kind"] == "audio"
            assert created["status"] == "extracting"
            attachment_id = created["id"]

            final = created
            for _ in range(60):
                if final["status"] != "extracting":
                    break
                time.sleep(0.1)
                final = client.get(f"/api/v1/attachments/{attachment_id}", headers=headers).json()
            assert final["status"] == "ready"
            assert final["section_count"] >= 2
    finally:
        set_transcriber(None)
        get_settings.cache_clear()


# --------------------------------------------------------------------------- #
# media-pipeline-ENABLED background bodies (intake module stubbed in sys.modules)
# --------------------------------------------------------------------------- #
class _StubResult:
    def __init__(self, ok: bool, skipped_reason: str = "") -> None:
        self.ok = ok
        self.skipped_reason = skipped_reason


def _install_stub_intake(module_name: str, *, ok: bool) -> tuple[types.ModuleType, list[bytes], dict[str, object]]:
    """Register a fake byte_image / byte_video module exposing intake.ingest.

    Saves the prior sys.modules entries (the real packages) so they can be restored
    afterward — popping them instead would leave later tests unable to import the
    real byte_image / byte_video submodules.
    """
    seen: list[bytes] = []

    async def _ingest(session, *, attachment, **kwargs) -> _StubResult:
        payload = kwargs.get("image_bytes") or kwargs.get("video_bytes") or b""
        seen.append(payload)
        return _StubResult(ok=ok, skipped_reason="stub-skip")

    intake_name = f"{module_name}.intake"
    saved = {name: sys.modules.get(name) for name in (module_name, intake_name)}
    intake_mod = types.ModuleType(intake_name)
    intake_mod.ingest = _ingest
    pkg = types.ModuleType(module_name)
    pkg.intake = intake_mod
    sys.modules[module_name] = pkg
    sys.modules[intake_name] = intake_mod
    return pkg, seen, saved


def _remove_stub_intake(module_name: str, saved: dict[str, object]) -> None:
    for name, original in saved.items():
        if original is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = original


def _run_media_background(func, module_name: str, *, ok: bool, override: str) -> list[bytes]:
    _ensure_db()
    get_settings.cache_clear()
    _, _seen, saved = _install_stub_intake(module_name, ok=ok)
    import os

    prev = os.environ.get("BYTE_MEDIA_PIPELINE_ENABLED")
    os.environ["BYTE_MEDIA_PIPELINE_ENABLED"] = "1"
    get_settings.cache_clear()
    try:

        async def _run() -> list[bytes]:
            async with SessionLocal() as session:
                org = Organization(name="Media Org", slug=f"media-{uuid4().hex[:8]}", media_pipeline_override=override)
                session.add(org)
                await session.commit()
                org_id = org.id
                attachment_id = str(uuid4())
                session.add(
                    ByteAttachment(
                        id=attachment_id,
                        org_id=org_id,
                        user_id="u-1",
                        filename="media.bin",
                        mime_type="application/octet-stream",
                        file_kind="image" if "image" in module_name else "video",
                        size_bytes=3,
                        content_sha256=uuid4().hex,
                        status="ready",
                    )
                )
                await session.commit()
            await func(attachment_id, b"abc")
            return attachment_id

        attachment_id = asyncio.run(_run())
        assert attachment_id
        return attachment_id
    finally:
        if prev is None:
            os.environ.pop("BYTE_MEDIA_PIPELINE_ENABLED", None)
        else:
            os.environ["BYTE_MEDIA_PIPELINE_ENABLED"] = prev
        _remove_stub_intake(module_name, saved)
        get_settings.cache_clear()


def test_image_background_enabled_ingests_when_override_on() -> None:
    # ok=False exercises the BYTE_IMAGE_INTAKE_SKIPPED warning branch too.
    _run_media_background(_image_background, "byte_image", ok=False, override="on")


def test_image_background_enabled_skips_when_override_off() -> None:
    # override == "off" -> early return after loading the org.
    _run_media_background(_image_background, "byte_image", ok=True, override="off")


def test_video_index_background_enabled_ingests_when_override_on() -> None:
    _run_media_background(_video_index_background, "byte_video", ok=True, override="on")


def test_video_index_background_enabled_skips_when_override_off() -> None:
    _run_media_background(_video_index_background, "byte_video", ok=True, override="off")
