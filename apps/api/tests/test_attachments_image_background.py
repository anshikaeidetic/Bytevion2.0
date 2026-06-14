"""Coverage tests for the `_image_background` async helper in attachments.py.

The helper is fire-and-forget under the same `BYTE_MEDIA_PIPELINE_ENABLED`
kill switch the voice/video bootstrappers use. We exercise both gate
branches (disabled / override='off' / happy path with intake mocked) so
pytest-cov sees them without standing up the full attachment HTTP flow.
"""

from __future__ import annotations

import asyncio
from uuid import uuid4

from byte_api import attachments as attachments_mod
from byte_api.config import get_settings
from byte_api.db import SessionLocal, engine, init_db
from byte_api.models import Base, ByteAttachment, Organization


def _bootstrap_org_and_attachment(*, override: str = "unset") -> tuple[int, str]:
    attachment_id = uuid4().hex

    async def setup() -> tuple[int, str]:
        await init_db()
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with SessionLocal() as session:
            org = Organization(name=f"bg-{uuid4().hex[:8]}", slug=f"bg-{uuid4().hex[:8]}")
            org.media_pipeline_override = override
            session.add(org)
            await session.commit()
            await session.refresh(org)
            session.add(
                ByteAttachment(
                    id=attachment_id,
                    org_id=org.id,
                    user_id="",
                    filename="byte.png",
                    mime_type="image/png",
                    file_kind="image",
                    size_bytes=12,
                    content_sha256=uuid4().hex,
                    status="ready",
                )
            )
            await session.commit()
            return int(org.id), attachment_id

    return asyncio.run(setup())


def test_image_background_skips_when_pipeline_disabled() -> None:
    # By default `media_pipeline_enabled` may be true on dev profile; force off.
    settings = get_settings()
    prior = settings.media_pipeline_enabled
    settings.media_pipeline_enabled = False
    try:
        _, attachment_id = _bootstrap_org_and_attachment()
        # No exception, no side effects -- function returns silently.
        asyncio.run(attachments_mod._image_background(attachment_id, b"any bytes"))
    finally:
        settings.media_pipeline_enabled = prior


def test_image_background_skips_when_override_off() -> None:
    settings = get_settings()
    prior = settings.media_pipeline_enabled
    settings.media_pipeline_enabled = True
    try:
        _, attachment_id = _bootstrap_org_and_attachment(override="off")
        asyncio.run(attachments_mod._image_background(attachment_id, b"any bytes"))
    finally:
        settings.media_pipeline_enabled = prior


def test_image_background_runs_intake_and_swallows_errors(monkeypatch) -> None:
    settings = get_settings()
    prior = settings.media_pipeline_enabled
    settings.media_pipeline_enabled = True
    org_id, attachment_id = _bootstrap_org_and_attachment(override="on")

    calls: dict[str, object] = {}

    async def fake_ingest(session, *, attachment, image_bytes):
        calls["org_id"] = int(attachment.org_id)
        calls["attachment_id"] = attachment.id
        calls["len"] = len(image_bytes)
        # Mark fake-success so the commit path runs.
        return type("Result", (), {"ok": True})

    try:
        from byte_image import intake as byte_image_intake

        monkeypatch.setattr(byte_image_intake, "ingest", fake_ingest)
        asyncio.run(attachments_mod._image_background(attachment_id, b"hello bytes"))
        assert calls["attachment_id"] == attachment_id
        assert calls["org_id"] == org_id
        assert calls["len"] == 11
    finally:
        settings.media_pipeline_enabled = prior


def test_image_background_handles_intake_exception(monkeypatch) -> None:
    settings = get_settings()
    prior = settings.media_pipeline_enabled
    settings.media_pipeline_enabled = True
    _, attachment_id = _bootstrap_org_and_attachment(override="on")

    async def fake_ingest(session, *, attachment, image_bytes):
        raise RuntimeError("BYTE_TEST_INTAKE_FAILURE")

    try:
        from byte_image import intake as byte_image_intake

        monkeypatch.setattr(byte_image_intake, "ingest", fake_ingest)
        # Must not raise -- error swallowed by the helper.
        asyncio.run(attachments_mod._image_background(attachment_id, b"hello"))
    finally:
        settings.media_pipeline_enabled = prior


def test_image_background_no_op_when_attachment_missing() -> None:
    settings = get_settings()
    prior = settings.media_pipeline_enabled
    settings.media_pipeline_enabled = True
    try:
        # Bootstrap so DB exists, but pass an unknown attachment id.
        _bootstrap_org_and_attachment()
        asyncio.run(attachments_mod._image_background(uuid4().hex, b"any"))
    finally:
        settings.media_pipeline_enabled = prior


def test_image_background_logs_when_intake_returns_not_ok(monkeypatch, caplog) -> None:
    settings = get_settings()
    prior = settings.media_pipeline_enabled
    settings.media_pipeline_enabled = True
    _, attachment_id = _bootstrap_org_and_attachment(override="on")

    async def fake_ingest(session, *, attachment, image_bytes):
        return type("Result", (), {"ok": False, "skipped_reason": "preflight_failed"})

    try:
        from byte_image import intake as byte_image_intake

        monkeypatch.setattr(byte_image_intake, "ingest", fake_ingest)
        with caplog.at_level("WARNING", logger="byte_api.attachments"):
            asyncio.run(attachments_mod._image_background(attachment_id, b"x"))
        assert any("BYTE_IMAGE_INTAKE_SKIPPED" in record.message for record in caplog.records)
    finally:
        settings.media_pipeline_enabled = prior


def test_image_background_logs_when_intake_import_fails(monkeypatch, caplog) -> None:
    """Force the dynamic `from byte_image import intake` to raise so the
    import-failure branch (logger.exception) is exercised."""

    settings = get_settings()
    prior = settings.media_pipeline_enabled
    settings.media_pipeline_enabled = True

    import builtins

    real_import = builtins.__import__

    def boom_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "byte_image.intake" or (name == "byte_image" and "intake" in (fromlist or ())):
            raise ImportError("BYTE_TEST_IMPORT_FAILED")
        return real_import(name, globals, locals, fromlist, level)

    try:
        monkeypatch.setattr(builtins, "__import__", boom_import)
        with caplog.at_level("ERROR", logger="byte_api.attachments"):
            asyncio.run(attachments_mod._image_background(uuid4().hex, b"x"))
        assert any("BYTE_IMAGE_INTAKE_IMPORT_FAILED" in record.message for record in caplog.records)
    finally:
        settings.media_pipeline_enabled = prior


def test_store_attachment_reuse_branch_spawns_image_background_when_artifact_missing(monkeypatch) -> None:
    """The cache-hit reuse branch in `_store_attachment` retries image
    indexing if the existing attachment row has no image_artifact_id."""

    settings = get_settings()
    settings.media_pipeline_enabled = True
    _, attachment_id = _bootstrap_org_and_attachment(override="on")

    # Mark the seeded attachment as ready + extractor-current so the reuse
    # branch fires on a duplicate upload.
    async def prime() -> bytes:
        from byte_attachments.engine import EXTRACTOR_VERSION

        async with SessionLocal() as session:
            record = await session.get(ByteAttachment, attachment_id)
            assert record is not None
            record.status = "ready"
            record.extractor_version = EXTRACTOR_VERSION
            record.image_artifact_id = 0  # explicit: no artifact landed yet
            await session.commit()
            return record.content_sha256.encode("utf-8")  # any bytes for re-upload

    asyncio.run(prime())

    captured: dict[str, object] = {}

    def fake_spawn(coro):
        captured.setdefault("spawned", []).append(getattr(coro, "__qualname__", str(coro)))
        coro.close()  # don't actually run

    async def stub_extract(filename, data, mime_type):
        from byte_attachments.engine import CanonicalDocument

        return CanonicalDocument(filename=filename, file_kind="image", status="ready")

    monkeypatch.setattr(attachments_mod, "_spawn_background", fake_spawn)
    # We don't need to mock extract -- the reuse branch returns before extract.

    async def go() -> None:
        async with SessionLocal() as session:
            # Re-store the same content_sha256 -> hits the reuse branch.
            record = await session.get(ByteAttachment, attachment_id)
            assert record is not None
            await attachments_mod._store_attachment(
                session,
                org_id=int(record.org_id),
                user_id="",
                filename="byte.png",
                mime_type="image/png",
                data=record.content_sha256.encode("utf-8"),
            )

    # The data we pass has a sha256 that won't actually match the seed row's
    # content_sha256 (the seed used a uuid hex string, not its own sha). To
    # force the reuse branch we patch content_sha256 to return the seed value.
    seed_digest = ""

    async def fetch_digest() -> None:
        nonlocal seed_digest
        async with SessionLocal() as session:
            record = await session.get(ByteAttachment, attachment_id)
            assert record is not None
            seed_digest = record.content_sha256

    asyncio.run(fetch_digest())
    monkeypatch.setattr(attachments_mod, "content_sha256", lambda data: seed_digest)
    monkeypatch.setattr(attachments_mod, "extract", stub_extract)

    asyncio.run(go())
    spawned = captured.get("spawned", [])
    # Image indexing is now spawned through the in-flight guard (_spawn_image_index_once),
    # which wraps _image_background so a concurrent duplicate upload can't double-index.
    assert any("_image_background" in name or "_spawn_image_index_once" in name for name in spawned)
