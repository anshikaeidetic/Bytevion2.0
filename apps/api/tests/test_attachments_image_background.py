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
