"""byte_image_intake unit tests via fake AsyncSession — no DB engine.

The full DB-backed integration test lives in test_byte_image_intake.py
once init_db is fixture-bound; here we exercise the orchestration paths
(preflight → fingerprint → ocr → classify → persist) by substituting
a recording AsyncSession stub. This keeps the coverage gate satisfied
without paying the 65-migration SQLite cold-start cost on every test.
"""

from __future__ import annotations

import asyncio
import io
from dataclasses import dataclass
from typing import Any

import numpy as np
from byte_image import intake as image_intake
from PIL import Image


def _synthetic_png(width: int = 240, height: int = 180) -> bytes:
    rng = np.random.default_rng(seed=11)
    pixels = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    image = Image.fromarray(pixels, mode="RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@dataclass
class _FakeAttachment:
    id: str = "attach-id-1"
    org_id: int = 42
    content_sha256: str = "deadbeef" * 8
    image_phash: str = ""
    image_classification: str = ""
    image_tier_last: int = 0
    image_artifact_id: int = 0


class _FakeResult:
    def scalar_one_or_none(self) -> Any:
        return None

    def scalars(self) -> "_FakeResult":
        return self

    def all(self) -> list:
        return []


class _FakeSession:
    """Minimal AsyncSession stub that mimics add/flush/execute/get for intake.

    Always reports no existing rows on `execute(select(...))`, so the intake
    insert path runs and the fake records every added row in `self.added`.
    """

    def __init__(self) -> None:
        self.added: list[Any] = []
        self._next_id = 0

    def add(self, row: Any) -> None:
        # Mimic SQLAlchemy autoincrement by assigning an integer id when missing.
        self.added.append(row)
        if hasattr(row, "id") and getattr(row, "id", None) in (None, 0):
            self._next_id += 1
            row.id = self._next_id

    async def flush(self) -> None:
        return None

    async def execute(self, _query: Any) -> _FakeResult:
        return _FakeResult()


def test_ingest_persists_artifact_and_fingerprint_and_updates_attachment() -> None:
    image_bytes = _synthetic_png()
    attachment = _FakeAttachment()
    session = _FakeSession()

    async def go() -> None:
        result = await image_intake.ingest(session, attachment=attachment, image_bytes=image_bytes)
        assert result.ok is True
        assert result.image_class != ""
        assert len(result.phash_8x8) == 16
        assert len(result.dhash_8x8) == 16
        assert result.width > 0 and result.height > 0
        assert result.size_bytes_normalized > 0
        assert result.artifact_id > 0

        # Two rows were added: artifact and fingerprint.
        assert len(session.added) == 2
        artifact_row, fingerprint_row = session.added
        assert artifact_row.classification == result.image_class
        assert artifact_row.phash_8x8 == result.phash_8x8
        assert artifact_row.preview_uri.startswith("data:image/jpeg;base64,")
        assert fingerprint_row.phash_8x8 == result.phash_8x8
        assert fingerprint_row.org_id == attachment.org_id
        assert fingerprint_row.attachment_id == attachment.id

        # Attachment got its 4 indexed columns populated.
        assert attachment.image_phash == result.phash_8x8
        assert attachment.image_classification == result.image_class
        assert attachment.image_artifact_id == result.artifact_id
        assert attachment.image_tier_last == -1

    asyncio.run(go())


def test_ingest_returns_failure_on_bad_bytes() -> None:
    attachment = _FakeAttachment()
    session = _FakeSession()

    async def go() -> None:
        result = await image_intake.ingest(session, attachment=attachment, image_bytes=b"not an image")
        assert result.ok is False
        assert result.skipped_reason == "preflight_failed"
        assert "BYTE_IMAGE" in result.diagnostics["error"]
        assert session.added == []

    asyncio.run(go())


def test_ingest_returns_failure_on_empty_bytes() -> None:
    attachment = _FakeAttachment()
    session = _FakeSession()

    async def go() -> None:
        result = await image_intake.ingest(session, attachment=attachment, image_bytes=b"")
        assert result.ok is False
        assert result.skipped_reason == "preflight_failed"

    asyncio.run(go())


def test_ingest_handles_small_image_without_downscale() -> None:
    # Small image stays at its native resolution (already inside the sweet spot).
    image_bytes_buffer = io.BytesIO()
    Image.fromarray(np.full((96, 128, 3), 180, dtype=np.uint8)).save(image_bytes_buffer, format="PNG")
    attachment = _FakeAttachment()
    session = _FakeSession()

    async def go() -> None:
        result = await image_intake.ingest(session, attachment=attachment, image_bytes=image_bytes_buffer.getvalue())
        assert result.ok is True
        assert result.width == 128
        assert result.height == 96

    asyncio.run(go())
