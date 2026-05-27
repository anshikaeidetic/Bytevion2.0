"""Direct tests for module-level _image_*_impl async helpers.

Mirrors the voice/video impl test pattern -- pytest-cov doesn't always
trace FastAPI closure dispatch cleanly, so we call the impls directly
with a real session and seeded rows.
"""

from __future__ import annotations

import asyncio
import base64
from uuid import uuid4

import pytest
from byte_api.crypto import encrypt_text
from byte_api.db import SessionLocal, engine, init_db
from byte_api.media_routes import (
    _artifact_payload,
    _estimate_cost_usd,
    _image_ocr_impl,
    _image_preflight_impl,
    _image_question_impl,
    _image_route_trace_impl,
    _load_image_artifact,
)
from byte_api.models import (
    Base,
    ByteAttachment,
    ByteImageArtifact,
    ByteImageRouteDecision,
    Organization,
)
from fastapi import HTTPException


def _bootstrap_org() -> int:
    async def setup() -> int:
        await init_db()
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with SessionLocal() as session:
            org = Organization(name=f"img-{uuid4().hex[:8]}", slug=f"img-{uuid4().hex[:8]}")
            session.add(org)
            await session.commit()
            await session.refresh(org)
            return int(org.id)

    return asyncio.run(setup())


def _seed_image(org_id: int, *, classification: str = "document", ocr_text: str = "BYTE TEST OCR LINE") -> tuple[str, int]:
    attachment_id = uuid4().hex
    artifact_id_holder: dict[str, int] = {}

    async def go() -> None:
        async with SessionLocal() as session:
            session.add(
                ByteAttachment(
                    id=attachment_id,
                    org_id=org_id,
                    user_id="",
                    filename="byte-test.png",
                    mime_type="image/png",
                    file_kind="image",
                    size_bytes=1024,
                    content_sha256=uuid4().hex,
                    status="ready",
                )
            )
            artifact = ByteImageArtifact(
                attachment_id=attachment_id,
                width=320,
                height=240,
                format="jpeg",
                size_bytes_original=20_000,
                size_bytes_normalized=8_000,
                phash_8x8="a" * 16,
                dhash_8x8="b" * 16,
                ocr_text_cipher=encrypt_text(ocr_text),
                ocr_text_length=len(ocr_text),
                ocr_density=12.5,
                ocr_lines=2,
                classification=classification,
                classification_confidence=0.82,
                edge_density=0.1,
                color_entropy=4.8,
                aspect_ratio=1.33,
                dominant_color_hex="#ffffff",
                preview_uri="data:image/jpeg;base64,/9j/test",
            )
            session.add(artifact)
            session.add(
                ByteImageRouteDecision(
                    request_id=None,
                    attachment_id=attachment_id,
                    chosen_tier=2,
                    chosen_provider="byte_alias_test",
                    chosen_alias="model-x",
                    question_class="summary",
                    image_class=classification,
                    ocr_density=12.5,
                    used_ocr_only_path=False,
                    bytes_uploaded=8_000,
                    bytes_avoided=12_000,
                    decision_reason="default_cheap_vlm",
                )
            )
            await session.commit()
            await session.refresh(artifact)
            artifact_id_holder["id"] = int(artifact.id)

    asyncio.run(go())
    return attachment_id, artifact_id_holder["id"]


def test_image_preflight_impl_returns_artifact_payload() -> None:
    org_id = _bootstrap_org()
    attachment_id, artifact_id = _seed_image(org_id)

    async def go() -> None:
        async with SessionLocal() as session:
            payload = await _image_preflight_impl(session, org_id=org_id, attachment_id=attachment_id)
            assert payload["id"] == artifact_id
            assert payload["classification"] == "document"
            assert payload["ocr_density"] == 12.5
            assert payload["preview_uri"].startswith("data:image/jpeg;base64,")
            assert payload["dominant_color_hex"] == "#ffffff"

            with pytest.raises(HTTPException) as excinfo:
                await _image_preflight_impl(session, org_id=org_id, attachment_id=uuid4().hex)
            assert excinfo.value.status_code == 404

    asyncio.run(go())


def test_image_preflight_impl_404_when_artifact_missing() -> None:
    org_id = _bootstrap_org()
    attachment_id = uuid4().hex

    async def go() -> None:
        async with SessionLocal() as session:
            session.add(
                ByteAttachment(
                    id=attachment_id,
                    org_id=org_id,
                    user_id="",
                    filename="x.png",
                    mime_type="image/png",
                    file_kind="image",
                    size_bytes=10,
                    content_sha256=uuid4().hex,
                    status="ready",
                )
            )
            await session.commit()
            with pytest.raises(HTTPException) as excinfo:
                await _image_preflight_impl(session, org_id=org_id, attachment_id=attachment_id)
            assert excinfo.value.status_code == 404
            assert "BYTE_IMAGE_ARTIFACT_NOT_FOUND" in str(excinfo.value.detail)

    asyncio.run(go())


def test_image_ocr_impl_returns_decrypted_text() -> None:
    org_id = _bootstrap_org()
    attachment_id, _ = _seed_image(org_id, ocr_text="ALPHA BETA GAMMA")

    async def go() -> None:
        async with SessionLocal() as session:
            payload = await _image_ocr_impl(session, org_id=org_id, attachment_id=attachment_id)
            assert payload["text"] == "ALPHA BETA GAMMA"
            assert payload["density"] == 12.5
            assert payload["lines"] == 2

            with pytest.raises(HTTPException):
                await _image_ocr_impl(session, org_id=org_id, attachment_id=uuid4().hex)

    asyncio.run(go())


def test_image_route_trace_impl_returns_decisions() -> None:
    org_id = _bootstrap_org()
    attachment_id, _ = _seed_image(org_id)

    async def go() -> None:
        async with SessionLocal() as session:
            payload = await _image_route_trace_impl(session, org_id=org_id, attachment_id=attachment_id, request_id=None)
            assert payload["attachment_id"] == attachment_id
            assert len(payload["decisions"]) == 1
            decision = payload["decisions"][0]
            assert decision["chosen_tier"] == 2
            assert decision["chosen_provider"] == "byte_alias_test"
            assert decision["bytes_uploaded"] == 8_000
            assert decision["bytes_avoided"] == 12_000

            # request_id filter (no matching rows)
            empty = await _image_route_trace_impl(session, org_id=org_id, attachment_id=attachment_id, request_id=999_999)
            assert empty["decisions"] == []

            with pytest.raises(HTTPException):
                await _image_route_trace_impl(session, org_id=org_id, attachment_id=uuid4().hex, request_id=None)

    asyncio.run(go())


def test_image_question_impl_tier_1_returns_ocr_text() -> None:
    org_id = _bootstrap_org()
    attachment_id, _ = _seed_image(org_id, ocr_text="BYTE TEXT ON SCREEN")

    async def go() -> None:
        async with SessionLocal() as session:
            payload = await _image_question_impl(
                session,
                org_id=org_id,
                attachment_id=attachment_id,
                payload={
                    "question": "what does it say on this screenshot",
                    "image_b64": base64.b64encode(b"any-bytes").decode("ascii"),
                },
            )
            assert payload["tier"] == 1
            assert payload["used_ocr_only_path"] is True
            assert payload["answer"] == "BYTE TEXT ON SCREEN"
            assert payload["provider_alias"] == "byte_local_ocr"
            assert payload["bytes_uploaded"] == 0

    asyncio.run(go())


def test_image_question_impl_rejects_bad_inputs() -> None:
    org_id = _bootstrap_org()
    attachment_id, _ = _seed_image(org_id)

    async def go() -> None:
        async with SessionLocal() as session:
            # Missing attachment
            with pytest.raises(HTTPException) as excinfo:
                await _image_question_impl(session, org_id=org_id, attachment_id=uuid4().hex, payload={"question": "x", "image_b64": "x"})
            assert excinfo.value.status_code == 404
            assert "BYTE_ATTACHMENT_NOT_FOUND" in str(excinfo.value.detail)

            # Missing question
            with pytest.raises(HTTPException) as excinfo:
                await _image_question_impl(session, org_id=org_id, attachment_id=attachment_id, payload={"image_b64": "x"})
            assert excinfo.value.status_code == 400
            assert "BYTE_IMAGE_QUESTION_REQUIRED" in str(excinfo.value.detail)

            # Missing image_b64
            with pytest.raises(HTTPException) as excinfo:
                await _image_question_impl(session, org_id=org_id, attachment_id=attachment_id, payload={"question": "what"})
            assert excinfo.value.status_code == 400
            assert "BYTE_IMAGE_BYTES_REQUIRED" in str(excinfo.value.detail)

            # Invalid base64
            with pytest.raises(HTTPException) as excinfo:
                await _image_question_impl(session, org_id=org_id, attachment_id=attachment_id, payload={"question": "what", "image_b64": "@@@not-b64@@@"})
            assert excinfo.value.status_code == 400
            assert "BYTE_IMAGE_BYTES_INVALID" in str(excinfo.value.detail)

    asyncio.run(go())


def test_image_question_impl_tier_2_provider_unavailable() -> None:
    org_id = _bootstrap_org()
    # Use a photo classification + a non-ocr question -> tier 2/3, then provider_arb
    # finds no enabled connection in this fresh org and returns failure.
    attachment_id, _ = _seed_image(org_id, classification="photo", ocr_text="")

    async def go() -> None:
        async with SessionLocal() as session:
            with pytest.raises(HTTPException) as excinfo:
                await _image_question_impl(
                    session,
                    org_id=org_id,
                    attachment_id=attachment_id,
                    payload={
                        "question": "describe this photo",
                        "image_b64": base64.b64encode(b"not-a-real-image").decode("ascii"),
                    },
                )
            # No vision-capable connection wired -> 409
            assert excinfo.value.status_code == 409

    asyncio.run(go())


def test_estimate_cost_usd_scales_with_price_and_bytes() -> None:
    # 1_000_000 bytes * $1/M tokens * 0.001 scaling = $0.001
    assert _estimate_cost_usd(1.0, 1_000_000) == pytest.approx(0.001)
    assert _estimate_cost_usd(0.0, 1_000_000) == 0.0
    assert _estimate_cost_usd(5.0, 0) == 0.0


def test_artifact_payload_serializes_all_fields() -> None:
    row = ByteImageArtifact(
        attachment_id="x" * 36,
        width=512,
        height=384,
        format="jpeg",
        size_bytes_original=12_000,
        size_bytes_normalized=4_500,
        phash_8x8="0" * 16,
        dhash_8x8="1" * 16,
        ocr_text_cipher="",
        ocr_text_length=0,
        ocr_density=0.0,
        ocr_lines=0,
        classification="photo",
        classification_confidence=0.7,
        edge_density=0.12,
        color_entropy=5.1,
        aspect_ratio=1.33,
        dominant_color_hex="#aabbcc",
        preview_uri="data:image/jpeg;base64,xxx",
    )
    payload = _artifact_payload(row)
    assert payload["classification"] == "photo"
    assert payload["dominant_color_hex"] == "#aabbcc"
    assert payload["aspect_ratio"] == 1.33
    assert payload["created_at"] is None


def test_load_image_artifact_returns_none_for_missing() -> None:
    org_id = _bootstrap_org()

    async def go() -> None:
        async with SessionLocal() as session:
            result = await _load_image_artifact(session, attachment_id=uuid4().hex)
            assert result is None

    asyncio.run(go())
    _ = org_id
