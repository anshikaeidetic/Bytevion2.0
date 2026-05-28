"""byte_image_intake — preflight + fingerprint + classify + OCR at upload.

  1. preflight  (EXIF-strip + downscale to a generic sweet spot)
  2. fingerprint  (8x8 pHash + dHash for org-scoped dedup)
  3. ocr  (rapidocr-onnxruntime with density)
  4. classify  (heuristic: document/diagram/photo/ui/screenshot/chart)
  5. persist  (ByteImageArtifact + ByteImageFingerprint + 4 columns on
               byte_attachments)

Q&A runs at request time and reads these indexed columns to skip the
provider call when an answer is derivable from the indexed text.
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass, field

from byte_api.crypto import encrypt_text
from byte_api.models import ByteAttachment, ByteImageArtifact, ByteImageFingerprint
from PIL import Image
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from . import classifier as image_classifier
from . import fingerprint as image_fingerprint
from . import ocr as image_ocr
from . import preflight as image_preflight
from .fingerprint import is_near_duplicate
from .sweet_spots import for_profile


@dataclass(slots=True)
class ImageIngestResult:
    ok: bool
    image_class: str = ""
    classification_confidence: float = 0.0
    ocr_density: float = 0.0
    width: int = 0
    height: int = 0
    size_bytes_original: int = 0
    size_bytes_normalized: int = 0
    phash_8x8: str = ""
    dhash_8x8: str = ""
    artifact_id: int = 0
    fingerprint_match_attachment_id: str = ""
    skipped_reason: str = ""
    diagnostics: dict[str, str] = field(default_factory=dict)


async def ingest(
    session: AsyncSession,
    *,
    attachment: ByteAttachment,
    image_bytes: bytes,
) -> ImageIngestResult:
    org_id = int(attachment.org_id)
    sweet = for_profile("byte_auto")
    try:
        preflighted = image_preflight.preflight(image_bytes, sweet)
    except ValueError as exc:
        return ImageIngestResult(ok=False, skipped_reason="preflight_failed", diagnostics={"error": str(exc)[:240]})

    phash_hex, dhash_hex = image_fingerprint.fingerprint_pair(preflighted.rgb)
    ocr_result = image_ocr.ocr(preflighted.rgb)
    classification = image_classifier.classify(preflighted.rgb, ocr_density=ocr_result.density)

    # Idempotent upsert: re-extractor runs (existing attachment, bumped extractor
    # version) re-enter this path, and the unique constraints on artifact and
    # fingerprint would otherwise trip IntegrityError. Update in place when a
    # row already exists; insert when it doesn't.
    artifact = (
        await session.execute(
            select(ByteImageArtifact).where(ByteImageArtifact.attachment_id == attachment.id).limit(1)
        )
    ).scalar_one_or_none()
    artifact_kwargs = dict(
        width=preflighted.width,
        height=preflighted.height,
        format=preflighted.format,
        size_bytes_original=preflighted.size_bytes_original,
        size_bytes_normalized=preflighted.size_bytes_normalized,
        phash_8x8=phash_hex,
        dhash_8x8=dhash_hex,
        ocr_text_cipher=encrypt_text(ocr_result.text) if ocr_result.text else "",
        ocr_text_length=ocr_result.character_count,
        ocr_density=ocr_result.density,
        ocr_lines=ocr_result.line_count,
        classification=classification.label,
        classification_confidence=classification.confidence,
        edge_density=classification.edge_density,
        color_entropy=classification.color_entropy,
        aspect_ratio=classification.aspect_ratio,
        dominant_color_hex=classification.dominant_color_hex,
        preview_uri=_inline_preview_uri(preflighted.rgb),
    )
    if artifact is None:
        artifact = ByteImageArtifact(attachment_id=attachment.id, **artifact_kwargs)
        session.add(artifact)
    else:
        for key, value in artifact_kwargs.items():
            setattr(artifact, key, value)
    await session.flush()

    # Cross-attachment dedup index inside this org. Update-in-place keeps the
    # row idempotent across re-ingests for the same (org_id, attachment_id).
    fingerprint = (
        await session.execute(
            select(ByteImageFingerprint).where(
                ByteImageFingerprint.org_id == org_id,
                ByteImageFingerprint.attachment_id == attachment.id,
            ).limit(1)
        )
    ).scalar_one_or_none()
    fingerprint_kwargs = dict(
        phash_8x8=phash_hex,
        dhash_8x8=dhash_hex,
        content_sha256=attachment.content_sha256,
        classification=classification.label,
    )
    if fingerprint is None:
        session.add(
            ByteImageFingerprint(
                org_id=org_id,
                attachment_id=attachment.id,
                **fingerprint_kwargs,
            )
        )
    else:
        for key, value in fingerprint_kwargs.items():
            setattr(fingerprint, key, value)

    attachment.image_phash = phash_hex
    attachment.image_classification = classification.label
    attachment.image_tier_last = -1
    attachment.image_artifact_id = int(artifact.id)
    await session.flush()

    # Similarity search against other org attachments to detect near-duplicates.
    similar_rows = (await session.execute(
        select(ByteImageFingerprint)
        .where(ByteImageFingerprint.org_id == org_id,
               ByteImageFingerprint.attachment_id != attachment.id)
        .limit(50)  # Check at most 50 recent fingerprints
    )).scalars().all()
    fingerprint_match_attachment_id = ""
    for fp_row in similar_rows:
        if is_near_duplicate(phash_hex, fp_row.phash_8x8):
            fingerprint_match_attachment_id = fp_row.attachment_id
            break

    return ImageIngestResult(
        ok=True,
        image_class=classification.label,
        classification_confidence=classification.confidence,
        ocr_density=ocr_result.density,
        width=preflighted.width,
        height=preflighted.height,
        size_bytes_original=preflighted.size_bytes_original,
        size_bytes_normalized=preflighted.size_bytes_normalized,
        phash_8x8=phash_hex,
        dhash_8x8=dhash_hex,
        artifact_id=int(artifact.id),
        fingerprint_match_attachment_id=fingerprint_match_attachment_id,
    )


def _inline_preview_uri(rgb) -> str:
    arr = rgb if hasattr(rgb, "astype") else None
    if arr is None or getattr(arr, "ndim", 0) < 2:
        return ""
    image = Image.fromarray(arr.astype("uint8"))
    try:
        image.thumbnail((128, 128))
        buffer = io.BytesIO()
        if image.mode not in {"RGB", "L"}:
            image = image.convert("RGB")
        image.save(buffer, format="JPEG", quality=70)
        payload = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{payload}"
    finally:
        image.close()
