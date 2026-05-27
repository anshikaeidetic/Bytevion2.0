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
from sqlalchemy.ext.asyncio import AsyncSession

from . import classifier as image_classifier
from . import fingerprint as image_fingerprint
from . import ocr as image_ocr
from . import preflight as image_preflight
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

    artifact = ByteImageArtifact(
        attachment_id=attachment.id,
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
    session.add(artifact)
    await session.flush()

    # Cross-attachment dedup index inside this org.
    fingerprint = ByteImageFingerprint(
        org_id=org_id,
        phash_8x8=phash_hex,
        dhash_8x8=dhash_hex,
        attachment_id=attachment.id,
        content_sha256=attachment.content_sha256,
        classification=classification.label,
    )
    session.add(fingerprint)

    attachment.image_phash = phash_hex
    attachment.image_classification = classification.label
    attachment.image_tier_last = -1
    attachment.image_artifact_id = int(artifact.id)
    await session.flush()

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
    )


def _inline_preview_uri(rgb) -> str:
    image = Image.fromarray(rgb.astype("uint8"))
    image.thumbnail((128, 128))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=70)
    payload = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{payload}"
