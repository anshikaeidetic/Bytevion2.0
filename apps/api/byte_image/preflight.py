"""byte_image_preflight — strip EXIF, normalize format, downscale per provider.

Pure Pillow. Decodes the upload, removes EXIF metadata (privacy + bytes
saved), normalizes to JPEG or PNG, downscales to the per-provider sweet
spot, and returns the normalized PCM-equivalent (raw RGB numpy array) plus
the encoded bytes for shipping.

The same preflight runs at upload time for indexing (with a default sweet
spot) and at request time for sending (with the chosen provider's sweet
spot).
"""

from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass

import numpy as np
from PIL import ExifTags, Image, ImageOps

from .sweet_spots import SweetSpot, scaled_dimensions

_EXIF_ORIENTATION_TAG = next((k for k, v in ExifTags.TAGS.items() if v == "Orientation"), None)


@dataclass(slots=True)
class PreflightResult:
    rgb: np.ndarray  # H x W x 3 uint8
    width: int
    height: int
    format: str
    encoded_bytes: bytes
    size_bytes_original: int
    size_bytes_normalized: int


def _open_image(data: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(data))
    # Apply EXIF rotation so downstream dimensions are correct.
    if _EXIF_ORIENTATION_TAG is not None:
        with contextlib.suppress(Exception):
            image = ImageOps.exif_transpose(image)
    if image.mode not in {"RGB", "RGBA"}:
        image = image.convert("RGB")
    elif image.mode == "RGBA":
        # Composite onto white so JPEG (no alpha) doesn't lose semantic content.
        background = Image.new("RGB", image.size, (255, 255, 255))
        background.paste(image, mask=image.split()[3])
        image = background
    return image


def preflight(data: bytes, sweet: SweetSpot) -> PreflightResult:
    """Decode, downscale to sweet spot, re-encode JPEG.

    Raises ValueError("BYTE_IMAGE_DECODE_FAILED") on unreadable bytes.
    """

    if not data:
        raise ValueError("BYTE_IMAGE_EMPTY")
    try:
        image = _open_image(data)
    except Exception as exc:
        raise ValueError("BYTE_IMAGE_DECODE_FAILED") from exc

    original_width, original_height = image.size
    target_width, target_height = scaled_dimensions(original_width, original_height, sweet)
    if (target_width, target_height) != (original_width, original_height):
        image = image.resize((target_width, target_height), Image.Resampling.LANCZOS)

    out_buffer = io.BytesIO()
    image.save(out_buffer, format="JPEG", quality=sweet.jpeg_quality, optimize=True)
    encoded = out_buffer.getvalue()

    rgb = np.asarray(image, dtype=np.uint8)
    return PreflightResult(
        rgb=rgb,
        width=target_width,
        height=target_height,
        format="jpeg",
        encoded_bytes=encoded,
        size_bytes_original=len(data),
        size_bytes_normalized=len(encoded),
    )
