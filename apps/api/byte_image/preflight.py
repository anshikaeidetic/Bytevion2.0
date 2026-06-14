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

import base64
import contextlib
import io
from dataclasses import dataclass
from typing import Any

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
    buffer = io.BytesIO(data)
    raw = Image.open(buffer)
    raw.load()
    image = raw
    # Apply EXIF rotation so downstream dimensions are correct.
    if _EXIF_ORIENTATION_TAG is not None:
        with contextlib.suppress(Exception):
            image = ImageOps.exif_transpose(image)
    # Modes that carry alpha (LA, PA, P+tRNS, RGBA) need a white-composite so
    # JPEG output doesn't render transparency as black. Convert non-alpha
    # modes (L, CMYK, YCbCr, etc.) straight to RGB.
    has_alpha = image.mode in {"RGBA", "LA", "PA"} or (
        image.mode == "P" and "transparency" in image.info
    )
    if has_alpha:
        if image.mode != "RGBA":
            image = image.convert("RGBA")
        background = Image.new("RGB", image.size, (255, 255, 255))
        background.paste(image, mask=image.split()[3])
        image = background
    elif image.mode != "RGB":
        image = image.convert("RGB")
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


def inline_jpeg_data_uri(pixels: Any, *, max_px: int, quality: int) -> str:
    """Inline ``data:image/jpeg;base64,...`` thumbnail of an RGB pixel array.

    Shared by the image intake preview (128px / q70) and the video keyframe thumb
    (96px / q68). Defensive: returns "" for anything that isn't a 2D+ array."""
    arr = pixels if hasattr(pixels, "astype") else None
    if arr is None or getattr(arr, "ndim", 0) < 2:
        return ""
    original = Image.fromarray(arr.astype("uint8"))
    image = original
    try:
        image.thumbnail((max_px, max_px))
        buffer = io.BytesIO()
        if image.mode not in {"RGB", "L"}:
            image = image.convert("RGB")
        image.save(buffer, format="JPEG", quality=quality)
        payload = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{payload}"
    finally:
        # convert() returns a new image; close both so the original isn't leaked.
        image.close()
        original.close()
