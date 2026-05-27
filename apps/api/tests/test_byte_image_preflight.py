"""byte_image_preflight unit tests — sweet-spot downscale + EXIF strip."""

from __future__ import annotations

import io

import pytest
from byte_image.preflight import preflight
from byte_image.sweet_spots import SweetSpot, for_profile, scaled_dimensions
from PIL import Image


def _synthetic_png(width: int = 2048, height: int = 1536) -> bytes:
    image = Image.new("RGB", (width, height), color=(180, 90, 45))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_scaled_dimensions_keeps_small_image_unchanged() -> None:
    sweet = SweetSpot(short_side_px=512, long_side_max_px=1024, jpeg_quality=85, reason="t")
    assert scaled_dimensions(256, 192, sweet) == (256, 192)


def test_scaled_dimensions_scales_by_short_side() -> None:
    sweet = SweetSpot(short_side_px=512, long_side_max_px=1024, jpeg_quality=85, reason="t")
    # short side 1024 -> 512, scale 0.5 across long side too
    out = scaled_dimensions(2048, 1024, sweet)
    assert out == (1024, 512)


def test_scaled_dimensions_respects_long_side_cap() -> None:
    sweet = SweetSpot(short_side_px=512, long_side_max_px=900, jpeg_quality=85, reason="t")
    # short=1024 would scale to 512; long would become 4096 — cap kicks in instead.
    out = scaled_dimensions(4096, 1024, sweet)
    assert out[0] <= 900
    assert out[1] <= sweet.short_side_px


def test_for_profile_returns_known_targets() -> None:
    openai_like = for_profile("byte_compatible")
    gemini_like = for_profile("byte_generative")
    anthropic_like = for_profile("byte_messages")
    assert openai_like.short_side_px == 512
    assert gemini_like.short_side_px == 768
    assert anthropic_like.short_side_px == 896


def test_preflight_downscales_to_sweet_spot() -> None:
    png = _synthetic_png()
    sweet = for_profile("byte_compatible")
    result = preflight(png, sweet)
    assert result.format == "jpeg"
    assert result.width <= 1024
    assert result.height <= 1024
    # short side must equal the sweet-spot target after downscale
    assert min(result.width, result.height) == sweet.short_side_px
    assert result.size_bytes_normalized > 0
    # JPEG should be smaller than the original PNG of a solid color.
    assert result.size_bytes_normalized < result.size_bytes_original


def test_preflight_rejects_empty_bytes() -> None:
    with pytest.raises(ValueError, match="BYTE_IMAGE_EMPTY"):
        preflight(b"", for_profile("byte_auto"))


def test_preflight_rejects_garbage_bytes() -> None:
    with pytest.raises(ValueError, match="BYTE_IMAGE_DECODE_FAILED"):
        preflight(b"not an image", for_profile("byte_auto"))


def test_preflight_handles_rgba_alpha_composite() -> None:
    image = Image.new("RGBA", (640, 480), color=(255, 0, 0, 128))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    result = preflight(buffer.getvalue(), for_profile("byte_auto"))
    assert result.format == "jpeg"
    # RGBA -> RGB conversion happens; the rgb array is HxWx3.
    assert result.rgb.shape[2] == 3
