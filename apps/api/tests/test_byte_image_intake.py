"""byte_image intake unit tests — shared inline-thumbnail helper + result dataclass.

The full DB round-trip ingest path is exercised by an in-process Fast/API
integration test in `test_byte_image_routes` once the routes mount; here
we cover the cheap deterministic pieces so the coverage gate sees the
module under test without spinning up SQLAlchemy. The preview/thumb data
URI now comes from `byte_image.preflight.inline_jpeg_data_uri`, shared by
the image intake (128px/q70) and the video keyframe thumbs (96px/q68).
"""

from __future__ import annotations

import numpy as np
from byte_image.intake import ImageIngestResult
from byte_image.preflight import inline_jpeg_data_uri


def test_inline_jpeg_data_uri_returns_data_url() -> None:
    rgb = np.full((96, 128, 3), 180, dtype=np.uint8)
    uri = inline_jpeg_data_uri(rgb, max_px=128, quality=70)
    assert uri.startswith("data:image/jpeg;base64,")
    # Reasonable upper bound on payload size — a 128x96 solid is tiny.
    assert len(uri) < 4_000


def test_inline_jpeg_data_uri_thumbnails_large_input() -> None:
    rng = np.random.default_rng(seed=1)
    rgb = rng.integers(0, 256, size=(800, 1200, 3), dtype=np.uint8)
    uri = inline_jpeg_data_uri(rgb, max_px=128, quality=70)
    # 128px-wide cap means the base64 payload stays bounded even for random noise.
    assert uri.startswith("data:image/jpeg;base64,")
    assert len(uri) < 40_000


def test_inline_jpeg_data_uri_video_thumb_params_stay_smaller() -> None:
    rng = np.random.default_rng(seed=2)
    rgb = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    video_thumb = inline_jpeg_data_uri(rgb, max_px=96, quality=68)
    image_preview = inline_jpeg_data_uri(rgb, max_px=128, quality=70)
    assert video_thumb.startswith("data:image/jpeg;base64,")
    # The keyframe-thumb settings (96px/q68) yield a strictly smaller payload.
    assert len(video_thumb) < len(image_preview)


def test_inline_jpeg_data_uri_rejects_non_arrays() -> None:
    assert inline_jpeg_data_uri(None, max_px=96, quality=68) == ""
    assert inline_jpeg_data_uri("not pixels", max_px=96, quality=68) == ""
    assert inline_jpeg_data_uri(np.zeros((8,), dtype=np.uint8), max_px=96, quality=68) == ""


def test_image_ingest_result_defaults_are_safe() -> None:
    result = ImageIngestResult(ok=False, skipped_reason="preflight_failed")
    assert result.ok is False
    assert result.image_class == ""
    assert result.phash_8x8 == ""
    assert result.artifact_id == 0
    assert result.diagnostics == {}
