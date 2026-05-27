"""byte_image intake unit tests — preview URI helper + result dataclass.

The full DB round-trip ingest path is exercised by an in-process Fast/API
integration test in `test_byte_image_routes` once the routes mount; here
we cover the cheap deterministic pieces of `byte_image.intake` so the
coverage gate sees the module under test without spinning up SQLAlchemy.
"""

from __future__ import annotations

import numpy as np
from byte_image.intake import ImageIngestResult, _inline_preview_uri


def test_inline_preview_uri_returns_data_url() -> None:
    rgb = np.full((96, 128, 3), 180, dtype=np.uint8)
    uri = _inline_preview_uri(rgb)
    assert uri.startswith("data:image/jpeg;base64,")
    # Reasonable upper bound on payload size — a 128x96 solid is tiny.
    assert len(uri) < 4_000


def test_inline_preview_uri_thumbnails_large_input() -> None:
    rng = np.random.default_rng(seed=1)
    rgb = rng.integers(0, 256, size=(800, 1200, 3), dtype=np.uint8)
    uri = _inline_preview_uri(rgb)
    # 128px-wide cap means the base64 payload stays bounded even for random noise.
    assert uri.startswith("data:image/jpeg;base64,")
    assert len(uri) < 40_000


def test_image_ingest_result_defaults_are_safe() -> None:
    result = ImageIngestResult(ok=False, skipped_reason="preflight_failed")
    assert result.ok is False
    assert result.image_class == ""
    assert result.phash_8x8 == ""
    assert result.artifact_id == 0
    assert result.diagnostics == {}
