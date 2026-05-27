"""byte_image_classifier unit tests — heuristic class banding."""

from __future__ import annotations

import numpy as np
from byte_image.classifier import classify, color_entropy, edge_density


def _flat(h: int = 64, w: int = 64) -> np.ndarray:
    return np.full((h, w, 3), 200, dtype=np.uint8)


def _photo_like(h: int = 96, w: int = 128) -> np.ndarray:
    rng = np.random.default_rng(seed=42)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def test_edge_density_zero_on_flat() -> None:
    assert edge_density(_flat()) == 0.0


def test_edge_density_positive_on_noise() -> None:
    assert edge_density(_photo_like()) > 0.05


def test_color_entropy_zero_on_flat() -> None:
    assert color_entropy(_flat()) == 0.0


def test_color_entropy_positive_on_noise() -> None:
    assert color_entropy(_photo_like()) > 4.0


def test_classify_photo_when_high_entropy_and_edges() -> None:
    result = classify(_photo_like(), ocr_density=0.0)
    assert result.label == "photo"
    assert result.confidence > 0.0


def test_classify_diagram_on_flat_low_entropy() -> None:
    result = classify(_flat(), ocr_density=0.0)
    # Flat low-entropy + low-edge image lands in diagram/chart band
    assert result.label in {"diagram", "chart"}


def test_classify_document_when_ocr_dense_and_edges_present() -> None:
    # Synthetic 'text-like' image: vertical stripes give moderate edge density.
    h, w = 80, 120
    rgb = np.full((h, w, 3), 240, dtype=np.uint8)
    rgb[:, ::4, :] = 30  # every 4th column is dark — simulates text
    result = classify(rgb, ocr_density=10.0)
    assert result.label == "document"
    assert result.confidence > 0.3


def test_classify_returns_aspect_and_dominant_color() -> None:
    result = classify(_photo_like(), ocr_density=0.0)
    assert result.aspect_ratio > 0
    assert result.dominant_color_hex.startswith("#")
    assert len(result.dominant_color_hex) == 7
