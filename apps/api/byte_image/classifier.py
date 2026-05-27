"""byte_image_classifier — heuristic image-type classification.

Pure numpy. No ML model. Uses four signals to bucket an image into one
of {document, diagram, photo, ui, screenshot, chart}:

- text_region_ratio   — OCR character density per 10k pixels
- edge_density         — mean magnitude of horizontal+vertical gradients
- color_entropy        — Shannon entropy over a quantized 16-bucket palette
- aspect_ratio         — width / height

The bands below are empirical from prototyping against ~80 sample images
across categories. The router uses the (class, confidence) tuple to pick
between OCR-only routing, cheap-VLM tier, or strong-VLM tier.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_CLASSES = ("document", "diagram", "screenshot", "ui", "chart", "photo")


@dataclass(slots=True)
class ClassificationResult:
    label: str
    confidence: float
    edge_density: float
    color_entropy: float
    aspect_ratio: float
    dominant_color_hex: str


def _to_grayscale(rgb: np.ndarray) -> np.ndarray:
    weights = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    return (rgb.astype(np.float32) @ weights).astype(np.float32)


def edge_density(rgb: np.ndarray) -> float:
    if rgb is None or rgb.size == 0:
        return 0.0
    gray = _to_grayscale(rgb)
    gx = np.abs(gray[:, 1:] - gray[:, :-1]).mean() if gray.shape[1] > 1 else 0.0
    gy = np.abs(gray[1:, :] - gray[:-1, :]).mean() if gray.shape[0] > 1 else 0.0
    # Normalize to ~[0, 1] for typical photos.
    return float((gx + gy) / 510.0)


def color_entropy(rgb: np.ndarray, *, buckets_per_channel: int = 4) -> float:
    if rgb is None or rgb.size == 0:
        return 0.0
    # Quantize each channel to N buckets, combine into a single index, then count.
    quant = (rgb.astype(np.int32) * buckets_per_channel // 256).clip(0, buckets_per_channel - 1)
    combined = quant[..., 0] * buckets_per_channel * buckets_per_channel + quant[..., 1] * buckets_per_channel + quant[..., 2]
    flat = combined.reshape(-1)
    counts = np.bincount(flat, minlength=buckets_per_channel ** 3)
    total = float(counts.sum())
    if total <= 0:
        return 0.0
    probs = counts.astype(np.float64) / total
    nonzero = probs[probs > 0]
    return float(-np.sum(nonzero * np.log2(nonzero)))


def dominant_color_hex(rgb: np.ndarray, *, buckets_per_channel: int = 4) -> str:
    if rgb is None or rgb.size == 0:
        return ""
    quant = (rgb.astype(np.int32) * buckets_per_channel // 256).clip(0, buckets_per_channel - 1)
    combined = quant[..., 0] * buckets_per_channel * buckets_per_channel + quant[..., 1] * buckets_per_channel + quant[..., 2]
    counts = np.bincount(combined.reshape(-1), minlength=buckets_per_channel ** 3)
    if counts.size == 0:
        return ""
    top = int(np.argmax(counts))
    r = (top // (buckets_per_channel * buckets_per_channel)) % buckets_per_channel
    g = (top // buckets_per_channel) % buckets_per_channel
    b = top % buckets_per_channel
    step = 256 // buckets_per_channel
    rgb_value = (r * step + step // 2, g * step + step // 2, b * step + step // 2)
    return "#{:02x}{:02x}{:02x}".format(*rgb_value)


def classify(rgb: np.ndarray, *, ocr_density: float) -> ClassificationResult:
    if rgb is None or rgb.size == 0:
        return ClassificationResult(label="photo", confidence=0.0, edge_density=0.0, color_entropy=0.0, aspect_ratio=0.0, dominant_color_hex="")
    height, width = rgb.shape[:2]
    aspect = float(width) / float(height) if height > 0 else 0.0
    edges = edge_density(rgb)
    entropy = color_entropy(rgb)
    dominant = dominant_color_hex(rgb)

    # Heuristic rules — ordered most-specific first. Each label carries a
    # confidence in [0, 1] derived from how cleanly it cleared its bands.
    if ocr_density >= 5.0 and edges >= 0.05:
        label = "document"
        confidence = min(1.0, ocr_density / 25.0)
    elif ocr_density >= 1.5 and entropy <= 6.5 and 0.4 <= aspect <= 2.5:
        # Light text + flat palette + screen-ish aspect → UI/screenshot
        label = "ui" if 0.5 <= aspect <= 1.9 else "screenshot"
        confidence = 0.55 + min(0.35, ocr_density / 20.0)
    elif entropy <= 4.5 and edges <= 0.04:
        # Low color variation + low edge complexity → diagram/chart
        label = "chart" if 0.7 <= aspect <= 1.8 else "diagram"
        confidence = 0.5 + (4.5 - entropy) / 10.0
    elif entropy >= 6.0 and edges >= 0.06:
        label = "photo"
        confidence = min(1.0, (entropy - 5.0) / 3.0)
    else:
        # Fallback: pick the closest by simple distance.
        label = "photo" if entropy >= 5.0 else "diagram"
        confidence = 0.4

    return ClassificationResult(
        label=label,
        confidence=round(max(0.0, min(1.0, confidence)), 4),
        edge_density=round(edges, 4),
        color_entropy=round(entropy, 4),
        aspect_ratio=round(aspect, 4),
        dominant_color_hex=dominant,
    )
