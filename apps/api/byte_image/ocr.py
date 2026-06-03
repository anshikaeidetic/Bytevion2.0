"""byte_image_ocr — rapidocr wrapper with density computation.

Reuses the same rapidocr backend that byte_video.ocr uses. Computes an
OCR density score = text characters per 10k pixels, used by the router to
decide whether a question is text-answerable (OCR-only Tier 1 path) or
needs a vision call.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from byte_image.ocr_shared import rapidocr_text


@dataclass(slots=True)
class ImageOCRResult:
    text: str
    line_count: int
    character_count: int
    density: float  # chars per 10k pixels


def _try_run_rapidocr(frame_rgb: np.ndarray) -> str:
    return rapidocr_text(frame_rgb, log_warnings=True)


def ocr(rgb: np.ndarray) -> ImageOCRResult:
    if rgb is None or rgb.size == 0 or rgb.ndim < 2:
        return ImageOCRResult(text="", line_count=0, character_count=0, density=0.0)
    text = _try_run_rapidocr(rgb)
    lines = [line for line in text.splitlines() if line.strip()]
    chars = sum(len(line) for line in lines)
    height, width = rgb.shape[:2]
    pixels = max(1, int(height) * int(width))
    density = round(chars / pixels * 10_000, 4)
    return ImageOCRResult(text="\n".join(lines), line_count=len(lines), character_count=chars, density=density)
