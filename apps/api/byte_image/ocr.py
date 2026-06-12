"""byte_image_ocr — rapidocr wrapper with density computation.

Reuses the same rapidocr backend that byte_video.ocr uses. Computes an
OCR density score = text characters per 10k pixels, used by the router to
decide whether a question is text-answerable (OCR-only Tier 1 path) or
needs a vision call.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

_LOG = logging.getLogger("byte_image.ocr")


@dataclass(slots=True)
class ImageOCRResult:
    text: str
    line_count: int
    character_count: int
    density: float  # chars per 10k pixels


# Process-wide engine: RapidOCR construction loads the ONNX models from disk,
# far too expensive to repeat per frame. Failures are not cached so a transient
# import/construction error can recover on a later call.
_ENGINE = None


def _get_engine():
    global _ENGINE
    if _ENGINE is not None:
        return _ENGINE
    try:
        from rapidocr_onnxruntime import RapidOCR
    except Exception:
        _LOG.warning("BYTE_OCR_RAPIDOCR_IMPORT_FAILED", exc_info=True)
        return None
    try:
        _ENGINE = RapidOCR()
    except Exception:
        _LOG.warning("BYTE_OCR_RAPIDOCR_RUNTIME_FAILED", exc_info=True)
        return None
    return _ENGINE


def _try_run_rapidocr(frame_rgb: np.ndarray) -> str:
    engine = _get_engine()
    if engine is None:
        return ""
    try:
        result, _elapse = engine(frame_rgb)
    except Exception:
        _LOG.warning("BYTE_OCR_RAPIDOCR_RUNTIME_FAILED", exc_info=True)
        return ""
    if not result:
        return ""
    lines: list[str] = []
    for entry in result:
        text = ""
        if isinstance(entry, list | tuple) and len(entry) >= 2:
            text = str(entry[1] or "")
        if text:
            lines.append(text)
    return "\n".join(lines)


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
