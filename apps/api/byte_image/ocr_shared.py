"""byte_image_ocr_shared — shared RapidOCR invocation helper.

Leaf module (numpy + lazy RapidOCR import only). Both the image OCR path
and the video keyframe OCR path call into the same best-effort RapidOCR
runner; the only difference is whether import/runtime failures are logged,
controlled by the ``log_warnings`` flag so each caller keeps its behavior.
"""

from __future__ import annotations

import logging

import numpy as np

_LOG = logging.getLogger("byte_image.ocr_shared")


def rapidocr_text(frame_rgb: np.ndarray, *, log_warnings: bool = False) -> str:
    """Best-effort RapidOCR invocation. Returns '' if the backend isn't available."""

    try:
        from rapidocr_onnxruntime import RapidOCR
    except Exception:
        if log_warnings:
            _LOG.warning("BYTE_OCR_RAPIDOCR_IMPORT_FAILED", exc_info=True)
        return ""
    try:
        engine = RapidOCR()
        result, _elapse = engine(frame_rgb)
    except Exception:
        if log_warnings:
            _LOG.warning("BYTE_OCR_RAPIDOCR_RUNTIME_FAILED", exc_info=True)
        return ""
    if not result:
        return ""
    lines: list[str] = []
    for entry in result:
        # rapidocr returns [box, text, confidence]
        text = ""
        if isinstance(entry, list | tuple) and len(entry) >= 2:
            text = str(entry[1] or "")
        if text:
            lines.append(text)
    return "\n".join(lines)
