"""byte_video_ocr — blur-gated OCR over keyframes.

Reuses the existing rapidocr-onnxruntime backend (already shipped, ~10 MB).
Blur-rejects motion-blurred frames before invoking OCR so we don't burn
compute hallucinating text from blurry pixels.
"""

from __future__ import annotations

from dataclasses import dataclass

_BLUR_FLOOR = 80.0


@dataclass(slots=True)
class OCRResult:
    text: str
    line_count: int
    blur_score: float
    blur_rejected: bool


def _try_run_rapidocr(frame_rgb) -> str:
    """Best-effort RapidOCR invocation. Returns '' if the backend isn't available."""

    try:
        from rapidocr_onnxruntime import RapidOCR
    except Exception:
        return ""
    try:
        engine = RapidOCR()
        result, _elapse = engine(frame_rgb)
    except Exception:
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


def ocr_frame(frame_rgb, *, blur_score: float) -> OCRResult:
    if blur_score < _BLUR_FLOOR:
        return OCRResult(text="", line_count=0, blur_score=blur_score, blur_rejected=True)
    text = _try_run_rapidocr(frame_rgb)
    lines = [line for line in text.splitlines() if line.strip()]
    return OCRResult(text="\n".join(lines), line_count=len(lines), blur_score=blur_score, blur_rejected=False)


def ocr_density(results: list[OCRResult]) -> float:
    if not results:
        return 0.0
    text_bearing = sum(1 for r in results if r.text and not r.blur_rejected)
    return text_bearing / len(results)
