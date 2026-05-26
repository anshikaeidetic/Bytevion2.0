from __future__ import annotations

import numpy as np
from byte_video import ocr as video_ocr


def test_blur_rejected_returns_empty_text() -> None:
    pixels = np.zeros((32, 32, 3), dtype=np.uint8)
    result = video_ocr.ocr_frame(pixels, blur_score=5.0)
    assert result.blur_rejected is True
    assert result.text == ""
    assert result.line_count == 0


def test_ocr_density_empty_returns_zero() -> None:
    assert video_ocr.ocr_density([]) == 0.0


def test_ocr_density_aggregates_text_bearing_results() -> None:
    results = [
        video_ocr.OCRResult(text="hello", line_count=1, blur_score=200.0, blur_rejected=False),
        video_ocr.OCRResult(text="", line_count=0, blur_score=180.0, blur_rejected=False),
        video_ocr.OCRResult(text="byte", line_count=1, blur_score=210.0, blur_rejected=False),
        video_ocr.OCRResult(text="", line_count=0, blur_score=10.0, blur_rejected=True),
    ]
    # 2 of 4 results carry text and are not blur-rejected.
    assert video_ocr.ocr_density(results) == 0.5
