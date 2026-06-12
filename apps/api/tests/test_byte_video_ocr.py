from __future__ import annotations

import numpy as np
import pytest
from byte_image import ocr as image_ocr
from byte_video import ocr as video_ocr


@pytest.fixture(autouse=True)
def _reset_ocr_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    # The shared byte_image engine is a process-wide singleton; the stub module
    # planted per test must not be shadowed by a previously cached instance.
    monkeypatch.setattr(image_ocr, "_ENGINE", None)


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


class _StubEngine:
    def __init__(self, return_value: object) -> None:
        self._return_value = return_value

    def __call__(self, frame_rgb):
        return self._return_value, 0.0


def _patch_rapidocr(monkeypatch: pytest.MonkeyPatch, stub: object | Exception) -> None:
    import sys
    import types

    fake_module = types.ModuleType("rapidocr_onnxruntime")

    class _FakeRapidOCR:
        def __init__(self) -> None:
            if isinstance(stub, Exception):
                raise stub

        def __call__(self, frame_rgb):
            return stub, 0.0

    fake_module.RapidOCR = _FakeRapidOCR  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", fake_module)


def test_ocr_frame_parses_rapidocr_text_when_engine_returns_lines(monkeypatch: pytest.MonkeyPatch) -> None:
    # rapidocr emits [box, text, confidence] per detection (box = 4-pt list).
    _patch_rapidocr(monkeypatch, [
        [[[0, 0], [10, 0], [10, 10], [0, 10]], "byte text", 0.95],
        [[[0, 11], [10, 11], [10, 21], [0, 21]], "second line", 0.85],
    ])
    pixels = np.zeros((32, 32, 3), dtype=np.uint8)
    result = video_ocr.ocr_frame(pixels, blur_score=200.0)
    assert result.blur_rejected is False
    assert "byte text" in result.text
    assert "second line" in result.text
    assert result.line_count == 2


def test_ocr_frame_handles_empty_rapidocr_result(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_rapidocr(monkeypatch, [])
    pixels = np.zeros((32, 32, 3), dtype=np.uint8)
    result = video_ocr.ocr_frame(pixels, blur_score=200.0)
    assert result.text == ""
    assert result.line_count == 0
    assert result.blur_rejected is False


def test_ocr_frame_swallows_engine_construction_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_rapidocr(monkeypatch, RuntimeError("byte-mock-fail"))
    pixels = np.zeros((32, 32, 3), dtype=np.uint8)
    result = video_ocr.ocr_frame(pixels, blur_score=200.0)
    assert result.text == ""
    assert result.blur_rejected is False
