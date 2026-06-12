"""byte_image_ocr unit tests — rapidocr wrapper behavior and density math.

Covers the no-text fallback, the empty/invalid input early-return, and a
mocked rapidocr engine that exercises the line-parsing + density math.
"""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest
from byte_image import ocr as image_ocr
from byte_image.ocr import ImageOCRResult, ocr


@pytest.fixture(autouse=True)
def _reset_ocr_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    # The engine is a process-wide singleton; each test plants its own stub module,
    # so the cached instance must be dropped per test.
    monkeypatch.setattr(image_ocr, "_ENGINE", None)


def test_ocr_returns_empty_result_on_none_input() -> None:
    result = ocr(np.array([]))
    assert isinstance(result, ImageOCRResult)
    assert result.text == ""
    assert result.character_count == 0
    assert result.line_count == 0
    assert result.density == 0.0


def test_ocr_returns_empty_result_on_low_dim_input() -> None:
    result = ocr(np.zeros((4,), dtype=np.uint8))
    assert result.character_count == 0
    assert result.density == 0.0


def test_ocr_handles_missing_rapidocr_module(monkeypatch) -> None:
    # Remove rapidocr_onnxruntime from sys.modules + force ImportError on import
    # so _try_run_rapidocr falls into its except branch.
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", None)
    rgb = np.full((64, 64, 3), 200, dtype=np.uint8)
    result = ocr(rgb)
    assert result.text == ""
    assert result.character_count == 0


def test_ocr_uses_stub_engine_and_computes_density(monkeypatch) -> None:
    # Plant a fake rapidocr_onnxruntime module with a stub engine that
    # returns 3 boxes worth of text, so density math gets exercised.
    fake_module = types.ModuleType("rapidocr_onnxruntime")

    class StubEngine:
        def __init__(self) -> None:
            pass

        def __call__(self, frame_rgb):
            return (
                [
                    [[[0, 0], [10, 0], [10, 10], [0, 10]], "first line text", 0.95],
                    [[[0, 12], [10, 12], [10, 22], [0, 22]], "second line", 0.9],
                    [[[0, 24], [10, 24], [10, 34], [0, 34]], "", 0.7],  # empty filtered
                ],
                3.5,
            )

    fake_module.RapidOCR = StubEngine
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", fake_module)

    rgb = np.full((80, 100, 3), 240, dtype=np.uint8)
    result = ocr(rgb)
    assert "first line text" in result.text
    assert "second line" in result.text
    assert result.line_count == 2
    assert result.character_count == len("first line text") + len("second line")
    # 26 chars / 8000 pixels * 10_000 = 32.5
    assert result.density > 0


def test_ocr_swallows_engine_exception(monkeypatch) -> None:
    fake_module = types.ModuleType("rapidocr_onnxruntime")

    class BadEngine:
        def __init__(self) -> None:
            pass

        def __call__(self, frame_rgb):
            raise RuntimeError("engine boom")

    fake_module.RapidOCR = BadEngine
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", fake_module)

    rgb = np.full((64, 64, 3), 100, dtype=np.uint8)
    result = ocr(rgb)
    assert result.text == ""
    assert result.character_count == 0


def test_try_run_rapidocr_returns_empty_on_no_results(monkeypatch) -> None:
    fake_module = types.ModuleType("rapidocr_onnxruntime")

    class EmptyEngine:
        def __init__(self) -> None:
            pass

        def __call__(self, frame_rgb):
            return None, 0.0

    fake_module.RapidOCR = EmptyEngine
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", fake_module)

    rgb = np.full((32, 32, 3), 50, dtype=np.uint8)
    assert image_ocr._try_run_rapidocr(rgb) == ""
