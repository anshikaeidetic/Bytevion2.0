from __future__ import annotations

import numpy as np
import pytest
from byte_video import frame_fingerprint as fp


def _solid_color(rgb: tuple[int, int, int], *, size: int = 32) -> np.ndarray:
    image = np.zeros((size, size, 3), dtype=np.uint8)
    image[..., 0] = rgb[0]
    image[..., 1] = rgb[1]
    image[..., 2] = rgb[2]
    return image


def test_dhash_is_stable_for_same_pixels() -> None:
    pixels = _solid_color((128, 200, 32))
    assert fp.dhash(pixels) == fp.dhash(pixels)


def test_phash_distinguishes_different_pixels() -> None:
    a = fp.phash(_solid_color((10, 20, 30)))
    # Create a "different" image with gradient
    grad = np.zeros((32, 32, 3), dtype=np.uint8)
    grad[..., 0] = np.linspace(0, 255, 32).astype(np.uint8)[None, :]
    b = fp.phash(grad)
    assert a != b


def test_hamming_hex_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError):
        fp.hamming_hex("00", "0000")


def test_is_near_duplicate_threshold() -> None:
    a = fp.phash(_solid_color((10, 20, 30)))
    same = fp.phash(_solid_color((10, 20, 30)))
    assert fp.is_near_duplicate(a, same, max_distance=0)
    distant = fp.phash(_solid_color((230, 50, 90)))
    assert not fp.is_near_duplicate(a, distant, max_distance=2)
