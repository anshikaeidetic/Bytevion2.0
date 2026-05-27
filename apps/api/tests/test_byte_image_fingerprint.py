"""byte_image_fingerprint unit tests — pHash/dHash stability."""

from __future__ import annotations

import numpy as np
from byte_image.fingerprint import fingerprint_pair, hamming_hex, is_near_duplicate


def _photo(seed: int, h: int = 64, w: int = 64) -> np.ndarray:
    rng = np.random.default_rng(seed=seed)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def test_fingerprint_pair_returns_hex_strings_of_known_length() -> None:
    phash, dhash = fingerprint_pair(_photo(1))
    assert len(phash) == 16
    assert len(dhash) == 16
    assert all(ch in "0123456789abcdef" for ch in phash)
    assert all(ch in "0123456789abcdef" for ch in dhash)


def test_fingerprint_is_deterministic() -> None:
    img = _photo(7)
    a = fingerprint_pair(img)
    b = fingerprint_pair(img)
    assert a == b


def test_fingerprint_differs_for_unrelated_images() -> None:
    fp1 = fingerprint_pair(_photo(1))
    fp2 = fingerprint_pair(_photo(99))
    assert fp1 != fp2
    # Hamming distance on phash should be > 0
    assert hamming_hex(fp1[0], fp2[0]) > 0


def test_is_near_duplicate_returns_true_for_same_image() -> None:
    img = _photo(3)
    fp = fingerprint_pair(img)
    assert is_near_duplicate(fp[0], fp[0], max_distance=4)
