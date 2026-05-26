"""byte_frame_fingerprint — perceptual hashing for frame dedup.

Pure numpy. Implements 8x8 dHash (difference hash) and pHash (DCT hash).
Returned as 16-char hex strings so they index cleanly in Postgres.
"""

from __future__ import annotations

import numpy as np
from PIL import Image


def _to_grayscale(frame_rgb: np.ndarray) -> np.ndarray:
    if frame_rgb.ndim == 2:
        return frame_rgb.astype(np.float32)
    weights = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    return frame_rgb.astype(np.float32) @ weights


def dhash(frame_rgb: np.ndarray, *, size: int = 8) -> str:
    """Difference hash — adjacent-pixel comparison. Robust to slight rotation/blur."""

    gray = _to_grayscale(frame_rgb)
    image = Image.fromarray(gray.astype(np.uint8)).resize((size + 1, size))
    arr = np.array(image).astype(np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).astype(np.uint8).flatten()
    packed = np.packbits(bits)
    return packed.tobytes().hex()


def phash(frame_rgb: np.ndarray, *, size: int = 8) -> str:
    """DCT-based perceptual hash. Captures structure independent of brightness."""

    target = 32
    gray = _to_grayscale(frame_rgb)
    image = Image.fromarray(gray.astype(np.uint8)).resize((target, target))
    arr = np.array(image).astype(np.float32)
    dct = _dct2(arr)
    dct_low = dct[:size, :size]
    median = float(np.median(dct_low[1:].ravel()))
    bits = (dct_low > median).astype(np.uint8).flatten()
    packed = np.packbits(bits)
    return packed.tobytes().hex()


def _dct2(matrix: np.ndarray) -> np.ndarray:
    n = matrix.shape[0]
    coeffs = np.zeros((n, n), dtype=np.float32)
    for k in range(n):
        for i in range(n):
            coeffs[k, i] = np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    return coeffs @ matrix @ coeffs.T


def hamming_hex(left: str, right: str) -> int:
    if len(left) != len(right):
        raise ValueError("BYTE_FRAME_HASH_SHAPE_MISMATCH")
    a = bytes.fromhex(left)
    b = bytes.fromhex(right)
    arr_a = np.frombuffer(a, dtype=np.uint8)
    arr_b = np.frombuffer(b, dtype=np.uint8)
    return int(np.unpackbits(arr_a ^ arr_b).sum())


def is_near_duplicate(hash_a: str, hash_b: str, *, max_distance: int = 4) -> bool:
    return hamming_hex(hash_a, hash_b) <= max_distance
