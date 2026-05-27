"""byte_image_fingerprint — perceptual hashes for image dedup.

8x8 dHash (difference) + 8x8 pHash (DCT). Hex-encoded 16-char strings so
they index cleanly in Postgres. Reused from byte_video.frame_fingerprint
to keep one canonical perceptual-hash implementation across modalities.
"""

from __future__ import annotations

import numpy as np
from byte_video.frame_fingerprint import dhash, hamming_hex, is_near_duplicate, phash


def fingerprint_pair(rgb: np.ndarray) -> tuple[str, str]:
    """Return (phash_hex, dhash_hex) for a HxWx3 uint8 RGB image."""

    return phash(rgb), dhash(rgb)


__all__ = ["dhash", "fingerprint_pair", "hamming_hex", "is_near_duplicate", "phash"]
