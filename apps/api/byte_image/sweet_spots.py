"""Per-provider image sweet-spot resolutions.

Each native LLM provider has an internal resolution at which billed image
tokens stop growing. Sending bigger images costs more without improving
answer quality at typical Q&A resolutions. The intake downscales to the
chosen provider's sweet spot before shipping.

Numbers come from each provider's published docs (vision model pricing
section) and are conservative — when in doubt we pick the cheaper tier.
"""

from __future__ import annotations

from dataclasses import dataclass

from byte_api.native_adapters import (
    BYTE_AUTO,
    BYTE_COMPATIBLE,
    BYTE_GENERATIVE,
    BYTE_MESSAGES,
    BYTE_PRIVATE,
    BYTE_REASONING,
)


@dataclass(slots=True, frozen=True)
class SweetSpot:
    short_side_px: int
    long_side_max_px: int
    jpeg_quality: int
    reason: str


# Conservative defaults: shorter side decides scale, longer side has a cap so
# extreme panoramas don't blow up tokens.
_DEFAULTS: dict[str, SweetSpot] = {
    BYTE_COMPATIBLE: SweetSpot(short_side_px=512, long_side_max_px=1024, jpeg_quality=85, reason="openai_low_detail_sweet_spot"),
    BYTE_GENERATIVE: SweetSpot(short_side_px=768, long_side_max_px=1536, jpeg_quality=85, reason="gemini_image_tile_sweet_spot"),
    BYTE_MESSAGES: SweetSpot(short_side_px=896, long_side_max_px=1568, jpeg_quality=88, reason="anthropic_vision_sweet_spot"),
    BYTE_REASONING: SweetSpot(short_side_px=512, long_side_max_px=1024, jpeg_quality=85, reason="deepseek_compat_sweet_spot"),
    BYTE_PRIVATE: SweetSpot(short_side_px=768, long_side_max_px=1536, jpeg_quality=85, reason="byte_private_default"),
    BYTE_AUTO: SweetSpot(short_side_px=768, long_side_max_px=1536, jpeg_quality=85, reason="byte_auto_default"),
}


def for_profile(adapter_profile: str) -> SweetSpot:
    """Return the sweet-spot resolution for the given Byte adapter profile."""

    return _DEFAULTS.get(adapter_profile, _DEFAULTS[BYTE_AUTO])


def scaled_dimensions(width: int, height: int, sweet: SweetSpot) -> tuple[int, int]:
    """Compute target (width, height) preserving aspect ratio for a given sweet spot."""

    if width <= 0 or height <= 0:
        return width, height
    short_side = min(width, height)
    long_side = max(width, height)
    if short_side <= sweet.short_side_px and long_side <= sweet.long_side_max_px:
        return width, height
    # Scale so short side matches the sweet spot target.
    scale_short = sweet.short_side_px / float(short_side)
    new_long = int(round(long_side * scale_short))
    if new_long > sweet.long_side_max_px:
        # Constrained by the long-side cap; rescale from there instead.
        scale_long = sweet.long_side_max_px / float(long_side)
        return _apply_scale(width, height, scale_long)
    return _apply_scale(width, height, scale_short)


def _apply_scale(width: int, height: int, scale: float) -> tuple[int, int]:
    return max(1, int(round(width * scale))), max(1, int(round(height * scale)))
