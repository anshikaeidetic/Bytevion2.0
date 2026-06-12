"""byte_multimodal_coalesce media-dedup unit tests.

Pure numpy/PIL fixtures. Covers the never-worse contract of `coalesce_media`
and `should_coalesce_media`: exact dedup, conservative near dedup on BOTH
hashes, temporal-order collapse for video frames, the min_keep floor, intent
gating, and undecodable passthrough. No network, no DB, no provider calls.
"""

from __future__ import annotations

import base64
import io

import numpy as np
import pytest
from byte_image.fingerprint import fingerprint_pair
from byte_image.preflight import _open_image
from byte_multimodal_coalesce import (
    CoalesceResult,
    coalesce_media,
    should_coalesce_media,
)
from PIL import Image, ImageFilter

# --- fixtures ---------------------------------------------------------------------------
#
# A Gaussian-blurred random field is a photo-like image: rich mid-frequency
# structure that yields stable pHash AND dHash, unlike flat colors or synthetic
# high-frequency patterns. Two encodings of one field (PNG vs JPEG) are
# byte-different but perceptual near-duplicates; two different seeds are clearly
# distinct. This gives deterministic exact / near / distinct cases.


def _field_image(seed: int, size: int = 96, blur: float = 6.0) -> Image.Image:
    rng = np.random.default_rng(seed=seed)
    noise = rng.integers(0, 256, size=(size, size, 3)).astype(np.uint8)
    return Image.fromarray(noise, "RGB").filter(ImageFilter.GaussianBlur(radius=blur))


def _b64(image: Image.Image, fmt: str = "PNG", **save_kw: object) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt, **save_kw)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _fingerprint_of_b64(b64: str) -> tuple[str, str]:
    rgb = np.asarray(_open_image(base64.b64decode(b64)), dtype=np.uint8)
    return fingerprint_pair(rgb)


# Stable handles reused across tests.
_FIELD_A = _field_image(seed=42)
_FIELD_B = _field_image(seed=7)

A_PNG = _b64(_FIELD_A, "PNG")
A_JPG = _b64(_FIELD_A, "JPEG", quality=88)  # near-dup of A_PNG (different bytes)
B_PNG = _b64(_FIELD_B, "PNG")
B_JPG = _b64(_FIELD_B, "JPEG", quality=88)  # near-dup of B_PNG


def _img(b64: str, **extra: object) -> dict[str, object]:
    return {"b64": b64, "media_type": "image/png", **extra}


def _frame(b64: str, timestamp_ms: int, **extra: object) -> dict[str, object]:
    return {"b64": b64, "media_type": "image/jpeg", "timestamp_ms": timestamp_ms, **extra}


# --- sanity on the fixtures themselves ---------------------------------------------------


def test_fixture_near_dup_is_within_thresholds_on_both_hashes() -> None:
    pa, da = _fingerprint_of_b64(A_PNG)
    pj, dj = _fingerprint_of_b64(A_JPG)
    from byte_video.frame_fingerprint import hamming_hex

    assert hamming_hex(pa, pj) <= 4
    assert hamming_hex(da, dj) <= 4
    assert A_PNG != A_JPG  # genuinely different bytes -> not an exact dup


def test_fixture_distinct_fields_exceed_thresholds() -> None:
    pa, da = _fingerprint_of_b64(A_PNG)
    pb, db = _fingerprint_of_b64(B_PNG)
    from byte_video.frame_fingerprint import hamming_hex

    # Distinct on at least one hash by a wide margin (here both).
    assert hamming_hex(pa, pb) > 4
    assert hamming_hex(da, db) > 4


# --- exact dedup (images) ----------------------------------------------------------------


def test_same_image_twice_collapses_to_one_exact() -> None:
    result = coalesce_media([_img(A_PNG), _img(A_PNG)], [], intent_class="qa")
    assert isinstance(result, CoalesceResult)
    assert len(result.images) == 1
    assert result.metrics["exact_drops"] == 1
    assert result.metrics["near_drops"] == 0
    assert result.metrics["items_in"] == 2
    assert result.metrics["items_out"] == 1
    assert result.metrics["items_dropped"] == 1
    assert result.metrics["tokens_saved_est"] == 85
    assert result.metrics["status"] == "coalesced"


def test_exact_dedup_keeps_earliest_and_preserves_order() -> None:
    # A, B, A(dup), B(dup) -> survivors [A, B] in original order.
    images = [_img(A_PNG, tag="a0"), _img(B_PNG, tag="b0"), _img(A_PNG, tag="a1"), _img(B_PNG, tag="b1")]
    result = coalesce_media(images, [], intent_class="qa")
    assert [img["tag"] for img in result.images] == ["a0", "b0"]
    assert result.metrics["exact_drops"] == 2
    assert result.metrics["near_drops"] == 0


def test_two_distinct_images_both_kept() -> None:
    result = coalesce_media([_img(A_PNG), _img(B_PNG)], [], intent_class="qa")
    assert len(result.images) == 2
    assert result.metrics["items_dropped"] == 0
    assert result.metrics["tokens_saved_est"] == 0
    assert result.metrics["status"] == "no_change"


# --- near dedup (images) -----------------------------------------------------------------


def test_exactly_two_near_dup_images_are_preserved_for_compare() -> None:
    # Exactly two images is the compare-question shape ("what differs between
    # these?") — near-duplicates ARE the question, so only exact dups may collapse.
    result = coalesce_media([_img(A_PNG, tag="left"), _img(A_JPG, tag="right")], [], intent_class="qa")
    assert len(result.images) == 2
    assert [img["tag"] for img in result.images] == ["left", "right"]
    assert result.metrics["near_drops"] == 0
    assert result.metrics["tokens_saved_est"] == 0


def test_near_dup_images_collapse_to_first_above_pair_count() -> None:
    # Three tiles: PNG, near-identical JPEG of the same field, and a distinct field.
    result = coalesce_media(
        [_img(A_PNG, tag="keep"), _img(A_JPG, tag="drop"), _img(B_PNG, tag="distinct")], [], intent_class="qa"
    )
    assert [img["tag"] for img in result.images] == ["keep", "distinct"]
    assert result.metrics["exact_drops"] == 0
    assert result.metrics["near_drops"] == 1
    assert result.metrics["tokens_saved_est"] == 85


def test_near_dedup_requires_both_hashes_distinct_content_survives() -> None:
    # A and B are distinct -> neither dropped even though near pass runs.
    result = coalesce_media([_img(A_PNG), _img(B_JPG)], [], intent_class="qa")
    assert len(result.images) == 2
    assert result.metrics["near_drops"] == 0


def test_single_hash_match_does_not_collapse_flat_colors() -> None:
    # Two solid colors share an all-zero dHash but differ on pHash. The
    # conservative "both hashes" rule must keep them as distinct tiles.
    red = np.zeros((64, 64, 3), dtype=np.uint8)
    red[:, :, 0] = 200
    blue = np.zeros((64, 64, 3), dtype=np.uint8)
    blue[:, :, 2] = 200
    red_b64 = _b64(Image.fromarray(red, "RGB"), "PNG")
    blue_b64 = _b64(Image.fromarray(blue, "RGB"), "PNG")

    # Confirm the precondition: dHash identical, pHash different.
    _, dr = _fingerprint_of_b64(red_b64)
    _, dbl = _fingerprint_of_b64(blue_b64)
    pr, _ = _fingerprint_of_b64(red_b64)
    pbl, _ = _fingerprint_of_b64(blue_b64)
    from byte_video.frame_fingerprint import hamming_hex

    assert hamming_hex(dr, dbl) <= 4  # near on dhash
    assert hamming_hex(pr, pbl) > 4  # but distinct on phash

    result = coalesce_media([_img(red_b64), _img(blue_b64)], [], intent_class="qa")
    assert len(result.images) == 2
    assert result.metrics["items_dropped"] == 0


# --- min_keep floor ----------------------------------------------------------------------


def test_all_identical_images_keep_exactly_min_keep() -> None:
    result = coalesce_media([_img(A_PNG)] * 4, [], intent_class="qa", min_keep=1)
    assert len(result.images) == 1  # never zero
    assert result.metrics["items_out"] == 1
    assert result.metrics["exact_drops"] == 3


def test_min_keep_floor_above_one_is_respected_for_near_dups() -> None:
    # Three mutual near-dups of field A (distinct bytes, so the exact pass keeps
    # all three). With floor 2 the near pass may drop only down to the floor, not
    # below it, so exactly two survive even though all three are near-duplicates.
    a_jpg_95 = _b64(_FIELD_A, "JPEG", quality=95)
    images = [_img(A_PNG), _img(a_jpg_95), _img(A_JPG)]
    result = coalesce_media(images, [], intent_class="qa", min_keep=2)
    assert len(result.images) == 2
    assert result.metrics["items_out"] == 2
    assert result.metrics["near_drops"] == 1


def test_only_one_image_is_untouched() -> None:
    result = coalesce_media([_img(A_PNG)], [], intent_class="qa")
    assert len(result.images) == 1
    assert result.metrics["items_dropped"] == 0
    assert result.metrics["status"] == "no_change"


# --- should_coalesce_media gate ----------------------------------------------------------


def test_should_coalesce_media_false_for_single_tile() -> None:
    assert should_coalesce_media(intent_class="qa", images=[_img(A_PNG)], video_frames=[]) is False
    assert should_coalesce_media(intent_class="qa", images=[], video_frames=[_frame(A_PNG, 0)]) is False


def test_should_coalesce_media_true_for_two_or_more() -> None:
    assert should_coalesce_media(intent_class="qa", images=[_img(A_PNG), _img(B_PNG)], video_frames=[]) is True
    assert (
        should_coalesce_media(intent_class="summary", images=[_img(A_PNG)], video_frames=[_frame(B_PNG, 0)]) is True
    )


@pytest.mark.parametrize("intent", ["creative", "brainstorm", "code_edit"])
def test_should_coalesce_media_false_for_excluded_intents(intent: str) -> None:
    assert (
        should_coalesce_media(intent_class=intent, images=[_img(A_PNG), _img(A_PNG)], video_frames=[]) is False
    )


def test_should_coalesce_media_handles_none_inputs() -> None:
    assert should_coalesce_media(intent_class="qa", images=None, video_frames=None) is False


# --- sensitive intent: coalesce_media itself is a no-op passthrough ----------------------


@pytest.mark.parametrize("intent", ["creative", "brainstorm", "code_edit"])
def test_sensitive_intent_passes_through_untouched(intent: str) -> None:
    images = [_img(A_PNG), _img(A_PNG)]
    result = coalesce_media(images, [], intent_class=intent)
    assert len(result.images) == 2
    assert result.metrics["items_dropped"] == 0
    assert result.metrics["status"] == "skipped_intent"


# --- video frames: temporal order, staged hashes, scene survival -------------------------


def test_near_dup_frames_collapse_to_temporal_first_order_preserved() -> None:
    # Supplied out of timestamp order. After sort:
    #   100:A, 200:A'(near A -> drop), 300:B, 400:B'(near B -> drop)
    # Survivors must be [100:A, 300:B] in timestamp order.
    frames = [
        _frame(B_PNG, 300, tag="B"),
        _frame(A_PNG, 100, tag="A"),
        _frame(A_JPG, 200, tag="Aprime"),
        _frame(B_JPG, 400, tag="Bprime"),
    ]
    result = coalesce_media([], frames, intent_class="qa")
    assert [f["timestamp_ms"] for f in result.video_frames] == [100, 300]
    assert [f["tag"] for f in result.video_frames] == ["A", "B"]
    assert result.metrics["near_drops"] == 2
    assert result.metrics["items_dropped"] == 2


def test_distinct_scene_between_near_dups_survives() -> None:
    # 100:A, 200:B(distinct), 300:A'(near A but NOT temporally adjacent).
    # Adjacent-only comparison keeps A' because its predecessor is the distinct B.
    frames = [_frame(A_PNG, 100), _frame(B_PNG, 200), _frame(A_JPG, 300)]
    result = coalesce_media([], frames, intent_class="qa")
    assert [f["timestamp_ms"] for f in result.video_frames] == [100, 200, 300]
    assert result.metrics["items_dropped"] == 0


def test_frames_reuse_staged_fingerprints_without_decoding() -> None:
    # b64 is undecodable garbage, but valid staged phash/dhash are present, so the
    # near pass still collapses the adjacent duplicate via the staged hashes.
    pa, da = _fingerprint_of_b64(A_PNG)
    pb, db = _fingerprint_of_b64(B_PNG)
    frames = [
        _frame("not-decodable-1", 0, phash=pa, dhash=da),
        _frame("not-decodable-2", 50, phash=pa, dhash=da),  # near first via staged hashes
        _frame("not-decodable-3", 100, phash=pb, dhash=db),  # distinct
    ]
    result = coalesce_media([], frames, intent_class="qa")
    assert [f["timestamp_ms"] for f in result.video_frames] == [0, 100]
    assert result.metrics["near_drops"] == 1


def test_all_identical_frames_keep_exactly_min_keep() -> None:
    frames = [_frame(A_PNG, ts) for ts in (30, 10, 20)]
    result = coalesce_media([], frames, intent_class="qa", min_keep=1)
    assert len(result.video_frames) == 1
    # Earliest timestamp survives the exact pass after the temporal sort.
    assert result.video_frames[0]["timestamp_ms"] == 10


def test_frame_with_invalid_staged_hash_falls_back_to_decode() -> None:
    # Garbage staged hashes (odd-length / non-hex) must be ignored; with a valid
    # b64 the frame is fingerprinted from pixels and the near-dup still collapses.
    frames = [
        _frame(A_PNG, 0, phash="zzz", dhash="not-hex!"),
        _frame(A_JPG, 50, phash="zzz", dhash="not-hex!"),
    ]
    result = coalesce_media([], frames, intent_class="qa")
    assert len(result.video_frames) == 1
    assert result.metrics["near_drops"] == 1


# --- undecodable passthrough -------------------------------------------------------------


def test_undecodable_images_pass_through_untouched() -> None:
    # Neither tile can be decoded to RGB; both are kept and the request is intact.
    images = [_img("@@@@not-an-image@@@@", tag="x"), _img("####garbage####", tag="y")]
    result = coalesce_media(images, [], intent_class="qa")
    assert len(result.images) == 2
    assert {img["tag"] for img in result.images} == {"x", "y"}
    assert result.metrics["items_dropped"] == 0
    assert result.metrics["near_drops"] == 0


def test_empty_b64_strings_pass_through() -> None:
    images = [_img(""), _img("")]
    result = coalesce_media(images, [], intent_class="qa")
    # Empty strings have no decodable bytes and no fingerprint -> both kept.
    assert len(result.images) == 2
    assert result.metrics["items_dropped"] == 0


def test_undecodable_alongside_real_near_dups() -> None:
    # An undecodable tile sits between real near-dups: it survives, and the real
    # near-dup still collapses against the kept real survivor.
    images = [_img(A_PNG, tag="a"), _img("not-image", tag="bad"), _img(A_JPG, tag="adup")]
    result = coalesce_media(images, [], intent_class="qa")
    tags = [img["tag"] for img in result.images]
    assert "a" in tags
    assert "bad" in tags
    assert "adup" not in tags
    assert result.metrics["near_drops"] == 1


# --- inputs are never mutated ------------------------------------------------------------


def test_inputs_are_not_mutated() -> None:
    images = [_img(A_PNG), _img(A_PNG)]
    frames = [_frame(B_PNG, 2), _frame(B_PNG, 1)]
    images_snapshot = [dict(img) for img in images]
    frames_snapshot = [dict(f) for f in frames]

    result = coalesce_media(images, frames, intent_class="qa")

    # Original lists and their dict contents are unchanged.
    assert len(images) == 2
    assert len(frames) == 2
    assert [dict(img) for img in images] == images_snapshot
    assert [dict(f) for f in frames] == frames_snapshot
    # Result lists are not the same objects as the inputs.
    assert result.images is not images
    assert result.video_frames is not frames


# --- combined modalities -----------------------------------------------------------------


def test_combined_image_and_frame_metrics_aggregate() -> None:
    images = [_img(A_PNG), _img(A_PNG)]  # one exact drop
    frames = [_frame(B_PNG, 1), _frame(B_PNG, 2)]  # one exact drop
    result = coalesce_media(images, frames, intent_class="qa")
    assert len(result.images) == 1
    assert len(result.video_frames) == 1
    assert result.metrics["items_in"] == 4
    assert result.metrics["items_out"] == 2
    assert result.metrics["items_dropped"] == 2
    assert result.metrics["exact_drops"] == 2
    assert result.metrics["tokens_saved_est"] == 170


def test_empty_inputs_yield_empty_result() -> None:
    result = coalesce_media([], [], intent_class="qa")
    assert result.images == []
    assert result.video_frames == []
    assert result.metrics["items_in"] == 0
    assert result.metrics["items_out"] == 0
    assert result.metrics["status"] == "no_change"
