"""byte_image_router unit tests — tier matrix + question classification."""

from __future__ import annotations

from byte_image.router import classify_question, select_tier


def test_classify_question_recognizes_ocr_text_requests() -> None:
    assert classify_question("what does it say in this slide") == "ocr_text"
    assert classify_question("transcribe the text on the screenshot") == "ocr_text"


def test_classify_question_recognizes_counting() -> None:
    assert classify_question("how many people are in this photo") == "counting"


def test_classify_question_recognizes_spatial() -> None:
    assert classify_question("where is the dog in the picture") == "spatial"


def test_classify_question_falls_back_to_summary() -> None:
    assert classify_question("") == "summary"
    assert classify_question("describe this image") == "summary"


def test_fingerprint_hit_short_circuits_to_tier_0() -> None:
    plan = select_tier(
        question="anything",
        image_class="document",
        ocr_density=5.0,
        fingerprint_hit=True,
    )
    assert plan.tier == 0
    assert plan.reason == "fingerprint_hit"


def test_ocr_text_question_on_dense_document_routes_tier_1() -> None:
    plan = select_tier(
        question="what does it say here",
        image_class="document",
        ocr_density=12.0,
        fingerprint_hit=False,
    )
    assert plan.tier == 1
    assert plan.used_ocr_only_path is True
    assert plan.reason == "ocr_only_sufficient"


def test_counting_question_routes_tier_3() -> None:
    plan = select_tier(
        question="how many people are visible",
        image_class="photo",
        ocr_density=0.0,
        fingerprint_hit=False,
    )
    assert plan.tier == 3
    assert plan.reason == "spatial_detail_needed"


def test_spatial_question_on_diagram_routes_tier_3() -> None:
    plan = select_tier(
        question="where is the arrow pointing",
        image_class="diagram",
        ocr_density=0.0,
        fingerprint_hit=False,
    )
    assert plan.tier == 3


def test_default_summary_on_photo_routes_tier_2() -> None:
    plan = select_tier(
        question="describe this image",
        image_class="photo",
        ocr_density=0.0,
        fingerprint_hit=False,
    )
    assert plan.tier == 2
    assert plan.reason == "default_cheap_vlm"
