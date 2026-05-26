from __future__ import annotations

from byte_video.router import classify_question, select_tier


def test_classify_question_routes_to_expected_class() -> None:
    assert classify_question("summarize this video") == "summary"
    assert classify_question("what does the slide say") == "ocr"
    assert classify_question("what happens at minute 12") == "motion"
    assert classify_question("show me at 02:15") == "timepoint"
    assert classify_question("what did the speaker mention") == "quote"
    assert classify_question("describe the scene") == "motion"
    assert classify_question("") == "summary"
    assert classify_question("anything else") == "visual"


def test_select_tier_summary_with_strong_transcript_routes_tier_1() -> None:
    plan = select_tier(
        question="summarize this",
        transcript_confidence=0.95,
        ocr_density=0.0,
        motion_density=0.1,
        scene_count=4,
        scene_span_ms=120_000,
    )
    assert plan.tier == 1
    assert plan.reason == "transcript_sufficient"
    assert plan.frames_uploaded_estimate == 0


def test_select_tier_visual_with_few_scenes_routes_tier_2() -> None:
    plan = select_tier(
        question="what is shown on screen",
        transcript_confidence=0.6,
        ocr_density=0.15,
        motion_density=0.1,
        scene_count=2,
        scene_span_ms=10_000,
    )
    assert plan.tier == 2
    assert plan.reason == "small_vlm_window"


def test_select_tier_motion_critical_routes_tier_3() -> None:
    plan = select_tier(
        question="what happens at minute 12",
        transcript_confidence=0.6,
        ocr_density=0.0,
        motion_density=0.7,
        scene_count=8,
        scene_span_ms=60_000,
    )
    assert plan.tier == 3
    assert plan.reason == "short_segment_upload"


def test_select_tier_default_fallback() -> None:
    plan = select_tier(
        question="explain this clip",
        transcript_confidence=0.55,
        ocr_density=0.05,
        motion_density=0.3,
        scene_count=12,
        scene_span_ms=400_000,
    )
    assert plan.tier == 2
    assert plan.reason == "default_small_vlm"
