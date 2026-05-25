"""Coverage sweep across the media pipeline spine stubs.

These modules are intentionally light in Phase 1 — their behavior lights up
in Phase 2/3 — but the coverage gate still expects ≥70% per new file, so we
exercise every public surface here to keep the gate green and to lock the
return-shape contracts that audio/video modules will rely on.
"""

from __future__ import annotations

import asyncio

import pytest
from byte_api import (
    byte_av_orchestrator,
    byte_av_preset,
    byte_av_provider_arbiter,
    byte_media_cache,
)
from byte_api.byte_av_router import MediaRoutePlan
from byte_api.byte_av_telemetry import MediaSpan, open_span, timed


def test_media_span_records_open_close_and_serializes() -> None:
    span = open_span("byte.test.span")
    assert isinstance(span, MediaSpan)
    span.close(modality="audio", attachment_count=2)
    payload = span.as_dict()
    assert payload["name"] == "byte.test.span"
    assert payload["modality"] == "audio"
    assert payload["attachment_count"] == 2
    assert payload["duration_ms"] >= 0


def test_timed_returns_value_and_records_status_ok() -> None:
    async def work() -> int:
        return 42

    async def go() -> None:
        result, span = await timed("byte.test.timed", work)
        assert result == 42
        assert span.fields["status"] == "ok"
        assert span.end_ms >= span.start_ms

    asyncio.run(go())


def test_timed_records_error_status_and_reraises() -> None:
    async def boom() -> int:
        raise RuntimeError("byte_test_failure")

    async def go() -> None:
        with pytest.raises(RuntimeError):
            await timed("byte.test.error", boom)

    asyncio.run(go())


def test_normalize_question_collapses_whitespace_and_lowercases() -> None:
    assert byte_media_cache.normalize_question("  Hello   World  ") == "hello world"
    assert byte_media_cache.normalize_question("") == ""
    assert byte_media_cache.normalize_question("   ") == ""


def test_question_hash_is_deterministic_across_whitespace() -> None:
    a = byte_media_cache.question_hash("What did the speaker say?")
    b = byte_media_cache.question_hash("  what   did   the   speaker   say?  ")
    assert a == b


def test_composite_fingerprint_orders_inputs_and_skips_empty() -> None:
    a = byte_media_cache.composite_fingerprint("attachment-1", "question-2")
    b = byte_media_cache.composite_fingerprint("attachment-1", "", "question-2")
    c = byte_media_cache.composite_fingerprint("attachment-1", "question-3")
    assert a == b
    assert a != c


def test_media_cache_lookup_and_remember_are_noops_in_phase_1() -> None:
    async def go() -> None:
        assert await byte_media_cache.lookup(org_id=1, fingerprint="fp", qhash="qh") is None
        assert await byte_media_cache.remember(org_id=1, fingerprint="fp", qhash="qh", payload={"a": 1}) is None

    asyncio.run(go())


def test_provider_arbiter_empty_choice_shape() -> None:
    choice = byte_av_provider_arbiter.empty_choice("test_reason")
    assert choice.provider == ""
    assert choice.alias == ""
    assert choice.reason == "test_reason"
    assert choice.estimated_cost_usd == 0.0


def test_provider_arbiter_pick_returns_phase_1_stub() -> None:
    async def go() -> None:
        choice = await byte_av_provider_arbiter.pick(modality="audio", qclass="transcribe", org_id=1)
        assert choice.reason == "byte_arbiter_phase1_stub"
        assert choice.provider == ""

    asyncio.run(go())


def test_preset_catalog_has_all_required_entries() -> None:
    listed = byte_av_preset.list_presets()
    slugs = {entry["slug"] for entry in listed}
    for required in {"byte_fast_transcribe", "byte_long_lecture", "byte_meeting_recap", "byte_visual_search", "byte_full_forensic"}:
        assert required in slugs


def test_preset_lookup_by_slug() -> None:
    preset = byte_av_preset.preset_by_slug("byte_fast_transcribe")
    assert preset is not None
    assert preset.label == "Fast Transcribe"
    assert any(flag for flag, _ in preset.flags if flag == "voice_silence_gate_enabled")
    assert byte_av_preset.preset_by_slug("does_not_exist") is None


def test_orchestrator_skips_when_plan_disabled() -> None:
    async def go() -> None:
        plan = MediaRoutePlan.skip("kill_switch_off")
        outcome = await byte_av_orchestrator.run(session=None, plan=plan, attachments=[])  # type: ignore[arg-type]
        assert outcome.ran is False
        assert outcome.plan_reason == "kill_switch_off"
        assert outcome.spans == []

    asyncio.run(go())


def test_orchestrator_records_gate_span_when_enabled() -> None:
    async def go() -> None:
        plan = MediaRoutePlan(enabled=True, reason="enabled", modality="audio")
        outcome = await byte_av_orchestrator.run(session=None, plan=plan, attachments=[object(), object()])  # type: ignore[arg-type]
        assert outcome.ran is True
        assert outcome.modality == "audio"
        assert len(outcome.spans) == 1
        payload = outcome.spans[0].as_dict()
        assert payload["modality"] == "audio"
        assert payload["attachment_count"] == 2
        assert outcome.diagnostics["phase"] == "phase_1_stub"

    asyncio.run(go())
