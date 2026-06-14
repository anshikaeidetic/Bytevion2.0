from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest
from byte_api import byte_av_dominance
from byte_api.byte_av_dominance import (
    LOSS,
    NEUTRAL,
    PARTIAL_WIN,
    WIN,
    BaselineResult,
    ProbeResult,
    output_hash,
    record_probe,
    wer,
    workspace_summary,
)
from byte_api.config import get_settings
from byte_api.db import SessionLocal, engine, init_db
from byte_api.models import Base, Organization


def _bootstrap_org_id() -> int:
    async def setup() -> int:
        await init_db()
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with SessionLocal() as session:
            org = Organization(name=f"test-{uuid4().hex[:8]}", slug=f"test-{uuid4().hex[:8]}")
            session.add(org)
            await session.commit()
            await session.refresh(org)
            return int(org.id)

    return asyncio.run(setup())


def _probe(byte_cost: float, single: BaselineResult, multi: BaselineResult) -> ProbeResult:
    return ProbeResult(
        modality="audio",
        qclass="transcribe",
        provider_chosen="byte_compatible",
        byte_cost_usd=byte_cost,
        byte_latency_ms=200,
        byte_output_hash=output_hash("byte"),
        single_model=single,
        multi_model=multi,
    )


def test_wer_basic_alignment() -> None:
    assert wer("the quick brown fox", "the quick brown fox") == 0.0
    assert wer("the quick brown fox", "the slow brown fox") == 0.25
    assert wer("", "anything goes here") == 1.0
    assert wer("foo", "") == 1.0


def test_dominance_win_requires_both_baselines_to_lose(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BYTE_AV_REQUIRE_BOTH_WINS", "1")
    get_settings.cache_clear()
    probe = _probe(
        byte_cost=0.001,
        single=BaselineResult(provider="byte_compatible", alias="alpha", cost_usd=0.003, latency_ms=400, accuracy_score=0.0),
        multi=BaselineResult(provider="byte_messages", alias="omega", cost_usd=0.010, latency_ms=900, accuracy_score=0.0),
    )
    assert probe.dominance_status() == WIN


def test_dominance_partial_when_only_one_baseline_loses(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BYTE_AV_REQUIRE_BOTH_WINS", "1")
    get_settings.cache_clear()
    probe = _probe(
        byte_cost=0.002,
        single=BaselineResult(provider="byte_compatible", alias="alpha", cost_usd=0.003, latency_ms=400, accuracy_score=0.0),
        multi=BaselineResult(provider="byte_messages", alias="omega", cost_usd=0.001, latency_ms=120, accuracy_score=0.0),
    )
    assert probe.dominance_status() == PARTIAL_WIN


def test_dominance_loss_when_neither_baseline_loses(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BYTE_AV_REQUIRE_BOTH_WINS", "1")
    get_settings.cache_clear()
    probe = _probe(
        byte_cost=0.010,
        single=BaselineResult(provider="byte_compatible", alias="alpha", cost_usd=0.003, latency_ms=400, accuracy_score=0.0),
        multi=BaselineResult(provider="byte_messages", alias="omega", cost_usd=0.001, latency_ms=120, accuracy_score=0.0),
    )
    assert probe.dominance_status() == LOSS


def test_dominance_neutral_when_no_baseline_present() -> None:
    probe = _probe(
        byte_cost=0.001,
        single=BaselineResult(),
        multi=BaselineResult(),
    )
    assert probe.dominance_status() == NEUTRAL


def test_dominance_respects_accuracy_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BYTE_AV_REQUIRE_BOTH_WINS", "1")
    monkeypatch.setenv("BYTE_AV_ACCURACY_FLOOR", "-0.05")
    get_settings.cache_clear()
    # cost wins on both, but accuracy regresses past floor on multi-model
    probe = _probe(
        byte_cost=0.001,
        single=BaselineResult(provider="byte_compatible", alias="alpha", cost_usd=0.003, latency_ms=400, accuracy_score=0.0),
        multi=BaselineResult(provider="byte_messages", alias="omega", cost_usd=0.010, latency_ms=900, accuracy_score=-0.20),
    )
    assert probe.dominance_status() == PARTIAL_WIN


class _Sel:
    """Duck-typed stand-in for a VoiceRouteChoice (rate = a REAL per-minute price)."""

    def __init__(self, model_ref: str, rate: float | None, provider: str = "byte_compatible") -> None:
        self.model_ref = model_ref
        self.price_per_minute_usd = rate
        self.cost_rank = rate or 0.0
        self.provider_alias = provider
        self.base_url = "http://provider.test"
        self.secret_key = "k"
        self.adapter_profile = "byte_compatible"


def test_measure_voice_baselines_records_distinct_real_baselines(monkeypatch: pytest.MonkeyPatch) -> None:
    org_id = _bootstrap_org_id()
    byte_sel = _Sel("whisper-cheap", 0.006)
    strong_sel = _Sel("whisper-strong", 0.020)

    async def fake_shadow(selection, audio_bytes, filename):
        if selection.model_ref == "whisper-cheap":
            return ("the quick brown fox", 500)
        return ("the quick brown fox jumped over", 900)

    monkeypatch.setattr(byte_av_dominance, "_shadow_transcribe", fake_shadow)

    async def go() -> None:
        row = await byte_av_dominance.measure_voice_baselines(
            org_id=org_id,
            attachment_id="att-distinct-1",
            byte_text="the quick brown fox",
            byte_cost_usd=0.003,
            byte_latency_ms=300,
            full_audio_bytes=b"RIFFfake",
            filename="a.wav",
            byte_selection=byte_sel,
            strong_selection=strong_sel,
            full_duration_ms=60_000,
        )
        assert row is not None
        # single-model: same model, full minute @ 0.006; multi: strong @ 0.020 — NOT identical.
        assert row.single_model_baseline_cost_usd == pytest.approx(0.006)
        assert row.multi_model_baseline_cost_usd == pytest.approx(0.020)
        assert row.single_model_baseline_cost_usd != row.multi_model_baseline_cost_usd
        assert row.single_model_baseline_alias == "whisper-cheap"
        assert row.multi_model_baseline_alias == "whisper-strong"
        # byte transcript == full-audio single transcript → WER 0 → no accuracy regression.
        assert row.single_model_accuracy_score == pytest.approx(0.0)
        assert row.attachment_id == "att-distinct-1"
        assert row.single_model_signed_cost_delta == pytest.approx(0.003)
        assert row.multi_model_signed_cost_delta == pytest.approx(0.017)

    asyncio.run(go())


def test_single_model_accuracy_reflects_trim_divergence(monkeypatch: pytest.MonkeyPatch) -> None:
    org_id = _bootstrap_org_id()
    byte_sel = _Sel("whisper-cheap", 0.006)

    async def fake_shadow(selection, audio_bytes, filename):
        # Full-audio transcript; the trimmed byte transcript dropped most words.
        return ("the quick brown fox jumps over the lazy dog", 500)

    monkeypatch.setattr(byte_av_dominance, "_shadow_transcribe", fake_shadow)

    async def go() -> None:
        row = await byte_av_dominance.measure_voice_baselines(
            org_id=org_id,
            attachment_id="att-divergent-2",
            byte_text="the dog",
            byte_cost_usd=0.001,
            byte_latency_ms=120,
            full_audio_bytes=b"RIFFfake",
            filename="a.wav",
            byte_selection=byte_sel,
            strong_selection=None,
            full_duration_ms=60_000,
        )
        assert row is not None
        # Trimming corrupted the transcript → negative accuracy past the floor.
        assert row.single_model_accuracy_score is not None
        assert row.single_model_accuracy_score < -0.05
        # Only one voice model → multi baseline collapses to absent.
        assert row.multi_model_baseline_cost_usd is None

    asyncio.run(go())


def test_shadow_transcribe_returns_text_and_latency(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    import byte_audio.native_bridge as nb

    async def fake_transcribe(**kwargs):
        return types.SimpleNamespace(text="hi there", provider_latency_ms=321)

    monkeypatch.setattr(nb, "transcribe", fake_transcribe)
    out = asyncio.run(byte_av_dominance._shadow_transcribe(_Sel("whisper-1", 0.006), b"audio", "a.wav"))
    assert out == ("hi there", 321)


def test_shadow_transcribe_returns_none_on_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import byte_audio.native_bridge as nb

    async def boom(**kwargs):
        raise RuntimeError("provider down")

    monkeypatch.setattr(nb, "transcribe", boom)
    assert asyncio.run(byte_av_dominance._shadow_transcribe(_Sel("whisper-1", 0.006), b"audio", "a.wav")) is None


def test_probe_from_video_route_builds_cost_estimate_probe() -> None:
    import types

    row = types.SimpleNamespace(
        direct_cost_estimate_usd=0.004,
        byte_cost_usd=0.001,
        chosen_provider="byte-org-vlm",
        question_class="visual",
    )
    probe = byte_av_dominance.probe_from_video_route(row)
    assert probe.modality == "video"
    assert probe.qclass == "visual"
    assert probe.provider_chosen == "byte-org-vlm"
    assert probe.byte_cost_usd == pytest.approx(0.001)
    assert probe.single_model.cost_usd == pytest.approx(0.004)
    assert probe.multi_model.cost_usd == pytest.approx(0.004)
    assert probe.accuracy_method == "cost_estimate"
    # Never measured for a route replay -> never asserted constants.
    assert probe.single_model.latency_ms is None
    assert probe.single_model.accuracy_score is None
    (single_cost, single_latency), (multi_cost, _multi_latency) = probe.signed_deltas()
    assert single_cost == pytest.approx(0.003)
    assert multi_cost == pytest.approx(0.003)
    assert single_latency is None  # route decisions carry no comparable latency
    # cost_estimate basis: accuracy was never measured, so the probe stays NEUTRAL
    # rather than claiming a win on cost alone (win requires measured accuracy).
    get_settings.cache_clear()
    assert probe.dominance_status() == NEUTRAL


def test_probe_from_video_route_defaults_for_sparse_rows() -> None:
    import types

    row = types.SimpleNamespace(direct_cost_estimate_usd=None, byte_cost_usd=None, chosen_provider=None, question_class="")
    probe = byte_av_dominance.probe_from_video_route(row)
    assert probe.qclass == "video_question"
    assert probe.provider_chosen == ""
    assert probe.byte_cost_usd == 0.0
    # An unpriced route has no baseline cost to replay — None, never a 0.0 claim.
    assert probe.single_model.cost_usd is None
    get_settings.cache_clear()
    assert probe.dominance_status() == NEUTRAL


def test_record_probe_persists_and_summary_rolls_up() -> None:
    org_id = _bootstrap_org_id()

    async def go() -> None:
        async with SessionLocal() as session:
            for byte_cost in (0.001, 0.002, 0.005):
                probe = _probe(
                    byte_cost=byte_cost,
                    single=BaselineResult(provider="byte_compatible", alias="alpha", cost_usd=byte_cost + 0.002, latency_ms=400, accuracy_score=0.0),
                    multi=BaselineResult(provider="byte_messages", alias="omega", cost_usd=byte_cost + 0.005, latency_ms=800, accuracy_score=0.0),
                )
                await record_probe(session, org_id=org_id, request_id=None, probe=probe)
            # A derived cost_estimate probe must appear in totals but never in win-rates.
            estimate_probe = byte_av_dominance.probe_from_voice_intake(
                provider_alias="byte_compatible",
                model_ref="alpha",
                full_cost_usd=0.009,
                byte_cost_usd=0.001,
                provider_latency_ms=120,
                transcript_text="hello",
            )
            await record_probe(session, org_id=org_id, request_id=None, probe=estimate_probe)
            await session.commit()

            summary = await workspace_summary(session, org_id=org_id, limit=10)
            assert summary["total_probes"] == 4
            assert summary["measured_probes"] == 3
            # cost_estimate rows ride totals/recent but are excluded from win-rates.
            assert summary["single_model_win_rate"] == 1.0
            assert summary["multi_model_win_rate"] == 1.0
            assert summary["both_sides_win_rate"] == 1.0
            assert len(summary["recent"]) == 4
            measured = [row for row in summary["recent"] if row["qclass"] == "transcribe"]
            assert len(measured) == 3
            for row in measured:
                assert row["dominance_status"] == byte_av_dominance.WIN
                assert row["single_model_signed_cost_delta"] is not None
                assert row["multi_model_signed_cost_delta"] is not None

    asyncio.run(go())
