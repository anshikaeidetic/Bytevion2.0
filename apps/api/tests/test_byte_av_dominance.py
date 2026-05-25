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
            await session.commit()

            summary = await workspace_summary(session, org_id=org_id, limit=10)
            assert summary["total_probes"] == 3
            assert summary["single_model_win_rate"] == 1.0
            assert summary["multi_model_win_rate"] == 1.0
            assert summary["both_sides_win_rate"] == 1.0
            assert len(summary["recent"]) == 3
            for row in summary["recent"]:
                assert row["dominance_status"] == byte_av_dominance.WIN
                assert row["single_model_signed_cost_delta"] is not None
                assert row["multi_model_signed_cost_delta"] is not None

    asyncio.run(go())
