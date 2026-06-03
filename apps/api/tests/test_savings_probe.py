from __future__ import annotations

import asyncio
from types import SimpleNamespace
from uuid import uuid4

from byte_api import savings_probe
from byte_api.db import SessionLocal, engine, init_db
from byte_api.models import Base, ByteRequestProbe, Organization
from byte_api.savings_probe import (
    DIVERGENT,
    DOMINANT,
    DOMINATED,
    EQUIVALENT,
    TRADEOFF,
    default_equivalence,
    record_chat_probe,
    should_probe_request,
)
from sqlalchemy import select

# --------------------------------------------------------------------------- #
# Real-session helpers (the probe must write to the actual byte_request_probe). #
# --------------------------------------------------------------------------- #


def _bootstrap_org_id() -> int:
    async def setup() -> int:
        await init_db()
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with SessionLocal() as session:
            org = Organization(name=f"probe-{uuid4().hex[:8]}", slug=f"probe-{uuid4().hex[:8]}")
            session.add(org)
            await session.commit()
            await session.refresh(org)
            return int(org.id)

    return asyncio.run(setup())


def _settings(*, enabled: bool = True, rate: float = 0.0, concurrency: int = 1) -> SimpleNamespace:
    return SimpleNamespace(
        ledger_probe_enabled=enabled,
        ledger_probe_rate=rate,
        ledger_probe_max_concurrency=concurrency,
    )


async def _fetch_probe(org_id: int, request_id: str) -> ByteRequestProbe | None:
    async with SessionLocal() as session:
        result = await session.execute(
            select(ByteRequestProbe).where(
                ByteRequestProbe.org_id == org_id,
                ByteRequestProbe.request_id == request_id,
            )
        )
        return result.scalar_one_or_none()


# --------------------------------------------------------------------------- #
# Fake session factory: records commits without a real DB (for never-raises /  #
# concurrency tests where we want full control over timing and failure).       #
# --------------------------------------------------------------------------- #


class _FakeSession:
    def __init__(self, log: list[str]) -> None:
        self._log = log
        self.added: list[object] = []

    async def __aenter__(self) -> _FakeSession:
        return self

    async def __aexit__(self, *exc: object) -> bool:
        return False

    def add(self, row: object) -> None:
        self.added.append(row)

    async def commit(self) -> None:
        self._log.append("commit")


def _fake_factory(log: list[str]):
    def factory() -> _FakeSession:
        return _FakeSession(log)

    return factory


# --------------------------------------------------------------------------- #
# should_probe_request                                                          #
# --------------------------------------------------------------------------- #


def test_should_probe_request_rate_zero_never_probes() -> None:
    settings = _settings(enabled=True, rate=0.0)
    assert all(not should_probe_request(settings) for _ in range(500))


def test_should_probe_request_rate_one_always_probes_when_enabled() -> None:
    settings = _settings(enabled=True, rate=1.0)
    assert all(should_probe_request(settings) for _ in range(500))


def test_should_probe_request_disabled_overrides_rate() -> None:
    # Even at rate 1.0, the disabled flag forces no probing.
    settings = _settings(enabled=False, rate=1.0)
    assert all(not should_probe_request(settings) for _ in range(500))


def test_should_probe_request_defaults_to_off() -> None:
    # A settings object missing the attributes entirely must not probe or raise.
    assert should_probe_request(SimpleNamespace()) is False


# --------------------------------------------------------------------------- #
# default_equivalence                                                          #
# --------------------------------------------------------------------------- #


def test_default_equivalence_classifies_equal_and_different() -> None:
    method, verdict = default_equivalence("Hello  World", "hello world")
    assert method == "normalized_exact"
    assert verdict == EQUIVALENT

    _, verdict_div = default_equivalence("hello world", "goodbye world")
    assert verdict_div == DIVERGENT


def test_default_equivalence_handles_empty_inputs() -> None:
    assert default_equivalence("", "")[1] == EQUIVALENT
    assert default_equivalence("text", "")[1] == DIVERGENT


# --------------------------------------------------------------------------- #
# record_chat_probe — persistence + signed deltas + hashes                     #
# --------------------------------------------------------------------------- #


def test_record_chat_probe_writes_row_with_deltas_and_hashes() -> None:
    org_id = _bootstrap_org_id()
    request_id = uuid4().hex
    byte_output = "the quick brown fox"
    baseline_output = "the quick brown fox"  # equivalent → dominant when cheaper

    async def run_baseline() -> tuple[str, float, int]:
        return baseline_output, 0.010, 800

    async def go() -> None:
        result = await record_chat_probe(
            org_id=org_id,
            request_id=request_id,
            byte_cost_usd=0.003,
            byte_latency_ms=300,
            byte_output=byte_output,
            baseline_alias="byte-baseline-cheap",
            run_baseline=run_baseline,
            session_factory=SessionLocal,
            settings=_settings(),
        )
        assert result is None  # fire-and-forget always returns None

        row = await _fetch_probe(org_id, request_id)
        assert row is not None
        assert row.byte_cost_usd == 0.003
        assert row.baseline_cost_usd == 0.010
        assert row.baseline_latency_ms == 800
        assert row.baseline_alias == "byte-baseline-cheap"
        # signed deltas are byte - baseline (negative = byte cheaper / faster).
        assert row.signed_cost_delta == 0.003 - 0.010
        assert row.signed_latency_delta == 300 - 800
        # hashes are sha256 of each output.
        assert row.byte_output_hash == savings_probe._output_hash(byte_output)
        assert row.baseline_output_hash == savings_probe._output_hash(baseline_output)
        assert len(row.byte_output_hash) == 64
        # equivalent + cheaper + faster → dominant.
        assert row.equivalence_verdict == EQUIVALENT
        assert row.dominance_status == DOMINANT

    asyncio.run(go())


def test_record_chat_probe_divergent_pricier_is_dominated() -> None:
    org_id = _bootstrap_org_id()
    request_id = uuid4().hex

    async def run_baseline() -> tuple[str, float, int]:
        # baseline is cheaper AND output differs → byte pricier + divergent = dominated.
        return "a totally different answer", 0.001, 100

    async def go() -> None:
        await record_chat_probe(
            org_id=org_id,
            request_id=request_id,
            byte_cost_usd=0.020,
            byte_latency_ms=900,
            byte_output="byte answer",
            baseline_alias="byte-baseline-cheap",
            run_baseline=run_baseline,
            session_factory=SessionLocal,
            settings=_settings(),
        )
        row = await _fetch_probe(org_id, request_id)
        assert row is not None
        assert row.equivalence_verdict == DIVERGENT
        assert row.dominance_status == DOMINATED

    asyncio.run(go())


def test_record_chat_probe_cheaper_but_divergent_is_tradeoff() -> None:
    org_id = _bootstrap_org_id()
    request_id = uuid4().hex

    async def run_baseline() -> tuple[str, float, int]:
        # byte is cheaper but the outputs diverge → no clean win → tradeoff.
        return "different content here", 0.050, 1000

    async def go() -> None:
        await record_chat_probe(
            org_id=org_id,
            request_id=request_id,
            byte_cost_usd=0.005,
            byte_latency_ms=200,
            byte_output="byte content",
            baseline_alias="byte-baseline",
            run_baseline=run_baseline,
            session_factory=SessionLocal,
            settings=_settings(),
        )
        row = await _fetch_probe(org_id, request_id)
        assert row is not None
        assert row.dominance_status == TRADEOFF

    asyncio.run(go())


def test_record_chat_probe_uses_custom_scorer() -> None:
    org_id = _bootstrap_org_id()
    request_id = uuid4().hex

    def always_equivalent(byte_output: str, baseline_output: str) -> tuple[str, str]:
        return "judge_model", EQUIVALENT

    async def run_baseline() -> tuple[str, float, int]:
        return "literally different text", 0.010, 800

    async def go() -> None:
        await record_chat_probe(
            org_id=org_id,
            request_id=request_id,
            byte_cost_usd=0.002,
            byte_latency_ms=300,
            byte_output="byte text",
            baseline_alias="byte-baseline",
            run_baseline=run_baseline,
            session_factory=SessionLocal,
            settings=_settings(),
            score_equivalence=always_equivalent,
        )
        row = await _fetch_probe(org_id, request_id)
        assert row is not None
        assert row.accuracy_method == "judge_model"
        assert row.equivalence_verdict == EQUIVALENT
        # custom scorer says equivalent + byte cheaper + faster → dominant.
        assert row.dominance_status == DOMINANT

    asyncio.run(go())


# --------------------------------------------------------------------------- #
# record_chat_probe — never raises, writes nothing on baseline failure         #
# --------------------------------------------------------------------------- #


def test_record_chat_probe_baseline_raises_returns_none_writes_nothing() -> None:
    log: list[str] = []

    async def boom() -> tuple[str, float, int]:
        raise RuntimeError("provider down")

    async def go() -> None:
        result = await record_chat_probe(
            org_id=1,
            request_id="req-fail",
            byte_cost_usd=0.003,
            byte_latency_ms=300,
            byte_output="byte",
            baseline_alias="byte-baseline",
            run_baseline=boom,
            session_factory=_fake_factory(log),
            settings=_settings(),
        )
        assert result is None

    asyncio.run(go())
    # No commit happened: a failing baseline writes nothing.
    assert log == []


def test_record_chat_probe_commit_failure_is_swallowed() -> None:
    async def run_baseline() -> tuple[str, float, int]:
        return "baseline out", 0.010, 800

    class _BrokenSession:
        async def __aenter__(self) -> _BrokenSession:
            return self

        async def __aexit__(self, *exc: object) -> bool:
            return False

        def add(self, row: object) -> None:
            pass

        async def commit(self) -> None:
            raise RuntimeError("db write failed")

    async def go() -> None:
        result = await record_chat_probe(
            org_id=1,
            request_id="req-dberr",
            byte_cost_usd=0.003,
            byte_latency_ms=300,
            byte_output="byte",
            baseline_alias="byte-baseline",
            run_baseline=run_baseline,
            session_factory=lambda: _BrokenSession(),
            settings=_settings(),
        )
        # A DB error during the probe must never propagate to the caller.
        assert result is None

    asyncio.run(go())


# --------------------------------------------------------------------------- #
# Concurrency guard                                                            #
# --------------------------------------------------------------------------- #


def test_semaphore_bounds_concurrency() -> None:
    # With max concurrency 1, two probes whose baselines overlap must not run their
    # baseline bodies at the same time.
    savings_probe._PROBE_SEMAPHORES.clear()
    state = {"active": 0, "max_active": 0}

    async def make_baseline(gate: asyncio.Event) -> tuple[str, float, int]:
        state["active"] += 1
        state["max_active"] = max(state["max_active"], state["active"])
        await gate.wait()
        state["active"] -= 1
        return "out", 0.010, 800

    async def go() -> None:
        gate = asyncio.Event()
        log: list[str] = []
        settings = _settings(concurrency=1)

        async def run_baseline() -> tuple[str, float, int]:
            return await make_baseline(gate)

        t1 = asyncio.create_task(
            record_chat_probe(
                org_id=1,
                request_id="c1",
                byte_cost_usd=0.003,
                byte_latency_ms=300,
                byte_output="b",
                baseline_alias="x",
                run_baseline=run_baseline,
                session_factory=_fake_factory(log),
                settings=settings,
            )
        )
        t2 = asyncio.create_task(
            record_chat_probe(
                org_id=1,
                request_id="c2",
                byte_cost_usd=0.003,
                byte_latency_ms=300,
                byte_output="b",
                baseline_alias="x",
                run_baseline=run_baseline,
                session_factory=_fake_factory(log),
                settings=settings,
            )
        )
        # Let both tasks reach the semaphore; only one should be inside its baseline.
        for _ in range(5):
            await asyncio.sleep(0)
        assert state["active"] == 1
        gate.set()
        await asyncio.gather(t1, t2)
        # Never more than one baseline body ran concurrently.
        assert state["max_active"] == 1
        # Both probes still committed (serially).
        assert log.count("commit") == 2

    asyncio.run(go())


def test_semaphore_allows_two_when_concurrency_is_two() -> None:
    savings_probe._PROBE_SEMAPHORES.clear()
    state = {"active": 0, "max_active": 0}

    async def make_baseline(gate: asyncio.Event) -> tuple[str, float, int]:
        state["active"] += 1
        state["max_active"] = max(state["max_active"], state["active"])
        await gate.wait()
        state["active"] -= 1
        return "out", 0.010, 800

    async def go() -> None:
        gate = asyncio.Event()
        log: list[str] = []
        settings = _settings(concurrency=2)

        async def run_baseline() -> tuple[str, float, int]:
            return await make_baseline(gate)

        tasks = [
            asyncio.create_task(
                record_chat_probe(
                    org_id=1,
                    request_id=f"d{i}",
                    byte_cost_usd=0.003,
                    byte_latency_ms=300,
                    byte_output="b",
                    baseline_alias="x",
                    run_baseline=run_baseline,
                    session_factory=_fake_factory(log),
                    settings=settings,
                )
            )
            for i in range(2)
        ]
        for _ in range(5):
            await asyncio.sleep(0)
        assert state["max_active"] == 2
        gate.set()
        await asyncio.gather(*tasks)

    asyncio.run(go())
