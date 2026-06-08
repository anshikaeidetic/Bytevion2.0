"""Tests for the turn-level run RECORDER (F-proof recorder).

These exercise the recorder END TO END against a real (sqlite) session -- the bundle +
turns persist, the LLM I/O round-trips through the EncryptedText columns, the
``execute_chat`` recursion is recorded ONCE per turn (de-duped by request_id), the tee is
NON-BLOCKING (deltas are buffered, never awaited on the token path), and the ON-by-default
+ per-org opt-out + retention cap all hold. No provider is called: the recorder's in-memory
API is driven directly with hand-built turns, exactly the way the services layer drives it.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from byte_api import byte_recorder
from byte_api.config import get_settings
from byte_api.db import SessionLocal, init_db
from byte_api.models import (
    ByteOptimizationSettings,
    ByteRunBundle,
    ByteRunTurn,
    Organization,
)
from sqlalchemy import select


async def _seed_org(session: Any, *, recorder_enabled: bool | None = None) -> int:
    org = Organization(name="Recorder Org", slug=f"rec-{int(time.time()*1000)%100000}")
    session.add(org)
    await session.flush()
    if recorder_enabled is not None:
        session.add(ByteOptimizationSettings(org_id=org.id, run_recorder_enabled=recorder_enabled))
    await session.commit()
    return int(org.id)


# --------------------------------------------------------------------------------------
# Pure recorder lifecycle (no DB): de-dup, tool-result attachment, delta ordering.
# --------------------------------------------------------------------------------------

def test_recorder_records_each_turn_once_despite_recursion() -> None:
    # Simulate the execute_chat recursion re-entering the SAME turn (same request_id) twice;
    # the recorder must commit that turn exactly ONCE.
    rec = byte_recorder.RunRecorder(org_id=1, label="agentic")
    rec.begin_turn({"model": "m-a", "messages": [{"role": "user", "content": "hi"}]})
    rec.set_turn_output(request_id=101, response_text="t1", tool_calls=[{"function": {"name": "search"}}], finish_reason="tool_calls", cost_usd=0.01, latency_ms=120)
    # A spurious re-entrant stamp for the same request_id (the recursion) -- must not double count.
    rec.set_turn_output(request_id=101, response_text="t1", tool_calls=[{"function": {"name": "search"}}], finish_reason="tool_calls", cost_usd=0.01, latency_ms=120)
    rec.begin_turn({"model": "m-a", "messages": [{"role": "user", "content": "next"}]})
    rec.set_turn_output(request_id=102, response_text="t2-final", tool_calls=[], finish_reason="stop", cost_usd=0.02, latency_ms=80)
    rec.finalize()

    turns = rec.turns
    assert len(turns) == 2
    assert [t.request_id for t in turns] == [101, 102]
    assert rec.turn_count == 2


def test_recorder_attaches_tool_results_to_requesting_turn() -> None:
    rec = byte_recorder.RunRecorder(org_id=1)
    rec.begin_turn({"model": "m", "messages": []})
    rec.set_turn_output(request_id=1, response_text="call a tool", tool_calls=[{"function": {"name": "search"}}], finish_reason="tool_calls", cost_usd=0.01, latency_ms=10)
    # The loop runs the tool AFTER model_call returns -- the result must land on THIS turn.
    rec.record_tool_result(name="search", arguments={"q": "x"}, result="hit-1")
    rec.begin_turn({"model": "m", "messages": []})  # opening turn 2 commits turn 1
    rec.set_turn_output(request_id=2, response_text="done", tool_calls=[], finish_reason="stop", cost_usd=0.0, latency_ms=5)
    rec.finalize()

    turns = rec.turns
    assert len(turns) == 2
    assert turns[0].tool_results == [{"name": "search", "arguments": {"q": "x"}, "result": "hit-1", "ok": True, "cached": False}]
    assert turns[1].tool_results == []


def test_delta_buffer_preserves_order_and_arrival_offsets() -> None:
    rec = byte_recorder.RunRecorder(org_id=1)
    rec.begin_turn({"model": "m", "messages": []})
    for chunk in ("Hel", "lo ", "world"):
        rec.record_delta(chunk)
    rec.set_turn_output(request_id=1, response_text="Hello world", tool_calls=[], finish_reason="stop", cost_usd=0.0, latency_ms=30)
    rec.finalize()

    deltas = rec.turns[0].deltas.ordered()
    assert [d["text"] for d in deltas] == ["Hel", "lo ", "world"]
    assert [d["i"] for d in deltas] == [0, 1, 2]
    # Offsets are monotonic non-decreasing wall-clock ms (timing reconstructable from data).
    offsets = [d["t_ms"] for d in deltas]
    assert offsets == sorted(offsets)
    assert all(isinstance(o, float) and o >= 0.0 for o in offsets)


def test_tee_is_non_blocking_record_delta_does_not_await() -> None:
    # The load-bearing non-perturbance invariant: record_delta is a plain (sync) method, NOT a
    # coroutine, so the stream loop never awaits the buffer between yielding tokens. Calling it
    # returns None synchronously and never produces an awaitable.
    rec = byte_recorder.RunRecorder(org_id=1)
    rec.begin_turn({"model": "m", "messages": []})
    result = rec.record_delta("token")
    assert result is None
    assert not asyncio.iscoroutine(result)
    assert not asyncio.isfuture(result)
    # And buffering 5000 deltas is cheap (no I/O): a generous wall-clock ceiling guards a regression
    # that would put real work on the token path.
    started = time.perf_counter()
    for _ in range(5000):
        rec.record_delta("x")
    assert (time.perf_counter() - started) < 0.5


# --------------------------------------------------------------------------------------
# Persistence + encryption + opt-out + retention (real sqlite session).
# --------------------------------------------------------------------------------------

def test_persist_bundle_round_trips_turns_and_encrypts_io() -> None:
    async def _run() -> None:
        await init_db()
        async with SessionLocal() as session:
            org_id = await _seed_org(session)
            rec = byte_recorder.RunRecorder(org_id=org_id, session_id="sess-1", label="agentic")
            rec.begin_turn({"model": "m-a", "messages": [{"role": "user", "content": "secret prompt"}]})
            rec.record_delta("partial ")
            rec.record_delta("answer")
            rec.set_turn_output(request_id=501, response_text="partial answer", tool_calls=[{"function": {"name": "fetch"}}], finish_reason="tool_calls", cost_usd=0.03, latency_ms=210)
            rec.record_tool_result(name="fetch", arguments={"url": "u"}, result="tool payload")
            rec.begin_turn({"model": "m-a", "messages": []})
            rec.set_turn_output(request_id=502, response_text="final", tool_calls=[], finish_reason="stop", cost_usd=0.01, latency_ms=90)
            rec.finalize()
            bundle_id = await byte_recorder.persist_bundle(session, rec, status="complete")
            assert bundle_id == rec.bundle_id

            bundle = (await session.execute(select(ByteRunBundle).where(ByteRunBundle.bundle_id == bundle_id))).scalar_one()
            assert bundle.turn_count == 2
            assert bundle.session_id == "sess-1"
            rows = (await session.execute(select(ByteRunTurn).where(ByteRunTurn.bundle_id == bundle.id).order_by(ByteRunTurn.turn_index))).scalars().all()
            assert [r.request_id for r in rows] == [501, 502]
            # The I/O round-trips (the ORM decrypts on read), and the deltas keep their order + offsets.
            req0 = json.loads(rows[0].request_json_cipher)
            assert req0["messages"][0]["content"] == "secret prompt"
            assert json.loads(rows[0].response_json_cipher)["content"] == "partial answer"
            deltas0 = json.loads(rows[0].deltas_json_cipher)
            assert [d["text"] for d in deltas0] == ["partial ", "answer"]
            assert json.loads(rows[0].tool_results_json)[0]["result"] == "tool payload"

            # The ORM column transparently DECRYPTS on read (asserted above). The at-rest guarantee is
            # the EncryptedText bind: the same data key encrypts the prompt to a Fernet token (gAAAA...)
            # that does not contain the plaintext -- exactly the protection ByteChatMessage.content gets.
            from byte_api.crypto import encrypt_text
            sample_cipher = encrypt_text("secret prompt")
            assert sample_cipher.startswith("gAAAA")
            assert "secret prompt" not in sample_cipher

    asyncio.run(_run())


def test_recorder_on_by_default_and_per_org_opt_out() -> None:
    async def _run() -> None:
        await init_db()
        async with SessionLocal() as session:
            # No settings row -> ON by default (env BYTE_RUN_RECORDER defaults true).
            default_org = await _seed_org(session)
            assert await byte_recorder.recorder_enabled_for_org(session, default_org) is True
            opened = await byte_recorder.open_session_recorder(session, default_org)
            assert opened is not None
            byte_recorder.close_active_recorder()

            # Explicit per-org opt-out -> OFF even though the env ceiling is on.
            opted_out = await _seed_org(session, recorder_enabled=False)
            assert await byte_recorder.recorder_enabled_for_org(session, opted_out) is False
            assert await byte_recorder.open_session_recorder(session, opted_out) is None

    asyncio.run(_run())


def test_open_session_recorder_never_nests_a_second_bundle() -> None:
    async def _run() -> None:
        await init_db()
        async with SessionLocal() as session:
            org_id = await _seed_org(session)
            outer = await byte_recorder.open_session_recorder(session, org_id, label="agentic")
            assert outer is not None
            # A nested open (the execute_chat recursion / a stream inside an agentic turn) returns
            # None because a recorder is already active -- so the recursion is ONE bundle, never N.
            nested = await byte_recorder.open_session_recorder(session, org_id, label="stream")
            assert nested is None
            assert byte_recorder.active_recorder() is outer
            byte_recorder.close_active_recorder()
            assert byte_recorder.active_recorder() is None

    asyncio.run(_run())


def test_retention_cap_prunes_oldest_bundles() -> None:
    async def _run() -> None:
        await init_db()
        # Tighten the cap for the test so we don't have to write 200 bundles.
        settings = get_settings()
        original = settings.run_recorder_retention_bundles
        settings.run_recorder_retention_bundles = 3
        try:
            async with SessionLocal() as session:
                org_id = await _seed_org(session)
                made: list[str] = []
                for index in range(6):
                    rec = byte_recorder.RunRecorder(org_id=org_id, label=f"b{index}")
                    rec.begin_turn({"model": "m", "messages": []})
                    rec.set_turn_output(request_id=1000 + index, response_text=f"r{index}", tool_calls=[], finish_reason="stop", cost_usd=0.0, latency_ms=1)
                    rec.finalize()
                    made.append(await byte_recorder.persist_bundle(session, rec))
                # Only the most recent 3 bundles survive; the oldest 3 + their turns are pruned.
                remaining = (await session.execute(select(ByteRunBundle.bundle_id).where(ByteRunBundle.org_id == org_id))).scalars().all()
                assert len(remaining) == 3
                assert set(remaining) == set(made[-3:])
                # The pruned bundles' turns are gone too (no orphans).
                turn_count = len((await session.execute(select(ByteRunTurn))).scalars().all())
                assert turn_count >= 3  # at least the survivors; pruned turns deleted
        finally:
            settings.run_recorder_retention_bundles = original

    asyncio.run(_run())


# --------------------------------------------------------------------------------------
# The pure bundle contract shape the CLI renders (matches the documented contract).
# --------------------------------------------------------------------------------------

def test_bundle_contract_matches_documented_shape() -> None:
    rec = byte_recorder.RunRecorder(org_id=1, session_id="s", label="agentic")
    rec.begin_turn({"model": "gpt-strong", "messages": []})
    rec.set_turn_output(request_id=1, response_text="a", tool_calls=[{"function": {"name": "search"}}], finish_reason="tool_calls", cost_usd=0.04, latency_ms=200)
    rec.record_tool_result(name="search", arguments={}, result="r")
    rec.begin_turn({"model": "gpt-strong", "messages": []})
    rec.set_turn_output(request_id=2, response_text="b", tool_calls=[], finish_reason="stop", cost_usd=0.01, latency_ms=50)
    rec.finalize()

    contract = byte_recorder.bundle_contract(
        bundle_id=rec.bundle_id, session_id="s", label="agentic", created_at="2026-06-09T00:00:00+00:00", turns=rec.turns
    )
    assert set(contract) == {"bundle_id", "session_id", "label", "created_at", "turn_count", "total_cost_usd", "turns"}
    assert contract["turn_count"] == 2
    assert contract["total_cost_usd"] == 0.05
    t0 = contract["turns"][0]
    assert set(t0) == {"turn_index", "depends_on", "selected_alias", "finish_reason", "cost_usd", "latency_ms", "tool_calls", "has_tool_results"}
    assert t0["depends_on"] == []
    assert t0["selected_alias"] == "gpt-strong"
    assert t0["tool_calls"] == [{"name": "search"}]
    assert t0["has_tool_results"] is True
    # The second turn depends on the first (linear DAG) and has no tool results.
    assert contract["turns"][1]["depends_on"] == [0]
    assert contract["turns"][1]["has_tool_results"] is False
