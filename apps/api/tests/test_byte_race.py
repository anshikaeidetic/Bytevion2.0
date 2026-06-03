"""Tests for the orchestration concurrency primitives in byte_api.byte_race.

These drive asyncio with ``asyncio.run`` (the suite does not configure
pytest-asyncio). They prove: first-accepted wins and losers are surfaced and
metered; raising factories are captured not propagated; nothing-accepted returns
``(None, outcomes)``; ``max_concurrency`` is honoured; and no orphan-task or
un-awaited-coroutine warnings escape the race.
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import warnings
from typing import Any

from byte_api.byte_race import overlap_dedup, race_first_accepted


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


def _factory(value: Any, *, delay: float = 0.0) -> Any:
    """Build a zero-arg factory that returns a fresh awaitable resolving to value."""

    def make() -> Any:
        async def body() -> Any:
            if delay:
                await asyncio.sleep(delay)
            return value

        return body()

    return make


def _raising_factory(exc: BaseException, *, delay: float = 0.0) -> Any:
    def make() -> Any:
        async def body() -> Any:
            if delay:
                await asyncio.sleep(delay)
            raise exc

        return body()

    return make


# ---------------------------------------------------------------------------
# race_first_accepted -- happy path
# ---------------------------------------------------------------------------


def test_first_accepted_wins_and_returns_no_losers_when_it_settles_first() -> None:
    # The fast factory settles first and is accepted before the slow one finishes.
    factories = [
        _factory("fast", delay=0.0),
        _factory("slow", delay=1.0),
    ]
    winner, losers = _run(
        race_first_accepted(factories, accept=lambda r: bool(r), max_concurrency=2)
    )
    assert winner == "fast"
    # The slow task was cancelled mid-flight, so it never produced a usable
    # outcome and is not recorded as a loser.
    assert losers == []


def test_rejected_results_become_losers_then_later_one_is_accepted() -> None:
    seen_losers: list[Any] = []
    # Two rejected (empty) results settle first; the third non-empty one wins.
    factories = [
        _factory("", delay=0.0),
        _factory("", delay=0.01),
        _factory("payload", delay=0.02),
    ]
    winner, losers = _run(
        race_first_accepted(
            factories,
            accept=lambda r: bool(r),
            max_concurrency=3,
            on_loser=seen_losers.append,
        )
    )
    assert winner == "payload"
    assert losers == ["", ""]
    # Each rejected result was metered exactly once.
    assert seen_losers == ["", ""]


def test_on_loser_called_for_each_loser_including_cancelled_presettled() -> None:
    metered: list[Any] = []
    # "a" and "b" are rejected (settle, fail accept). "win" is accepted. We use a
    # gate so several losers are already settled in the same wait-batch as the win.
    factories = [
        _factory("a", delay=0.0),
        _factory("b", delay=0.0),
        _factory("win", delay=0.0),
        _factory("late", delay=1.0),
    ]
    winner, losers = _run(
        race_first_accepted(
            factories,
            accept=lambda r: r == "win",
            max_concurrency=4,
            on_loser=metered.append,
        )
    )
    assert winner == "win"
    # "a" and "b" were rejected; "late" was still running and got cancelled (no
    # outcome). The metered set is exactly the rejected, settled losers.
    assert set(losers) == {"a", "b"}
    assert set(metered) == {"a", "b"}
    assert "late" not in metered


def test_presettled_value_loser_is_drained_and_metered_at_win() -> None:
    # Winner (seq 0) and a non-winning result (seq 1) both become ready in the
    # same wait wakeup. The loop settles the winner first, then drains the rest:
    # the already-finished seq-1 task is awaited (it returns a value, not a
    # cancellation) and is recorded + metered as a loser.
    metered: list[Any] = []
    barrier = asyncio.Event()

    def winner_factory() -> Any:
        async def body() -> str:
            await barrier.wait()
            return "win"

        return body()

    def settled_loser_factory() -> Any:
        async def body() -> str:
            await barrier.wait()
            return "also-done"

        return body()

    async def scenario() -> tuple[Any, list[Any]]:
        # Release both bodies in the same step so they complete together, then
        # run the race to completion.
        async def release() -> None:
            await asyncio.sleep(0)
            barrier.set()

        rel = asyncio.ensure_future(release())
        try:
            return await race_first_accepted(
                [winner_factory, settled_loser_factory],
                accept=lambda r: r == "win",
                max_concurrency=2,
                on_loser=metered.append,
            )
        finally:
            await rel

    winner, losers = _run(scenario())
    assert winner == "win"
    assert losers == ["also-done"]
    assert metered == ["also-done"]


def test_presettled_exception_loser_is_drained_and_metered_at_win() -> None:
    # Same race shape, but the trailing settled task raised: draining it at win
    # time captures the exception object as the loser (never propagates it).
    metered: list[Any] = []
    err = ValueError("settled-but-failed")
    barrier = asyncio.Event()

    def winner_factory() -> Any:
        async def body() -> str:
            await barrier.wait()
            return "win"

        return body()

    def failing_loser_factory() -> Any:
        async def body() -> str:
            await barrier.wait()
            raise err

        return body()

    async def scenario() -> tuple[Any, list[Any]]:
        async def release() -> None:
            await asyncio.sleep(0)
            barrier.set()

        rel = asyncio.ensure_future(release())
        try:
            return await race_first_accepted(
                [winner_factory, failing_loser_factory],
                accept=lambda r: r == "win",
                max_concurrency=2,
                on_loser=metered.append,
            )
        finally:
            await rel

    winner, losers = _run(scenario())
    assert winner == "win"
    assert losers == [err]
    assert metered == [err]


def test_metering_error_does_not_break_the_race() -> None:
    def boom(_outcome: Any) -> None:
        raise RuntimeError("meter exploded")

    factories = [
        _factory("", delay=0.0),  # rejected -> triggers on_loser which raises
        _factory("good", delay=0.01),
    ]
    winner, losers = _run(
        race_first_accepted(
            factories,
            accept=lambda r: bool(r),
            max_concurrency=2,
            on_loser=boom,
        )
    )
    # The raising meter callback is swallowed; the race still returns the winner.
    assert winner == "good"
    assert losers == [""]


# ---------------------------------------------------------------------------
# race_first_accepted -- raising factories captured, never propagated
# ---------------------------------------------------------------------------


def test_raising_awaitable_is_captured_as_loser_not_propagated() -> None:
    metered: list[Any] = []
    err = ValueError("provider blew up")
    factories = [
        _raising_factory(err, delay=0.0),
        _factory("recovered", delay=0.01),
    ]
    winner, losers = _run(
        race_first_accepted(
            factories,
            accept=lambda r: bool(r),
            max_concurrency=2,
            on_loser=metered.append,
        )
    )
    assert winner == "recovered"
    # The exception object itself is the recorded (and metered) loser.
    assert len(losers) == 1
    assert losers[0] is err
    assert metered == [err]


def test_factory_that_raises_on_construction_is_captured() -> None:
    err = RuntimeError("could not build awaitable")

    def bad_make() -> Any:
        raise err

    factories = [
        bad_make,
        _factory("ok", delay=0.0),
    ]
    winner, losers = _run(
        race_first_accepted(factories, accept=lambda r: bool(r), max_concurrency=2)
    )
    assert winner == "ok"
    assert losers == [err]


def test_all_factories_raise_returns_none_with_every_exception() -> None:
    e1, e2 = ValueError("one"), KeyError("two")
    factories = [
        _raising_factory(e1, delay=0.0),
        _raising_factory(e2, delay=0.01),
    ]
    winner, losers = _run(
        race_first_accepted(factories, accept=lambda r: bool(r), max_concurrency=2)
    )
    assert winner is None
    assert set(losers) == {e1, e2}


# ---------------------------------------------------------------------------
# race_first_accepted -- nothing accepted
# ---------------------------------------------------------------------------


def test_nothing_accepted_returns_none_and_all_outcomes() -> None:
    metered: list[Any] = []
    factories = [
        _factory("", delay=0.0),
        _factory(None, delay=0.01),
        _factory(0, delay=0.02),
    ]
    winner, losers = _run(
        race_first_accepted(
            factories,
            accept=lambda r: bool(r),  # rejects "", None, 0
            max_concurrency=2,
            on_loser=metered.append,
        )
    )
    assert winner is None
    # Every settled outcome is surfaced and metered exactly once.
    assert sorted(map(repr, losers)) == sorted(map(repr, ["", None, 0]))
    assert sorted(map(repr, metered)) == sorted(map(repr, ["", None, 0]))


def test_empty_factories_returns_none_and_empty_losers() -> None:
    winner, losers = _run(
        race_first_accepted([], accept=lambda r: True, max_concurrency=2)
    )
    assert winner is None
    assert losers == []


# ---------------------------------------------------------------------------
# race_first_accepted -- bounded concurrency
# ---------------------------------------------------------------------------


def test_max_concurrency_is_honoured_peak_never_exceeds_cap() -> None:
    state = {"now": 0, "peak": 0, "started_order": []}

    def tracking_factory(idx: int) -> Any:
        def make() -> Any:
            async def body() -> Any:
                state["started_order"].append(idx)
                state["now"] += 1
                state["peak"] = max(state["peak"], state["now"])
                # Hold the slot long enough that, were the cap not enforced, all
                # six would overlap and drive the peak to 6.
                await asyncio.sleep(0.02)
                state["now"] -= 1
                # Reject every result so the race must drain all factories.
                return ""

            return body()

        return make

    factories = [tracking_factory(i) for i in range(6)]
    winner, losers = _run(
        race_first_accepted(factories, accept=lambda r: bool(r), max_concurrency=2)
    )
    assert winner is None
    assert len(losers) == 6
    # Never more than two awaitables in flight at once.
    assert state["peak"] == 2
    # Backfill happened in submission order as slots freed up.
    assert state["started_order"] == [0, 1, 2, 3, 4, 5]


def test_unstarted_factories_skipped_when_early_winner_found() -> None:
    started: list[int] = []

    def tracking_factory(idx: int, value: str, delay: float) -> Any:
        def make() -> Any:
            async def body() -> str:
                started.append(idx)
                if delay:
                    await asyncio.sleep(delay)
                return value

            return body()

        return make

    # With cap=1 the factories run strictly one at a time. The first is accepted,
    # so factories 1 and 2 must never be constructed/started.
    factories = [
        tracking_factory(0, "win", 0.0),
        tracking_factory(1, "never", 0.0),
        tracking_factory(2, "never", 0.0),
    ]
    winner, losers = _run(
        race_first_accepted(factories, accept=lambda r: bool(r), max_concurrency=1)
    )
    assert winner == "win"
    assert losers == []
    assert started == [0]


def test_non_positive_concurrency_is_clamped_and_still_progresses() -> None:
    # A zero/negative cap must not hang; it is clamped to a single slot.
    factories = [_factory("x", delay=0.0), _factory("y", delay=0.0)]
    winner, _losers = _run(
        race_first_accepted(factories, accept=lambda r: r == "y", max_concurrency=0)
    )
    assert winner == "y"


# ---------------------------------------------------------------------------
# race_first_accepted -- no orphan tasks / un-awaited coroutine warnings
# ---------------------------------------------------------------------------


def test_no_orphan_task_or_unawaited_coroutine_warnings() -> None:
    async def scenario() -> None:
        # A long-running losing task is cancelled when the fast winner lands.
        factories = [
            _factory("winner", delay=0.0),
            _factory("loser-a", delay=5.0),
            _factory("loser-b", delay=5.0),
            _raising_factory(RuntimeError("boom"), delay=5.0),
        ]
        winner, _losers = await race_first_accepted(
            factories, accept=lambda r: r == "winner", max_concurrency=4
        )
        assert winner == "winner"

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # promote any RuntimeWarning to a failure
        _run(scenario())
        # Force finalization of any garbage so a leaked task/coroutine would warn.
        gc.collect()


def test_caller_cancellation_drains_inflight_without_warnings() -> None:
    async def scenario() -> None:
        started = asyncio.Event()

        def gated_factory() -> Any:
            async def body() -> str:
                started.set()
                await asyncio.sleep(5.0)
                return "late"

            return body()

        race = asyncio.ensure_future(
            race_first_accepted(
                [gated_factory, gated_factory],
                accept=lambda r: bool(r),
                max_concurrency=2,
            )
        )
        await started.wait()
        race.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await race

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _run(scenario())
        gc.collect()


# ---------------------------------------------------------------------------
# overlap_dedup
# ---------------------------------------------------------------------------


def test_overlap_dedup_full_overlap_drops_entire_continuation() -> None:
    # continuation is wholly a suffix of emitted -> nothing new to splice.
    assert overlap_dedup("hello world", "world") == ""


def test_overlap_dedup_partial_tail_head_overlap() -> None:
    # emitted ends with "abc", continuation starts with "abc" -> drop that prefix.
    assert overlap_dedup("...the quick brown", "brown fox jumps") == " fox jumps"


def test_overlap_dedup_picks_longest_overlap() -> None:
    # Both k=1 ("a") and k=3 ("aba") match; the longest must win.
    assert overlap_dedup("xxaba", "abaYY") == "YY"


def test_overlap_dedup_no_overlap_returns_continuation_unchanged() -> None:
    assert overlap_dedup("foo", "bar") == "bar"


def test_overlap_dedup_empty_emitted_returns_continuation() -> None:
    assert overlap_dedup("", "anything") == "anything"


def test_overlap_dedup_empty_continuation_returns_empty() -> None:
    assert overlap_dedup("emitted text", "") == ""


def test_overlap_dedup_both_empty() -> None:
    assert overlap_dedup("", "") == ""


def test_overlap_dedup_is_bounded_by_max_overlap() -> None:
    # The true overlap is 10 chars, but max_overlap caps the search at 4, so only
    # a 4-char seam can be detected and removed.
    emitted = "PREFIX" + "0123456789"
    continuation = "0123456789" + "TAIL"
    out = overlap_dedup(emitted, continuation, max_overlap=4)
    # k is capped at 4: emitted[-4:] == "6789", continuation[:4] == "0123" -> no
    # match at k<=4, so nothing is dropped.
    assert out == continuation


def test_overlap_dedup_respects_max_overlap_when_seam_fits() -> None:
    # A 3-char seam ("end") sits within max_overlap=3 and is removed.
    assert overlap_dedup("the end", "end of line", max_overlap=3) == " of line"


def test_overlap_dedup_zero_max_overlap_is_noop() -> None:
    assert overlap_dedup("abc", "abc", max_overlap=0) == "abc"
